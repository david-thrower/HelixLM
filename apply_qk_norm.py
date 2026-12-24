#!/usr/bin/env python3
"""
QK-norm on the HelixLM pool and update attention paths. Base: dc1a776.

What it does
------------
Adds four per-head RMSNorms (_ECMSAMemoryBase.__init__):

    pool_q_norm, pool_k_norm, update_q_norm, update_k_norm      each RMSNorm(Dh)

and applies them at the THREE sites that build pool/update attention, after the
head transpose so the last dim is Dh:

  A. _summarize_blocks            (pool attention)
  B. _latent_update               (writer, hot-cache path)
  C. _memory_scan, OFF branch     (writer, no-cache path -- an inline DUPLICATE
                                   of B; missing it would leave OFF unnormalised,
                                   the same asymmetry that compromised write_norm)

What it deliberately does NOT do
--------------------------------
  * does not split the fused pool_kv / update_kv Linears. They are already
    sliced by `kv.unbind(2)` before k reaches attention, so normalising the K
    half after the slice has the same effect for a fraction of the diff.
  * does not touch the consolidation divisor (S / count). That belongs to the
    other arms; mixing it in destroys single-variable attribution.
  * does not remove the Dh ** -0.5 scale. The scale was never missing; the norm
    is what was missing. Leaving it keeps this a one-variable change.
  * does not re-wrap pool_query as a Linear. It is (memory_slots, Dc) = one
    query per window, not per head; a Linear(Dc, Dc) would change its size and
    meaning. Normalising it where it is used is the correct fix.

Verification: refuses to write unless every site matches exactly once.
"""
import pathlib
import subprocess
import sys

P = pathlib.Path("helix_lm/nodes.py")
if not P.exists():
    sys.exit(f"FAILED: {P} not found - run from the repo root")

src = P.read_text()
orig = src

print("=== pre-flight ===")
print(f"  lines                        : {len(src.splitlines())}")
print(f"  write_norm present (should be False): {'write_norm' in src}")
print(f"  divisor is base 'count' (should be True): "
      f"{'S = S / count.clamp_min(1.0)[:, None, None]' in src}")
if "write_norm" in src:
    sys.exit("FAILED: this tree already has write_norm - you are not on the dc1a776 base. "
             "Branch from from-83-use-smollm2-plus-fineweb instead.")

# --- 1. insert the four norm modules after memory_norm ---------------------
ANCHOR = "        self.memory_norm = RMSNorm(Dc)\n"
if src.count(ANCHOR) != 1:
    sys.exit(f"FAILED: anchor for the norm modules matched {src.count(ANCHOR)} times, expected 1")

NORMS = '''        # QK-norm: bound the pool and update attention logits. Pool K,
        # pool_query and update_kv receive no normalisation, so their pre-softmax
        # logits grow with weight norm - lambda_max rises from 10-27 at 10M
        # tokens to ~194 at scale. Per-head RMSNorm over compressed_head_dim,
        # gain initialised to 1. The Dh ** -0.5 scale is kept: it was present,
        # the bound is what was missing. Empty rows are masked downstream, so
        # S == 0 stays safe.
        self.pool_q_norm = RMSNorm(self.compressed_head_dim)
        self.pool_k_norm = RMSNorm(self.compressed_head_dim)
        self.update_q_norm = RMSNorm(self.compressed_head_dim)
        self.update_k_norm = RMSNorm(self.compressed_head_dim)
'''
src = src.replace(ANCHOR, ANCHOR + NORMS, 1)
print("added: 4 per-head RMSNorm modules")

# --- 2. site A: pool attention --------------------------------------------
SITE_A_OLD = """        q = self.pool_query.view(1, self.memory_slots, self.compressed_heads,
                                 self.compressed_head_dim).expand(N, -1, -1, -1)
        q = q.transpose(1, 2).contiguous()
"""
SITE_A_NEW = SITE_A_OLD + """        k = self.pool_k_norm(k)
        q = self.pool_q_norm(q)
"""
if src.count(SITE_A_OLD) != 1:
    sys.exit(f"FAILED: pool site matched {src.count(SITE_A_OLD)} times, expected 1")
src = src.replace(SITE_A_OLD, SITE_A_NEW, 1)
print("patched: _summarize_blocks (pool Q/K)")

# --- 3. sites B and C: the two writer copies, differing only by indent -----
SITE_B_OLD = """        q = self.update_q(M).view(B, self.memory_slots, H, Dh).transpose(1, 2).contiguous()
        kv = self.update_kv(S).view(B, self.memory_slots, 2, H, Dh)
        k, v = kv.unbind(2)
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
"""
SITE_C_OLD = """                q = self.update_q(M).view(B, self.memory_slots, H, Dh).transpose(1, 2).contiguous()
                kv = self.update_kv(S).view(B, self.memory_slots, 2, H, Dh)
                k, v = kv.unbind(2)
                k = k.transpose(1, 2).contiguous()
                v = v.transpose(1, 2).contiguous()
"""

for label, old, ind in (("_latent_update (hot-cache writer)", SITE_B_OLD, "        "),
                        ("_memory_scan OFF branch (duplicate writer)", SITE_C_OLD, "                ")):
    if src.count(old) != 1:
        sys.exit(f"FAILED: {label} matched {src.count(old)} times, expected 1")
    src = src.replace(old, old + f"{ind}k = self.update_k_norm(k)\n"
                                  f"{ind}q = self.update_q_norm(q)\n", 1)
    print(f"patched: {label}")

# --- 4. verify ------------------------------------------------------------
# Each is DEFINED once. Application counts differ on purpose: the writer exists
# in two copies (_latent_update and the inline OFF branch in _memory_scan), so
# the update norms must appear twice. A count of 1 there would mean the OFF path
# was left unnormalised - the exact asymmetry that compromised write_norm.
EXPECTED = {
    "pool_q_norm": 1,      # _summarize_blocks only
    "pool_k_norm": 1,      # _summarize_blocks only
    "update_q_norm": 2,    # _latent_update + _memory_scan OFF branch
    "update_k_norm": 2,    # _latent_update + _memory_scan OFF branch
}
for name, n_apply in EXPECTED.items():
    assert src.count(f"self.{name} = RMSNorm") == 1, f"{name} not defined exactly once"
    got = src.count(f"self.{name}(")
    assert got == n_apply, (f"{name} applied {got} times, expected {n_apply} "
                            "(2 = both writer copies, 1 = pool path only)")
print("verified: pool norms applied once each, update norms applied in both writer copies")

assert src.count("S = S / count.clamp_min(1.0)[:, None, None]") == 1, \
    "the divisor changed - it must not be touched on this branch"
assert "write_norm" not in src, "write_norm leaked in"
assert "self.pool_kv = nn.Linear(Dc, 2 * Dc)" in src, "pool_kv was split - it should not be"
assert "self.update_kv = nn.Linear(Dc, 2 * Dc)" in src, "update_kv was split - it should not be"

if src == orig:
    print("\nno changes needed - already patched")
else:
    P.write_text(src)
    print(f"\nwrote {P}: {len(orig.splitlines())} -> {len(src.splitlines())} lines "
          f"(+{len(src.splitlines()) - len(orig.splitlines())})")

for args in (["diff", "--stat", "--", "helix_lm/nodes.py"],):
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True)
        if out.stdout.strip():
            print(out.stdout.rstrip())
    except FileNotFoundError:
        print("(git unavailable - skipping diff)")

#!/usr/bin/env python3
"""
Land the removed-decay arm: S = S / sqrt(count), with write_norm gone.

Edits by locating lines, not by diff context, so it cannot fail the way a
pasted patch does. State-agnostic: from either the base tree (no write_norm)
or the write-norm tree (write_norm at ~209 and ~506) it produces the same end
state - base + sqrt(count), no write_norm. Idempotent, and it reports what it
found so you can confirm which path it took.
"""
import pathlib
import subprocess
import sys

P = pathlib.Path("helix_lm/nodes.py")
if not P.exists():
    sys.exit(f"FAILED: {P} not found - run from the repo root")

lines = P.read_text().splitlines(keepends=True)
before_n = len(lines)
text = "".join(lines)

has_init = "self.write_norm = RMSNorm(Dc)" in text
has_apply = "S = self.write_norm(S)" in text
has_sqrt = "count.clamp_min(1.0).sqrt()" in text

print("=== found ===")
print(f"  write_norm in __init__   : {has_init}")
print(f"  write_norm applied to S  : {has_apply}")
print(f"  sqrt divisor present     : {has_sqrt}")
print(f"  lines                    : {before_n}")


def remove_with_comments(marker):
    """Delete the line containing marker, plus contiguous comment lines above it.

    Returns the removed span as text, or None if the marker is absent.
    """
    hits = [i for i, l in enumerate(lines) if marker in l]
    if not hits:
        return None
    if len(hits) > 1:
        sys.exit(f"FAILED: '{marker}' found on {len(hits)} lines: {hits} - "
                 "refusing to guess which one to edit")
    idx = hits[0]
    start = idx
    while start - 1 >= 0 and lines[start - 1].lstrip().startswith("#"):
        start -= 1
    removed = "".join(lines[start:idx + 1])
    del lines[start:idx + 1]
    return removed


# --- 1. drop write_norm from __init__ (and the comment explaining it) -----
r = remove_with_comments("self.write_norm = RMSNorm(Dc)")
print(f"removed __init__ block    : {r.count(chr(10)) if r else 0} lines"
      + (" (none present)" if r is None else ""))

# --- 2. drop the normalisation applied to S -------------------------------
r = remove_with_comments("S = self.write_norm(S)")
print(f"removed S-write_norm block: {r.count(chr(10)) if r else 0} lines"
      + (" (none present)" if r is None else ""))

# --- 3. swap the divisor: count -> sqrt(count) ----------------------------
changed = False
for i, line in enumerate(lines):
    if "S = S / count.clamp_min(1.0)[:, None, None]" in line:
        lines[i] = line.replace(
            "count.clamp_min(1.0)[:, None, None]",
            "count.clamp_min(1.0).sqrt()[:, None, None]")
        changed = True
        break

if changed:
    print("divisor                   : count -> sqrt(count)")
elif has_sqrt:
    print("divisor                   : already sqrt(count)")
else:
    sys.exit("FAILED: divisor line 'S = S / count.clamp_min(1.0)[:, None, None]' "
             "not found - nothing written")

new_text = "".join(lines)

# --- 4. verify before writing ---------------------------------------------
assert "write_norm" not in new_text, "write_norm survived the edit"
assert new_text.count("count.clamp_min(1.0).sqrt()") == 1, \
    f"expected one sqrt divisor, found {new_text.count('count.clamp_min(1.0).sqrt()')}"

if new_text == text:
    print("\nno changes needed - already in the target state")
else:
    P.write_text(new_text)
    print(f"\nwrote {P}: {before_n} -> {len(lines)} lines")

# --- 5. show the result ---------------------------------------------------
for args in (["diff", "--stat", "--", "helix_lm/nodes.py"],
             ["diff", "-U0", "--", "helix_lm/nodes.py"]):
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True)
        if out.stdout.strip():
            print(out.stdout.rstrip())
    except FileNotFoundError:
        print("(git unavailable - skipping diff)")
        break

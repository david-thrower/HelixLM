#!/usr/bin/env python3
"""
Minimal CPU demo for ErrorCorrectingMultiScaleAttnNode (ECMSA).
Tests multi-scale windowed attention on a small model.
Uses PretrainTrainer for continuous token windows (no padding, no document-aware chunking).

NOTE: the sweep numbers cited in earlier revisions of this script were measured
before the H1/G3/WSD fixes (clobbered node init, constant-LR cosine, and
fixed-stride/derived-J bugs). They are historical and unverified; re-measure
after this fix set before locking defaults.

Parameter rules baked into the derived values below:
  - N_HEADS must divide D_MODEL (asserted).
  - COMPRESSED_DIM must be divisible by COMPRESSED_HEADS (asserted).
  - Fixed stride is enabled for MAX_SEQ_LEN <= 512 (certain fix for the H1
    dead-write path; at seq 512 both stride modes give the same W=32/J=16).
    Above 512 it is a design choice and needs an A/B with a long-context probe.
  - W (memory block) is read back from the built node (node.memory_block),
    J = ceil(seq_len / W); assert 1 <= H <= J - 2 and J - H - 1 >= 2
    (first write sees M=0, so update_q.weight needs a second read-later write).
  - No divisibility rule between K and V: K is the slot count, V the read-view count.
  - local_window / coarse_window need not divide seq_len (padding is masked).
  - The H7 forward+backward gate uses real text, strict_nan_check=True,
    isfinite gradients, and a relative floor against the global grad norm.
"""
import random
from math import ceil

from datasets import load_dataset
import torch

from helix_lm import HelixConfig, HelixForCausalLM, HelixTokenizer, PretrainTrainer
from helix_lm.nodes import ErrorCorrectingMultiScaleAttnNode


# ---------------------------------------------------------------------------
# Key scaling constants: set these at the top, everything else derives.
# ---------------------------------------------------------------------------
MAX_SEQ_LEN = 96          # 96 / 128 / 256 / 512 verified; any multiple of LOCAL_WINDOW
D_MODEL = 256             # small_v2 width
N_HEADS = D_MODEL // 64   # 4 at D_MODEL=256; must divide D_MODEL

EPOCHS = 2
NUM_SAMPLES = 750
VAL_SPLIT = 0.1
BATCH_SIZE = 8
LR = 5e-4
WARMUP_STEPS = 30
MIN_LR_RATIO = 0.1        # WSD decay floor (must be < 1.0)
TOKENIZER_NAME = "HuggingFaceTB/SmolLM2-135M"

EXAMPLE_PROMPTS = [
    "The next day, something unexpected",
    "I have an idea, Ben. Let's build a",
    "The oyster and its friends decided to make"
]
GENERATED_EXAMPLE_LENGTH = 50

# ---------------------------------------------------------------------------
# Derived architecture / ECMSA constants
# ---------------------------------------------------------------------------
LOCAL_WINDOW = 32
COARSE_WINDOW = MAX_SEQ_LEN // 2

# H1 fix: fixed stride makes the memory block
# W = max(1, MAX_SEQ_LEN // COMPRESSED_WINDOWS) tokens, so J = ceil(MAX_SEQ_LEN / W)
# (= K when MAX_SEQ_LEN is divisible by K) instead of MAX_SEQ_LEN / LOCAL_WINDOW.
# Certain for seq <= 512; above 512 A/B before deciding.
ECMSA_FIXED_STRIDE = MAX_SEQ_LEN <= 512

# K = number of learned latent memory slots (memory_slots); with fixed stride
# it also sets the memory block W = max(1, MAX_SEQ_LEN // K) and block count
# J = ceil(MAX_SEQ_LEN / W). No divisibility relation with V.
COMPRESSED_WINDOWS = 16
MEMORY_BLOCK = (
    max(1, MAX_SEQ_LEN // COMPRESSED_WINDOWS) if ECMSA_FIXED_STRIDE else LOCAL_WINDOW
)
NUM_BLOCKS = ceil(MAX_SEQ_LEN / MEMORY_BLOCK)

# Compressed pathway widths.
COMPRESSED_DIM = D_MODEL // 2                     # Dc = 128
COMPRESSED_HEADS = max(1, N_HEADS // 2)           # 2; Dc must be divisible by this
CORRECTOR_DIM = D_MODEL // 2                      # 128
COMPRESSED_FFN_DIM = int(round(2.0 * COMPRESSED_DIM))  # ffn_expansion * Dc = 256

# --- Episodic hot-cache / rehearsal knobs -----------------------------------
# Rule: 1 <= H <= J - 2 and J - H - 1 >= 2 (the first write has M=0, so
# update_q.weight needs a second read-later write to receive gradient).
EPISODIC_HOT_BLOCKS = min(2, NUM_BLOCKS - 3)

# V = number of independent read views from the same memory bank. Dominant
# wall-clock cost (V sequential read loops); no divisibility relation to K.
COMPRESSED_VIEWS = max(4, N_HEADS)

# Rehearsal history: only the last (R+1) overflow records are rehearsed per
# event; capped at 10 so long sequences stay bounded.
EPISODIC_REHEARSAL_HISTORY = min(
    10, max(0, NUM_BLOCKS - EPISODIC_HOT_BLOCKS - 1)
)

# P=1 is the default (noise is still applied via sigma, resolved mode
# "noisy_single"); set P>1 for "noisy_replicas".
EPISODIC_REHEARSAL_REPLICAS = 1
EPISODIC_REHEARSAL_NOISE_STD = 0.05


def count_windows(texts, tokenizer, seq_len):
    """Count full seq_len windows exactly as ContinuousWindowDataset yields them.

    Mirrors ContinuousWindowDataset._token_stream: strip, skip empty texts,
    append eos_token_id when present, then drop the incomplete tail.
    """
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    total_tokens = 0
    for text in texts:
        stripped = text.strip()
        if not stripped:
            continue
        total_tokens += len(tokenizer.encode(stripped, add_special_tokens=False))
        if eos_token_id is not None:
            total_tokens += 1
    return total_tokens // seq_len


def make_gate_batch(texts, tokenizer, seq_len, batch_size=2):
    """Build a real-text gate batch (right-padded, padded labels = -100)."""
    ids_list = []
    for text in texts[:batch_size]:
        ids = tokenizer.encode(text.strip(), add_special_tokens=False)[:seq_len]
        if len(ids) < 2:
            ids = ids + [tokenizer.eos_token_id] * (2 - len(ids))
        ids_list.append(ids)
    x = torch.full((len(ids_list), seq_len), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(ids_list), seq_len), dtype=torch.long)
    labels = torch.full((len(ids_list), seq_len), -100, dtype=torch.long)
    for i, ids in enumerate(ids_list):
        n = len(ids)
        ids_t = torch.tensor(ids, dtype=torch.long)
        x[i, :n] = ids_t
        mask[i, :n] = 1
        labels[i, :n] = ids_t
    return x, mask, labels


def main():
    random.seed(42)
    torch.manual_seed(42)

    # Fail fast on the parameter rules before building anything.
    assert D_MODEL % N_HEADS == 0, "N_HEADS must divide D_MODEL"
    assert COMPRESSED_DIM % COMPRESSED_HEADS == 0, (
        "COMPRESSED_DIM must be divisible by COMPRESSED_HEADS "
        "(the node otherwise silently falls back to 1 compressed head)")
    assert 1 <= EPISODIC_HOT_BLOCKS <= NUM_BLOCKS - 2, (
        f"episodic_hot_blocks={EPISODIC_HOT_BLOCKS} must satisfy "
        f"1 <= H <= J - 2 = {NUM_BLOCKS - 2}")
    assert NUM_BLOCKS - EPISODIC_HOT_BLOCKS - 1 >= 2, (
        f"J - H - 1 = {NUM_BLOCKS - EPISODIC_HOT_BLOCKS - 1} must be >= 2 so "
        "update_q.weight receives gradient from a non-first read-later write")
    assert EPISODIC_REHEARSAL_HISTORY >= 0 and EPISODIC_REHEARSAL_REPLICAS >= 1

    tokenizer = HelixTokenizer(TOKENIZER_NAME)
    vocab_size = len(tokenizer)
    print(f"Vocab size: {vocab_size}")

    cfg = HelixConfig.small_v2(
        vocab_size=vocab_size,
        seq_len=MAX_SEQ_LEN,
        tokenizer_name=TOKENIZER_NAME,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_columns=3,
        batch_size=BATCH_SIZE,
        use_titans_memory=False,
        n_loops=3,
        ffn_expansion=2.67,
        lateral_p=0.7,
        vertical_p=0.9,
        attention_mode="multi_scale_windowed",
        local_window=LOCAL_WINDOW,
        coarse_window=COARSE_WINDOW,
        compressed_windows=COMPRESSED_WINDOWS,
        compressed_views=COMPRESSED_VIEWS,
        compressed_dim=COMPRESSED_DIM,
        compressed_heads=COMPRESSED_HEADS,
        corrector_dim=CORRECTOR_DIM,
        # ABLATION: separate FFN block for each of q, k, v after the compressed
        # down-projection. Width follows ffn_expansion (matched-ratio default,
        # here 2.0 * Dc = 256).
        compressed_qkv_ffn=True,
        compressed_qkv_ffn_residual=True,
        compressed_qkv_ffn_prenorm=True,
        compressed_ffn_dim=COMPRESSED_FFN_DIM,
        # ABLATION: the most recent EPISODIC_HOT_BLOCKS blocks stay exact
        # (hot-addressable). Older blocks overflow into latent memory and are
        # consolidated with up to EPISODIC_REHEARSAL_HISTORY previous overflow
        # records, EPISODIC_REHEARSAL_REPLICAS deterministic replicas per record
        # and fixed-noise std EPISODIC_REHEARSAL_NOISE_STD.
        episodic_hot_cache=True,
        episodic_hot_blocks=EPISODIC_HOT_BLOCKS,
        episodic_rehearsal_history=EPISODIC_REHEARSAL_HISTORY,
        episodic_rehearsal_replicas=EPISODIC_REHEARSAL_REPLICAS,
        episodic_rehearsal_noise_std=EPISODIC_REHEARSAL_NOISE_STD,
        ecmsa_fixed_stride=ECMSA_FIXED_STRIDE,
        strict_nan_check=True,
        consensus_type="cosine",
        corrector_type="ffn",
        dropout=0.0,
        attn_dropout=0.0,
        warmup_steps=WARMUP_STEPS,
        lr=LR,
        lr_schedule="wsd",
        wsd_decay_frac=0.2,
    )

    cfg.pad_token_id = tokenizer.pad_token_id
    cfg.eos_token_id = tokenizer.eos_token_id
    cfg.bos_token_id = tokenizer.bos_token_id

    assert cfg.compressed_qkv_ffn_mode == "residual_prenorm"
    assert cfg.compressed_episodic_mode == "noisy_single", cfg.compressed_episodic_mode
    assert cfg.strict_nan_check is True
    assert cfg.lr_schedule == "wsd"

    model = HelixForCausalLM(cfg)

    # ---- Read W/J from the built node and assert the intended init (G3) ----
    ecmsa_nodes = [
        m for m in model.modules()
        if isinstance(m, ErrorCorrectingMultiScaleAttnNode)
    ]
    assert ecmsa_nodes, "no ECMSA node found in the built model"
    node_W = int(ecmsa_nodes[0].memory_block)
    for node in ecmsa_nodes:
        assert int(node.memory_block) == node_W
        assert torch.allclose(
            node.update_gate.bias.detach(),
            torch.full_like(node.update_gate.bias, -2.0),
            atol=1e-6,
        ), "G3: update_gate.bias was clobbered by _init_weights"
        if getattr(node, "compressed_qkv_ffn", False) and getattr(
            node, "compressed_qkv_ffn_residual", False
        ):
            for name in ("q_path_ffn", "k_path_ffn", "v_path_ffn"):
                last = getattr(node, name)[-1]
                assert last.weight.detach().abs().max().item() == 0.0, (
                    f"G3: {name} last weight not identity-initialized")
                if last.bias is not None:
                    assert last.bias.detach().abs().max().item() == 0.0, (
                        f"G3: {name} last bias not identity-initialized")
    assert node_W == MEMORY_BLOCK, (node_W, MEMORY_BLOCK)
    J = ceil(MAX_SEQ_LEN / node_W)
    assert J == NUM_BLOCKS, (J, NUM_BLOCKS)
    assert J - EPISODIC_HOT_BLOCKS - 1 >= 2
    print(f"Compressed Q/K/V FFN mode: {cfg.compressed_qkv_ffn_mode}")
    print(
        "Episodic overflow mode: "
        f"{cfg.compressed_episodic_mode} "
        f"(hot_blocks={cfg.episodic_hot_blocks}, "
        f"history={cfg.episodic_rehearsal_history}, "
        f"replicas={cfg.episodic_rehearsal_replicas}, "
        f"noise_std={cfg.episodic_rehearsal_noise_std})"
    )
    print(
        f"Derived: seq_len={MAX_SEQ_LEN}, fixed_stride={ECMSA_FIXED_STRIDE}, "
        f"memory_block={node_W} (node), blocks={J}, "
        f"windows={COMPRESSED_WINDOWS}, views={COMPRESSED_VIEWS}, "
        f"read_keys={COMPRESSED_WINDOWS + EPISODIC_HOT_BLOCKS * node_W}, "
        f"consolidations/forward={max(0, J - EPISODIC_HOT_BLOCKS)}"
    )

    # Data
    ds = load_dataset("david-thrower/HelixLM-pretrain-1B-raw-balanced-5M-corrected-structure")
    texts = ds["pretrain_train"]['text'][:NUM_SAMPLES]

    random.seed(42)
    random.shuffle(texts)

    split_idx = ceil(NUM_SAMPLES * (1 - VAL_SPLIT))
    train_texts = texts[:split_idx]
    val_texts = texts[split_idx:]

    # H7 smoke gate: one forward+backward on real text must give every
    # latent-memory write parameter a finite, non-negligible gradient.
    gate_names = (
        "pool_query", "pool_kv", "pool_out", "update_q", "update_kv",
        "update_out", "update_gate", "memory_norm",
    )
    def _is_write_param(name):
        parts = name.split(".")
        return parts[-1] in gate_names or (len(parts) >= 2 and parts[-2] in gate_names)
    gate_params = [(n, q) for n, q in model.named_parameters()
                   if _is_write_param(n)]
    for node in ecmsa_nodes:
        node.strict_nan_check = True
    gate_x, gate_mask, gate_labels = make_gate_batch(
        train_texts, tokenizer, MAX_SEQ_LEN, batch_size=2)
    model.train()
    gate_out = model(input_ids=gate_x, labels=gate_labels, attention_mask=gate_mask)
    gate_out.loss.backward()

    total_grad_norm = torch.sqrt(sum(
        (p.grad.detach().float().norm() ** 2
         for p in model.parameters() if p.grad is not None),
        torch.zeros((), dtype=torch.float32),
    )).item()
    gate_none, gate_nonfinite, gate_weak = [], [], []
    for name, p in gate_params:
        if p.grad is None:
            gate_none.append(name)
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            gate_nonfinite.append(name)
            continue
        rel = g.float().norm().item() / max(total_grad_norm, 1e-30)
        if rel <= 1e-8:
            gate_weak.append((name, rel))
    assert gate_params and not gate_none and not gate_nonfinite and not gate_weak, (
        f"H7 grad gate failed: write_params={len(gate_params)} "
        f"grad_None={len(gate_none)} nonfinite={len(gate_nonfinite)} "
        f"weak={gate_weak[:4]} sample_missing={(gate_none + gate_nonfinite)[:4]} "
        f"total_grad_norm={total_grad_norm:.3e}"
    )
    print(
        f"H7 grad gate OK: {len(gate_params)} memory-write params, "
        f"0 grad-None, 0 non-finite, 0 weak "
        f"(rel floor 1e-8; total_grad_norm={total_grad_norm:.3e}; "
        f"W={node_W}, J={J}, H={EPISODIC_HOT_BLOCKS})"
    )
    model.zero_grad(set_to_none=True)
    torch.manual_seed(42)

    model.forward = torch.compile(model.forward)
    params = model.count_parameters()
    print(f"Parameters: {params['total']:,}")

    # WSD needs a real horizon. Count full windows the same way the dataset
    # will, then convert to optimizer steps (grad_accum_steps=1 in this demo).
    windows_per_epoch = count_windows(train_texts, tokenizer, MAX_SEQ_LEN)
    batches_per_epoch = (
        ceil(windows_per_epoch / cfg.batch_size) if windows_per_epoch > 0 else 0
    )
    total_optimizer_steps = max(1, batches_per_epoch * EPOCHS)
    print(
        f"WSD horizon: {windows_per_epoch} windows/epoch, "
        f"{batches_per_epoch} batches/epoch -> {total_optimizer_steps} optimizer steps "
        f"(warmup={cfg.warmup_steps}, decay_frac={cfg.wsd_decay_frac}, "
        f"min_lr_ratio={MIN_LR_RATIO})"
    )

    # Use PretrainTrainer (continuous windows) instead of the legacy Trainer
    trainer = PretrainTrainer(
        model=model,
        cfg=cfg,
        train_texts=train_texts,
        val_texts=val_texts,
        tokenizer=tokenizer,
        output_dir="./checkpoints_multiscale_episodic_sweep_defaults",
        example_prompts=EXAMPLE_PROMPTS,
        generated_example_length=GENERATED_EXAMPLE_LENGTH,
        total_optimizer_steps=total_optimizer_steps,
        min_lr_ratio=MIN_LR_RATIO,
    )

    history = trainer.train(num_epochs=EPOCHS)

    model.save_pretrained("./helix-multiscale-demo-sweep-defaults")
    print("\nModel saved to ./helix-multiscale-demo-sweep-defaults")

    print("\n--- Generation ---")
    prompt = "In 1492,"
    input_ids = torch.tensor([tokenizer.encode(prompt)]).to(model.device)
    generated = model.generate_ext(input_ids, max_new_tokens=25, temperature=0.8)
    text = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"  '{prompt}' -> '{text}'")


if __name__ == "__main__":
    main()

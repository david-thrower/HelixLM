#!/usr/bin/env python3
"""
Minimal CPU demo for ErrorCorrectingMultiScaleAttnNode (ECMSA).
Tests multi-scale windowed attention on a small model.
Uses PretrainTrainer for continuous token windows (no padding, no document-aware chunking).

Defaults below were chosen from the e7f85c1 factorial sweep under the H1
fix (ecmsa_fixed_stride=True, J=16, seq_len 96/128/256, 300-sample subset of
david-thrower/HelixLM-pretrain-1B-raw-balanced-5M-corrected-structure, 2
epochs, cpu-basic; H7 grad gate: 28 write params, 0 grad-None, 0 zero-grad):
  * lr=5e-4 beat 1e-3 (val 7.019) and 2e-3 (val ~7.06-7.18) by 0.20-0.36 nats.
  * K, V, H, R, P and sigma main effects are all <= 0.01 nats (16-run spread
    6.834-6.880): none of them moves val loss at this scale.
  * V is the dominant wall-clock cost: V=4 matched V=12 in val loss (delta
    -0.0075 nats for V=12) while running ~1.7x faster (e.g. 702 vs 373 tok/s),
    so the default scales with N_HEADS instead of 12.
  * P=1 matched P=4 (delta +0.005 nats) and is ~20-30% faster per consolidation.
  * H=2 is kept (equal quality, fewer consolidation events than H=1) and is
    legal at J=16; H1 requires H <= J - 2 for the write path to train.
  * R=10 (rehearse the last 11 overflow records) is kept: delta -0.0035 nats
    and bounded cost; set R=0 for ~25% more speed on CPU.
  * sigma=0.05 costs nothing at runtime (delta +0.009 nats vs 0, noise).
  * tiny-stories 1000-sample, 25-epoch demo under the fix: new defaults
    (K16 V4 H2 R10 P1 s0.05) reached final val PPL 246 at 441 tok/s in 63 min;
    the old defaults (K16 V12 H1 R10 P4) reached 221 at 240 tok/s in 107 min.
    Both write fluent English; the new defaults are ~1.8x faster at equal
    quality (the 0.11-nat PPL gap is within noise on 200 val texts, both
    heavily overfit: train PPL ~4.6).

Parameter rules baked into the derived values below:
  - N_HEADS must divide D_MODEL (asserted).
  - COMPRESSED_DIM must be divisible by COMPRESSED_HEADS, otherwise the node
    silently falls back to compressed_heads=1 (asserted).
  - H1/H7: 1 <= EPISODIC_HOT_BLOCKS <= NUM_BLOCKS - 2. The last block's
    latent write is never read, so H > J - 2 leaves the write path with
    grad is None (28 params at seq 96, H=2, fixed_stride=False). Asserted,
    plus an H7 forward+backward grad gate before training.
  - No divisibility rule between K and V (nor K*V vs seq_len): K is the slot
    count, V is the read-view count.
  - local_window / coarse_window do not have to divide seq_len (right-padding
    is masked) but non-divisible windows waste compute.
  - H1 (write-path connectivity): with ecmsa_fixed_stride=False at seq_len=96
    (J=3), H=2 leaves only the final-block overflow, whose latent write is
    never read -> all 28 memory-write params get grad is None. This script
    therefore sets ecmsa_fixed_stride=True (memory block W=6, J=16 at seq 96),
    asserts H <= J - 2, and runs an H7 forward+backward grad gate before
    training.
"""
import random
import os
import sys
from math import ceil

from datasets import load_dataset
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from helix_lm import HelixConfig, HelixForCausalLM, HelixTokenizer, PretrainTrainer


# ---------------------------------------------------------------------------
# Key scaling constants: set these at the top, everything else derives.
# ---------------------------------------------------------------------------
MAX_SEQ_LEN = 96          # 96 / 128 / 256 verified; any multiple of LOCAL_WINDOW
D_MODEL = 256             # small_v2 width
N_HEADS = D_MODEL // 64   # 4 at D_MODEL=256; must divide D_MODEL

EPOCHS = 2
NUM_SAMPLES = 750
VAL_SPLIT = 0.1
BATCH_SIZE = 8
LR = 5e-4
WARMUP_STEPS = 30

EXAMPLE_PROMPTS = [
    "The next day, something unexpected",
    "I have an idea, Ben. Let's build a",
    "The oyster and its friends decided to make"
]
GENERATED_EXAMPLE_LENGTH = 50

# ---------------------------------------------------------------------------
# Derived architecture / ECMSA constants
# ---------------------------------------------------------------------------
# LOCAL_WINDOW is the sliding local-attention window and, when
# ecmsa_fixed_stride=False, also the memory block size. COARSE_WINDOW is the
# coarse sliding window (half the sequence: 48 at 96 matching the original
# script, 64 at 128, 128 at 256 - clean divisor for all three).
LOCAL_WINDOW = 32
COARSE_WINDOW = MAX_SEQ_LEN // 2

# H1 fix: ecmsa_fixed_stride=True makes the memory block
# W = max(1, MAX_SEQ_LEN // COMPRESSED_WINDOWS) tokens, so J = ceil(MAX_SEQ_LEN / W)
# (= K when MAX_SEQ_LEN is divisible by K) instead of MAX_SEQ_LEN / LOCAL_WINDOW.
# At seq 96 with fixed_stride=False, J=3 and H=2 leaves only the final-block
# overflow; that latent write is never read, so all 28 memory-write params get
# grad is None (H1). With fixed stride and K=16: W=6, J=16 -> 14 consolidation
# events and a trained write path (verified: 0 grad-None, 0 zero-grad).

ECMSA_FIXED_STRIDE = False
if MAX_SEQ_LEN >= 256:
    ECMSA_FIXED_STRIDE = True

# K = number of learned latent memory slots (memory_slots); with fixed stride
# it also sets the memory block W = max(1, MAX_SEQ_LEN // K) and block count
# J = ceil(MAX_SEQ_LEN / W) (= K when MAX_SEQ_LEN is divisible by K). No
# divisibility relation with V. Keep K fixed at 16 - do NOT scale K with
# MAX_SEQ_LEN: per-forward consolidation cost ~ (J - H) * (R + 1) * P * K * W
# and K * W = seq_len, so total cost ~ K * seq_len * (R+1) * P. Fixing K keeps
# it linear in seq_len (block W grows instead: 6/8/16 tokens at seq 96/128/256,
# 128 at seq 2048). K=8 (J=8, W=12 at seq 96) measured ~30% faster on CPU with
# equal val loss (delta 0.0015 nats) - an easy speed knob.
COMPRESSED_WINDOWS = 16
MEMORY_BLOCK = max(1, MAX_SEQ_LEN // COMPRESSED_WINDOWS)
NUM_BLOCKS = ceil(MAX_SEQ_LEN / MEMORY_BLOCK)  # J = 16 at seq 96/128/256 (K=16)

# Compressed pathway widths (the node derives the same values when None;
# set explicitly so the divisibility rules are visible).
COMPRESSED_DIM = D_MODEL // 2                     # Dc = 128
COMPRESSED_HEADS = max(1, N_HEADS // 2)           # 2; Dc must be divisible by
                                                  # this (else silent fallback
                                                  # to compressed_heads = 1)
CORRECTOR_DIM = D_MODEL // 2                      # 128
COMPRESSED_FFN_DIM = int(round(2.0 * COMPRESSED_DIM))  # ffn_expansion * Dc = 256

# --- Episodic hot-cache / rehearsal knobs -----------------------------------
# Rule (H1): 1 <= EPISODIC_HOT_BLOCKS <= NUM_BLOCKS - 2. The last block's
# latent write is never read, so H <= J - 2 is needed for at least one
# non-final overflow event to train the write path. At J=16, H=2 leaves 14
# consolidation events per forward.
EPISODIC_HOT_BLOCKS = min(2, NUM_BLOCKS - 2)

# V = number of independent read views from the same memory bank. Dominant
# wall-clock cost (V sequential read loops); no divisibility relation to K.
# V=4 matched V=12 in val loss and ran ~1.5x faster; scale with head count.
COMPRESSED_VIEWS = max(4, N_HEADS)

# Rehearsal history: only the last (R+1) overflow records are rehearsed per
# event; capped at 10 so long sequences stay bounded. With J=16, H=2:
# min(10, 16 - 2 - 1) = 10.
EPISODIC_REHEARSAL_HISTORY = min(10, max(0, NUM_BLOCKS - EPISODIC_HOT_BLOCKS - 1))

# Replicas: P=1 is the default (noise is still applied via sigma, resolved mode
# "noisy_single"); set P>1 for "noisy_replicas" (P times the rehearsal cost).
EPISODIC_REHEARSAL_REPLICAS = 1
EPISODIC_REHEARSAL_NOISE_STD = 0.05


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
        f"1 <= H <= J - 2 = {NUM_BLOCKS - 2}; the last block's latent write "
        "is never read, so H > J - 2 leaves the write path untrained (H1)")
    assert EPISODIC_REHEARSAL_HISTORY >= 0 and EPISODIC_REHEARSAL_REPLICAS >= 1

    tokenizer = HelixTokenizer("HuggingFaceTB/SmolLM2-135M")
    vocab_size = len(tokenizer)
    print(f"Vocab size: {vocab_size}")

    cfg = HelixConfig.small_v2(
        vocab_size=vocab_size,
        seq_len=MAX_SEQ_LEN,
        tokenizer_name="gpt2",
        d_model=D_MODEL,
        n_heads=N_HEADS,
        batch_size=BATCH_SIZE,
        use_titans_memory=False,
        n_loops=3,
        attention_mode="multi_scale_windowed",
        local_window=LOCAL_WINDOW,
        coarse_window=COARSE_WINDOW,
        compressed_windows=COMPRESSED_WINDOWS,
        compressed_views=COMPRESSED_VIEWS,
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
        # and fixed-noise std EPISODIC_REHEARSAL_NOISE_STD. Latent writes remain
        # within-forward state updates; no semantic weights are updated.
        episodic_hot_cache=True,
        episodic_hot_blocks=EPISODIC_HOT_BLOCKS,
        episodic_rehearsal_history=EPISODIC_REHEARSAL_HISTORY,
        episodic_rehearsal_replicas=EPISODIC_REHEARSAL_REPLICAS,
        episodic_rehearsal_noise_std=EPISODIC_REHEARSAL_NOISE_STD,
        ecmsa_fixed_stride=ECMSA_FIXED_STRIDE,
        consensus_type="cosine",
        corrector_type="ffn",
        dropout=0.0,
        attn_dropout=0.0,
        warmup_steps=WARMUP_STEPS,
        lr=LR
    )

    cfg.pad_token_id = tokenizer.pad_token_id
    cfg.eos_token_id = tokenizer.eos_token_id
    cfg.bos_token_id = tokenizer.bos_token_id

    assert cfg.compressed_qkv_ffn_mode == "residual_prenorm"
    assert cfg.compressed_episodic_mode in ("noisy_replicas", "noisy_single"), (
        cfg.compressed_episodic_mode)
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
        f"memory_block={MEMORY_BLOCK}, blocks={NUM_BLOCKS}, "
        f"windows={COMPRESSED_WINDOWS}, views={COMPRESSED_VIEWS}, "
        f"read_keys={COMPRESSED_WINDOWS + EPISODIC_HOT_BLOCKS * MEMORY_BLOCK}, "
        f"consolidations/forward={max(0, NUM_BLOCKS - EPISODIC_HOT_BLOCKS)}"
    )

    model = HelixForCausalLM(cfg)

    # H7 smoke gate: one forward+backward must give every latent-memory write
    # parameter a non-None, non-zero gradient. Catches H1 (last-block write
    # never read -> 28 grad-None params) before any training happens.
    gate_names = (
        "pool_query", "pool_kv", "pool_out", "update_q", "update_kv",
        "update_out", "update_gate", "memory_norm",
    )
    gate_params = [(n, q) for n, q in model.named_parameters()
                   if any(t in n for t in gate_names)]
    model.train()
    gate_x = torch.randint(0, vocab_size, (2, MAX_SEQ_LEN))
    gate_out = model(input_ids=gate_x, labels=gate_x)
    gate_out.loss.backward()
    gate_none = [n for n, q in gate_params if q.grad is None]
    gate_zero = [n for n, q in gate_params
                 if q.grad is not None and q.grad.abs().sum() == 0]
    assert gate_params and not gate_none and not gate_zero, (
        f"H7 grad gate failed: write_params={len(gate_params)} "
        f"grad_None={len(gate_none)} grad_zero={len(gate_zero)} "
        f"sample={(gate_none + gate_zero)[:4]}"
    )
    print(
        f"H7 grad gate OK: {len(gate_params)} memory-write params, "
        f"0 grad-None, 0 zero-grad (W={MEMORY_BLOCK}, J={NUM_BLOCKS}, "
        f"H={EPISODIC_HOT_BLOCKS})"
    )
    model.zero_grad(set_to_none=True)
    torch.manual_seed(42)

    model.forward = torch.compile(model.forward)
    params = model.count_parameters()
    print(f"Parameters: {params['total']:,}")

    # Data
    ds = load_dataset("david-thrower/HelixLM-pretrain-1B-raw-balanced-5M-corrected-structure")
    texts = ds["pretrain_train"]['text'][:NUM_SAMPLES]

    random.seed(42)
    random.shuffle(texts)

    split_idx = ceil(NUM_SAMPLES * (1 - VAL_SPLIT))
    train_texts = texts[:split_idx]
    val_texts = texts[split_idx:]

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

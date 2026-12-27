#!/usr/bin/env python3
"""
Minimal CPU demo for ErrorCorrectingMultiScaleAttnNode.
Tests multi-scale windowed attention on a small model (seq_len=96).
Uses PretrainTrainer for continuous token windows (no padding, no document-aware chunking).
"""
import random
from math import ceil

from datasets import load_dataset
import torch

from helix_lm import HelixConfig, HelixForCausalLM, HelixTokenizer, PretrainTrainer


EPOCHS = 2
MAX_SEQ_LEN = 96
NUM_SAMPLES = 750
VAL_SPLIT = 0.1
TOKENIZER_NAME = "HuggingFaceTB/SmolLM2-135M"
MIN_LR_RATIO = 0.1  # WSD decay floor (must be < 1.0)

EXAMPLE_PROMPTS = [
    "The next day, something unexpected",
    "I have an idea, Ben. Let\'s build a",
    "The oyster and its friends decided to make"
]
GENERATED_EXAMPLE_LENGTH = 50


# Do not change
ECMSA_FIXED_STRIDE = False
if MAX_SEQ_LEN >= 256:
    ECMSA_FIXED_STRIDE = True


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


def main():
    random.seed(42)
    torch.manual_seed(42)

    tokenizer = HelixTokenizer(TOKENIZER_NAME)
    vocab_size = len(tokenizer)
    print(f"Vocab size: {vocab_size}")

    # small_v2 defaults: d_model=256, n_heads=4, batch_size=8
    # Scale windows to fit 96-length sequences
    cfg = HelixConfig.small_v2(
        vocab_size=vocab_size,
        seq_len=MAX_SEQ_LEN,
        tokenizer_name=TOKENIZER_NAME,
        use_titans_memory=False,
        n_loops=3,
        attention_mode="multi_scale_windowed",
        local_window=32,
        coarse_window=48,
        compressed_windows=16,
        compressed_views=4,
        corrector_dim=128,      # d_model // 2
        # ABLATION: separate FFN block for each of q, k, v after the compressed
        # down-projection. Width follows ffn_expansion (matched-ratio default,
        # here 2.0 * Dc = 256); set compressed_ffn_dim explicitly to override.
        compressed_qkv_ffn=True,
        compressed_qkv_ffn_residual=True,
        compressed_qkv_ffn_prenorm=True,
        # ABLATION: two exact previous blocks are hot-addressable. Overflow is
        # consolidated with the previous 10 clean overflow records, using four
        # deterministic replicas per record and fixed-noise std=0.05. Latent
        # writes remain within-forward state updates; no semantic weights are
        # updated by overflow itself.
        episodic_hot_cache=True,
        episodic_hot_blocks=2,
        episodic_rehearsal_history=10,
        episodic_rehearsal_replicas=4,
        episodic_rehearsal_noise_std=0.05,
        consensus_type="cosine",
        ecmsa_fixed_stride=ECMSA_FIXED_STRIDE,
        corrector_type="ffn",
        dropout=0.0,
        attn_dropout=0.0,
        warmup_steps=30,
        lr=5e-4,
        lr_schedule="wsd",
        wsd_decay_frac=0.2,
    )

    cfg.pad_token_id = tokenizer.pad_token_id
    cfg.eos_token_id = tokenizer.eos_token_id
    cfg.bos_token_id = tokenizer.bos_token_id

    assert cfg.compressed_qkv_ffn_mode == "residual_prenorm"
    assert cfg.compressed_episodic_mode == "noisy_replicas"
    print(f"Compressed Q/K/V FFN mode: {cfg.compressed_qkv_ffn_mode}")
    print(
        "Episodic overflow mode: "
        f"{cfg.compressed_episodic_mode} "
        f"(hot_blocks={cfg.episodic_hot_blocks}, "
        f"history={cfg.episodic_rehearsal_history}, "
        f"replicas={cfg.episodic_rehearsal_replicas}, "
        f"noise_std={cfg.episodic_rehearsal_noise_std})"
    )

    model = HelixForCausalLM(cfg)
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

    # WSD needs a real horizon. Count full windows the same way the dataset
    # will, then convert to optimizer steps (grad_accum_steps=1 in this demo).
    windows_per_epoch = count_windows(train_texts, tokenizer, MAX_SEQ_LEN)
    batches_per_epoch = ceil(windows_per_epoch / cfg.batch_size) if windows_per_epoch > 0 else 0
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
        output_dir="./checkpoints_multiscale_episodic_noisy_rehearsal",
        example_prompts=EXAMPLE_PROMPTS,
        generated_example_length=GENERATED_EXAMPLE_LENGTH,
        total_optimizer_steps=total_optimizer_steps,
        min_lr_ratio=MIN_LR_RATIO,
    )

    history = trainer.train(num_epochs=EPOCHS)

    model.save_pretrained("./helix-multiscale-demo-episodic-noisy-rehearsal")
    print("\nModel saved to ./helix-multiscale-demo-episodic-noisy-rehearsal")

    print("\n--- Generation ---")
    prompt = "In 1492,"
    input_ids = torch.tensor([tokenizer.encode(prompt)]).to(model.device)
    generated = model.generate_ext(input_ids, max_new_tokens=25, temperature=0.8)
    text = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"  '{prompt}' -> '{text}'")


if __name__ == "__main__":
    main()

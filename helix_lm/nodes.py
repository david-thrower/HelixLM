"""
Heterogeneous neural nodes for HelixLM.

Each node type implements a different computational mechanism inspired by
diverse neural structures in biological brains.

REMEDIATION (2026-08-22):
  ErrorCorrectingMultiScaleAttnNode rewritten to fix:
    - Issue 1: parameterized strict NaN detection (default non-raising)
    - Issue 2: causal prefix compression + causal compressed attention + causal expansion
    - Issue 3: mask-aware pooling (torch.where, valid-token sums/counts)
    - Issue 6: removed output_ffn (graph owns FFN via SwiGLU)
  Also: corrector_type="attn" now uses causal + padding masks.

ABLATION (compressed_qkv_ffn):
  Optional per-component FFN blocks on the compressed pathway: one FFN
  each for the read attention's q, k, and v tensors, applied after the
  per-view read projections and before memory-read attention. Supports
  replacement and identity-initialized residual variants, with optional
  prenorm confined to the residual FFN branch. Off by default; when off
  the module is bit-identical to the baseline.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Any


def apply_rotary(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """RoPE for [N, H, L, Dh] using per-token absolute positions [N, L].

    Rotating q and k by their absolute position makes attention depend on the
    relative offset only, which is what the architecture's README claims and
    what was previously missing: freqs_cis was computed and never used.
    """
    _, _, _, dh = x.shape
    if dh % 2 != 0:
        return x
    half = dh // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = positions.to(torch.float32).unsqueeze(-1) * freqs.view(1, 1, -1)
    cos = angles.cos().unsqueeze(1)
    sin = angles.sin().unsqueeze(1)
    # Rotate in fp32 for accuracy, then return in the caller's dtype: returning
    # fp32 here promoted q/k (and the scores) to fp32 under pure-bf16 weights,
    # and the attn @ v matmul then failed on mixed dtypes.
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        norm = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        weight = self.weight.to(x_f.dtype)
        return (x_f * norm * weight).to(dtype)


class HeteroNode(nn.Module):
    """Base class for all heterogeneous nodes.

    Node subclasses that hand-initialize a Linear/Embedding must mark it with
    ``module._custom_init = True`` so HelixLMCore's generic init skips it.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor, state: Any = None, cache: Any = None, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, Any]:
        raise NotImplementedError


class _ECMSAMemoryBase(HeteroNode):
    """Shared fixed-block compressed-memory machinery.

    compressed_windows = number of memory slots m.
    compressed_views   = independent memory-read views V.
    compressed_stride  = optional block width W; defaults to local_window.

    The memory scan is sequential only over ceil(T / W) blocks. All summary
    pooling is block-parallel, and all memory reads are batched after the scan.
    A block reads memory written strictly before that block. Its own summary is
    written only afterwards, so no within-block future information can enter.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        local_window: int = 64,
        coarse_window: int = 128,
        compressed_windows: int = 8,
        compressed_views: int = 8,
        compressed_dim: Optional[int] = None,
        compressed_heads: Optional[int] = None,
        corrector_dim: Optional[int] = None,
        consensus_type: str = "cosine",
        corrector_type: str = "ffn",
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        strict_nan_check: bool = True,
        compressed_stride: Optional[int] = None,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
        compressed_qkv_ffn: bool = False,
        compressed_ffn_dim: Optional[int] = None,
        compressed_qkv_ffn_residual: bool = False,
        compressed_qkv_ffn_prenorm: bool = False,
        episodic_hot_cache: bool = False,
        episodic_hot_blocks: int = 1,
        episodic_rehearsal_history: int = 10,
        episodic_rehearsal_replicas: int = 4,
        episodic_rehearsal_noise_std: float = 0.05,
        attn_dropout_resample_per_loop: bool = True,
        qk_norm: bool = True,
        write_norm: bool = False,
        sqrt_divisor: bool = False,
    ):
        super().__init__(d_model)
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if local_window <= 0 or coarse_window <= 0:
            raise ValueError("local_window and coarse_window must be positive")
        if compressed_windows <= 0 or compressed_views <= 0:
            raise ValueError("compressed_windows and compressed_views must be positive")
        if corrector_type.lower() != "ffn":
            raise ValueError("These O(T) variants support corrector_type='ffn' only")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.local_window = int(local_window)
        self.coarse_window = int(coarse_window)
        self.compressed_windows = int(compressed_windows)  # memory slots m
        self.compressed_views = int(compressed_views)      # read views V
        self.memory_slots = int(compressed_windows)
        self.memory_block = int(compressed_stride) if compressed_stride is not None else int(local_window)
        if self.memory_block <= 0:
            raise ValueError("compressed_stride must be positive when supplied")
        self.compressed_stride = compressed_stride
        self.episodic_hot_cache = bool(episodic_hot_cache)
        self.episodic_hot_blocks = int(episodic_hot_blocks)
        self.episodic_rehearsal_history = int(episodic_rehearsal_history)
        self.episodic_rehearsal_replicas = int(episodic_rehearsal_replicas)
        self.episodic_rehearsal_noise_std = float(episodic_rehearsal_noise_std)
        if self.episodic_hot_blocks < 1:
            raise ValueError("episodic_hot_blocks must be at least 1")
        if self.episodic_rehearsal_history < 0:
            raise ValueError("episodic_rehearsal_history must be non-negative")
        if self.episodic_rehearsal_replicas < 1:
            raise ValueError("episodic_rehearsal_replicas must be at least 1")
        if self.episodic_rehearsal_noise_std < 0:
            raise ValueError("episodic_rehearsal_noise_std must be non-negative")
        self.strict_nan_check = bool(strict_nan_check)
        self.use_rope = bool(use_rope)
        self.rope_theta = float(rope_theta)

        # F6: _safe_attention is called once per read loop (compressed_views
        # views, plus the memory scan); with nn.Dropout each call draws its own
        # mask. The effective dropout probability is therefore
        #     1 - (1 - p) ** n_loops   (27.1% at p=0.1 with n_loops=3),
        # not the p the config specifies. True (default) keeps today's
        # resample-every-loop behaviour, so default numerics are unchanged;
        # False draws one mask per forward and reuses it in every loop.
        self.attn_dropout_resample_per_loop = bool(attn_dropout_resample_per_loop)
        self.qk_norm = bool(qk_norm)
        self.write_norm_enabled = bool(write_norm)
        self.sqrt_divisor = bool(sqrt_divisor)
        self._loop_dropout_mask = None

        Dc = compressed_dim if compressed_dim is not None else max(1, d_model // 2)
        c_heads = compressed_heads if compressed_heads is not None else max(1, n_heads // 2)
        if Dc <= 0:
            raise ValueError("compressed_dim must be positive")
        if Dc % c_heads != 0:
            c_heads = 1
        self.compressed_dim = Dc
        self.compressed_heads = c_heads
        self.compressed_head_dim = Dc // c_heads

        # Fixed noise codes make overflow consolidation reproducible and keep
        # appended future tokens from changing earlier writes. Block-dependent
        # rolls/signs diversify the codes without consuming the global RNG.
        if self.episodic_hot_cache and self.episodic_rehearsal_noise_std > 0:
            generator = torch.Generator().manual_seed(0xECA51C)
            noise = torch.randn(
                self.episodic_rehearsal_replicas,
                self.memory_block,
                Dc,
                generator=generator,
            )
            self.register_buffer("episodic_rehearsal_noise", noise, persistent=True)

        # Exact-local attention in Strategy 1; conditioned block MHA in Strategy 2.
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Shared tokenwise down-projection and learned Perceiver-style block pool.
        self.memory_in = nn.Linear(d_model, Dc)
        self.pool_query = nn.Parameter(torch.empty(self.memory_slots, Dc))
        self.pool_kv = nn.Linear(Dc, 2 * Dc)
        self.pool_out = nn.Linear(Dc, Dc)

        # Fixed-slot recurrent memory update. Weights are shared across blocks.
        self.update_q = nn.Linear(Dc, Dc)
        self.update_kv = nn.Linear(Dc, 2 * Dc)
        self.update_out = nn.Linear(Dc, Dc)
        self.update_gate = nn.Linear(2 * Dc, Dc)
        self.memory_norm = RMSNorm(Dc)
        self.register_buffer(
            "slot_embed",
            torch.randn(self.memory_slots, Dc, generator=torch.Generator().manual_seed(0x5107)) * 0.02,
            persistent=True,
        )
        if self.qk_norm:
            self.pool_q_norm = RMSNorm(self.compressed_head_dim)
            self.pool_k_norm = RMSNorm(self.compressed_head_dim)
            self.update_q_norm = RMSNorm(self.compressed_head_dim)
            self.update_k_norm = RMSNorm(self.compressed_head_dim)
        if self.write_norm_enabled:
            self.write_norm = RMSNorm(Dc)

        # V independent content-addressed reads from the same memory bank.
        self.read_q = nn.ModuleList([nn.Linear(Dc, Dc) for _ in range(self.compressed_views)])
        self.read_kv = nn.ModuleList([nn.Linear(Dc, 2 * Dc) for _ in range(self.compressed_views)])
        self.read_out = nn.ModuleList([nn.Linear(Dc, Dc) for _ in range(self.compressed_views)])
        self.view_up = nn.ModuleList([nn.Linear(Dc, d_model) for _ in range(self.compressed_views)])

        # ABLATION: separate FFN block for each of q, k, v in the compressed
        # pathway, inserted after the per-view read projections and before
        # memory-read attention. Shared across views. Modes are:
        #   off:               q/k/v projections unchanged
        #   replace:           q/k/v = FFN(projection)
        #   residual:          q/k/v = projection + FFN(projection)
        #   residual_prenorm:  q/k/v = projection + FFN(RMSNorm(projection))
        # Residual variants zero-initialize each output projection, so their
        # initial forward pass is exactly the non-FFN read path. Off creates
        # no additional parameters and preserves the baseline.
        self.compressed_qkv_ffn = bool(compressed_qkv_ffn)
        self.compressed_qkv_ffn_residual = bool(compressed_qkv_ffn_residual)
        self.compressed_qkv_ffn_prenorm = bool(compressed_qkv_ffn_prenorm)
        if self.compressed_qkv_ffn_residual and not self.compressed_qkv_ffn:
            raise ValueError(
                "compressed_qkv_ffn_residual requires compressed_qkv_ffn=True")
        if self.compressed_qkv_ffn_prenorm and not (
            self.compressed_qkv_ffn and self.compressed_qkv_ffn_residual
        ):
            raise ValueError(
                "compressed_qkv_ffn_prenorm is currently defined only "
                "for the residual Q/K/V FFN variant")
        if self.compressed_qkv_ffn:
            ffn_hidden = (compressed_ffn_dim if compressed_ffn_dim is not None
                          else 2 * Dc)
            if ffn_hidden <= 0:
                raise ValueError("compressed_ffn_dim must be positive")
            self.q_path_ffn = nn.Sequential(
                nn.Linear(Dc, ffn_hidden), nn.GELU(), nn.Linear(ffn_hidden, Dc))
            self.k_path_ffn = nn.Sequential(
                nn.Linear(Dc, ffn_hidden), nn.GELU(), nn.Linear(ffn_hidden, Dc))
            self.v_path_ffn = nn.Sequential(
                nn.Linear(Dc, ffn_hidden), nn.GELU(), nn.Linear(ffn_hidden, Dc))
            if self.compressed_qkv_ffn_prenorm:
                self.q_path_norm = RMSNorm(Dc)
                self.k_path_norm = RMSNorm(Dc)
                self.v_path_norm = RMSNorm(Dc)
        self.consensus_type = consensus_type.lower()
        if self.consensus_type not in {"cosine", "mha"}:
            raise ValueError(f"Unknown consensus_type: {consensus_type}")
        if self.consensus_type == "mha":
            self.view_cross_attn = nn.MultiheadAttention(
                d_model, n_heads, dropout=attn_dropout, batch_first=True)
            self.view_consensus_norm = RMSNorm(d_model)
            self.cross_view_attn = nn.MultiheadAttention(
                d_model, n_heads, dropout=attn_dropout, batch_first=True)
            self.cross_view_norm = RMSNorm(d_model)
        else:
            self.view_consensus_temp = nn.Parameter(torch.ones(1))
            self.view_consensus_norm = RMSNorm(d_model)
            self.consensus_temp = nn.Parameter(torch.ones(1))
            self.consensus_norm = RMSNorm(d_model)

        corrector_hidden = corrector_dim if corrector_dim is not None else max(1, d_model // 2)
        self.corrector = nn.Sequential(
            nn.Linear(2 * d_model, corrector_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(corrector_hidden, d_model),
        )
        self.corrector_gate = nn.Linear(2 * d_model, 1)
        self.out_gate = nn.Linear(2 * d_model, 1)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(attn_dropout if attn_dropout > 0 else dropout)
        self._reset_parameters()
        # Identity initialization for the residual ablation must happen after
        # the common Xavier reset, otherwise that reset overwrites the zeros.
        if self.compressed_qkv_ffn and self.compressed_qkv_ffn_residual:
            for block in (self.q_path_ffn, self.k_path_ffn, self.v_path_ffn):
                nn.init.zeros_(block[-1].weight)
                if block[-1].bias is not None:
                    nn.init.zeros_(block[-1].bias)

    def _repair_runtime_buffers(self):
        """Deterministically restore non-persistent buffers after Hub loading.

        slot_embed and episodic_rehearsal_noise are fixed constants (never
        trained) and were originally registered persistent=False, so they are
        absent from older model.safetensors files. Some transformers loading
        paths leave them uninitialized; recomputing them from their seeds is
        exact and safe.
        """
        with torch.no_grad():
            self.slot_embed.copy_(
                (torch.randn(
                    self.memory_slots,
                    self.compressed_dim,
                    generator=torch.Generator().manual_seed(0x5107),
                ) * 0.02).to(self.slot_embed)
            )
            if hasattr(self, "episodic_rehearsal_noise"):
                self.episodic_rehearsal_noise.copy_(
                    torch.randn(
                        self.episodic_rehearsal_replicas,
                        self.memory_block,
                        self.compressed_dim,
                        generator=torch.Generator().manual_seed(0xECA51C),
                    ).to(self.episodic_rehearsal_noise)
                )

    @property
    def compressed_qkv_ffn_mode(self) -> str:
        if not self.compressed_qkv_ffn:
            return "off"
        if self.compressed_qkv_ffn_residual:
            return "residual_prenorm" if self.compressed_qkv_ffn_prenorm else "residual"
        return "replace"

    def _apply_compressed_path_ffn(
        self,
        x: torch.Tensor,
        ffn: nn.Sequential,
        norm: Optional[RMSNorm] = None,
    ) -> torch.Tensor:
        # Keep the residual stream unnormalized: only the FFN branch sees
        # the optional RMSNorm.
        residual = x
        h = norm(x) if norm is not None else x
        y = ffn(h)
        if self.compressed_qkv_ffn_residual:
            return residual + y
        return y

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                module._custom_init = True
        nn.init.xavier_uniform_(self.pool_query)
        # Start with cautious writes/injections; the exact-local path remains dominant.
        nn.init.constant_(self.update_gate.bias, -2.0)

    def _valid_mask(self, x, attention_mask):
        B, T, _ = x.shape
        if attention_mask is None:
            return torch.ones(B, T, dtype=torch.bool, device=x.device)
        return attention_mask.to(device=x.device, dtype=torch.bool)

    def _safe_attention(self, q, k, v, causal_allowed, key_valid, query_valid):
        """Finite-safe attention supporting different query and key lengths."""
        N, H, Lq, Dh = q.shape
        Lk = k.shape[-2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * (Dh ** -0.5)
        allowed = key_valid[:, None, None, :] & query_valid[:, None, :, None]
        if causal_allowed is not None:
            allowed = allowed & causal_allowed[None, None, :, :]
        row_has_key = allowed.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~allowed, float("-inf"))
        safe_scores = torch.where(row_has_key, scores, torch.zeros_like(scores))
        attn = torch.softmax(safe_scores.float(), dim=-1).to(scores.dtype)
        if self.strict_nan_check:
            valid_attn = attn.masked_select(row_has_key.expand_as(attn))
            if valid_attn.numel() > 0 and not torch.isfinite(valid_attn).all().item():
                raise FloatingPointError("non-finite attention on a row containing lawful keys")
        else:
            attn = torch.where(torch.isfinite(attn), attn, torch.zeros_like(attn))
        attn = torch.where(row_has_key, attn, torch.zeros_like(attn))
        # F6: see attn_dropout_resample_per_loop. Default path below is byte-for-
        # byte the old behaviour (fresh mask per call, eval = identity).
        if getattr(self, "attn_dropout_resample_per_loop", True):
            attn = self.attn_dropout(attn)
        elif self.training:
            # One mask per forward, reused by every loop whose shapes match.
            mask = self._loop_dropout_mask
            if (
                mask is None
                or mask.shape != attn.shape
                or mask.device != attn.device
                or mask.dtype != attn.dtype
            ):
                p = float(getattr(self.attn_dropout, "p", 0.0))
                if p <= 0.0:
                    mask = None
                else:
                    keep = 1.0 - p
                    mask = torch.empty_like(attn).bernoulli_(keep).div_(keep)
                self._loop_dropout_mask = mask
            if mask is not None:
                attn = attn * mask
        return torch.matmul(attn.to(v.dtype), v)

    def _check_finite_output(self, out, valid_mask, label):
        if self.strict_nan_check:
            valid_out = out.masked_select(valid_mask.unsqueeze(-1).expand_as(out))
            if valid_out.numel() > 0 and not torch.isfinite(valid_out).all().item():
                raise FloatingPointError(f"non-finite output on a valid position ({label})")
            return out
        return torch.where(torch.isfinite(out), out, torch.zeros_like(out))

    def _pad_to_window(self, x, win):
        B, T, D = x.shape
        pad_len = (win - T % win) % win
        if pad_len:
            x = F.pad(x, (0, 0, 0, pad_len))
        return x, pad_len

    def _project_qkv(self, x, positions=None):
        N, L, D = x.shape
        qkv = self.qkv_proj(x).view(N, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        if positions is not None:
            q = apply_rotary(q, positions, self.rope_theta)
            k = apply_rotary(k, positions, self.rope_theta)
        return q, k, v

    def _sliding_windowed_attn(self, x, win, valid):
        """Exact causal sliding attention; keys are [t-win+1, t]."""
        B, T, D = x.shape
        x_pad, pad_len = self._pad_to_window(x, win)
        T_pad = T + pad_len
        nwin = T_pad // win
        if pad_len:
            valid = F.pad(valid, (0, pad_len), value=False)
        x_pad = torch.where(valid.unsqueeze(-1), x_pad, torch.zeros_like(x_pad))
        pos = (torch.arange(T_pad, device=x.device).unsqueeze(0).expand(B, T_pad)
               if self.use_rope else None)
        q, k, v = self._project_qkv(x_pad, positions=pos)
        H, Dh = self.n_heads, self.head_dim

        def blocks(t):
            t = t.view(B, H, nwin, win, Dh).permute(0, 2, 1, 3, 4)
            prev = torch.cat([torch.zeros_like(t[:, :1]), t[:, :-1]], dim=1)
            return torch.cat([prev, t], dim=3).reshape(B * nwin, H, 2 * win, Dh)

        qb, kb, vb = blocks(q), blocks(k), blocks(v)
        vw = valid.view(B, nwin, win)
        vprev = torch.cat([torch.zeros_like(vw[:, :1]), vw[:, :-1]], dim=1)
        key_valid = torch.cat([vprev, vw], dim=2).reshape(B * nwin, 2 * win)
        query_valid = torch.cat([torch.zeros_like(vw), vw], dim=2).reshape(B * nwin, 2 * win)
        r = torch.arange(2 * win, device=x.device)
        band = ((r.view(-1, 1) >= r.view(1, -1))
                & (r.view(-1, 1) - r.view(1, -1) < win))
        out = self._safe_attention(qb, kb, vb, band, key_valid, query_valid)
        out = out[:, :, win:, :].transpose(1, 2).reshape(B * nwin, win, D)
        out = self.out_proj(out)
        mask_win = vw.reshape(B * nwin, win)
        out = torch.where(mask_win.unsqueeze(-1), out, torch.zeros_like(out))
        out = self._check_finite_output(out, mask_win, "sliding")
        return out.view(B, nwin, win, D).reshape(B, T_pad, D)[:, :T, :]

    def _summarize_blocks(self, z_blocks, valid_blocks):
        """Learned attention pooling, batched over every block."""
        B, J, W, Dc = z_blocks.shape
        N = B * J
        z = z_blocks.reshape(N, W, Dc)
        valid = valid_blocks.reshape(N, W)
        block_has = valid.any(dim=-1)
        kv = self.pool_kv(z).view(N, W, 2, self.compressed_heads, self.compressed_head_dim)
        k, v = kv.unbind(2)
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        q = self.pool_query.view(1, self.memory_slots, self.compressed_heads,
                                 self.compressed_head_dim).expand(N, -1, -1, -1)
        q = q.transpose(1, 2).contiguous()
        if self.qk_norm:
            k = self.pool_k_norm(k)
            q = self.pool_q_norm(q)
        query_valid = block_has[:, None].expand(N, self.memory_slots)
        out = self._safe_attention(q, k, v, None, valid, query_valid)
        out = out.transpose(1, 2).reshape(N, self.memory_slots, Dc)
        out = self.pool_out(out)
        out = torch.where(query_valid.unsqueeze(-1), out, torch.zeros_like(out))
        return out.view(B, J, self.memory_slots, Dc), block_has.view(B, J)

    def _latent_update(self, M, M_valid, S, has):
        """Apply the canonical fixed-slot writer for one selected block."""
        B, _, Dc = M.shape
        H, Dh = self.compressed_heads, self.compressed_head_dim
        next_valid = M_valid | has[:, None]
        q = self.update_q(M).view(B, self.memory_slots, H, Dh).transpose(1, 2).contiguous()
        kv = self.update_kv(S).view(B, self.memory_slots, 2, H, Dh)
        k, v = kv.unbind(2)
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        if self.qk_norm:
            k = self.update_k_norm(k)
            q = self.update_q_norm(q)
        key_valid = has[:, None].expand(B, self.memory_slots)
        delta = self._safe_attention(q, k, v, None, key_valid, next_valid)
        delta = delta.transpose(1, 2).reshape(B, self.memory_slots, Dc)
        delta = self.update_out(delta)
        gate = torch.sigmoid(self.update_gate(torch.cat([M, S], dim=-1)))
        candidate = self.memory_norm(M + gate * delta)
        M = torch.where(has[:, None, None], candidate, M)
        M = self._check_finite_output(M, next_valid, "memory update")
        M = torch.where(next_valid.unsqueeze(-1), M, torch.zeros_like(M))
        return M, next_valid

    def _consolidate_rehearsal(self, rehearsal):
        """Pool clean overflow records plus deterministic noisy replicas.

        Each tuple is (clean block activations, valid tokens, original block
        index). Noise is regenerated from fixed codes, never accumulated on
        top of a previously noised rehearsal. Averaging is per consolidation
        event, so a larger rehearsal buffer does not scale the write by its
        record count. Repeated writes across events are the intended rehearsal.
        """
        noisy_blocks, replica_valid = [], []
        for clean, valid, block_index in rehearsal:
            for replica in range(self.episodic_rehearsal_replicas):
                noisy = clean
                if self.episodic_rehearsal_noise_std > 0:
                    code = self.episodic_rehearsal_noise[replica].to(dtype=clean.dtype)
                    token_shift = (block_index * (replica + 1)) % self.memory_block
                    dim_shift = (block_index * 17 + replica * 31) % self.compressed_dim
                    code = torch.roll(code, shifts=(token_shift, dim_shift), dims=(0, 1))
                    if (block_index + replica) % 2:
                        code = -code
                    noisy = clean + self.episodic_rehearsal_noise_std * code.unsqueeze(0)
                noisy_blocks.append(noisy)
                replica_valid.append(valid)
        stacked = torch.stack(noisy_blocks, dim=1)
        stacked_valid = torch.stack(replica_valid, dim=1)
        summaries, block_has = self._summarize_blocks(stacked, stacked_valid)
        weights = block_has.to(summaries.dtype)
        count = weights.sum(dim=1)
        S = (summaries * weights[:, :, None, None]).sum(dim=1)
        if self.sqrt_divisor:
            S = S / count.clamp_min(1.0).sqrt()[:, None, None]
        else:
            S = S / count.clamp_min(1.0)[:, None, None]
        if self.write_norm_enabled:
            S = self.write_norm(S)
        return S, count > 0

    def _hot_history(self, z, hot):
        """Pad the variable-length hot list to a compile-time fixed shape."""
        B, _, Dc = z.shape
        W = self.memory_block
        missing = self.episodic_hot_blocks - len(hot)
        memory_parts = [z.new_zeros(B, W, Dc) for _ in range(missing)]
        valid_parts = [torch.zeros(B, W, dtype=torch.bool, device=z.device)
                       for _ in range(missing)]
        memory_parts.extend(record[0] for record in hot)
        valid_parts.extend(record[1] for record in hot)
        return torch.cat(memory_parts, dim=1), torch.cat(valid_parts, dim=1)

    def _memory_scan(self, z, valid):
        """Return strictly lagged latent/hot memory for every block.

        Canonical mode is unchanged. The opt-in episodic mode retains exact
        post-projection tokens for recent blocks and writes latent memory only
        when the hot cache overflows. The new overflow record and up to the
        configured number of previous clean overflow records are rehearsed.
        """
        B, T, Dc = z.shape
        W = self.memory_block
        z_pad, pad_len = self._pad_to_window(z, W)
        T_pad = T + pad_len
        J = T_pad // W
        if pad_len:
            valid = F.pad(valid, (0, pad_len), value=False)
        z_pad = torch.where(valid.unsqueeze(-1), z_pad, torch.zeros_like(z_pad))
        z_blocks = z_pad.view(B, J, W, Dc)
        valid_blocks = valid.view(B, J, W)
        block_has = valid_blocks.any(dim=-1)
        summaries = None
        if not self.episodic_hot_cache:
            summaries, block_has = self._summarize_blocks(z_blocks, valid_blocks)

        M = self.slot_embed.unsqueeze(0).expand(B, -1, -1).to(device=z.device, dtype=z.dtype).clone()
        M_valid = torch.zeros(B, self.memory_slots, dtype=torch.bool, device=z.device)
        history, history_valid = [], []
        hot, rehearsal = [], []
        H, Dh = self.compressed_heads, self.compressed_head_dim
        for j in range(J):
            # What block j is allowed to read: state before writing block j.
            if self.episodic_hot_cache:
                hot_memory, hot_valid = self._hot_history(z, hot)
                history.append(torch.cat([M, hot_memory], dim=1))
                history_valid.append(torch.cat([M_valid, hot_valid], dim=1))
            else:
                history.append(M)
                history_valid.append(M_valid)
            has = block_has[:, j]
            if not self.episodic_hot_cache:
                # Keep the canonical operation order unchanged when disabled.
                S = summaries[:, j]
                next_valid = M_valid | has[:, None]
                q = self.update_q(M).view(B, self.memory_slots, H, Dh).transpose(1, 2).contiguous()
                kv = self.update_kv(S).view(B, self.memory_slots, 2, H, Dh)
                k, v = kv.unbind(2)
                k = k.transpose(1, 2).contiguous()
                v = v.transpose(1, 2).contiguous()
                if self.qk_norm:
                    k = self.update_k_norm(k)
                    q = self.update_q_norm(q)
                key_valid = has[:, None].expand(B, self.memory_slots)
                delta = self._safe_attention(q, k, v, None, key_valid, next_valid)
                delta = delta.transpose(1, 2).reshape(B, self.memory_slots, Dc)
                delta = self.update_out(delta)
                gate = torch.sigmoid(self.update_gate(torch.cat([M, S], dim=-1)))
                candidate = self.memory_norm(M + gate * delta)
                M = torch.where(has[:, None, None], candidate, M)
                M = self._check_finite_output(M, next_valid, "memory update")
                M = torch.where(next_valid.unsqueeze(-1), M, torch.zeros_like(M))
                M_valid = next_valid
                continue

            hot.append((z_blocks[:, j], valid_blocks[:, j], j))
            if len(hot) <= self.episodic_hot_blocks:
                continue
            overflow = hot.pop(0)
            rehearsal.append(overflow)
            rehearsal = rehearsal[-(self.episodic_rehearsal_history + 1):]
            S, rehearsal_has = self._consolidate_rehearsal(rehearsal)
            # An invalid/padded current block cannot cause an eviction write.
            has = has & rehearsal_has
            M, M_valid = self._latent_update(M, M_valid, S, has)
        return torch.stack(history, dim=1), torch.stack(history_valid, dim=1)

    def _read_memory(self, z, valid, M_history, M_valid):
        """Batch all per-block memory reads after the recurrent scan."""
        B, T, Dc = z.shape
        W = self.memory_block
        z_pad, pad_len = self._pad_to_window(z, W)
        T_pad = T + pad_len
        J = T_pad // W
        if pad_len:
            valid = F.pad(valid, (0, pad_len), value=False)
        N = B * J
        slots = M_history.shape[-2]
        memory = M_history.reshape(N, slots, Dc)
        memory_valid = M_valid.reshape(N, slots)
        query_valid = valid.reshape(N, W)
        z_blocks = z_pad.reshape(N, W, Dc)
        H, Dh = self.compressed_heads, self.compressed_head_dim
        view_outputs = []
        for view in range(self.compressed_views):
            q = self.read_q[view](z_blocks)
            kv = self.read_kv[view](memory)
            if self.compressed_qkv_ffn:
                # Split read_kv's 2*Dc output so k and v each get their own
                # FFN, then re-concatenate for the head reshape below.
                q = self._apply_compressed_path_ffn(
                    q, self.q_path_ffn, getattr(self, "q_path_norm", None))
                k_ffn_in, v_ffn_in = kv.chunk(2, dim=-1)
                k_ffn_out = self._apply_compressed_path_ffn(
                    k_ffn_in, self.k_path_ffn, getattr(self, "k_path_norm", None))
                v_ffn_out = self._apply_compressed_path_ffn(
                    v_ffn_in, self.v_path_ffn, getattr(self, "v_path_norm", None))
                kv = torch.cat([k_ffn_out, v_ffn_out], dim=-1)
            q = q.view(N, W, H, Dh).transpose(1, 2).contiguous()
            kv = kv.view(N, slots, 2, H, Dh)
            k, v = kv.unbind(2)
            k = k.transpose(1, 2).contiguous()
            v = v.transpose(1, 2).contiguous()
            out = self._safe_attention(q, k, v, None, memory_valid, query_valid)
            out = out.transpose(1, 2).reshape(N, W, Dc)
            out = self.read_out[view](out)
            out = self.view_up[view](out)
            out = torch.where(query_valid.unsqueeze(-1), out, torch.zeros_like(out))
            out = self._check_finite_output(out, query_valid, "memory read")
            view_outputs.append(out.view(B, T_pad, -1)[:, :T, :])
        return torch.stack(view_outputs, dim=2)  # [B, T, V, D]

    @staticmethod
    def _cosine_consensus(stacked, temp, norm):
        # Zero-memory blocks produce zero view vectors. F.normalize's default
        # eps=1e-12 turns those into a ~1e12 backward amplification; mask them.
        vec_norm = torch.linalg.vector_norm(stacked, dim=-1, keepdim=True)
        normalized = torch.where(
            vec_norm > 1e-6,
            stacked / vec_norm.clamp_min(1e-6),
            torch.zeros_like(stacked),
        )
        similarity = torch.matmul(normalized, normalized.transpose(-2, -1))
        confidence = similarity.mean(dim=-1)
        weights = F.softmax(confidence * temp, dim=-1).unsqueeze(-1)
        return norm((stacked * weights).sum(dim=2))

    def _view_consensus(self, stacked):
        if self.consensus_type == "cosine":
            return self._cosine_consensus(
                stacked, self.view_consensus_temp, self.view_consensus_norm)
        B, T, V, D = stacked.shape
        flat = stacked.reshape(B * T, V, D)
        out, _ = self.view_cross_attn(flat, flat, flat, need_weights=False)
        return self.view_consensus_norm(flat + out).mean(dim=1).reshape(B, T, D)

    def _external_consensus(self, local, coarse, compressed):
        stacked = torch.stack([local, coarse, compressed], dim=2)
        if self.consensus_type == "cosine":
            return self._cosine_consensus(stacked, self.consensus_temp, self.consensus_norm)
        B, T, V, D = stacked.shape
        flat = stacked.reshape(B * T, V, D)
        cv_out, weights = self.cross_view_attn(flat, flat, flat)
        cv_out = self.cross_view_norm(flat + cv_out)
        confidence = weights.diagonal(dim1=1, dim2=2)
        vote = F.softmax(confidence, dim=-1).unsqueeze(-1)
        return (cv_out * vote).sum(dim=1).reshape(B, T, D)

    def _correct_and_merge(self, consensus, x, valid):
        corrector_input = torch.cat([consensus, x], dim=-1)
        delta = self.corrector(corrector_input)
        fix_gate = torch.sigmoid(self.corrector_gate(corrector_input))
        corrected = consensus + fix_gate * delta
        out_gate = torch.sigmoid(self.out_gate(torch.cat([corrected, x], dim=-1)))
        out = x + out_gate * self.dropout(corrected)
        return torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))


class ErrorCorrectingMultiScaleAttnNode(_ECMSAMemoryBase):
    """Strategy 1: exact sliding local paths + query-dependent global reads.

    Local and coarse sliding attention are computed independently of the memory
    scan. Each token then queries its block's strictly previous memory. Fusion
    occurs only after exact-local and global pathways have been evaluated.

    Complexity for fixed windows, memory slots, views, and model widths: O(T).
    """

    def forward(self, x, state=None, cache=None, attention_mask=None, **kwargs) -> Tuple[torch.Tensor, Any]:
        # F6: the per-forward dropout mask (only used when
        # attn_dropout_resample_per_loop=False) must not survive into the next
        # forward, or dropout would be frozen across steps.
        self._loop_dropout_mask = None
        valid = self._valid_mask(x, attention_mask)
        x = self.norm(x)

        local = self._sliding_windowed_attn(x, self.local_window, valid)
        coarse = self._sliding_windowed_attn(x, self.coarse_window, valid)

        z = self.memory_in(x)
        z = torch.where(valid.unsqueeze(-1), z, torch.zeros_like(z))
        M_history, M_valid = self._memory_scan(z, valid)
        view_outputs = self._read_memory(z, valid, M_history, M_valid)
        compressed = self._view_consensus(view_outputs)

        consensus = self._external_consensus(local, coarse, compressed)
        out = self._correct_and_merge(consensus, x, valid)
        return out, None


class LinearAttnNode(HeteroNode):
    """
    Causal linear attention node using feature maps.
    O(n) in sequence length during training via prefix sums.
    """
    def __init__(self, d_model: int, n_heads: int = 4, feature_dim: int = 64, dropout: float = 0.0,
                 attn_dropout: float = 0.0):
        super().__init__(d_model)
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.feature_dim = feature_dim

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.q_feat = nn.Linear(self.head_dim, feature_dim, bias=False)
        self.k_feat = nn.Linear(self.head_dim, feature_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(attn_dropout if attn_dropout > 0 else dropout)

        self._reset_parameters()

    def _feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def _reset_parameters(self):
        for module in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            module._custom_init = True

    def forward(self, x: torch.Tensor, state: Any = None, cache: Any = None, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, Any]:
        B, T, D = x.shape
        x = self.norm(x)

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # AMP-safe: compute feature maps and cumulatives in fp32 to prevent
        # float16 overflow. The einsum over feature_dim can exceed 65504.
        # Cast weights to fp32 so matmul dtype matches even when weights are bf16.
        q_fp32 = self._feature_map(F.linear(q.float(), self.q_feat.weight.float(),
                                            self.q_feat.bias.float() if self.q_feat.bias is not None else None))
        k_fp32 = self._feature_map(F.linear(k.float(), self.k_feat.weight.float(),
                                            self.k_feat.bias.float() if self.k_feat.bias is not None else None))
        v_fp32 = v.float()

        # NaN/Inf isolation: a single contaminated position would otherwise
        # spread through the prefix scans (kv_cum and z below) to EVERY later
        # position in the sequence. Zero the bad position's contribution
        # instead of poisoning the suffix. Positions before it stay exact.
        q_fp32 = torch.nan_to_num(q_fp32, nan=0.0, posinf=0.0, neginf=0.0)
        k_fp32 = torch.nan_to_num(k_fp32, nan=0.0, posinf=0.0, neginf=0.0)
        v_fp32 = torch.nan_to_num(v_fp32, nan=0.0, posinf=0.0, neginf=0.0)

        # Apply attention mask: zero out k,v contributions from pad positions
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(-1).float()  # (B, 1, T, 1)
            k_fp32 = k_fp32 * mask
            v_fp32 = v_fp32 * mask

        kv = torch.einsum('bhTf,bhTd->bhTfd', k_fp32, v_fp32)

        # Move T to the LAST dimension so cumsum scans contiguous memory (stride = 1)
        kv = kv.permute(0, 1, 3, 4, 2).contiguous()   # [B, H, F, D, T]
        kv_cum = torch.cumsum(kv, dim=-1)              # one contiguous scan per row
        kv_cum = kv_cum.permute(0, 1, 4, 2, 3)        # [B, H, T, F, D]

        # Normaliser of causal linear attention: z_t = phi(q_t) . sum_{s<=t} phi(k_s),
        # so the weights phi(q_t).phi(k_s) / z_t sum to 1 over s <= t. The old
        # sum over features of cumsum(phi(k)) left q out of the denominator, so
        # the output was not a convex combination of the values.
        z = torch.einsum('bhTf,bhTf->bhT', q_fp32, torch.cumsum(k_fp32, dim=2)).unsqueeze(-1).clamp(min=1e-6)

        out = torch.einsum('bhTf,bhTfd->bhTd', q_fp32, kv_cum) / z
        out = out.to(x.dtype)  # cast back to fp16/bf16
        # --------------------------------------------------------------

        out = out.transpose(1, 2).reshape(B, T, D)
        out = self.attn_dropout(self.out_proj(out))
        return out, None


class FullAttnNode(HeteroNode):
    """Standard causal softmax attention with multi-head support and optional RoPE."""
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.0, use_rope: bool = True,
                 attn_dropout: float = 0.0, rope_theta: float = 10000.0):
        super().__init__(d_model)
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.rope_theta = float(rope_theta)
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(attn_dropout if attn_dropout > 0 else dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self):
        for module in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            module._custom_init = True

    def forward(self, x: torch.Tensor, state: Any = None, cache: Any = None, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, Any]:
        B, T, D = x.shape
        x = self.norm(x)

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # use_rope was accepted and ignored: the node had no positional signal
        # beyond the causal mask. Rotate q/k by absolute position (relative
        # offsets only enter the scores).
        if self.use_rope:
            pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            q = apply_rotary(q, pos, self.rope_theta)
            k = apply_rotary(k, pos, self.rope_theta)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # Causal mask
        allowed = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool)).view(1, 1, T, T)
        # Padding mask: prevent attending to padded positions
        valid = None
        if attention_mask is not None:
            # attention_mask: (B, T) with 0 for pad, 1 for real
            valid = attention_mask.to(device=x.device).bool()
            allowed = allowed & valid.view(B, 1, 1, T)
        allowed = allowed.expand(B, self.n_heads, T, T)
        # A query with no lawful key (e.g. a left-padded position) softmaxed over
        # all -inf and produced NaN; give such rows a finite placeholder and zero
        # their weights instead.
        row_has_key = allowed.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~allowed, float('-inf'))
        scores = torch.where(row_has_key, scores, torch.zeros_like(scores))

        attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
        attn = torch.where(row_has_key, attn, torch.zeros_like(attn))
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, T, D)
        out = self.resid_dropout(self.out_proj(out))
        if valid is not None:
            # padded query positions carry no output (no out_proj bias leak)
            out = torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))
        return out, None


class DenseNode(HeteroNode):
    """Dense processing node with GELU activation."""
    def __init__(self, d_model: int, expansion: float = 2.0, dropout: float = 0.0):
        super().__init__(d_model)
        h = int(d_model * expansion)
        self.w1 = nn.Linear(d_model, h)
        self.w2 = nn.Linear(h, d_model)
        self.dropout = nn.Dropout(dropout)
        for module in (self.w1, self.w2):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            module._custom_init = True

    def forward(self, x: torch.Tensor, state: Any = None, cache: Any = None, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, Any]:
        x = self.norm(x)
        h = F.gelu(self.w1(x))
        out = self.w2(h)
        return self.dropout(out), None


class SwiGLUNode(HeteroNode):
    """SwiGLU activation node as used in modern LLMs."""
    def __init__(self, d_model: int, expansion: float = 2.0, dropout: float = 0.0):
        super().__init__(d_model)
        h = int(d_model * expansion)
        self.gate = nn.Linear(d_model, h, bias=False)
        self.up = nn.Linear(d_model, h, bias=False)
        self.down = nn.Linear(h, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        for module in (self.gate, self.up, self.down):
            nn.init.xavier_uniform_(module.weight)
            module._custom_init = True

    def forward(self, x: torch.Tensor, state: Any = None, cache: Any = None, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, Any]:
        x = self.norm(x)
        h = F.silu(self.gate(x)) * self.up(x)
        out = self.down(h)
        return self.dropout(out), None


class SSMNode(HeteroNode):
    """
    Simplified SSM node (Mamba-style) with efficient batched sequential scan.
    For production, replace with Mamba2SSD from mamba2.py.
    """
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dropout: float = 0.0):
        super().__init__(d_model)
        self.d_inner = int(expand * d_model)
        self.d_state = d_state
        self.d_conv = d_conv

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=False
        )
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.B_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log.data = torch.log(A)

    def forward(self, x: torch.Tensor, state: Any = None, cache: Any = None, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, Any]:
        B, T, D = x.shape
        x = self.norm(x)

        x_and_gate = self.in_proj(x)
        x_inner, gate = x_and_gate.chunk(2, dim=-1)
        x_inner = x_inner * F.silu(gate)

        x_conv = self.conv(x_inner.transpose(1, 2))[:, :, :T].transpose(1, 2)

        dt = F.softplus(self.dt_proj(x_conv))
        A = -torch.exp(self.A_log.float())
        # (named B_sel, not B: `B` is the batch size from x.shape above, and
        # shadowing it made torch.zeros(B, ...) below crash with a tensor arg)
        B_sel = self.B_proj(x_conv)
        C = self.C_proj(x_conv)

        dt = dt.float()
        A_bar = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        B_bar = dt.unsqueeze(-1) * B_sel.unsqueeze(2)

        if state is None:
            h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        else:
            h = state

        ys = []
        for t in range(T):
            h = A_bar[:, t] * h + B_bar[:, t] * x_conv[:, t].unsqueeze(-1)
            y = (h * C[:, t].unsqueeze(1)).sum(dim=-1)
            y = y + self.D * x_conv[:, t]
            ys.append(y)

        out = torch.stack(ys, dim=1)
        out = self.dropout(self.out_proj(out.to(x.dtype)))
        return out, h.detach()


class Mamba2Node(HeteroNode):
    """Mamba-2 SSD node wrapper."""
    def __init__(self, d_model: int, d_state: int = 64, d_conv: int = 4, expand: int = 2,
                 dt_rank: str = "auto", conv_bias: bool = True, bias: bool = False, dropout: float = 0.0):
        super().__init__(d_model)
        from .mamba2 import Mamba2SSD
        self.mamba = Mamba2SSD(
            d_model=d_model, d_state=d_state, d_conv=d_conv,
            expand=expand, dt_rank=dt_rank, conv_bias=conv_bias, bias=bias,
            use_fast_path=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, state: Any = None, cache: Any = None, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, Any]:
        x = self.norm(x)
        out, new_state = self.mamba(x, state=state)
        return self.dropout(out), new_state


class GateNode(HeteroNode):
    """Aggregation node with learned softmax weighted sum.

    Dead-parameter fixes:
      - forward() now applies self.norm (previously built by HeteroNode but
        never used, so every gate's norm.weight received grad=None).
      - A single-predecessor gate is a pure pass-through: softmax over one
        logit is identically 1, so its mixing weights could never receive
        gradient. HelixGraph calls set_n_preds() with the ACTUAL predecessor
        count after wiring; with <= 1 predecessor the weights parameter is
        removed instead of left dead. This also closes the opposite hazard:
        when actual predecessors exceeded n_preds, weights[:n] truncated and
        zip() silently dropped the extra predecessors.
    """
    def __init__(self, d_model: int, n_preds: int = 2, dropout: float = 0.0):
        super().__init__(d_model)
        self.n_preds = n_preds
        self.weights = nn.Parameter(torch.ones(n_preds) / n_preds) if n_preds > 1 else None
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)
        self.out_proj._custom_init = True

    def set_n_preds(self, n_preds: int):
        """Re-size (or remove) mixing weights to match the actual wiring."""
        self.n_preds = n_preds
        if n_preds > 1:
            self.weights = nn.Parameter(
                torch.ones(n_preds, device=self.out_proj.weight.device) / n_preds
            )
        else:
            self.weights = None  # single-predecessor pass-through, no dead param

    def forward(self, x_list, state: Any = None, cache: Any = None, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, Any]:
        if not isinstance(x_list, list):
            raise TypeError("GateNode expects a list of predecessor tensors")
        n = len(x_list)
        if n == 0:
            raise ValueError("GateNode received no predecessors")
        if n == 1 or self.weights is None:
            if n > 1:
                # weights removed (single-pred at build time) but more inputs
                # arrived: fall back to a uniform mean rather than dropping any.
                out = torch.stack(x_list, dim=0).mean(dim=0)
            else:
                out = x_list[0]
        else:
            weights = F.softmax(self.weights[:n], dim=0)
            out = sum(w * x for w, x in zip(weights, x_list))
        out = self.out_proj(self.norm(out))
        return self.dropout(out), None



class TitansMemoryNode(HeteroNode):
    """
    Titans-style neural long-term memory node for HelixLM.

    Maintains persistent memory across forward passes using a surprise-gated
    delta rule. Compatible with the existing heterogeneous graph interface.

    Architecture (based on Behrouz et al. 2025 "Titans: Learning to Memorize
    at Test Time" MAC variant):
        - Keys and values are projected from the input hidden states.
        - A persistent memory tensor M (batch, feature_dim, d_model) stores
          the long-term key->value mapping via outer-product updates.
        - Surprise metric = ||v_pred - v_true|| drives update magnitude.
        - Retrieval uses query projection + ELU feature map.

    The memory tensor is returned as ``state`` and can be persisted across
    chunks by the caller (HelixRecurrentBlock / HelixLMCore).
    """
    def __init__(
        self,
        d_model: int,
        feature_dim: int = 64,
        eta_init: float = 0.01,
        n_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__(d_model)
        self.feature_dim = feature_dim
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Projections for memory keys, values, and retrieval queries
        self.k_proj = nn.Linear(d_model, feature_dim, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_proj = nn.Linear(d_model, feature_dim, bias=False)

        # Learnable per-coordinate learning rate for memory updates
        self.eta = nn.Parameter(torch.ones(feature_dim) * eta_init)

        # Feature map: ELU + 1 (standard in Titans / linear attention literature)
        self.phi = lambda x: F.elu(x, alpha=1.0) + 1.0

        # Output projection and dropout
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        for module in (self.k_proj, self.v_proj, self.q_proj, self.out_proj):
            nn.init.xavier_uniform_(module.weight)
            module._custom_init = True

    def _init_memory(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Initialize a zero memory tensor for a new batch."""
        return torch.zeros(batch_size, self.feature_dim, self.d_model, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        state: Any = None,
        cache: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Any]:
        """
        Args:
            x: (B, T, D) input hidden states.
            state: Previous persistent memory tensor (B, feature_dim, D) or None.
            cache: Unused (for API compatibility).

        Returns:
            (output, updated_memory) where updated_memory has shape
            (B, feature_dim, D) and should be passed back on the next chunk.
        """
        B, T, D = x.shape
        device, dtype = x.device, x.dtype

        # 1. Retrieve or initialize persistent memory
        if state is not None:
            M = state  # (B, feature_dim, D)
        else:
            M = self._init_memory(B, device, dtype)

        # 2. Pre-norm and project to keys / values
        x_norm = self.norm(x)

        k = self.phi(self.k_proj(x_norm))  # (B, T, feature_dim)
        v = self.v_proj(x_norm)             # (B, T, d_model)

        # 3. Memory read + update loop (test-time learning).
        # Causal: token t reads the memory BEFORE it is written with token t
        # (it holds tokens < t only). Previously every position read the memory
        # after the whole sequence had been written, so position 0 saw the future.
        eta = self.eta.abs().clamp(min=1e-6)  # (feature_dim,)
        q = self.phi(self.q_proj(x_norm))  # (B, T, feature_dim)
        valid = (attention_mask.to(device=device).bool()
                 if attention_mask is not None else None)

        reads = []
        for t in range(T):
            k_t = k[:, t, :]          # (B, feature_dim)
            v_t = v[:, t, :]          # (B, d_model)

            # 4. Retrieval for position t from memory over tokens < t
            reads.append(torch.einsum('bf,bfd->bd', q[:, t, :], M))

            # Surprise metric: deviation of memory prediction from true value
            v_pred = torch.einsum('bf,bfd->bd', k_t, M)
            surprise = torch.norm(v_t - v_pred, dim=-1, keepdim=True)  # (B, 1)

            # Delta rule update: outer product of key and value
            delta = torch.matmul(k_t.unsqueeze(-1), v_t.unsqueeze(1))

            # Surprise-gated update with learnable per-coordinate LR
            M_new = M + eta.view(1, -1, 1) * surprise.unsqueeze(-1) * delta

            # Layer norm over the feature_dim dimension to prevent explosion
            M_new = F.layer_norm(M_new, M_new.shape[-2:])
            # padded positions do not write into the memory
            M = M_new if valid is None else torch.where(valid[:, t].view(B, 1, 1), M_new, M)

        mem_out = torch.stack(reads, dim=1)  # (B, T, d_model)

        # 5. Output projection + residual
        out = self.dropout(self.out_proj(mem_out))
        output = x + out

        return output, M

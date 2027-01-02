"""
HelixLM Configuration with HuggingFace PretrainedConfig integration.

Scales from tiny smoke-test models (128 d_model) up to multi-billion
parameter production models via a single dataclass.

REMEDIATION (2026-08-22):
  - Added compressed_views (V), compressed_dim (Dc), compressed_heads,
    strict_nan_check for the ErrorCorrectingMultiScaleAttnNode.
  - Added compressed_qkv_ffn / compressed_ffn_dim for the optional
    per-component q/k/v FFN ablation on the compressed pathway.
    compatibility but ignored (the node no longer has an output FFN;
    the graph owns FFN via SwiGLU).
"""

from math import e
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import torch
from transformers import PretrainedConfig

# Sampling parameters belong in generation_config.json. transformers >= 5 raises
# in save_pretrained()/generate() when the *model* config carries them, so
# HelixConfig no longer accepts them as named arguments. Old config.json files
# that still contain them load fine: the keys arrive via **kwargs and are dropped.
GENERATION_KEYS = ("max_new_tokens", "temperature", "top_k", "top_p", "min_p",
                   "repetition_penalty", "do_sample")


class HelixConfig(PretrainedConfig):
    """
    Configuration class for HelixLM models.

    Inherits from PretrainedConfig for seamless HuggingFace integration.
    All dimensions are configurable to allow scaling from proof-of-concept
    to production (100M - 4B parameters).

    Preset recipes:
      - tiny:   d_model=128,  n_columns=2, nodes=(2,2),         ~0.5M
      - small:  d_model=256,  n_columns=3, nodes=(2,3,2),       ~5M
      - base:   d_model=512,  n_columns=4, nodes=(3,4,4,3),     ~25M
      - medium: d_model=768,  n_columns=5, nodes=(3,4,4,4,3),   ~100M
      - large:  d_model=1024, n_columns=6, nodes=(4,5,5,5,5,4),  ~300M
      - xl:     d_model=1536, n_columns=6, nodes=(5,6,6,6,6,5),  ~1B
      - xxl:    d_model=2048, n_columns=7, nodes=(5,6,6,6,6,6,5), ~4B
    """
    model_type = "helix"

    def __init__(
        self,
        # --- Token / Sequence ---
        vocab_size: int = 50257,
        seq_len: int = 2048,
        batch_size: int = 8,

        # --- Core dimensions ---
        d_model: int = 256,
        n_columns: int = 3,
        nodes_per_column: Tuple[int, ...] = (2, 3, 2),

        # --- Attention ---
        attention_mode: str = "hybrid",  # "linear", "full", "hybrid"
        hybrid_full_attention_interval: int = 4,
        n_heads: int = 4,
        dropout: float = 0.05,
        attn_dropout: float = 0.1,  # Higher dropout specifically for attention nodes
        # F6: True = resample attention dropout on every read loop (today's
        # behaviour, effective rate 1-(1-p)**n_loops); False = one mask per forward.
        attn_dropout_resample_per_loop: bool = True,

        # --- Linear Attention ---
        linear_feature_dim: int = 64,

        # --- Error-Correcting Multi-Scale Attention ---
        local_window: int = 64,
        coarse_window: int = 128,
        compressed_windows: int = 8,           # K: temporal compressed positions
        compressed_views: int = 8,             # V: independent compressed kernels
        compressed_dim: Optional[int] = None,  # Dc: bottleneck width (default d_model//2)
        compressed_heads: Optional[int] = None,
        corrector_dim: Optional[int] = None,
        consensus_type: str = "cosine",
        corrector_type: str = "ffn",
        strict_nan_check: bool = True,          # raise on corrupt NaN (default on)
        ecmsa_fixed_stride: bool = False,       # compressed boundaries every seq_len//K tokens
        ecmsa_qk_norm: bool = True,             # G2: pool/update per-head QK-norm
        ecmsa_write_norm: bool = False,         # RMSNorm on consolidation summary S
        ecmsa_sqrt_divisor: bool = True,       # removed_decay: S / count.sqrt()
        compressed_qkv_ffn: bool = False,        # ABLATION: per-component q/k/v FFNs after the compressed down-proj
        compressed_ffn_dim: Optional[int] = None,  # hidden width of each; None -> follow ffn_expansion
        compressed_qkv_ffn_residual: bool = False,  # projection + FFN(projection), identity-initialized
        compressed_qkv_ffn_prenorm: bool = False,   # RMSNorm inside residual FFN branch only
        episodic_hot_cache: bool = False,            # ABLATION: exact recent blocks + consolidated overflow
        episodic_hot_blocks: int = 1,                # exact previous memory blocks retained before overflow
        episodic_rehearsal_history: int = 10,        # previous clean overflow records rehearsed per write
        episodic_rehearsal_replicas: int = 4,        # deterministic replicas of each rehearsed record
        episodic_rehearsal_noise_std: float = 0.05,  # 0=clean replicas; >0=noisy consolidation

        # --- SSM (Mamba-2 SSD) ---
        use_ssm: bool = False,
        ssm_d_state: int = 64,
        ssm_d_conv: int = 4,
        ssm_expand: int = 2,
        ssm_dt_rank: str = "auto",
        ssm_conv_bias: bool = True,
        ssm_bias: bool = False,

        # --- Titans Neural Memory ---
        use_titans_memory: bool = True,
        titans_feature_dim: int = 64,
        titans_eta_init: float = 0.01,
        titans_n_heads: int = 4,
        titans_dropout: float = 0.0,
        titans_always_select: bool = True,

        # --- Recurrent depth ---
        n_loops: int = 2,
        act_threshold: float = 0.99,
        loop_dim_ratio: float = 0.125,

        # --- Graph topology ---
        lateral_p: float = 0.5,
        vertical_depth: int = 2,
        vertical_p: float = 0.7,
        honor_nodes_per_column: bool = False,   # build exactly nodes_per_column[i] processing nodes

        # --- FFN ---
        ffn_expansion: float = 2.0,

        # --- Positional encoding ---
        rope_theta: float = 10000.0,
        use_rope: bool = True,

        # --- Training ---
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        epochs: int = 100,
        warmup_steps: int = 100,
        grad_clip: float = 1.0,
        lr_schedule: str = "wsd",        # "cosine" | "wsd" | "constant" (WSD default)
        wsd_decay_frac: float = 0.2,     # fraction of steps spent in the decay phase

        # --- Initialization ---
        initializer_range: float = 0.02,
        lti_init_A: float = None,  # 1/e ≈ 0.368 default (set in recurrent.py)

        # --- Device ---
        device: str = "auto",
        dtype: str = "float32",
        amp_dtype: str = "float16",  # AMP autocast dtype: "float16" | "bfloat16"

        # --- Tokenizer ---
        tokenizer_name: str = "gpt2",  # "char", "gpt2", "qwen", "custom"
        pad_token_id: int = 0,
        eos_token_id: int = 0,
        bos_token_id: int = 0,

        # --- Chat / Template ---
        chat_template: Optional[str] = None,
        stop_strings: Optional[List[str]] = None,

        # --- VLM ---
        is_vlm: bool = False,
        vision_encoder: Optional[str] = None,
        vision_hidden_size: int = 768,
        vision_patch_size: int = 16,
        vision_image_size: int = 448,
        vision_num_hidden_layers: int = 24,
        vision_intermediate_size: int = 3072,
        vision_num_attention_heads: int = 16,
        fusion_strategy: str = "perceiver",  # "perceiver", "simple_merge"

        # memory
        memory_efficient_forward: bool = False,

        # --- Curriculum Component Activation ---
        use_cca: bool = False,
        cca_warmup_steps: int = 5000,
        cca_ramp_mode: str = "quadratic",  # "quadratic" | "cubic_ease" | "linear"
        cca_min_scale: float = 0.05,  # Minimum attention contribution (prevents FFN-only collapse)

        # --- RNG seeding ---
        seed: Optional[int] = 42,  # None = user manages RNG manually

        # --- Misc ---
        tie_word_embeddings: bool = True,
        grad_buffer_ratio: float = None,  # Gradient buffer for safe weight tying (0=standard tying, 1=max buffer)
        **kwargs,
    ):
        # --- HF PretrainedConfig expects these ---
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id or 0
        self.eos_token_id = eos_token_id or 0
        self.bos_token_id = bos_token_id or 0
        self.tie_word_embeddings = tie_word_embeddings
        self.grad_buffer_ratio = grad_buffer_ratio
        self.seed = seed
        if self.grad_buffer_ratio is None:
            self.grad_buffer_ratio = 1.0 / e

        # --- Core dims ---
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.d_model = d_model
        self.n_columns = n_columns
        self.nodes_per_column = nodes_per_column

        # --- Attention ---
        self.attention_mode = attention_mode
        self.hybrid_full_attention_interval = hybrid_full_attention_interval
        self.n_heads = n_heads
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        self.attn_dropout_resample_per_loop = attn_dropout_resample_per_loop
        self.linear_feature_dim = linear_feature_dim

        # --- Error-Correcting Multi-Scale Attention ---
        self.local_window = local_window
        self.coarse_window = coarse_window
        self.compressed_windows = compressed_windows
        self.compressed_views = compressed_views
        self.compressed_dim = compressed_dim
        self.compressed_heads = compressed_heads
        self.corrector_dim = corrector_dim
        self.consensus_type = consensus_type
        self.corrector_type = corrector_type
        self.strict_nan_check = bool(strict_nan_check)
        # Fixed-stride compressed boundaries make ECMSA length-invariant and
        # remove the window-start blind spot. Changing this flag on a trained
        # checkpoint changes its outputs -> retrain.
        self.ecmsa_fixed_stride = bool(ecmsa_fixed_stride)
        self.ecmsa_qk_norm = bool(ecmsa_qk_norm)
        self.ecmsa_write_norm = bool(ecmsa_write_norm)
        self.ecmsa_sqrt_divisor = bool(ecmsa_sqrt_divisor)
        self.compressed_qkv_ffn = bool(compressed_qkv_ffn)
        self.compressed_ffn_dim = compressed_ffn_dim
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

        # --- CCA ---
        self.use_cca = use_cca
        self.cca_warmup_steps = cca_warmup_steps
        self.cca_ramp_mode = cca_ramp_mode
        self.cca_min_scale = cca_min_scale

        # --- SSM ---
        self.use_ssm = use_ssm
        self.ssm_d_state = ssm_d_state
        self.ssm_d_conv = ssm_d_conv
        self.ssm_expand = ssm_expand
        self.ssm_dt_rank = ssm_dt_rank
        self.ssm_conv_bias = ssm_conv_bias
        self.ssm_bias = ssm_bias

        # --- Titans ---
        self.use_titans_memory = use_titans_memory
        self.titans_feature_dim = titans_feature_dim
        self.titans_eta_init = titans_eta_init
        self.titans_n_heads = titans_n_heads
        self.titans_dropout = titans_dropout
        self.titans_always_select = titans_always_select

        # --- Recurrent ---
        self.n_loops = n_loops
        self.act_threshold = act_threshold
        self.loop_dim_ratio = loop_dim_ratio

        # --- Graph ---
        self.lateral_p = lateral_p
        self.vertical_depth = vertical_depth
        self.vertical_p = vertical_p
        self.honor_nodes_per_column = honor_nodes_per_column

        # --- FFN ---
        self.ffn_expansion = ffn_expansion

        # --- ROPE ---
        self.rope_theta = rope_theta
        self.use_rope = use_rope

        # --- Training ---
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.warmup_steps = warmup_steps
        self.grad_clip = grad_clip
        self.lr_schedule = lr_schedule
        self.wsd_decay_frac = wsd_decay_frac
        self.initializer_range = initializer_range
        self.device = device
        if isinstance(dtype, str):
            dtype_str = dtype.replace("torch.", "")
            if dtype_str in ("None", "none"):
                self.dtype = None
            else:
                self.dtype = getattr(torch, dtype_str)
        else:
            self.dtype = dtype

        self.amp_dtype = amp_dtype

        # --- Tokenizer ---
        self.tokenizer_name = tokenizer_name

        # --- Generation ---
        # Not stored on the model config (see GENERATION_KEYS); legacy values
        # passed by old configs are dropped here, before PretrainedConfig sees them.
        for _key in GENERATION_KEYS:
            kwargs.pop(_key, None)
        # Removed dead config keys: drop them from legacy config.json files so
        # they are not re-serialized as unknown attributes.
        for _key in ("k_proj_dim", "gate_sinkhorn_iters", "ecmsa_sliding"):
            kwargs.pop(_key, None)

        # --- Chat ---
        self.chat_template = chat_template
        # Default to None — stop strings should be set explicitly by the user.
        # Having defaults here breaks model.generate() in HF 5.8 because
        # generate() requires a tokenizer when stop strings are present.
        self.stop_strings = stop_strings

        # --- VLM ---
        self.is_vlm = is_vlm
        self.vision_encoder = vision_encoder
        self.vision_hidden_size = vision_hidden_size
        self.vision_patch_size = vision_patch_size
        self.vision_image_size = vision_image_size
        self.vision_num_hidden_layers = vision_num_hidden_layers
        self.vision_intermediate_size = vision_intermediate_size
        self.vision_num_attention_heads = vision_num_attention_heads
        self.fusion_strategy = fusion_strategy

        # memory
        self.memory_efficient_forward = memory_efficient_forward

        # --- Validation ---
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.attention_mode in [
            "linear",
            "full",
            "hybrid",
            "multi_scale_windowed"]

        # Compressed-branch validation
        if self.attention_mode == "multi_scale_windowed":
            assert self.compressed_windows >= 1, "compressed_windows (K) must be >= 1"
            assert self.compressed_views >= 1, "compressed_views (V) must be >= 1"
            if self.compressed_dim is not None:
                assert self.compressed_dim >= 1, "compressed_dim (Dc) must be >= 1"
            if self.compressed_ffn_dim is not None:
                assert self.compressed_ffn_dim >= 1, "compressed_ffn_dim must be >= 1"

        # Ensure nodes_per_column matches n_columns
        npc = self.nodes_per_column
        if len(npc) != self.n_columns:
            if len(npc) < self.n_columns:
                npc = npc + (npc[-1],) * (self.n_columns - len(npc))
            else:
                npc = npc[:self.n_columns]
            self.nodes_per_column = npc

        # --- HF compat: attributes required by GenerationMixin and utilities ---
        self.use_cache = kwargs.get("use_cache", True)
        # num_hidden_layers is required by HF GenerationMixin for cache shape inference
        # For HelixLM, this is the effective depth: n_columns * n_loops
        self.num_hidden_layers = kwargs.get("num_hidden_layers", self.n_columns * self.n_loops)
        # Required by HF for encoder-decoder detection
        self.is_encoder_decoder = kwargs.get("is_encoder_decoder", False)
        # hidden_size is an attribute (not just property) so it serializes in to_dict()
        self.hidden_size = d_model
        # num_attention_heads is checked by some HF utilities
        self.num_attention_heads = n_heads
        # max_position_embeddings is required by HF for positional embeddings and validation
        # It should match seq_len to suppress warnings about token sequences
        self.max_position_embeddings = kwargs.get("max_position_embeddings", seq_len)

        # Pass dtype explicitly so PretrainedConfig.__init__ doesn't
        # override it with its default None.
        dtype_for_super = self.dtype
        if isinstance(dtype_for_super, torch.dtype):
            dtype_for_super = str(dtype_for_super).replace("torch.", "")

        super().__init__(
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
            bos_token_id=self.bos_token_id,
            tie_word_embeddings=self.tie_word_embeddings,
            dtype=dtype_for_super,
            **kwargs,
        )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def compressed_qkv_ffn_mode(self) -> str:
        """Single resolved label suitable for resolved-config/run logging."""
        if not self.compressed_qkv_ffn:
            return "off"
        if self.compressed_qkv_ffn_residual:
            return "residual_prenorm" if self.compressed_qkv_ffn_prenorm else "residual"
        return "replace"

    @property
    def compressed_episodic_mode(self) -> str:
        """Resolved overflow-consolidation arm for resolved-config logging."""
        if not self.episodic_hot_cache:
            return "off"
        if self.episodic_rehearsal_noise_std > 0:
            return ("noisy_replicas" if self.episodic_rehearsal_replicas > 1
                    else "noisy_single")
        if self.episodic_rehearsal_replicas > 1:
            return "clean_replicas"
        if self.episodic_rehearsal_history > 0:
            return "clean_rehearsal"
        return "clean_single"

    @property
    def loop_dim(self) -> int:
        return max(1, int(self.d_model * self.loop_dim_ratio))

    @property
    def ssm_dt_rank_value(self) -> int:
        if self.ssm_dt_rank == "auto":
            return max(1, self.d_model // 16)
        return int(self.ssm_dt_rank)

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        # Serialize dtype as string for JSON compatibility
        if hasattr(self, "dtype") and self.dtype is not None:
            d["dtype"] = str(self.dtype).replace("torch.", "")
        else:
            d["dtype"] = None
        # Ensure seed is serialized
        d["seed"] = getattr(self, "seed", None)
        return d

    @classmethod
    def tiny(cls, **kwargs):
        """~0.5M parameters -- smoke test / debugging."""
        defaults = dict(
            d_model=128, n_columns=2, nodes_per_column=(2, 2),
            n_heads=4, n_loops=1, seq_len=256, use_ssm=False,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def small(cls, **kwargs):
        """~5M parameters -- experiments and small-scale training."""
        defaults = dict(
            d_model=256, n_columns=3, nodes_per_column=(2, 3, 2),
            n_heads=4, n_loops=2, seq_len=512, use_ssm=False,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def micro(cls, **kwargs):
        """~10M parameters with tied embeddings -- rapid iteration / ablations."""
        defaults = dict(
            d_model=192, n_columns=2, nodes_per_column=(3, 3),
            n_heads=4, n_loops=2, seq_len=512, use_ssm=False,
            use_titans_memory=False, ffn_expansion=2.0,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def mini(cls, **kwargs):
        """~13M parameters with tied embeddings -- small-scale pretraining target."""
        defaults = dict(
            d_model=224, n_columns=2, nodes_per_column=(3, 3),
            n_heads=4, n_loops=2, seq_len=512, use_ssm=False,
            use_titans_memory=False, ffn_expansion=2.0,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def small_v2(cls, **kwargs):
        """~15M parameters with tied embeddings -- Gate 2b target."""
        defaults = dict(
            d_model=256, n_columns=2, nodes_per_column=(3, 3),
            n_heads=4, n_loops=2, seq_len=512, use_ssm=False,
            use_titans_memory=False, ffn_expansion=2.0,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def base(cls, **kwargs):
        """~25M parameters -- serious pretraining."""
        defaults = dict(
            d_model=512, n_columns=4, nodes_per_column=(3, 4, 4, 3),
            n_heads=8, n_loops=2, seq_len=1024, use_ssm=True,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def medium(cls, **kwargs):
        """~100M parameters -- production small model."""
        defaults = dict(
            d_model=768, n_columns=5, nodes_per_column=(3, 4, 4, 4, 3),
            n_heads=12, n_loops=3, seq_len=2048, use_ssm=True,
            ssm_d_state=64,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def large(cls, **kwargs):
        """~300M parameters -- competitive with popular small LLMs."""
        defaults = dict(
            d_model=1024, n_columns=6, nodes_per_column=(4, 5, 5, 5, 5, 4),
            n_heads=16, n_loops=3, seq_len=4096, use_ssm=True,
            ssm_d_state=128, ssm_expand=2,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def xl(cls, **kwargs):
        """~1B parameters -- frontier small model."""
        defaults = dict(
            d_model=1536, n_columns=6, nodes_per_column=(5, 6, 6, 6, 6, 5),
            n_heads=24, n_loops=4, seq_len=8192, use_ssm=True,
            ssm_d_state=128, ssm_expand=2,
            ffn_expansion=2.5,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def xxl(cls, **kwargs):
        """~4B parameters -- approaching frontier territory."""
        defaults = dict(
            d_model=2048, n_columns=7, nodes_per_column=(5, 6, 6, 6, 6, 6, 5),
            n_heads=32, n_loops=4, seq_len=16384, use_ssm=True,
            ssm_d_state=256, ssm_expand=2,
            ffn_expansion=3.0,
        )
        defaults.update(kwargs)
        return cls(**defaults)

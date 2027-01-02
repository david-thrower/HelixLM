"""CPU tests for ECMSA fixed-stride wiring, init restoration, and write gradients."""
import math

import torch
from safetensors import safe_open

from helix_lm.config import HelixConfig
from helix_lm.hf_model import HelixForCausalLM
from helix_lm.nodes import ErrorCorrectingMultiScaleAttnNode


WRITE_PARAM_NAMES = (
    "pool_query", "pool_kv", "pool_out", "update_q", "update_kv",
    "update_out", "update_gate", "memory_norm",
)


def _tiny_cfg(seq_len, fixed_stride, hot_blocks=2, k=16, local_window=8, views=4):
    return HelixConfig(
        vocab_size=64,
        seq_len=seq_len,
        d_model=32,
        n_heads=2,
        n_columns=1,
        nodes_per_column=(2,),
        n_loops=1,
        attention_mode="multi_scale_windowed",
        local_window=local_window,
        coarse_window=8,
        compressed_windows=k,
        compressed_views=views,
        compressed_dim=16,
        compressed_heads=1,
        corrector_dim=16,
        dropout=0.0,
        attn_dropout=0.0,
        use_titans_memory=False,
        use_ssm=False,
        compressed_qkv_ffn=True,
        compressed_qkv_ffn_residual=True,
        compressed_qkv_ffn_prenorm=True,
        episodic_hot_cache=True,
        episodic_hot_blocks=hot_blocks,
        episodic_rehearsal_history=2,
        episodic_rehearsal_replicas=1,
        episodic_rehearsal_noise_std=0.05,
        ecmsa_fixed_stride=fixed_stride,
        strict_nan_check=True,
        lr_schedule="wsd",
        seed=7,
    )


def _is_write_param(name):
    parts = name.split(".")
    return parts[-1] in WRITE_PARAM_NAMES or (len(parts) >= 2 and parts[-2] in WRITE_PARAM_NAMES)


def _ecmsa_nodes(model):
    return [m for m in model.modules() if isinstance(m, ErrorCorrectingMultiScaleAttnNode)]


def test_memory_block_and_J_follow_flag():
    cases = [
        (96, True, 96 // 16),
        (256, True, 256 // 16),
        (256, False, 8),
        (2048, True, 2048 // 16),
        (2048, False, 8),
    ]
    for seq_len, fixed_stride, expected_w in cases:
        cfg = _tiny_cfg(seq_len, fixed_stride)
        model = HelixForCausalLM(cfg)
        nodes = _ecmsa_nodes(model)
        assert nodes, "expected at least one ECMSA node"
        w = int(nodes[0].memory_block)
        assert w == expected_w, (seq_len, fixed_stride, w, expected_w)
        j = math.ceil(seq_len / w)
        assert j == math.ceil(seq_len / expected_w)
        assert all(node.strict_nan_check is True for node in nodes)


def test_construction_restores_intended_init():
    cfg = _tiny_cfg(96, True)
    model = HelixForCausalLM(cfg)
    nodes = _ecmsa_nodes(model)
    assert nodes
    for node in nodes:
        assert torch.allclose(
            node.update_gate.bias.detach(),
            torch.full_like(node.update_gate.bias, -2.0),
            atol=1e-6,
        )
        for name in ("q_path_ffn", "k_path_ffn", "v_path_ffn"):
            last = getattr(node, name)[-1]
            assert last.weight.detach().abs().max().item() == 0.0
            if last.bias is not None:
                assert last.bias.detach().abs().max().item() == 0.0


def test_write_params_receive_finite_nontrivial_gradients():
    for seq_len, fixed_stride in ((96, True), (256, True), (2048, True), (256, False)):
        torch.manual_seed(0)
        cfg = _tiny_cfg(seq_len, fixed_stride)
        model = HelixForCausalLM(cfg)
        model.train()
        ids = torch.randint(0, cfg.vocab_size, (2, seq_len))
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()

        write_params = [
            (n, p) for n, p in model.named_parameters() if _is_write_param(n)
        ]
        assert write_params
        total_norm = torch.sqrt(sum(
            (p.grad.detach().float().norm() ** 2
             for p in model.parameters() if p.grad is not None),
            torch.zeros((), dtype=torch.float32),
        )).item()
        floor = 1e-9 if seq_len >= 2048 else 1e-8
        for name, p in write_params:
            assert p.grad is not None, (seq_len, fixed_stride, name)
            assert torch.isfinite(p.grad).all(), (seq_len, fixed_stride, name)
            rel = p.grad.detach().float().norm().item() / max(total_norm, 1e-30)
            assert rel > floor, (seq_len, fixed_stride, name, rel)


def test_cosine_consensus_zero_rows_no_gradient_explosion():
    from helix_lm.nodes import RMSNorm, _ECMSAMemoryBase

    torch.manual_seed(0)
    stacked = torch.randn(1, 4, 3, 8, requires_grad=True)
    with torch.no_grad():
        stacked[0, 0] = 0.0
    temp = torch.ones(1)
    norm = RMSNorm(8)
    out = _ECMSAMemoryBase._cosine_consensus(stacked, temp, norm)
    out.sum().backward()
    assert torch.isfinite(stacked.grad).all()
    assert stacked.grad.abs().max().item() < 1e3


def test_defaults_and_dead_config_keys():
    cfg = HelixConfig(vocab_size=64, seq_len=32)
    assert cfg.strict_nan_check is True
    assert cfg.lr_schedule == "wsd"
    # Legacy dead keys are dropped rather than re-serialized.
    cfg_legacy = HelixConfig(
        vocab_size=64, seq_len=32,
        k_proj_dim=16, gate_sinkhorn_iters=3, ecmsa_sliding=True,
    )
    assert "k_proj_dim" not in cfg_legacy.to_dict()
    assert "gate_sinkhorn_iters" not in cfg_legacy.to_dict()
    assert "ecmsa_sliding" not in cfg_legacy.to_dict()


def test_generic_init_restored_for_unmarked_linears():
    """Iteration 2: unmarked Linears get generic normal(0, init_range)+zero bias;
    node-level custom inits survive via per-module _custom_init flags."""
    import torch.nn as nn

    from helix_lm.mamba2 import Mamba2SSD
    from helix_lm.nodes import (
        DenseNode, FullAttnNode, GateNode, LinearAttnNode, SwiGLUNode,
        TitansMemoryNode,
    )
    from helix_lm.recurrent import ACTHalting

    cfg = _tiny_cfg(96, True)
    cfg.n_columns = 2
    cfg.nodes_per_column = (2, 2)
    cfg.initializer_range = 0.5  # distinctive: generic normal std 0.5 vs xavier ~0.1
    model = HelixForCausalLM(cfg)
    core = model.model
    unmarked = [
        m for m in core.modules()
        if isinstance(m, nn.Linear) and not getattr(m, "_custom_init", False)
    ]
    assert unmarked, "expected at least one unmarked Linear (e.g. graph merge)"
    for module in unmarked:
        if module.bias is not None:
            assert module.bias.detach().abs().max().item() == 0.0
        assert module.weight.detach().std().item() > 0.25

    ecmsa = next(m for m in model.modules() if isinstance(m, ErrorCorrectingMultiScaleAttnNode))
    assert torch.allclose(
        ecmsa.update_gate.bias.detach(), torch.full_like(ecmsa.update_gate.bias, -2.0))
    assert getattr(ecmsa.qkv_proj, "_custom_init", False)
    assert ecmsa.qkv_proj.weight.detach().std().item() < 0.25

    for node in (LinearAttnNode(32, n_heads=2), FullAttnNode(32, n_heads=2, use_rope=False)):
        assert node.q_proj.bias.detach().abs().max().item() == 0.0
        assert getattr(node.q_proj, "_custom_init", False)
    la = LinearAttnNode(32, n_heads=2)
    assert not getattr(la.q_feat, "_custom_init", False)

    dense = DenseNode(32)
    assert dense.w1.bias.detach().abs().max().item() == 0.0
    assert getattr(dense.w1, "_custom_init", False)
    swiglu = SwiGLUNode(32)
    assert getattr(swiglu.gate, "_custom_init", False)
    gate = GateNode(32, n_preds=2)
    assert gate.out_proj.bias.detach().abs().max().item() == 0.0
    assert getattr(gate.out_proj, "_custom_init", False)
    titans = TitansMemoryNode(32)
    assert getattr(titans.k_proj, "_custom_init", False)
    act = ACTHalting(32)
    assert act.halt.bias.detach().abs().max().item() == 0.0
    assert getattr(act.halt, "_custom_init", False)
    mamba = Mamba2SSD(32, d_state=8)
    assert getattr(mamba.dt_proj, "_custom_init", False)
    assert not getattr(mamba.in_proj, "_custom_init", False)
    assert torch.allclose(
        mamba.dt_proj.bias.detach(), torch.full_like(mamba.dt_proj.bias, math.log(0.5)))


def test_persistent_ecmsa_buffers_round_trip_without_repair(tmp_path):
    model = HelixForCausalLM(_tiny_cfg(96, True))
    nodes = _ecmsa_nodes(model)
    assert nodes
    with torch.no_grad():
        for index, node in enumerate(nodes):
            node.slot_embed.fill_(0.125 + index)
            node.episodic_rehearsal_noise.fill_(-0.25 - index)

    model.save_pretrained(tmp_path)
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as handle:
        keys = set(handle.keys())
    assert sum(key.endswith("slot_embed") for key in keys) == len(nodes)
    assert sum(
        key.endswith("episodic_rehearsal_noise") for key in keys
    ) == len(nodes)

    loaded, _ = HelixForCausalLM.from_pretrained(
        tmp_path, output_loading_info=True
    )
    for expected, actual in zip(nodes, _ecmsa_nodes(loaded)):
        torch.testing.assert_close(
            actual.slot_embed, expected.slot_embed, rtol=0, atol=0
        )
        torch.testing.assert_close(
            actual.episodic_rehearsal_noise,
            expected.episodic_rehearsal_noise,
            rtol=0,
            atol=0,
        )

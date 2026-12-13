"""CPU regression tests for the opt-in episodic overflow ablation."""
import torch
import pytest

from helix_lm.config import HelixConfig
from helix_lm.nodes import ErrorCorrectingMultiScaleAttnNode


NODE_KWARGS = dict(
    d_model=16,
    n_heads=2,
    local_window=4,
    coarse_window=6,
    compressed_windows=2,
    compressed_views=2,
    compressed_dim=8,
    compressed_heads=2,
    corrector_dim=12,
    dropout=0.0,
    attn_dropout=0.0,
    use_rope=True,
)


def make_node(**overrides):
    kwargs = dict(
        NODE_KWARGS,
        episodic_hot_cache=True,
        episodic_hot_blocks=1,
        episodic_rehearsal_history=2,
        episodic_rehearsal_replicas=3,
        episodic_rehearsal_noise_std=0.1,
    )
    kwargs.update(overrides)
    torch.manual_seed(321)
    return ErrorCorrectingMultiScaleAttnNode(**kwargs).eval()


def test_hot_cache_is_strictly_lagged():
    node = make_node()
    z = torch.randn(1, 12, 8)
    valid = torch.ones(1, 12, dtype=torch.bool)
    with torch.no_grad():
        history, history_valid = node._memory_scan(z, valid)
    assert history.shape == (1, 3, 6, 8)  # two latent + four exact hot slots
    assert not history_valid[:, 0].any()
    assert not history_valid[:, 1, :2].any()
    assert history_valid[:, 1, 2:].all()
    assert history_valid[:, 2, :2].all()

    changed = z.clone()
    changed[:, 4:8] = 1000.0
    with torch.no_grad():
        changed_history, _ = node._memory_scan(changed, valid)
    torch.testing.assert_close(history[:, 1], changed_history[:, 1], rtol=0, atol=0)


def test_prefix_invariance_and_deterministic_noise():
    node = make_node()
    x = torch.randn(1, 12, 16)
    mask = torch.ones(1, 12, dtype=torch.bool)
    with torch.no_grad():
        full, _ = node(x, attention_mask=mask)
        repeated, _ = node(x, attention_mask=mask)
        prefix, _ = node(x[:, :8], attention_mask=mask[:, :8])
    torch.testing.assert_close(full, repeated, rtol=0, atol=0)
    torch.testing.assert_close(full[:, :8], prefix, rtol=2e-5, atol=2e-5)


def test_clean_replicas_match_clean_single():
    single = make_node(
        episodic_rehearsal_replicas=1,
        episodic_rehearsal_noise_std=0.0,
    )
    replicated = make_node(
        episodic_rehearsal_replicas=3,
        episodic_rehearsal_noise_std=0.0,
    )
    replicated.load_state_dict(single.state_dict())
    x = torch.randn(2, 12, 16)
    mask = torch.ones(2, 12, dtype=torch.bool)
    with torch.no_grad():
        expected, _ = single(x, attention_mask=mask)
        actual, _ = replicated(x, attention_mask=mask)
    # Different reduction sizes can change floating-point summation order.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_backward_reaches_latent_writer():
    node = make_node().train()
    x = torch.randn(2, 12, 16)
    out, _ = node(x)
    out.square().mean().backward()
    assert node.read_q[0].weight.grad is not None
    assert node.update_q.weight.grad is not None
    assert torch.isfinite(node.read_q[0].weight.grad).all()
    assert torch.isfinite(node.update_q.weight.grad).all()


def test_right_padding_is_masked():
    node = make_node()
    x = torch.randn(2, 12, 16)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, 7:] = False
    with torch.no_grad():
        out, _ = node(x, attention_mask=mask)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(
        out[1, 7:], torch.zeros_like(out[1, 7:]), rtol=0, atol=0)


def test_config_modes_and_validation():
    base = dict(episodic_hot_cache=True, episodic_hot_blocks=1)
    assert HelixConfig(**base).compressed_episodic_mode == "noisy_replicas"
    assert HelixConfig(
        **base,
        episodic_rehearsal_replicas=1,
        episodic_rehearsal_noise_std=0.0,
    ).compressed_episodic_mode == "clean_rehearsal"
    assert HelixConfig(episodic_hot_cache=False).compressed_episodic_mode == "off"
    with pytest.raises(ValueError):
        HelixConfig(episodic_hot_blocks=0)
    with pytest.raises(ValueError):
        HelixConfig(episodic_rehearsal_history=-1)
    with pytest.raises(ValueError):
        HelixConfig(episodic_rehearsal_replicas=0)
    with pytest.raises(ValueError):
        HelixConfig(episodic_rehearsal_noise_std=-0.1)

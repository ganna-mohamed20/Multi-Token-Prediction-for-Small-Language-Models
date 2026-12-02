"""Tests for more heads, argument checks, parameter counts, causality,
all-padding batches and config loading. Same tiny GPT-2 as test_mtp.py."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (  # noqa: E402
    IGNORE_INDEX,
    BaseLM,
    ExtraHead,
    MTPLM,
    build_model,
    count_parameters,
    head_cross_entropy,
    shift_for_head,
)

V, T, B, D = 50, 10, 3, 32


def tiny_gpt2(seed=0):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=V, n_positions=32, n_embd=D, n_layer=2, n_head=2,
                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    return GPT2LMHeadModel(cfg)


def batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (B, T), generator=g)
    return ids, torch.ones(B, T, dtype=torch.long)


def test_head2_targets_on_small_example():
    ids = torch.tensor([[10, 11, 12, 13, 14]])
    logits = torch.zeros(1, 5, V)
    pred, tgt = shift_for_head(logits, ids, torch.ones_like(ids), k=2)
    assert pred.shape == (1, 3, V)
    assert tgt.tolist() == [[12, 13, 14]]


def test_three_heads_outputs_and_loss():
    model = MTPLM(tiny_gpt2(), num_heads=3, loss_weights=(0.5, 0.3, 0.2))
    ids, mask = batch()
    out = model(input_ids=ids, attention_mask=mask)
    assert out["head3_logits"].shape == (B, T, V)
    expected = 0.5 * out["ce1"] + 0.3 * out["ce2"] + 0.2 * out["ce3"]
    assert torch.allclose(out["loss"], expected, atol=1e-6)
    manual_ce3 = head_cross_entropy(out["head3_logits"], ids, mask, k=3)
    assert torch.allclose(out["ce3"], manual_ce3, atol=1e-6)


def test_mtp_needs_at_least_two_heads():
    with pytest.raises(ValueError):
        MTPLM(tiny_gpt2(), num_heads=1, loss_weights=(1.0,))


def test_mtp_needs_one_weight_per_head():
    with pytest.raises(ValueError):
        MTPLM(tiny_gpt2(), num_heads=2, loss_weights=(1.0,))


def test_extra_head_parameter_count():
    n = sum(p.numel() for p in ExtraHead(D).parameters())
    assert n == 2 * (D * D + D) + 2 * D  # two Linear layers + LayerNorm


def test_mtp_adds_only_the_extra_head_parameters():
    base = count_parameters(BaseLM(tiny_gpt2()))["total"]
    mtp = count_parameters(MTPLM(tiny_gpt2(), 2, (0.5, 0.5)))["total"]
    assert mtp - base == 2 * (D * D + D) + 2 * D


def test_head2_at_t_does_not_see_future_tokens():
    model = MTPLM(tiny_gpt2(), 2, (0.5, 0.5)).eval()
    for p in model.extra_heads.parameters():  # make head 2 different from head 1
        torch.nn.init.normal_(p, std=0.1)
    ids, mask = batch()
    changed = ids.clone()
    t = 4
    changed[:, t + 1:] = (changed[:, t + 1:] + 1) % V
    with torch.no_grad():
        a = model(input_ids=ids, attention_mask=mask)["head2_logits"]
        b = model(input_ids=changed, attention_mask=mask)["head2_logits"]
    assert torch.allclose(a[:, : t + 1], b[:, : t + 1], atol=1e-5)
    assert not torch.allclose(a[:, t + 1:], b[:, t + 1:])


def test_all_padding_batch_gives_zero_loss_and_no_nan():
    model = MTPLM(tiny_gpt2(), 2, (0.5, 0.5))
    ids, _ = batch()
    mask = torch.zeros(B, T, dtype=torch.long)
    out = model(input_ids=ids, attention_mask=mask)
    assert out["loss"].item() == 0.0
    out["loss"].backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_zero_weight_on_head2_gives_no_gradient_to_head2():
    model = MTPLM(tiny_gpt2(), 2, (1.0, 0.0))
    ids, mask = batch()
    out = model(input_ids=ids, attention_mask=mask)
    assert torch.allclose(out["loss"], out["ce1"])
    out["loss"].backward()
    for p in model.extra_heads.parameters():
        assert p.grad is None or p.grad.abs().sum() == 0


def test_build_model_from_config():
    base = build_model({"model_type": "base"}, hf_model=tiny_gpt2())
    mtp = build_model({"model_type": "mtp", "num_heads": 2, "loss_weights": [0.5, 0.5]},
                      hf_model=tiny_gpt2())
    assert type(base) is BaseLM and isinstance(mtp, MTPLM)
    assert mtp.loss_weights == [0.5, 0.5]
    with pytest.raises(ValueError):
        build_model({"model_type": "other"}, hf_model=tiny_gpt2())
    assert IGNORE_INDEX == -100

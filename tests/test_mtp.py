"""Unit tests for shifting, masking, loss, gradient flow and evaluation.

They use a TINY randomly initialised GPT-2 (2 layers, 32-dim, vocab 50) so they
run in seconds on CPU and need no internet.   Run:  pytest -q
"""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import collate, group_texts  # noqa: E402
from evaluate import evaluate  # noqa: E402
from models import (  # noqa: E402
    IGNORE_INDEX,
    BaseLM,
    MTPLM,
    head_cross_entropy,
    shift_for_head,
)

V, T, B = 50, 10, 3


def tiny_gpt2(seed=0):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=V, n_positions=32, n_embd=32, n_layer=2, n_head=2,
                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    return GPT2LMHeadModel(cfg)


def batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (B, T), generator=g)
    return ids, torch.ones(B, T, dtype=torch.long)


# ----------------------------------------------------------------- 1. shifting
@pytest.mark.parametrize("k", [1, 2, 3])
def test_shift_targets_are_k_steps_ahead(k):
    ids = torch.arange(T).unsqueeze(0).repeat(B, 1)          # token at position t is t
    logits = torch.zeros(B, T, V)
    pred, tgt = shift_for_head(logits, ids, torch.ones_like(ids), k)
    assert pred.shape == (B, T - k, V)
    assert tgt.shape == (B, T - k)
    # position t must be paired with token t + k
    assert torch.equal(tgt[0], torch.arange(k, T))


def test_head1_and_head2_lengths():
    ids, mask = batch()
    _, t1 = shift_for_head(torch.zeros(B, T, V), ids, mask, 1)
    _, t2 = shift_for_head(torch.zeros(B, T, V), ids, mask, 2)
    assert t1.shape[1] == T - 1 and t2.shape[1] == T - 2


def test_invalid_k_raises():
    ids, mask = batch()
    with pytest.raises(ValueError):
        shift_for_head(torch.zeros(B, T, V), ids, mask, 0)


# ----------------------------------------------------------------- 2. masking
def test_padding_targets_are_ignored():
    ids, mask = batch()
    mask[0, -3:] = 0                                          # last 3 tokens are padding
    _, tgt1 = shift_for_head(torch.zeros(B, T, V), ids, mask, 1)
    _, tgt2 = shift_for_head(torch.zeros(B, T, V), ids, mask, 2)
    # head 1: targets at positions 7,8,9 are pad -> pairs (6->7),(7->8),(8->9) ignored
    assert (tgt1[0, -3:] == IGNORE_INDEX).all() and (tgt1[0, :-3] != IGNORE_INDEX).all()
    # head 2: pairs (5->7),(6->8),(7->9) ignored
    assert (tgt2[0, -3:] == IGNORE_INDEX).all() and (tgt2[0, :-3] != IGNORE_INDEX).all()
    # other rows untouched
    assert (tgt1[1:] != IGNORE_INDEX).all()


def test_left_padding_input_positions_are_ignored():
    ids, mask = batch()
    mask[0, :2] = 0                                           # left padding
    _, tgt2 = shift_for_head(torch.zeros(B, T, V), ids, mask, 2)
    assert (tgt2[0, :2] == IGNORE_INDEX).all()               # inputs 0,1 are pad


def test_loss_ignores_logits_at_padded_positions():
    ids, mask = batch()
    mask[0, -3:] = 0
    logits = torch.randn(B, T, V)
    l_before = head_cross_entropy(logits, ids, mask, 2)
    logits2 = logits.clone()
    logits2[0, -5:] = 1e3 * torch.randn(5, V)                 # garbage where it must not matter
    # positions 5..9 of row 0: inputs 5,6,7 have targets 7,8,9 (pad); 8,9 have no target
    assert torch.allclose(l_before, head_cross_entropy(logits2, ids, mask, 2))


def test_loss_equals_manual_mean_over_valid_tokens():
    ids, mask = batch()
    mask[1, -4:] = 0
    logits = torch.randn(B, T, V)
    k = 2
    total, n = 0.0, 0
    for b in range(B):
        for t in range(T - k):
            if mask[b, t] and mask[b, t + k]:
                total += -F.log_softmax(logits[b, t], -1)[ids[b, t + k]].item()
                n += 1
    assert math.isclose(head_cross_entropy(logits, ids, mask, k).item(), total / n, rel_tol=1e-5)


# ----------------------------------------------------------------- 3. models / loss
def test_base_ce1_matches_huggingface_loss():
    hf = tiny_gpt2()
    ids, mask = batch()
    ours = BaseLM(hf)(input_ids=ids, attention_mask=mask)
    ref = hf(input_ids=ids, attention_mask=mask, labels=ids).loss
    assert torch.allclose(ours["ce1"], ref, atol=1e-5)
    assert ours["logits"].shape == (B, T, V)


def test_mtp_outputs_and_weighted_loss():
    model = MTPLM(tiny_gpt2(), num_heads=2, loss_weights=[0.5, 0.5])
    ids, mask = batch()
    out = model(input_ids=ids, attention_mask=mask)
    assert set(out) >= {"loss", "logits", "head2_logits", "ce1", "ce2"}
    assert out["logits"].shape == out["head2_logits"].shape == (B, T, V)
    assert torch.allclose(out["loss"], 0.5 * out["ce1"] + 0.5 * out["ce2"])
    assert torch.allclose(out["ce2"], head_cross_entropy(out["head2_logits"], ids, mask, 2))


def test_head2_starts_as_copy_of_head1():
    model = MTPLM(tiny_gpt2())
    ids, mask = batch()
    out = model(input_ids=ids, attention_mask=mask)
    assert torch.allclose(out["logits"], out["head2_logits"])


def test_mtp_head1_identical_to_base_with_same_weights():
    base, mtp = BaseLM(tiny_gpt2(seed=3)), MTPLM(tiny_gpt2(seed=3))
    ids, mask = batch()
    assert torch.allclose(base(input_ids=ids, attention_mask=mask)["logits"],
                          mtp(input_ids=ids, attention_mask=mask)["logits"], atol=1e-6)


# ----------------------------------------------------------------- 4. gradient flow
def _grads(model):
    return {n: (p.grad is not None and p.grad.abs().sum().item() > 0)
            for n, p in model.named_parameters()}


def test_gradient_flow_total_loss_reaches_everything():
    model = MTPLM(tiny_gpt2())
    ids, mask = batch()
    model(input_ids=ids, attention_mask=mask)["loss"].backward()
    g = _grads(model)
    assert g["lm.transformer.wte.weight"]                     # shared embedding / lm_head
    assert g["lm.transformer.h.0.attn.c_attn.weight"]         # first trunk layer
    assert g["extra_heads.0.fc_out.weight"]                   # head 2 block
    for n, p in model.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), n


def test_ce1_does_not_touch_head2_but_ce2_does():
    model = MTPLM(tiny_gpt2())
    ids, mask = batch()
    model(input_ids=ids, attention_mask=mask)["ce1"].backward()
    assert all(p.grad is None for p in model.extra_heads.parameters())

    model.zero_grad(set_to_none=True)
    model(input_ids=ids, attention_mask=mask)["ce2"].backward()
    assert _grads(model)["extra_heads.0.fc_out.weight"]
    assert _grads(model)["lm.transformer.h.0.attn.c_attn.weight"]   # CE2 trains the trunk too


def test_one_training_step_reduces_loss():
    torch.manual_seed(0)
    model = MTPLM(tiny_gpt2())
    ids, mask = batch()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    l0 = model(input_ids=ids, attention_mask=mask)["loss"]
    l0.backward()
    opt.step()
    l1 = model(input_ids=ids, attention_mask=mask)["loss"]
    assert l1.item() < l0.item()


# ----------------------------------------------------------------- 5. evaluation
def test_evaluate_uses_head1_only_and_counts_valid_tokens():
    base, mtp = BaseLM(tiny_gpt2(seed=5)), MTPLM(tiny_gpt2(seed=5))
    ids, mask = batch()
    mask[0, -2:] = 0
    loader = [{"input_ids": ids, "attention_mask": mask}]
    rb = evaluate(base, loader, torch.device("cpu"))
    rm = evaluate(mtp, loader, torch.device("cpu"))
    assert rb["num_tokens"] == B * (T - 1) - 2
    assert math.isclose(rb["loss"], rm["loss"], rel_tol=1e-6)    # same trunk + head 1
    assert math.isclose(rb["perplexity"], math.exp(rb["loss"]), rel_tol=1e-9)
    assert 0.0 <= rb["top1_acc"] <= 1.0 and "head2_top1_acc" in rm


def test_evaluate_is_token_weighted_not_batch_weighted():
    model = BaseLM(tiny_gpt2())
    ids, mask = batch()
    full = evaluate(model, [{"input_ids": ids, "attention_mask": mask}], torch.device("cpu"))
    split = evaluate(model, [{"input_ids": ids[:1], "attention_mask": mask[:1]},
                             {"input_ids": ids[1:], "attention_mask": mask[1:]}],
                     torch.device("cpu"))
    assert math.isclose(full["loss"], split["loss"], rel_tol=1e-6)


# ----------------------------------------------------------------- 6. data pipeline
def test_group_texts_makes_fixed_blocks_and_drops_remainder():
    ex = {"input_ids": [[1, 2, 3], [], [4, 5, 6, 7, 8], [9, 10]]}   # 10 tokens
    out = group_texts(ex, block_size=4)
    assert out["input_ids"] == [[1, 2, 3, 4], [5, 6, 7, 8]]       # 9,10 dropped
    assert out["attention_mask"] == [[1] * 4, [1] * 4]


def test_collate_shapes():
    ex = [{"input_ids": torch.arange(T), "attention_mask": torch.ones(T, dtype=torch.long)}
          for _ in range(B)]
    b = collate(ex)
    assert b["input_ids"].shape == b["attention_mask"].shape == (B, T)


def test_seeded_shuffle_is_reproducible():
    from torch.utils.data import DataLoader

    data = list(range(100))

    def order():
        g = torch.Generator().manual_seed(42)
        return [x.item() for b in DataLoader(data, batch_size=10, shuffle=True, generator=g) for x in b]

    assert order() == order()

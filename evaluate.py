"""Evaluation (Phase 1, part D).

Evaluation uses only head 1 (the next-token head) for both models, so the base
model and the MTP model are judged on exactly the same task.

Metrics (all token-level, over valid positions only):
    val_loss   = sum of per-token NLL / number of valid tokens
    perplexity = exp(val_loss)          (= exp(total NLL / total tokens))
    top1_acc   = #(argmax(logits_t) == token_{t+1}) / number of valid tokens

We accumulate SUMS over the whole split and divide once at the end. Averaging
per-batch means instead would be wrong whenever batches have different numbers
of valid tokens (e.g. the last smaller batch, or padded batches).
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn.functional as F

from models import IGNORE_INDEX, shift_for_head


@torch.no_grad()
def evaluate(model, loader, device, fp16: bool = True, max_batches: int | None = None):
    model.eval()
    use_amp = fp16 and device.type == "cuda"
    nll_sum, correct, n_tokens = 0.0, 0, 0
    head2_correct, head2_tokens = 0, 0
    t0 = time.time()
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask)

        # ---- head 1 (the one we report) ----
        pred, tgt = shift_for_head(out["logits"], input_ids, attention_mask, k=1)
        valid = tgt != IGNORE_INDEX
        nll_sum += F.cross_entropy(
            pred.float().reshape(-1, pred.size(-1)),
            tgt.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        ).item()
        correct += ((pred.argmax(-1) == tgt) & valid).sum().item()
        n_tokens += valid.sum().item()

        # ---- head 2 accuracy (extra info only, MTP model) ----
        if "head2_logits" in out:
            p2, t2 = shift_for_head(out["head2_logits"], input_ids, attention_mask, k=2)
            v2 = t2 != IGNORE_INDEX
            head2_correct += ((p2.argmax(-1) == t2) & v2).sum().item()
            head2_tokens += v2.sum().item()

    loss = nll_sum / max(n_tokens, 1)
    res = {
        "loss": loss,
        "perplexity": math.exp(loss),
        "top1_acc": correct / max(n_tokens, 1),
        "num_tokens": n_tokens,
        "eval_time_s": time.time() - t0,
    }
    if head2_tokens:
        res["head2_top1_acc"] = head2_correct / head2_tokens
    model.train()
    return res


if __name__ == "__main__":
    # Zero-shot evaluation of the pretrained model, e.g.
    #   python evaluate.py --config configs/base.yaml --split validation
    from data import build_dataloaders, build_datasets
    from models import build_model
    from utils import get_device, load_config, set_seed

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--max_batches", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    lm, _ = build_datasets(cfg)
    loaders = build_dataloaders(cfg, lm)
    model = build_model(cfg).to(device)
    print(evaluate(model, loaders[args.split], device, cfg["fp16"], args.max_batches))

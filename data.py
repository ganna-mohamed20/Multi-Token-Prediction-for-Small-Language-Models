"""Data + tokenization pipeline (Phase 1, part A).

Pipeline
--------
1. Load WikiText-2 raw v1 from the Hugging Face Hub. It ships with FIXED
   official splits (train / validation / test), so we never re-split and the
   splits are identical on every machine.
2. Tokenize every line with the GPT-2 BPE tokenizer (vocab = 50257).
3. Concatenate all token ids of a split into one long stream and cut it into
   non-overlapping blocks of `block_size` (=128) tokens. The last incomplete
   block is dropped, so no padding is needed, every token in a block is real.
4. Each example is {"input_ids": [T], "attention_mask": [T]}; the DataLoader
   stacks them into [B, T] tensors.

Why concatenate + chunk instead of padding?
  * WikiText lines are very uneven (many are empty or headings). Padding each
    line to 128 would waste most of the compute on pad tokens.
  * Every position is a real token, so every position gives a training signal.
  * GPT-2 has no pad token, so we set pad_token = eos_token. With chunking it is
    never actually used, but the masking code still supports padded batches
    (tested in tests/test_mtp.py).
"""
from __future__ import annotations

import hashlib
from itertools import chain

import numpy as np
import torch
from torch.utils.data import DataLoader

SPLITS = ("train", "validation", "test")


def get_tokenizer(name: str = "gpt2"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token  # GPT-2 has no pad token
    return tok


def group_texts(examples: dict, block_size: int) -> dict:
    """Concatenate a batch of tokenized lines and cut into fixed-size blocks.

    examples["input_ids"] is a list of lists (one list per text line).
    Returns blocks of exactly `block_size` tokens; the remainder is dropped.
    """
    concatenated = list(chain.from_iterable(examples["input_ids"]))
    total = (len(concatenated) // block_size) * block_size
    blocks = [concatenated[i : i + block_size] for i in range(0, total, block_size)]
    return {
        "input_ids": blocks,
        "attention_mask": [[1] * block_size for _ in blocks],
    }


def build_datasets(cfg: dict, tokenizer=None):
    """Return (dataset_dict, tokenizer). dataset_dict has train/validation/test."""
    from datasets import load_dataset

    tokenizer = tokenizer or get_tokenizer(cfg["tokenizer_name"])
    raw = load_dataset(cfg["dataset_name"], cfg["dataset_config"])

    def tokenize(batch):
        return tokenizer(batch["text"])

    tokenized = raw.map(
        tokenize, batched=True, remove_columns=["text"], desc="Tokenizing"
    )
    # batch_size=None -> group the WHOLE split at once, so blocks are a pure
    # function of the split (not of an arbitrary map batch size).
    lm = tokenized.map(
        lambda ex: group_texts(ex, cfg["block_size"]),
        batched=True,
        batch_size=None,
        remove_columns=tokenized["train"].column_names,
        desc=f"Grouping into blocks of {cfg['block_size']}",
    )
    lm.set_format(type="torch", columns=["input_ids", "attention_mask"])
    return lm, tokenizer


def collate(examples):
    """Stack a list of examples into a batch dict of [B, T] tensors."""
    return {
        "input_ids": torch.stack([e["input_ids"] for e in examples]).long(),
        "attention_mask": torch.stack([e["attention_mask"] for e in examples]).long(),
    }


def build_dataloaders(cfg: dict, lm_datasets) -> dict:
    """Train loader is shuffled with a SEEDED generator -> same order every run."""
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    return {
        "train": DataLoader(
            lm_datasets["train"],
            batch_size=cfg["batch_size"],
            shuffle=True,
            generator=g,
            collate_fn=collate,
            drop_last=False,
        ),
        "validation": DataLoader(
            lm_datasets["validation"],
            batch_size=cfg["eval_batch_size"],
            shuffle=False,
            collate_fn=collate,
        ),
        "test": DataLoader(
            lm_datasets["test"],
            batch_size=cfg["eval_batch_size"],
            shuffle=False,
            collate_fn=collate,
        ),
    }


def dataset_stats(lm_datasets) -> dict:
    """Numbers to log + a fingerprint so anyone can check they got the same data."""
    stats = {}
    for split in SPLITS:
        # [:] slicing returns a plain dict of arrays in every `datasets` version
        ids = np.asarray(lm_datasets[split].with_format("numpy")[:]["input_ids"], dtype=np.int64)
        h = hashlib.sha256(ids.tobytes()).hexdigest()[:16]
        stats[split] = {
            "num_blocks": int(ids.shape[0]),
            "block_size": int(ids.shape[1]),
            "num_tokens": int(ids.size),
            "sha256_16": h,
        }
    return stats


if __name__ == "__main__":
    # Quick look at the pipeline:  python data.py
    from utils import load_config

    cfg = load_config("configs/base.yaml")
    lm, tok = build_datasets(cfg)
    for k, v in dataset_stats(lm).items():
        print(k, v)
    batch = next(iter(build_dataloaders(cfg, lm)["train"]))
    print({k: tuple(v.shape) for k, v in batch.items()})
    print(repr(tok.decode(batch["input_ids"][0][:40])))

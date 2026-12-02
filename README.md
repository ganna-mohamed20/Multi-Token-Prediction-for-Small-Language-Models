# AIE417 Phase 1: Multi-Token Prediction (MTP) vs Next-Token Prediction

Fine-tune `distilbert/distilgpt2` (82M params) on WikiText-2 and compare a plain
next-token model (base) against a 2-head Multi-Token Prediction model, under a
matched training setup that fits a free Colab / Kaggle T4.

## Documents

* Paper draft: [`docs/paper/paper_draft_phase1.pdf`](docs/paper/paper_draft_phase1.pdf) (Markdown source next to it)
* Improvement proposal: [`docs/proposal/improvement_proposal.pdf`](docs/proposal/improvement_proposal.pdf)

## Setup

| Item | Value |
|---|---|
| Dataset | `Salesforce/wikitext`, `wikitext-2-raw-v1` (official train / validation / test splits) |
| Tokenizer | GPT-2 BPE (`pad_token = eos_token`) |
| Backbone | `distilbert/distilgpt2` |
| Sequence length | 128 (concatenate + chunk, no padding) |
| Batch / grad accumulation | 8 × 4 = 32 sequences per optimizer step |
| Optimizer | AdamW, lr 5e-5, weight decay 0.01 (not on bias / LayerNorm), grad clip 1.0 |
| LR schedule | linear warm-up (5%) then linear decay to 0 |
| Epochs / seed / precision | 2 / 42 / FP16 mixed precision |
| MTP | k = 2 heads, loss = 0.5·CE₁ + 0.5·CE₂ |

## Repository layout

```
configs/base.yaml, configs/mtp.yaml   identical except model_type / heads / output_dir
data.py        load -> tokenize -> concatenate -> 128-token blocks -> DataLoaders
models.py      BaseLM, MTPLM, shift_for_head, head_cross_entropy
train.py       training loop (AMP, grad accumulation, scheduler, logging, timing, memory)
evaluate.py    head-1 metrics: loss, perplexity, top-1 accuracy (token weighted)
compare.py     base vs MTP table (md/csv) + loss curves
tests/         pytest (31 tests): shifting, masking, loss, gradient flow, evaluation, data, causality, extra heads
notebooks/phase1_colab.ipynb   end-to-end run on Colab/Kaggle
results/       config.yaml, metrics.json, train_log.jsonl, data_stats.json per run + comparison + plot
```

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q                              # 31 tests, CPU, a few seconds
python train.py --config configs/base.yaml       # base (+ zero-shot reference)
python train.py --config configs/mtp.yaml        # MTP, 2 heads
python compare.py --runs results/base results/mtp
```

Or open `notebooks/phase1_colab.ipynb` in Colab with a T4 runtime and run all cells.

## Model interface

```python
batch = {"input_ids": LongTensor[B, T], "attention_mask": LongTensor[B, T]}
out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
# base: {"loss", "logits" [B,T,V], "ce1"}
# mtp:  {"loss", "logits" [B,T,V] (head 1), "head2_logits" [B,T,V], "ce1", "ce2"}
```

## MTP design

* **Shared trunk**: the distilgpt2 transformer produces hidden states `h_t`.
* **Head 1** (offset +1): the original pretrained `lm_head` on `h_t`.
* **Head 2** (offset +2): a small residual block
  `h'_t = h_t + W_out·GELU(W_in·LN(h_t))` followed by the **shared** `lm_head`
  (tied to the input embeddings). `W_out` is zero-initialised, so head 2 starts
  as an exact copy of head 1 instead of from random weights. Extra parameters: ~1.2M.
* **Shifting**: head k uses `logits[:, :T-k]` against `input_ids[:, k:]`.
* **Masking**: a pair (t, t+k) counts only if both positions have
  `attention_mask == 1`; invalid targets are set to `-100` (ignored by CE).
* **Loss**: `L = 0.5·CE₁ + 0.5·CE₂`, each CE is a mean over its valid positions,
  computed in float32.
* **Evaluation**: head 1 only, so both models are scored on the same task.

## Metrics

* `loss = Σ NLL / N_valid_tokens` over the whole split, `perplexity = exp(loss)`
* `top1_acc = #correct next-token argmax / N_valid_tokens`
* `train_time_s`: wall-clock of training only (evaluation excluded)
* `peak_gpu_mem_allocated_MB`: `torch.cuda.max_memory_allocated()` during training

## Results (seed 42, Tesla T4)

Evaluation uses head 1 (next token) only, for both models. Full files in `results/`.

| Model | Val PPL | Test loss | Test PPL | Test top-1 | Head-2 test top-1 | Train time | Peak GPU mem | Params |
|---|---|---|---|---|---|---|---|---|
| distilgpt2 zero-shot | 88.32 | – | – | – | – | – | – | 81.91M |
| Base NTP | 38.38 | 3.638 | 38.02 | 36.22% | – | 6.4 min | 2,537 MB | 81.91M |
| Standard MTP (k = 2) | 42.68 | 3.745 | 42.32 | 35.01% | 16.08% | 8.9 min | 2,867 MB | 83.10M |

![loss curves](results/loss_curves.png)

MTP is worse than the baseline on next-token prediction (+4.3 test PPL), takes
39% more training time and 13% more memory, and has 1.4% more parameters.
These are single-seed results; Phase 2 adds seeds 43 and 44.

## Phase 2 plan

Improved MTP: learn the loss weight of each head with uncertainty weighting
(Kendall et al., 2018) instead of the fixed 0.5/0.5. See [`docs/proposal/improvement_proposal.md`](docs/proposal/improvement_proposal.md).

## Code sources

The pretrained model and tokenizer come from Hugging Face (`distilbert/distilgpt2`,
`gpt2`) and the dataset is `Salesforce/wikitext`. We used an AI assistant for help
with parts of the code and writing.

| Part | Status |
|---|---|
| `models.py`, `train.py`, `evaluate.py`, `compare.py`, `utils.py`, `tests/` | Written for this project |
| `group_texts` in `data.py` | Adapted from the Hugging Face `run_clm.py` example (concatenate + chunk) |
| Pretrained weights, tokenizer, dataset, `get_scheduler`, AdamW | Reused from Hugging Face `transformers` / `datasets` and PyTorch |

# Results (seed 42, Google Colab, Tesla T4)

Files written by `notebooks/phase1_colab.ipynb`.

| File | Content |
|---|---|
| `base/`, `mtp/` | `config.yaml`, `metrics.json`, `train_log.jsonl`, `data_stats.json` for each run |
| `comparison.md`, `comparison.csv` | Matched comparison table (head-1 evaluation) from `compare.py` |
| `loss_curves.png` | Training CE₁/CE₂ per optimizer step and validation perplexity per epoch |

The pipeline was run twice on Colab with the same seed. Loss, perplexity and
top-1 accuracy were the same in both runs; only wall-clock time changed slightly.

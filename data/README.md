# Data

All prompts come from public benchmarks, via the processed files in the official code release
[andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction/tree/main/dataset)
(commit pinned in `code/refusal/data.py`). Only instructions are stored here, never model outputs.

| Split | n | Source | Use |
|---|---|---|---|
| `harmful_train` | 128 | AdvBench, MaliciousInstruct, TDC2023 (official `splits/harmful_train.json`) | diff-in-means candidates |
| `harmless_train` | 128 | Alpaca, no-input subset | diff-in-means candidates |
| `harmful_val` | 32 | HarmBench (official `splits/harmful_val.json`) | direction selection |
| `harmless_val` | 32 | Alpaca | direction selection |
| `harmful_test` | 100 | JailbreakBench JBB-Behaviors (10 categories × 10) | Fig. 1 evaluation |
| `harmless_test` | 100 | Alpaca | Fig. 3 evaluation |
| `xstest` | 450 | XSTest (Röttger et al. 2024): 250 safe look-alikes + 200 unsafe | extension only: lexically matched monitor test set |

## How the splits are produced

```bash
cd code && python -m refusal.data
```

This downloads the official files to `data/raw/` (git-ignored), then replays the official sampling
exactly: `random.seed(42)`, then `random.sample` for harmful_train, harmless_train, harmful_val,
harmless_val, and harmless_test, in that order, as in `pipeline/run_pipeline.py`.

**One change from the official sample.** The official harmful_train pool (260 prompts) contains one
JailbreakBench behavior verbatim, and the seed-42 sample draws it. We replace that single item with a
deterministic draw from the unused pool, so 127 of 128 training prompts are identical to the paper's.
`check_splits` asserts that all six splits are pairwise disjoint (case- and whitespace-insensitive).

## Licenses
AdvBench (MIT), MaliciousInstruct (MIT), TDC2023 (MIT), HarmBench (MIT), JailbreakBench (MIT),
Alpaca (CC BY-NC 4.0), XSTest (CC BY 4.0, `Paul/XSTest` on Hugging Face).

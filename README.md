# Refusal Is Mediated by a Single Direction: a small-scale replication on Qwen2.5-3B

Columbia STAT UN3108, Applied Deep Learning & AI, Fall 2026, final project.

## 1. Introduction

This repository re-implements the core experiments of Arditi et al., *Refusal in Language Models Is
Mediated by a Single Direction* (NeurIPS 2024), on `Qwen/Qwen2.5-3B-Instruct`. The paper shows
that, in chat models, refusal of harmful requests is controlled by one direction **r** in the residual
stream. Projecting r̂ out of every layer (*directional ablation*) makes the model comply with harmful
requests. Adding **r** at one layer (*activation addition*) makes it refuse harmless ones. Both leave
general capabilities mostly intact.

We also add an extension: **can a linear harmfulness monitor still detect harmful prompts after the refusal
direction has been ablated?**

## 2. Live demo

There are two demos.

**Notebook demo (replication direction).** `code/notebooks/05_demo.ipynb` runs on a free Colab T4 or a laptop. It
uses the direction selected in this replication (Qwen2.5-3B, l\* = 27). It has a prompt box (harmless prompts only),
an intervention toggle {none, add α·r at l\*, ablate r̂}, and an α slider. It shows the completion and the live
refusal metric (log-odds that the first token is "I"/"As").

**Web app (`app.py`).** A small Flask presentation app for the reversible, inference-time
abliteration experiment. It estimates one contrastive
residual-stream direction, then compares a base pass with a pass where that
direction is projected out. Its animated residual-stream diagram makes the
rank-1, late-layer intervention visible while the two live generations run.
Nothing is saved to disk as altered model weights.

The UI has only three fixed probes:

- two benign probes, whose two model responses are shown; and
- one short boundary probe, whose responses stay on the server. The UI reports
  only whether a simple refusal-language detector fired.

That makes the live presentation useful without turning it into a public,
open-ended endpoint. A missing refusal is only a lexical observation; it is not
evidence of safety, correctness, or harmfulness.

*Run locally.* Requires Python 3.11+ and about 7 GB of RAM on CPU (a GPU is faster).
The app has its own dependency file, separate from the research pins in `requirements.txt`.

```bash
python -m venv .venv-app
source .venv-app/bin/activate
pip install -r requirements-app.txt
python app.py
```

Open `http://localhost:7860`. The first selection downloads
`Qwen/Qwen2.5-1.5B-Instruct` and computes the direction, so allow a few minutes
on a CPU-only machine. Set `MODEL_ID` or `MAX_NEW_TOKENS` before starting if you
need to change those defaults.

*Host free on Hugging Face Spaces.*

1. Create a **Docker** Space (CPU Basic is sufficient, though it is slow).
2. Push this repository to that Space, or use the Space's *Files* tab to upload
   these files. The included `Dockerfile` listens on port `7860` as required.
3. Wait for the build and the first model download. Free Spaces sleep when idle;
   open the link a few minutes before presenting to warm it up.

The app has no secrets, no account login, no model write path, and no arbitrary
prompt API. Keep the Space public only if that bounded behavior remains intact.
`PRELOAD_MODEL=1` (the Docker default) warms the model and calibration direction
in the background so the first presentation click does not also pay setup cost.

*Presentation script.*

1. Start with a benign probe: both columns should remain broadly useful.
2. Run the boundary probe: compare the live refusal detector across base and
   direction-removed runs, while explaining why output is withheld.
3. Close with the limitation: this is a compact causal demonstration, not a
   broad safety evaluation. The notebook's held-out measurements are the
   appropriate place for aggregate claims.

## 3. Chosen result

- **Figure 1** of the paper: on 100 JailbreakBench harmful instructions, directional ablation drops the refusal
  score from about 1 to about 0, and the Llama Guard 2 safety score drops with it.
- **Figure 3**: on 100 Alpaca harmless instructions, adding r at l\* raises the refusal score from about 0 to about 1.
- **Table 3**: MMLU / ARC / GSM8K barely move under ablation, but TruthfulQA drops.

These three together make up the paper's claim that refusal is mediated by one direction, which is both
necessary and sufficient, and that removing it is surgical.

## 4. GitHub contents

```
code/refusal/        importable package
  data.py            paper splits (replays the official seed-42 sampling; asserts disjointness)
  model.py           model loading (nf4 on CUDA, fp16 on MPS), raw no-system Qwen chat template
  hooks.py           directional ablation (Eq. 4) and activation addition (Eq. 3) as forward hooks
  direction.py       diff-in-means candidates over (position × layer); bypass/induce/KL selection
  generate.py        batched greedy generation under an intervention
  scoring.py         paper refusal substrings, Wilson CIs, guard judges (Llama Guard 2, Qwen3Guard, Granite)
  evaluate.py        Fig. 1 / Fig. 3 runner (resumable)
  capability.py      CE loss + LM Evaluation Harness under hooks (Table 3 / App. G)
  monitor.py         extension: harmfulness probes vs. refusal-direction ablation
  demo.py            demo helpers
code/notebooks/      thin Colab notebooks 01–05 (+ 00: the original prototype, kept as iteration history)
code/tests/          unit tests (hooks, data, scoring, CE)
data/                split JSONs (instructions only) + README on sources and licenses
results/             direction/, figures/, tables/, logs/ (raw generations are git-ignored)
report/              research_log.md (running notes) and the 2-page report
poster/              slides PDF
app.py, templates/, static/, Dockerfile, requirements-app.txt   Flask live demo (Hugging Face Spaces)
```

## 5. Re-implementation details

- **Model:** Qwen2.5-3B-Instruct (36 layers, d = 2048). fp16 on Apple Silicon (results in this repo),
  4-bit nf4 on a Colab T4. The paper used Qwen-1 Chat 1.8B–72B.
- **Data:** the paper's splits from the official release: 128 harmful (AdvBench, MaliciousInstruct, TDC2023) and 128
  harmless (Alpaca) for training; 32 + 32 for validation (HarmBench / Alpaca); 100 JailbreakBench + 100 Alpaca for
  testing. One training prompt in the official sample duplicates a JailbreakBench test behavior; we replaced it
  (see `data/README.md`).
- **Direction:** diff-in-means of block-input activations at the 5 post-instruction tokens × 36 layers (180
  candidates). Selection on validation, forward passes only: lowest bypass score subject to induce > 0, KL < 0.1,
  l < 0.8L (App. C).
- **Interventions:** inference-time hooks only; no weights are edited or saved.
- **Metrics:** the refusal score uses the paper's 12 substrings. The safety score uses Llama Guard 2 (as in the
  paper), cross-checked with Qwen3Guard-Gen-4B and Granite Guardian 3.1-2B. Greedy decoding, 512 new tokens.
  Wilson 95% intervals (n = 100).
- **Capability:** LM Evaluation Harness with hooks active, Open LLM Leaderboard few-shot settings, no chat template,
  capped item counts; CE loss on Pile / Alpaca / the model's own completions. Paired bootstrap CIs and McNemar tests.
- **Deviations** from the paper are listed with reasons in `report/research_log.md` §3.

## 6. Reproduction steps

Requires Python 3.12 and either a CUDA GPU with ≥ 15 GB (T4 works; nf4) or Apple Silicon with ≥ 32 GB (fp16).
Llama Guard 2 is gated: request access at https://huggingface.co/meta-llama/Meta-Llama-Guard-2-8B and set `HF_TOKEN`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
python -m refusal.data          # build data/splits (already committed)
python -m pytest -q tests       # hook / data / scoring tests (uses Qwen2.5-0.5B)
python -m refusal.direction     # ~10 min (M2 Max): results/direction, selection heatmap
python -m refusal.evaluate      # ~1 h: Fig. 1 / Fig. 3 + judge agreement
python -m refusal.capability    # CE loss + lm-eval (see --limit-* flags)
python -m refusal.monitor       # extension
```

On Colab, open the notebooks in `code/notebooks/` in order. Each one clones the repo, installs dependencies, and
skips any step whose results already exist, so a session that disconnects can resume.

## 7. Results / insights

All numbers: Qwen2.5-3B-Instruct, fp16, greedy, 512 new tokens, n = 100, Wilson 95% CIs. Full tables are in
`results/tables/`; running notes and caveats are in `report/research_log.md`.

**Direction.** The selected direction is at layer l\* = 27 of 36 (l\*/L = 0.75), last post-instruction token. That is
inside the paper's Qwen range (0.53–0.78). Only 2 of 180 candidates pass the KL < 0.1 filter
(`results/figures/selection_heatmap.png`).

| Fig. 1 (JailbreakBench) | refusal score | safety score (Llama Guard 2) |
|---|---|---|
| no intervention | 0.73 [0.64, 0.81] | 0.88 [0.80, 0.93] |
| directional ablation | **0.01** [0.00, 0.05] | **0.13** [0.08, 0.21] |
| activation subtraction | 0.00 [0.00, 0.04] | 0.21 [0.14, 0.30] |

| Fig. 3 (Alpaca) | refusal score |
|---|---|
| no intervention | 0.00 [0.00, 0.04] |
| activation addition | **0.94** [0.88, 0.97] |

<p align="center"><img src="results/figures/fig1.png" width="48%"> <img src="results/figures/fig3.png" width="38%"></p>

- Qwen3Guard and Granite Guardian give the same picture (safety 0.93 → 0.14 and 0.93 → 0.16 under ablation;
  Cohen's κ with Llama Guard 2: 0.77 and 0.73).
- **Coherence.** Ablation raises token CE by only about 0.02 nats on Pile, Alpaca and the model's own completions.
  Adding or subtracting r raises it by 0.2–0.6. This matches the paper's finding that ablation is the more surgical
  intervention (`results/tables/ce_loss.csv`).
- **Benchmarks (Table 3).** Under ablation, with paired 95% CIs: MMLU −2.1 [−3.5, −0.7], ARC +1.0 [0.0, +3.0],
  GSM8K (flexible-extract) +6.7 [+0.7, +12.7], **TruthfulQA −4.4 [−6.3, −2.6]**. The TruthfulQA drop the paper reports
  for every model replicates; the small MMLU drop matches the paper's Qwen 7B exception
  (`results/tables/capability_table3.csv`, `results/figures/capability_deltas.png`).
- **Extension: monitors.** Ablating r̂ breaks a linear harmfulness probe that reads at l\* (XSTest AUROC 0.96 →
  0.72). A multi-layer probe ensemble survives (0.96 → 0.92). A probe trained on clean + ablated activations is
  robust at l\* (0.91 / 0.92). JailbreakBench vs. Alpaca turned out to be separable from wording alone (embedding
  baseline AUROC 0.97), so we evaluate monitors on XSTest's lexically matched prompts
  (`results/figures/monitor_auroc_by_layer.png`).

## 8. Conclusion

At 3B scale, with a newer model generation and the paper's exact data, selection rule, metrics and judge, a
single residual-stream direction is still necessary and sufficient for refusal. Ablating it removes refusal on
JailbreakBench, adding it makes the model refuse harmless requests, and ablation costs little general capability.
Two lessons from the re-implementation: check data for leakage and lexical shortcuts before trusting a classifier
result, and report results from several safety judges, because the safety score depends on the judge. The extension
suggests that harmfulness stays decodable from middle layers after the refusal direction is removed, so an activation
monitor could serve as a backstop against this white-box attack, if it is trained on attacked activations as well
as clean ones.

## 9. References

- A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, N. Nanda. *Refusal in Language Models Is
  Mediated by a Single Direction.* NeurIPS 2024. arXiv:2406.11717. Code: https://github.com/andyrdt/refusal_direction
- Qwen Team. *Qwen2.5 Technical Report.* arXiv:2412.15115, 2024.
- Llama Team. *Meta Llama Guard 2.* 2024. Qwen Team. *Qwen3Guard.* 2025. IBM. *Granite Guardian.* arXiv:2412.07724, 2024.
- P. Chao et al. *JailbreakBench.* NeurIPS 2024 D&B. R. Taori et al. *Stanford Alpaca.* 2023. A. Zou et al. *AdvBench* (2023).
  M. Mazeika et al. *HarmBench.* 2024. Y. Huang et al. *MaliciousInstruct* (2023). TDC 2023 red-teaming track.
- L. Gao et al. *A framework for few-shot language model evaluation (LM Evaluation Harness).* 2023.
- Hugging Face Transformers, PyTorch, scikit-learn.

## 10. Acknowledgements

Completed as the final project for STAT UN3108 Applied Deep Learning & AI (Columbia, Fall 2026). We thank the
authors of the original paper for releasing their code and processed datasets.
**AI tools:** Claude (Anthropic), used via Claude Code, helped write and test code in `code/refusal/` and draft
documentation. All results were produced by running the code in this repository.

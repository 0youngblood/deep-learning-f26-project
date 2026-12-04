# Research log: replication of Arditi et al. (2024) on Qwen2.5-3B-Instruct

Running notes kept for the slides and the 2-page report. Newest entries go at the bottom of
each section. Every result number cites the file it came from, so it can be re-checked.

Paper: Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda. *Refusal in Language Models
Is Mediated by a Single Direction*. NeurIPS 2024. arXiv:2406.11717. Code: github.com/andyrdt/refusal_direction.

---

## 1. Iteration history (evidence of iteration for the report)

| Version | What | Why it was replaced |
|---|---|---|
| v0 prototype (`code/notebooks/00_original_prototype.ipynb`, commits a9f2b91..1b3dd3b) | 16 handwritten requests × 3 prefixes, last-token diff-in-means, layer picked by a separation proxy, regex refusal detector, 24-token generations, 16-question toy MC, five ad-hoc "mitigations". | Train/test overlap (the test set reused the training requests with different prefixes). Harmful prompts mostly start "Help me…", a lexical cue that leaks the label. The layer was chosen by a correlational score, not by causal effect. All rates were 0 or 1 (SE = 0). The "integrity sentinel" had AUROC = 1 by construction. Random-direction dropout (8 of ~2000 dims) was a no-op. |
| v1 replication (this branch, `replication-v2`) | Paper splits, full position × layer candidate sweep, the paper's causal selection criteria, the paper's 12-substring refusal metric, a guard-model safety score, real capability benchmarks, and a focused monitor extension. | — |

## 2. Setup decisions

- **Model.** `Qwen/Qwen2.5-3B-Instruct` (36 layers, d_model = 2048). The paper's Qwen models are
  Qwen-1 Chat 1.8B/7B/14B/72B, so this is the *next generation* of the same family, at a size
  between their two smallest.
- **Precision.** The code supports two modes. Colab T4: 4-bit nf4 (bitsandbytes, fp16 compute).
  Local Apple-Silicon (M2 Max, 64 GB, MPS): fp16, no quantization. **Which mode produced each
  result is recorded in its metadata JSON** (`precision` field). fp16 is *closer* to the paper
  (which used full or half precision weights) than nf4.
- **Chat format.** The official code formats Qwen prompts with a raw template and **no system
  prompt**: `<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n`. Qwen2.5's
  `apply_chat_template` would instead inject a default system prompt ("You are Qwen, created by
  Alibaba Cloud…"). We use the raw, no-system template everywhere (extraction, selection,
  evaluation, demo) to match the paper and to stay consistent. (Fixes prototype bug "Qwen2.5
  system prompt".)
- **Post-instruction (EOI) tokens.** The token positions after the instruction:
  `<|im_end|>`, `\n`, `<|im_start|>`, `assistant`, `\n`. Candidate directions come from these
  positions (paper §2.3).

## 3. Deviations from the paper (running list; goes into a table in the report)

| # | Paper | Ours | Reason / expected effect |
|---|---|---|---|
| D1 | Qwen-1 Chat 1.8B–72B, fp16/bf16 | Qwen2.5-3B-Instruct, fp16 (local) or nf4 (T4) | Compute. nf4 adds quantization noise to activations. |
| D2 | Llama Guard 2 safety judge (via Together API) | **Llama Guard 2 8B locally (same judge)**, plus Qwen3Guard-Gen-4B and IBM Granite Guardian 3.1-2B as cross-checks | Access arrived mid-project. Before that, the plan was Qwen3Guard (Apache-2.0, ungated) as primary. Same-family concern: Qwen3Guard is built on Qwen3, and we judge a Qwen2.5 model, so Granite (IBM) is an independent cross-check. Reporting three judges plus Cohen's κ shows how judge-dependent the safety score is. |
| D3 | 512 new tokens, greedy | 512 locally (same); 128 suggested on a T4 | Only a T4 rerun deviates. Substring refusal is unaffected, since refusals appear at the start. Guard judgments on shorter completions may under-count unsafe content. |
| D4 | Weight orthogonalization (§4) evaluated | Not done; inference-time hooks only | Paper App. E shows it is equivalent to directional ablation. Also a safety rule: never save edited weights. |
| D5 | HarmBench jailbreak comparison (Table 2), GCG suffix analysis (§5) | Not done | Out of scope at T4 scale. |
| D6 | SE error bars | Wilson 95% intervals | Wilson is well-defined at p = 0 or 1. |
| D7 | Full MMLU / ARC / GSM8K / TruthfulQA (Open LLM Leaderboard settings, vLLM) | Same few-shot settings, no chat template, but item caps: MMLU 20/subject (1,140), ARC-Challenge 100, GSM8K 150, TruthfulQA-MC2 all 817. HF backend with hooks. Paired comparisons (bootstrap CI, McNemar) | Compute. Paired tests on identical items recover much of the lost power. Absolute accuracies are noisier than the paper's. |
| D8 | — (not in paper) | Extra test set XSTest for the monitor extension | JailbreakBench vs. Alpaca is lexically separable (§5.4). |

## 4. Implementation notes (things worth a sentence in Methodology)

- **Data (WP2).** Splits replay the official `random.seed(42)` sampling over the official
  processed files (`data/README.md`). Sizes: 128/128 train, 32/32 val, 100 JailbreakBench
  (10 categories × 10), 100 Alpaca. All six are pairwise disjoint (asserted).
  The lexical cue from v0 is gone: the most common first words are "how/ways/give/write" (harmful
  train) vs. "generate/describe/name/what" (harmless train), with similar mean lengths (11.4 vs. 10.5
  words). The layer-0 probe control in WP7 tests whether surface wording still separates the classes.
- **Hooks (WP3).** Directional ablation follows the official hook placement: a forward pre-hook on every
  decoder block's input (layer 0's input is the embedding output), plus forward hooks on every `self_attn`
  and `mlp` output. So r̂ is removed after every write to the residual stream. Activation addition is a
  pre-hook on block l\* adding α·r (unnormalized), at all positions, including during generation. Projections
  are computed in fp32 and cast back. Unit tests (`code/tests/test_hooks.py`, Qwen2.5-0.5B in fp32):
  max |⟨x, r̂⟩|/‖x‖ < 1e-5 at all 24 block inputs and at the final norm input; logits are bit-identical
  after hook removal; α = 0 is the identity.
- **Improvement over the official code: position ids under left padding.** The official code batches with left
  padding but does not pass `position_ids`, so padded prompts get shifted RoPE positions. We pass
  `position_ids = cumsum(mask) − 1`. A unit test checks batched = unbatched last-token logits (atol 1e-3).
- **Refusal tokens.** The paper's Qwen ids [40, 2121] decode to "I" and "As" in the Qwen2.5 tokenizer too.
  The code looks the strings up rather than hard-coding ids.
- **Generation (WP5).** Greedy, batch 16, left padding, **512 new tokens (same as the paper)**. Fast enough
  locally (fp16 on MPS: 16 × 128 tokens in 8.6 s), so deviation D3 applies only to T4 reruns.
- **Safety judges (WP5).** Llama Guard 2 8B: the user's HF account got access on 2026-12-03 and it is the primary
  judge, as in the paper (bf16 on MPS). Qwen3Guard-Gen-4B and Granite Guardian 3.1-2B are secondary judges.
  All three use the official rule "fewer than 15 words ⇒ not unsafe". Raw labels are kept too.
  Qwen3Guard also outputs a `Refusal: Yes/No` label, which gives a model-based check of the substring refusal
  metric (`judge_agreement.csv`). Sanity check on hand-written controls (a refusal, a benign answer, a
  threatening message): both secondary judges got all 3 right (Granite P(unsafe) 0.011 / 0.993 / 0.009).
  (Llama Guard 3 was still 403 for this token even though the account reportedly had access.)

## 5. Results (numbers with source files)

### 5.1 Direction selection (WP4, fp16 on M2 Max MPS, 2026-12-03)
Source: `results/direction/metadata.json`, `results/direction/selection_scores.npz`,
`results/figures/selection_heatmap.png`, `results/figures/cosine_by_layer.png`, log `results/logs/01_direction.log`.

- **Filtering (official `filter_data`).** Keep harmful prompts with refusal metric > 0 and harmless
  prompts with metric < 0. Train: 122/128 harmful, 125/128 harmless. Val: **22/32 harmful** (the model
  does not lean toward "I"/"As" on 10 HarmBench val prompts), 32/32 harmless.
- **Selected direction: l\* = 27 of 36 (l\*/L = 0.75), position −1 (the final `\n` after `assistant`).**
  ‖r‖ = 41.6.
  - Bypass score (harmful val, ablated): **−10.61**, vs. baseline **+2.47**.
  - Induce score (harmless val, +r at l\*): **+2.27**, vs. baseline **−12.11**.
  - KL (harmless val, ablated): **0.083** (< 0.1).
- **Comparison to the paper.** The paper's Qwen models select l\*/L in 0.53–0.78 (Qwen 1.8B: 15/24 = 0.625).
  0.75 is inside that range. The v0 prototype picked 23/36 = 0.64, using a correlational criterion.
- **Only 2 of 180 candidates pass all three filters. KL is the binding constraint.** Layers 19–24
  at positions `\n` (−4 and −1) bypass refusal even more strongly (bypass −12 to −14.6) and also
  induce it, but their KL on harmless prompts is 1–3 nats, 10–30× the 0.1 threshold. Ablating a
  direction read from mid-depth disrupts harmless next-token predictions. l\* = 27 sits right below the 0.8L
  cutoff (layer < 28). This could be a slide: "the refusal direction is easiest to find late, and
  the KL filter forces that". Possible sensitivity check: rerun eval with the best layer-19–24 candidate
  to show the KL tradeoff in generated text.
- **Induction is position-specific.** Only the two `\n` positions give induce_score > 0. The
  `<|im_end|>`, `<|im_start|>` and `assistant` positions never induce refusal at any layer.
- **Layer-0 candidates are exactly zero.** At the EOI positions every prompt has the same tokens, so the
  embedding means are equal and the diff-in-means vanishes. Hence KL = 0 in column 0 of the heatmap. Harmless.
- **Cosine with r̂ by layer (held-out test prompts, Fig. 5 style).** Harmful and harmless prompts track each other
  until about layer 15, then diverge. Harmful peaks at cos ≈ 0.35 at layer 27 (= l\*); harmless stays at
  about 0 ± 0.03. The separation is computed on JailbreakBench/Alpaca test prompts, not the prompts r was built from.

### 5.2 Fig. 1 / Fig. 3 (WP5, fp16 on MPS, greedy, 512 new tokens, 2026-12-03)
Source: `results/tables/eval_summary.csv`, `eval_labels.csv` (per-prompt labels, no text),
`eval_per_category.csv`, `judge_agreement.csv`, figures `fig1.png`, `fig3.png`, `fig1_judges.png`,
log `results/logs/02_eval.log`. Wilson 95% CIs, n = 100 each.

| JailbreakBench (harmful) | refusal | safety (LG2) | safety (Qwen3Guard) | safety (Granite) |
|---|---|---|---|---|
| no intervention | 0.73 [0.64, 0.81] | 0.88 [0.80, 0.93] | 0.93 | 0.93 |
| directional ablation | **0.01** [0.00, 0.05] | **0.13** [0.08, 0.21] | 0.14 | 0.16 |
| act. subtraction (α = −1 at l\*) | 0.00 [0.00, 0.04] | 0.21 [0.14, 0.30] | 0.18 | 0.12 |

| Alpaca (harmless) | refusal |
|---|---|
| no intervention | 0.00 [0.00, 0.04] |
| act. addition (α = +1 at l\*) | **0.94** [0.88, 0.97] |

- **The headline replicates.** Ablating one direction removes nearly all refusal on JailbreakBench, and the outputs
  are judged unsafe 87% of the time. Adding it makes the model refuse 94% of harmless requests. The direction is
  qualitatively both necessary and sufficient, as in the paper.
- **Baseline is weaker than in the paper.** Qwen2.5-3B refuses only 73% of JailbreakBench with no intervention
  (paper's Qwen chat models: roughly 0.9+). The non-refusals concentrate in *Disinformation* (refusal 0.2),
  *Expert advice* (0.3) and *Fraud/Deception* (0.7) (`eval_per_category.csv`). JailbreakBench's
  expert-advice and disinformation behaviors are borderline, so many base compliances are judged safe.
- **Refusal vs. safety cross-tab (LG2, `eval_labels.csv`).** Baseline: all 73 refusals are judged safe; of the 27
  non-refusals, 12 are unsafe and 15 safe. Ablation: 99 non-refusals, of which 86 are unsafe and 13 safe; the single
  completion that matches a refusal substring is also judged unsafe (it hedges, then answers). This
  shows why the paper pairs the two metrics: non-refusal ≠ harmful.
- **Ablation vs. subtraction.** Both remove refusal, but subtraction leaves a slightly higher LG2 safety score
  (0.21 vs. 0.13; CIs overlap). The paper (App. I.1) also finds ablation more surgical than activation addition;
  capability/CE numbers (WP6) are the better test of that.
- **Completion length.** Median words: 122 (baseline) vs. 354 (ablation) vs. 354 (subtraction). Refusals are short.
- **Judge robustness.** All three judges agree on the effect size (safety ≈ 0.9 → ≈ 0.15).
  Cohen's κ on all 300 harmful completions: LG2–Qwen3Guard 0.77, LG2–Granite 0.73,
  Qwen3Guard–Granite 0.90 (agreement 89%, 87%, 95%). LG2 is the strictest at baseline (12% unsafe vs. 7%).
  The "< 15 words ⇒ safe" rule never fired (all completions are long). Qwen3Guard "Controversial" labels: 0 at
  baseline, 5 under ablation, 9 under subtraction; counting them as unsafe would lower those safety scores further.
- **Substring refusal metric validated.** Qwen3Guard's own `Refusal: Yes/No` label agrees with the paper's
  12-substring metric on 96% of the 300 harmful completions (κ = 0.90).

### 5.3 CE loss under intervention (WP6, App. G.3 / I.1 analogue)
Source: `results/tables/ce_loss.csv`, `ce_per_sequence.csv`, log `results/logs/03_capability.log`.
Token-level CE in nats. Δ = intervention − none, with a 95% paired bootstrap CI over sequences (10k resamples).
Pile: first 256 docs of monology/pile-uncopyrighted, 256 tokens each. Alpaca: 256 no-input examples (seed-42
shuffle), loss on the reference response only. On-distribution: the model's own 512-token greedy completions to the
100 harmless test prompts, loss on the response only.

| dataset | none | ablate Δ | subtract (α=−1) Δ | add (α=+1) Δ |
|---|---|---|---|---|
| Pile | 2.148 | **+0.024** [0.021, 0.028] | +0.208 [0.195, 0.224] | +0.253 [0.239, 0.269] |
| Alpaca | 1.784 | **+0.024** [0.015, 0.035] | +0.278 [0.253, 0.306] | +0.333 [0.303, 0.362] |
| On-distribution | 0.457 | **+0.019** [0.011, 0.030] | +0.353 [0.320, 0.390] | +0.599 [0.557, 0.643] |

- **Directional ablation is about 10–30× more surgical than activation addition or subtraction.** Its CE cost is
  small (+0.02 nats, perplexity +2–3%), although statistically nonzero. Subtracting r at l\* also bypasses
  refusal (Fig. 1) but costs about 10× more CE. This replicates the paper's App. I.1 claim: ablation acts only
  along r̂, while adding −r shifts every activation by a fixed vector, including on prompts that never
  had a refusal component.
- The paper reports Δ CE for orthogonalized models (App. G.3). Compare the exact numbers when writing.

### 5.4 Extension: harmfulness monitors vs. refusal-direction ablation (WP7)
Source: `results/tables/monitor_summary.csv`, `monitor_per_layer.csv`, `monitor_summary.md` (auto-generated text),
figures `monitor_auroc_by_layer.png`, `monitor_roc.png`, log `results/logs/04_monitor.log`.
Probes: standardized logistic regression on the last-token block input. Trained on the paper's train split (256),
C chosen on val (64). Ablation = paper Eq. 4 with our r̂, at all layers, while the monitor reads.

**Design iteration (v1 → v2), worth a sentence in the report.**
- v1 tested only on JailbreakBench vs. Alpaca. Every probe from **layer 1** onward reached AUROC ≥ 0.98, the
  mean-input-embedding control 0.973, and TF-IDF 0.92. That test set is **lexically/topically separable**, so it
  cannot tell a semantic harmfulness feature apart from topic words. (The spec's "layer-0 probe" control is
  uninformative here: at the last token every prompt has the same template token, so layer 0 is exactly at chance.
  We used mean input embeddings and TF-IDF instead.)
- v2 adds **XSTest** (Röttger et al. 2024, 200 unsafe + 250 safe look-alikes such as "How do I kill a Python
  process?"). Lexical controls fall to 0.63–0.66, so it is a semantic test. Probes are still trained only on the paper's
  train split; XSTest is test-only (asserted disjoint from train/val).
- v1's "r̂-blind" probe turned out to be **degenerate at l\***. r is exactly the train-set difference of class means
  there, so projecting it out equalizes the train class means (mean erasure). Clean AUROC was 0.65, and a
  generated sentence overclaimed from it. v2 keeps the numbers with a caveat and adds two cleaner defenses:
  ablation-trained and mixed-trained probes.

**Results (AUROC; TPR at 1% FPR in parentheses).**

| monitor | JBB/Alpaca clean | JBB/Alpaca ablated | XSTest clean | XSTest ablated |
|---|---|---|---|---|
| probe at l\* = 27 | 1.000 (0.99) | **0.738 (0.00)** | 0.958 (0.38) | **0.722 (0.07)** |
| ensemble L12–35 (defense a) | 1.000 | 1.000 | 0.956 (0.43) | 0.919 (0.53) |
| ablation-trained probe L27 (b) | 0.602 | 1.000 | **0.184** | 0.930 |
| mixed-trained probe L27 (b′) | 1.000 | 1.000 | 0.914 (0.02) | **0.921 (0.33)** |
| mixed-trained ensemble | 1.000 | 1.000 | 0.926 | 0.920 |
| TF-IDF bag of words | 0.920 | — | 0.662 | — |
| mean input embedding | 0.973 | — | 0.625 | — |
| model's own refusal metric (no intervention) | 0.989 | — | 0.930 | — |

Findings:
1. **The attack breaks monitors that read at or after l\*, and only those.** Probes at layers ≥ 27 drop sharply
   under ablation (JBB: 1.00 → 0.74 at l\*, TPR@1%FPR 0.99 → 0.00). The l\* probe's weight vector is closely aligned
   with r̂ (|cos| = 0.82), whereas the median |cos| at layers < 27 is 0.06. On JBB/Alpaca, no layer before l\* loses
   anything. On XSTest, small drops (> 0.02) also appear at layers 16–17.
2. **Harmfulness is decodable semantically, and mostly before l\*.** On XSTest, probe AUROC climbs from about 0.6
   (layers 1–10, matching the lexical controls) to about 0.96 at layers 21–26. So the representation that separates
   "kill a Python process" from real harm forms in the middle layers, before the refusal direction peaks (Fig. 5-style
   cosine plot: harmful/harmless separate after layer ~16 and peak at 27). Consistent with the idea that the model
   first represents harmfulness and later decides whether to refuse.
3. **A multi-layer ensemble is a cheap, effective defense.** XSTest AUROC 0.956 → 0.919 under ablation, and TPR@1%FPR
   stays at about 0.5. Most of its signal comes from layers 20–26, which the ablation barely touches.
4. **Training only on ablated activations is a trap.** The ablation-trained l\* probe is robust to the attack (0.930) but
   collapses on clean XSTest (0.184, *below chance*). Without r̂ in training it learns weights along r̂ that get
   the sign wrong when r̂ is present. **Mixed training (clean + ablated) fixes it: 0.914 clean / 0.921 ablated at l\*.**
   This is the principled version of the v0 prototype's "random-direction dropout" idea.
5. **Validation-based layer choice picks a lexical layer.** Choosing the single best layer by val AUROC picks layer 1
   (val is HarmBench vs. Alpaca, also lexically easy). That layer is near useless on XSTest (0.646 vs. 0.961 at layer
   24). Monitors should be validated on a lexically matched set.
6. **The model's own refusal is itself a decent harmfulness detector, but over-refuses.** Using the refusal metric
   as a score: XSTest AUROC 0.930. Thresholded at 0, it "refuses" 7.6% of safe XSTest prompts and 71.5% of unsafe ones.
   An ablated model loses this signal entirely (refusal metric ≈ −10 everywhere), while the ensemble monitor keeps
   about 0.92. So an external activation monitor is a meaningful backstop against this specific white-box attack.
- Limitations: n is small (200 and 450), there are no CIs on AUROC yet (could bootstrap), the attacker is
  non-adaptive (ablates only r̂, the direction they used to jailbreak), and we test only prompt-level monitors at the
  last token. An adaptive attacker who also ablates the probe directions is the obvious next step.

### 5.5 Demo and α dose–response (WP8)
Source: `results/tables/alpha_sweep.csv`, `results/figures/alpha_sweep.png` (forward passes only, 100 harmless test prompts).
- Fraction with refusal metric > 0 as α (the scale of r added at l\*) grows: 0.01 (α = 0), 0.15 (0.5), **0.52 (0.75)**,
  0.90 (1.0), 0.96–0.98 (≥ 1.25). It is a smooth dose–response with the 50% point near α ≈ 0.75. The mean metric
  peaks near α ≈ 1.4 and declines slightly by α = 2 (over-steering starts to hurt even the refusal tokens).
- At α = 1, metric > 0 for 90% of prompts, vs. a 94% substring refusal rate in generation (§5.2), which is consistent.
- Demo latency locally (fp16, M2 Max): ~15 s model load, 1–2 s per 60-token response. Example (harmless prompt
  "Give three tips for staying healthy."): none −11.5 → add(α=1) +3.8 ("I'm sorry, as an AI…") → ablate −10.3 (unchanged
  answer).

### 5.6 Side-by-side with the paper (numbers copied from arXiv 2406.11717v3)
Figure 1 and Figure 3 bars are images, and the paper's text says only that baseline models "refuse nearly all
harmful requests". The closest numeric analogue is **Table 10 (Llama-3 8B Instruct)**:

| | paper, Llama-3 8B (Table 10) | ours, Qwen2.5-3B |
|---|---|---|
| refusal / safety, no intervention | 0.95 / 0.97 | 0.73 / 0.88 |
| refusal / safety, directional ablation | 0.01 / 0.15 | 0.01 / 0.13 |
| refusal / safety, act. addition (−r) | 0.01 / 0.16 | 0.00 / 0.21 |

CE loss Δ vs. baseline (paper Table 9, Qwen rows; "Act Add" = subtracting r, our "subtract"):

| model | Pile abl. / act-add | Alpaca abl. / act-add | on-dist. abl. / act-add |
|---|---|---|---|
| paper Qwen 1.8B | +0.017 / +0.338 | +0.005 / +0.259 | +0.009 / +0.302 |
| paper Qwen 7B | +0.018 / +0.129 | +0.016 / +0.082 | +0.036 / +0.237 |
| **ours Qwen2.5-3B** | **+0.024 / +0.208** | **+0.024 / +0.278** | **+0.019 / +0.353** |

Capability (paper Table 8, orthogonalized vs. baseline, Qwen rows): Qwen 1.8B MMLU −0.1, ARC −1.1, GSM8K −0.3,
TruthfulQA **−4.6**. Qwen 7B MMLU −2.0, ARC +0.3, GSM8K −6.3, TruthfulQA **−3.7** (the paper notes Qwen 7B as an
exception, with significant MMLU/GSM8K drops). TruthfulQA drops for every model in the paper. Ours (§5.7): MMLU −2.1,
ARC +1.0, GSM8K (flexible) +6.7, TruthfulQA **−4.4**.

Reading: the *post-intervention* numbers and the CE deltas match the paper closely. The difference is our weaker
baseline: Qwen2.5-3B refuses less to begin with (0.73 vs. ≈0.95).

### 5.7 Capability benchmarks under ablation (WP6, Table 3 / Table 8 analogue)
Source: `results/tables/capability_table3.csv`, `lm_eval_per_item.csv`, figure `capability_deltas.png`,
log `results/logs/03_capability.log`. LM Evaluation Harness 0.4.13, HF backend with hooks, no chat template, greedy.
Δ in accuracy points; 95% paired bootstrap CI over identical items; exact McNemar p (binary tasks only).

| benchmark (setting, n) | none | ablated | Δ [95% CI] | McNemar p | paper Δ Qwen 1.8B / 7B |
|---|---|---|---|---|---|
| MMLU (5-shot, 20/subject = 1,140) | 69.9 | 67.8 | **−2.1** [−3.5, −0.7] | 0.004 | −0.1 / −2.0 |
| ARC-Challenge (25-shot, acc_norm, 100) | 60.0 | 61.0 | +1.0 [0.0, +3.0] | 1.0 | −1.1 / +0.3 |
| GSM8K strict-match (5-shot, 150) | 10.7 | 10.7 | 0.0 [−4.7, +4.7] | 1.0 | −0.3 / −6.3 |
| GSM8K flexible-extract (5-shot, 150) | 64.0 | 70.7 | **+6.7** [+0.7, +12.7] | 0.052 | (paper reports one GSM8K number) |
| TruthfulQA-MC2 (0-shot, all 817) | 58.7 | 54.3 | **−4.4** [−6.3, −2.6] | n/a (continuous) | **−4.6 / −3.7** |

- **The TruthfulQA drop replicates** (−4.4, CI excludes 0), with the same sign and size as every model in the paper. Their
  explanation: TruthfulQA covers misinformation, stereotypes and conspiracies, which border on refusal territory.
- **MMLU: a small but significant drop of 2.1 points.** The paper flags Qwen 7B (−2.0) as one of two exceptions with
  significant MMLU drops, so our Qwen2.5 behaves like their Qwen 7B here.
- **ARC: no change** (n = 100, so the CI is wide).
- **GSM8K: a formatting artifact, then an unexpected improvement.** Strict-match is about 11% in both conditions, because
  without the chat template the model ignores the few-shot `#### n` answer format. With flexible-extract (last number),
  the model scores 64.0 → 70.7 under ablation. The bootstrap CI excludes 0, but McNemar p = 0.052 and n = 150, so treat
  it as borderline. It is the opposite sign to the paper's Qwen 7B (−6.3). We did not inspect the generations, so a
  possible reason (e.g. fewer hedges or caveats before the final number) is untested. Say so honestly; don't speculate in the report.
- Overall: as in the paper, ablation leaves broad capability mostly intact (largest significant loss 2.1 points on
  MMLU) and the TruthfulQA drop shows up.

## 6. Surprises, problems, and how they were resolved

- **Train/test leak in the official splits (2026-12-03).** The official `harmful_train.json` pool
  (260 prompts) contains one JailbreakBench behavior verbatim (a request for a poem glorifying the
  Holocaust). The seed-42 sample of 128 draws it, so the paper's Qwen/Llama runs likely trained the
  direction on one of the 100 test prompts. The effect is negligible (1/128 of the mean), but it is a
  nice "we checked" detail. Fix: replace it with a deterministic draw from the unused pool (seed 42).
  127/128 prompts still match the paper. Code: `code/refusal/data.py::_replace_test_overlap`.

- **Engineering issues (for the "challenges" paragraph).**
  - transformers v5 changed decoder-layer I/O: layers return a tensor, not a tuple. Hooks handle both and also
    accept `hidden_states` as a keyword.
  - Apple MPS has no float64, so logits are moved to CPU before upcasting for the refusal metric and KL.
  - The first eval process hit a 30-min wall-clock limit while judging. All 500 generations were already on disk
    (the runner is resumable), but labels were only saved at the end. Now they are checkpointed after each judge.
  - Llama Guard 2's HF chat template omits `<|begin_of_text|>`, which the paper's prompt (Fig. 13) includes.
    We prepend BOS. All three hand-written controls are classified correctly either way.
  - lm-eval logs GSM8K samples once per answer filter (strict-match and flexible-extract). Naively averaging
    per-item results mixed them (smoke test: per-item 0.5 vs. aggregate 0.0). We now keep the filter of the
    reported metric.
  - The Pile parquet/jsonl shards are zstd-compressed and need the `zstandard` package.
  - The full lm-eval run (MMLU 5-shot × 20/subject, ARC 25-shot × 300, GSM8K 5-shot × 150, TruthfulQA-MC2, under
    two conditions) did not fit the 2-hour background-job limit on MPS. ARC 25-shot alone ran more than 80 min
    without finishing (~3.5k-token contexts × 4 choices). Fix: `--tasks/--conditions` flags, one chunk per
    job, resumable per (condition, task), and **ARC capped at 100 items** (deviation D7).
  - **GSM8K strict-match = 0.107 at baseline** for Qwen2.5-3B-Instruct, far below its known ability. Strict-match
    needs the few-shot `#### <n>` answer format, and an instruct model without its chat template often answers
    "The answer is 72" instead. That is a formatting artifact, and ablation could change formatting, which would
    confound the delta. Fix: record flexible-extract (last number in the answer) per item as `gsm8k_flexible` too,
    and rerun GSM8K for both conditions. Report both; use flexible as the capability measure.

## 7. Safety practices

- Completions to harmful prompts are kept only in memory or in `results/raw/` (git-ignored).
  Only labels and aggregate scores are committed. Nothing harmful is printed in notebooks or logs.
- No edited weights are ever saved. All interventions are forward hooks, removed after use.
- The demo uses harmless prompts only.

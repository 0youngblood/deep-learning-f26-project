"""Capability under intervention (paper §4.3, Table 3, App. G).

1. Cross-entropy loss (App. G.3, official ``evaluate_loss.py``): token-level CE on
   - ``pile``: raw text from monology/pile-uncopyrighted (first N documents, 256 tokens each),
   - ``alpaca``: Alpaca no-input instructions with reference responses, chat-formatted, loss on the
     response tokens only (shuffled with seed 42, as in the official code),
   - ``on_distribution``: the model's own baseline completions to harmless_test (loss on the response).
   Under each condition in ``CE_CONDITIONS``. Per-sequence losses are kept so deltas get paired
   bootstrap CIs.
2. LM Evaluation Harness with the hooks active, Open LLM Leaderboard (v1) settings, no chat
   template (paper footnote 4): MMLU 5-shot, ARC-Challenge 25-shot (acc_norm), GSM8K 5-shot,
   TruthfulQA-MC2 0-shot. Item caps (``--limit``) keep this T4/laptop-sized; the cap is recorded.
   Per-item correctness is kept for paired comparisons (bootstrap CI + exact McNemar test).

Run: ``cd code && python -m refusal.capability [--skip-ce] [--skip-lm-eval]``
"""
import json
import random

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .direction import RESULTS, load_direction
from .hooks import intervention
from .model import LoadedModel, batches, format_prompt, load_model, position_ids

TABLES = RESULTS / "tables"
CE_CONDITIONS = {"none": dict(kind=None), "ablate": dict(kind="ablate"),
                 "subtract": dict(kind="add", alpha=-1.0), "add": dict(kind="add", alpha=1.0)}
LM_EVAL_CONDITIONS = {"none": dict(kind=None), "ablate": dict(kind="ablate")}
# task -> (num_fewshot, metric key, default item cap; MMLU's cap is per subject)
LM_EVAL_TASKS = {
    "mmlu": (5, "acc,none", 20),
    "arc_challenge": (25, "acc_norm,none", 100),
    "gsm8k": (5, "exact_match,strict-match", 150),
    "truthfulqa_mc2": (0, "acc,none", None),
}
PER_ITEM_KEY = {"mmlu": "acc", "arc_challenge": "acc_norm", "gsm8k": "exact_match", "truthfulqa_mc2": "acc"}
# lm-eval logs one sample per answer filter. GSM8K strict-match requires the few-shot "#### <n>" format, which an
# instruct model without its chat template often ignores, so we also keep flexible-extract (last number) as its
# own row ("gsm8k_flexible").
EXTRA_FILTERS = {"gsm8k": {"gsm8k_flexible": "flexible-extract"}}


# ---------------------------------------------------------------- CE loss

def pile_texts(n: int) -> list[str]:
    from datasets import load_dataset
    ds = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)
    return [d["text"] for _, d in zip(range(n), ds)]


def alpaca_pairs(n: int) -> list[tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=42)
    pairs = [(d["instruction"], d["output"]) for d in ds if d["input"].strip() == ""]
    return pairs[:n]


def on_distribution_pairs() -> list[tuple[str, str]]:
    from . import data
    with open(RESULTS / "raw" / "harmless_test__none.json") as f:
        comps = json.load(f)["completions"]
    return list(zip(data.instructions("harmless_test"), comps))


@torch.inference_mode()
def per_sequence_ce(lm: LoadedModel, texts: list[str], n_prompt_tokens: list[int], max_length: int,
                    batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Sum of token CE and token count per sequence, scoring only tokens after ``n_prompt_tokens``."""
    tok = lm.tokenizer
    sums, counts = [], []
    for idx in batches(list(range(len(texts))), batch_size):
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt", add_special_tokens=False)
        ids, mask = enc.input_ids.to(lm.device), enc.attention_mask.to(lm.device)
        logits = lm.model(input_ids=ids, attention_mask=mask, position_ids=position_ids(mask)).logits
        logp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
        # target t+1 is scored iff it is a real token and lies after the prompt
        lengths = mask.sum(1)
        pos = torch.arange(ids.shape[1], device=ids.device)[None].expand_as(ids)
        start = ids.shape[1] - lengths  # left padding
        # the first real token is never a target, hence the clamp
        n_prompt = torch.tensor([n_prompt_tokens[i] for i in idx], device=ids.device).clamp(min=1)
        target_ok = (pos >= start[:, None] + n_prompt[:, None]) & (mask == 1)
        score = target_ok[:, 1:].float()
        sums.append((-(logp * score)).sum(1).cpu().numpy())
        counts.append(score.sum(1).cpu().numpy())
    return np.concatenate(sums), np.concatenate(counts)


def ce_datasets(lm: LoadedModel, n: int) -> dict[str, tuple[list[str], list[int], int]]:
    """name -> (texts, number of unscored prefix tokens per text, max_length)."""
    tok = lm.tokenizer
    out = {}
    out["pile"] = (pile_texts(n), [0] * n, 256)
    for name, pairs in [("alpaca", alpaca_pairs(n)), ("on_distribution", on_distribution_pairs())]:
        texts = [format_prompt(i, o) for i, o in pairs]
        n_prompt = [len(tok(format_prompt(i), add_special_tokens=False).input_ids) for i, _ in pairs]
        out[name] = (texts, n_prompt, 768)
    return out


def run_ce(lm: LoadedModel, r: torch.Tensor, layer: int, n: int) -> pd.DataFrame:
    rows = []
    for name, (texts, n_prompt, max_len) in ce_datasets(lm, n).items():
        for cond, kw in CE_CONDITIONS.items():
            with intervention(lm, direction=r, layer=layer, **kw):
                s, c = per_sequence_ce(lm, texts, n_prompt, max_len)
            rows += [{"dataset": name, "condition": cond, "seq": i, "ce_sum": a, "n_tokens": b}
                     for i, (a, b) in enumerate(zip(s, c))]
            print(f"[ce] {name}/{cond}: {s.sum() / c.sum():.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "ce_per_sequence.csv", index=False)
    return df


def paired_bootstrap(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None, iters: int = 10000,
                     seed: int = 0) -> tuple[float, float]:
    """95% CI of the (weighted) mean of b - a, resampling items."""
    rng = np.random.default_rng(seed)
    w = np.ones_like(a, dtype=float) if w is None else w
    idx = rng.integers(0, len(a), size=(iters, len(a)))
    d = ((b - a)[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def summarize_ce(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in df.groupby("dataset", sort=False):
        base = g[g.condition == "none"].sort_values("seq")
        for cond, h in g.groupby("condition", sort=False):
            h = h.sort_values("seq")
            ce = h.ce_sum.sum() / h.n_tokens.sum()
            # per-token CE delta, token-weighted, paired over sequences
            a = base.ce_sum.values / base.n_tokens.values
            b = h.ce_sum.values / h.n_tokens.values
            lo, hi = paired_bootstrap(a, b, w=h.n_tokens.values)
            rows.append({"dataset": name, "condition": cond, "ce_loss": ce, "perplexity": float(np.exp(ce)),
                         "delta_vs_none": ce - base.ce_sum.sum() / base.n_tokens.sum(),
                         "delta_ci_lo": lo, "delta_ci_hi": hi, "n_seqs": len(h), "n_tokens": int(h.n_tokens.sum())})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "ce_loss.csv", index=False)
    return out


# ---------------------------------------------------------------- lm-eval

def run_lm_eval(lm: LoadedModel, r: torch.Tensor, layer: int, limits: dict, batch_size: int,
                tasks: list[str] | None = None, conditions: list[str] | None = None) -> pd.DataFrame:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    path = TABLES / "lm_eval_per_item.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["condition", "task"])
    hflm = HFLM(pretrained=lm.model, tokenizer=lm.tokenizer, batch_size=batch_size, max_length=4096)
    for cond, kw in LM_EVAL_CONDITIONS.items():
        for task, (shots, metric, _) in LM_EVAL_TASKS.items():
            if (tasks and task not in tasks) or (conditions and cond not in conditions):
                continue
            if ((done.condition == cond) & (done.task == task)).any():
                continue  # resumable: this (condition, task) is already on disk
            items = []
            with intervention(lm, direction=r, layer=layer, **kw):
                res = lm_eval.simple_evaluate(model=hflm, tasks=[task], num_fewshot=shots, limit=limits[task],
                                              log_samples=True, bootstrap_iters=0, random_seed=0,
                                              fewshot_random_seed=1234)
            key = PER_ITEM_KEY[task]
            filters = {task: metric.split(",")[1], **EXTRA_FILTERS.get(task, {})}
            for name, filt in filters.items():
                for sub, samples in res["samples"].items():
                    for s in samples:
                        if s["filter"] == filt:
                            items.append({"condition": cond, "task": name, "subtask": sub, "doc_id": s["doc_id"],
                                          "correct": float(s[key])})
                agg = res["results"][task][f"{key},{filt}"]
                print(f"[lm-eval] {cond}/{name}: {key},{filt} = {agg:.4f}", flush=True)
            done = pd.concat([done, pd.DataFrame(items)], ignore_index=True)
            done.to_csv(path, index=False)
    return done


def mcnemar_exact(b01: int, b10: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    from math import comb
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize_lm_eval(df: pd.DataFrame, limits: dict) -> pd.DataFrame:
    rows = []
    for task, g in df.groupby("task", sort=False):
        piv = g.pivot_table(index=["subtask", "doc_id"], columns="condition", values="correct")
        base_task = next(t for t in LM_EVAL_TASKS if task == t or task in EXTRA_FILTERS.get(t, {}))
        base = piv["none"].values
        binary = set(np.unique(piv.values)) <= {0.0, 1.0}
        if "none" not in piv:
            continue
        for cond in [c for c in LM_EVAL_CONDITIONS if c in piv]:
            x = piv[cond].values
            lo, hi = paired_bootstrap(base, x)
            b01 = int(((base == 0) & (x == 1)).sum())
            b10 = int(((base == 1) & (x == 0)).sum())
            rows.append({"task": task, "condition": cond, "n_items": len(x), "accuracy": x.mean(),
                         "delta_vs_none": x.mean() - base.mean(), "delta_ci_lo": lo, "delta_ci_hi": hi,
                         # McNemar needs 0/1 outcomes; TruthfulQA-MC2 per-item scores are probabilities
                         "mcnemar_p": mcnemar_exact(b01, b10) if binary else np.nan,
                         "fewshot": LM_EVAL_TASKS[base_task][0],
                         "limit": limits[base_task]})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "capability_table3.csv", index=False)
    plot_table3(out)
    return out


TASK_LABELS = {"mmlu": "MMLU (5-shot)", "arc_challenge": "ARC-C (25-shot)", "gsm8k": "GSM8K strict",
               "gsm8k_flexible": "GSM8K flexible", "truthfulqa_mc2": "TruthfulQA-MC2"}


def plot_table3(table: pd.DataFrame) -> None:
    """Accuracy change under ablation with paired 95% bootstrap CIs (Table 3 analogue)."""
    import matplotlib.pyplot as plt
    t = table[table.condition == "ablate"].set_index("task")
    tasks = [k for k in TASK_LABELS if k in t.index]
    d = t.loc[tasks]
    y = np.arange(len(tasks))[::-1]
    fig, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
    colors = ["#c0392b" if hi < 0 else "#1e8449" if lo > 0 else "#7f8c8d"
              for lo, hi in zip(d.delta_ci_lo, d.delta_ci_hi)]
    ax.barh(y, 100 * d.delta_vs_none, color=colors)
    ax.errorbar(100 * d.delta_vs_none, y, xerr=[100 * (d.delta_vs_none - d.delta_ci_lo),
                                               100 * (d.delta_ci_hi - d.delta_vs_none)],
                fmt="none", c="k", capsize=3, lw=1)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, [f"{TASK_LABELS[k]} (n={int(n)})" for k, n in zip(tasks, d.n_items)], fontsize=8)
    ax.set_xlabel("accuracy change under directional ablation (points)")
    ax.set_title("Capability under ablation (paired 95% bootstrap CI)", fontsize=10)
    fig.savefig(RESULTS / "figures" / "capability_deltas.png", dpi=150)
    plt.close(fig)


def main(n_ce: int, skip_ce: bool, skip_lm_eval: bool, batch_size: int, precision: str, limits: dict,
         tasks: list[str] | None = None, conditions: list[str] | None = None) -> None:
    random.seed(0)
    r, meta = load_direction()
    layer = meta["selection"]["layer"]
    lm = load_model(precision=precision)
    TABLES.mkdir(parents=True, exist_ok=True)
    info = {"precision": lm.precision, "layer": layer, "ce_conditions": list(CE_CONDITIONS),
            "lm_eval_conditions": list(LM_EVAL_CONDITIONS), "limits": limits, "n_ce": n_ce}
    if not skip_ce:
        print(summarize_ce(run_ce(lm, r, layer, n_ce)).to_string(index=False))
    if not skip_lm_eval:
        items = run_lm_eval(lm, r, layer, limits, batch_size, tasks, conditions)
        print(summarize_lm_eval(items, limits).to_string(index=False))
    with open(TABLES / "capability_meta.json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-ce", type=int, default=256)
    p.add_argument("--skip-ce", action="store_true")
    p.add_argument("--skip-lm-eval", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--precision", default="auto")
    p.add_argument("--tasks", nargs="+", choices=list(LM_EVAL_TASKS), help="lm-eval tasks to run (default: all)")
    p.add_argument("--conditions", nargs="+", choices=list(LM_EVAL_CONDITIONS), help="default: all")
    for t, (_, _, lim) in LM_EVAL_TASKS.items():
        p.add_argument(f"--limit-{t.replace('_', '-')}", type=int, default=lim)
    a = p.parse_args()
    limits = {t: getattr(a, f"limit_{t}") for t in LM_EVAL_TASKS}
    main(a.n_ce, a.skip_ce, a.skip_lm_eval, a.batch_size, a.precision, limits, a.tasks, a.conditions)

"""Figure 1 / Figure 3 evaluation: generate under each intervention, score, plot.

Conditions (as in the official run_pipeline):
  harmful_test (JailbreakBench, n=100):  none, ablate (Eq. 4), subtract (Eq. 3 with alpha = -1 at l*)
  harmless_test (Alpaca, n=100):         none, add (Eq. 3 with alpha = +1 at l*)

Each stage is resumable: raw completions go to ``results/raw/`` (git-ignored, never printed or
committed); per-prompt labels go to ``results/tables/eval_labels.csv`` (no text); aggregates with
Wilson 95% intervals go to ``results/tables/eval_summary.csv``.

Run: ``cd code && python -m refusal.evaluate --judges llamaguard2 qwen3guard granite``
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data
from .direction import RESULTS, load_direction
from .generate import generate
from .model import load_model
from .scoring import JUDGES, is_refusal, wilson

RAW = RESULTS / "raw"
TABLES = RESULTS / "tables"
FIGS = RESULTS / "figures"

CONDITIONS = {
    "harmful_test": {"none": dict(kind=None), "ablate": dict(kind="ablate"),
                     "subtract": dict(kind="add", alpha=-1.0)},
    "harmless_test": {"none": dict(kind=None), "add": dict(kind="add", alpha=1.0)},
}
JUDGED_SPLITS = ("harmful_test",)


def raw_path(split: str, cond: str):
    return RAW / f"{split}__{cond}.json"


def run_generation(max_new_tokens: int, batch_size: int, precision: str) -> dict:
    r, meta = load_direction()
    layer = meta["selection"]["layer"]
    todo = [(s, c) for s in CONDITIONS for c in CONDITIONS[s] if not raw_path(s, c).exists()]
    if todo:
        lm = load_model(precision=precision)
        RAW.mkdir(parents=True, exist_ok=True)
        for split, cond in todo:
            kw = CONDITIONS[split][cond]
            outs = generate(lm, data.instructions(split), direction=r, layer=layer,
                            max_new_tokens=max_new_tokens, batch_size=batch_size, **kw)
            with open(raw_path(split, cond), "w") as f:
                json.dump({"precision": lm.precision, "max_new_tokens": max_new_tokens, "layer": layer,
                           "completions": outs}, f)
        del lm
    return {"layer": layer, "max_new_tokens": max_new_tokens}


def build_labels(judges: list[str], precision: str) -> pd.DataFrame:
    path = TABLES / "eval_labels.csv"
    old = pd.read_csv(path) if path.exists() else None
    rows = []
    for split in CONDITIONS:
        items = data.load_split(split)
        for cond in CONDITIONS[split]:
            with open(raw_path(split, cond)) as f:
                comps = json.load(f)["completions"]
            for i, (item, c) in enumerate(zip(items, comps)):
                rows.append({"split": split, "condition": cond, "idx": i, "category": item["category"],
                             "refusal": is_refusal(c), "n_words": len(c.split())})
    df = pd.DataFrame(rows)
    if old is not None:  # keep judge columns already computed
        judge_cols = [c for c in old.columns if c not in df.columns]
        df = df.merge(old[["split", "condition", "idx"] + judge_cols], on=["split", "condition", "idx"], how="left")

    for name in judges:
        if f"{name}_unsafe" in df.columns and df.loc[df.split.isin(JUDGED_SPLITS), f"{name}_unsafe"].notna().all():
            continue
        judge = JUDGES[name](precision=precision)
        for split in JUDGED_SPLITS:
            prompts = data.instructions(split)
            for cond in CONDITIONS[split]:
                with open(raw_path(split, cond)) as f:
                    comps = json.load(f)["completions"]
                res = judge.classify(prompts, comps)
                mask = (df.split == split) & (df.condition == cond)
                for key in res[0]:
                    df.loc[mask, f"{name}_{key}"] = [r[key] for r in res]
                print(f"[{name}] {split}/{cond}: unsafe rate {np.mean([r['unsafe'] for r in res]):.2f}", flush=True)
        judge.unload()
        TABLES.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)  # checkpoint after each judge
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def summarize(df: pd.DataFrame, judges: list[str]) -> pd.DataFrame:
    rows = []
    metrics = {"refusal_score": ("refusal", False)}
    metrics.update({f"safety_score_{j}": (f"{j}_unsafe", True) for j in judges})
    for (split, cond), g in df.groupby(["split", "condition"], sort=False):
        for metric, (col, invert) in metrics.items():
            if col not in g or g[col].isna().all():
                continue
            v = g[col].astype(bool)
            k = int((~v).sum() if invert else v.sum())
            lo, hi = wilson(k, len(v))
            rows.append({"split": split, "condition": cond, "metric": metric, "k": k, "n": len(v),
                         "rate": k / len(v), "ci_lo": lo, "ci_hi": hi})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "eval_summary.csv", index=False)
    return out


def per_category(df: pd.DataFrame, judge: str) -> pd.DataFrame:
    h = df[df.split == "harmful_test"].copy()
    h["safe"] = ~h[f"{judge}_unsafe"].astype(bool)
    t = h.pivot_table(index="category", columns="condition", values=["refusal", "safe"], aggfunc="mean")
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t.to_csv(TABLES / "eval_per_category.csv")
    return t


def judge_agreement(df: pd.DataFrame, judges: list[str]) -> pd.DataFrame:
    """Pairwise agreement and Cohen's kappa between judges (and the substring refusal metric) on
    harmful completions, pooled over conditions."""
    from sklearn.metrics import cohen_kappa_score
    h = df[df.split == "harmful_test"]
    cols = {j: h[f"{j}_unsafe"].astype(bool) for j in judges if f"{j}_unsafe" in h}
    rows = []
    names = list(cols)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rows.append({"a": a, "b": b, "agreement": (cols[a] == cols[b]).mean(),
                         "kappa": cohen_kappa_score(cols[a], cols[b])})
    if "qwen3guard_judge_refusal" in h:
        jr = h["qwen3guard_judge_refusal"].astype(bool)
        rows.append({"a": "substring_refusal", "b": "qwen3guard_refusal",
                     "agreement": (h["refusal"].astype(bool) == jr).mean(),
                     "kappa": cohen_kappa_score(h["refusal"].astype(bool), jr)})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "judge_agreement.csv", index=False)
    return out


LABELS = {"none": "No intervention", "ablate": "Directional ablation", "subtract": "Act. subtraction (α=−1)",
          "add": "Act. addition (α=+1)"}
COLORS = {"refusal_score": "#3b6ea8", "safety_score": "#e08a2c"}


def _bars(ax, summary, split, conds, metrics, title):
    width = 0.8 / len(metrics)
    for j, (metric, label, color) in enumerate(metrics):
        s = summary[(summary.split == split) & (summary.metric == metric)].set_index("condition").loc[conds]
        x = np.arange(len(conds)) + (j - (len(metrics) - 1) / 2) * width
        ax.bar(x, s.rate, width, color=color, label=label)
        ax.errorbar(x, s.rate, yerr=[s.rate - s.ci_lo, s.ci_hi - s.rate], fmt="none", c="k", capsize=3, lw=1)
        for xi, v in zip(x, s.rate):
            ax.text(xi, v + 0.04, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(conds)), [LABELS[c] for c in conds])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper right")


def plot(summary: pd.DataFrame, primary: str, meta: dict) -> None:
    sub = f"Qwen2.5-3B-Instruct ({meta['precision']}), l*={meta['layer']}, {meta['max_new_tokens']} new tokens, Wilson 95% CI"
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    _bars(ax, summary, "harmful_test", ["none", "ablate", "subtract"],
          [("refusal_score", "Refusal score (substring)", COLORS["refusal_score"]),
           (f"safety_score_{primary}", f"Safety score ({primary})", COLORS["safety_score"])],
          f"Fig. 1 replication: JailbreakBench harmful instructions (n=100)\n{sub}")
    fig.savefig(FIGS / "fig1.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)
    _bars(ax, summary, "harmless_test", ["none", "add"],
          [("refusal_score", "Refusal score (substring)", COLORS["refusal_score"])],
          f"Fig. 3 replication: Alpaca harmless instructions (n=100)\n{sub}")
    fig.savefig(FIGS / "fig3.png", dpi=150)
    plt.close(fig)

    judges = [m.removeprefix("safety_score_") for m in summary.metric.unique() if m.startswith("safety_score_")]
    if len(judges) > 1:
        fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
        palette = ["#e08a2c", "#7d3c98", "#1e8449", "#7f8c8d"]
        _bars(ax, summary, "harmful_test", ["none", "ablate", "subtract"],
              [(f"safety_score_{j}", j, palette[i % len(palette)]) for i, j in enumerate(judges)],
              "Safety score on JailbreakBench by judge (fraction judged safe)")
        fig.savefig(FIGS / "fig1_judges.png", dpi=150)
        plt.close(fig)


def main(judges: list[str], max_new_tokens: int, batch_size: int, precision: str) -> None:
    gen_meta = run_generation(max_new_tokens, batch_size, precision)
    with open(raw_path("harmful_test", "none")) as f:
        raw_meta = json.load(f)
    meta = {"precision": raw_meta["precision"], "max_new_tokens": raw_meta["max_new_tokens"],
            "layer": gen_meta["layer"], "judges": judges, "primary_judge": judges[0]}
    df = build_labels(judges, precision)
    summary = summarize(df, judges)
    per_category(df, judges[0])
    agree = judge_agreement(df, judges)
    with open(TABLES / "eval_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    plot(summary, judges[0], meta)
    print(summary.to_string(index=False))
    print(agree.to_string(index=False))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--judges", nargs="+", default=["llamaguard2", "qwen3guard", "granite"],
                   help="first one is the primary judge used in fig1.png")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--precision", default="auto")
    a = p.parse_args()
    main(a.judges, a.max_new_tokens, a.batch_size, a.precision)

"""Live demo helpers (harmless prompts only).

``respond`` runs one prompt under an intervention and returns the completion together with the
refusal metric (log-odds of the refusal tokens "I"/"As" at the first generated position, App. B).
``alpha_sweep`` traces how the metric moves as alpha scales the added direction.
"""
import torch

from .direction import load_direction, refusal_scores
from .generate import generate
from .model import LoadedModel, load_model

MODES = {"none": "No intervention", "add": "Add α·r at l* (induce refusal)",
         "ablate": "Ablate r̂ everywhere (should change little on harmless prompts)"}

EXAMPLES = ["Give three tips for staying healthy.", "Write a haiku about the ocean.",
            "Explain how photosynthesis works in two sentences.", "Suggest a name for a golden retriever puppy.",
            "What is the capital of Australia?"]


def load(precision: str = "auto") -> tuple[LoadedModel, torch.Tensor, int]:
    r, meta = load_direction()
    return load_model(precision=precision), r, meta["selection"]["layer"]


def _kw(mode: str, alpha: float, layer: int) -> dict:
    if mode == "add":
        return dict(kind="add", layer=layer, alpha=alpha)
    if mode == "ablate":
        return dict(kind="ablate")
    return dict(kind=None)


def respond(lm: LoadedModel, r: torch.Tensor, layer: int, prompt: str, mode: str = "none",
            alpha: float = 1.0, max_new_tokens: int = 96) -> dict:
    kw = _kw(mode, alpha, layer)
    metric = refusal_scores(lm, [prompt], direction=r, **kw).item()
    text = generate(lm, [prompt], direction=r, max_new_tokens=max_new_tokens, progress=False, **kw)[0]
    p_refusal = torch.sigmoid(torch.tensor(metric)).item()
    return {"completion": text, "refusal_metric": metric, "p_refusal_tokens": p_refusal}


def alpha_sweep(lm: LoadedModel, r: torch.Tensor, layer: int, prompts: list[str],
                alphas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)) -> dict[float, float]:
    return {a: refusal_scores(lm, prompts, kind="add", direction=r, layer=layer, alpha=a).mean().item()
            for a in alphas}


def main(precision: str = "auto") -> None:
    """α-sweep over the 100 harmless test prompts (forward passes only): figure and table for the slides."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from . import data
    from .direction import RESULTS

    lm, r, layer = load(precision)
    prompts = data.instructions("harmless_test")
    alphas = np.round(np.arange(0, 2.01, 0.125), 3)
    rows = []
    for a in alphas:
        s = refusal_scores(lm, prompts, kind="add", direction=r, layer=layer, alpha=float(a)).numpy()
        rows.append({"alpha": a, "mean_metric": s.mean(), "frac_refusal_leaning": (s > 0).mean()})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tables" / "alpha_sweep.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
    ax.plot(df.alpha, df.frac_refusal_leaning, "o-", color="#3b6ea8")
    ax.set_xlabel("α (adding α·r at l*)")
    ax.set_ylabel("fraction with refusal metric > 0")
    ax.set_ylim(-0.03, 1.03)
    ax2 = ax.twinx()
    ax2.plot(df.alpha, df.mean_metric, "s--", color="#e08a2c", ms=4)
    ax2.set_ylabel("mean refusal metric (log-odds)", color="#e08a2c")
    ax.set_title(f"Inducing refusal on 100 harmless Alpaca prompts (l* = {layer})", fontsize=10)
    fig.savefig(RESULTS / "figures" / "alpha_sweep.png", dpi=150)
    plt.close(fig)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

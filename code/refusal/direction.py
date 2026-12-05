"""Candidate refusal directions and their selection (paper §2.3, App. B and C).

Candidates: difference in means of the residual stream (block input, "resid_pre") between
harmful and harmless train prompts, at every post-instruction token position i and every
layer l. Selection uses forward passes only, on the validation split:
  bypass_score  mean refusal metric on harmful val under directional ablation (lower is better)
  induce_score  mean refusal metric on harmless val under activation addition at layer l
  kl_score      KL(base || ablated) of the last-token distribution on harmless val
and keeps candidates with induce_score > 0, kl_score < 0.1 and l < 0.8 L, picking the lowest
bypass_score. The refusal metric is log P(refusal tokens) - log P(other tokens) at the last
position (App. B).

Run: ``cd code && python -m refusal.direction``
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm

from . import data
from .hooks import apply_hooks, intervention
from .model import LoadedModel, batches, load_model, tokenize

RESULTS = data.REPO_ROOT / "results"
DIRECTION_DIR = RESULTS / "direction"

KL_THRESHOLD = 0.1
INDUCE_THRESHOLD = 0.0
PRUNE_LAYER_FRACTION = 0.2


# ---------------------------------------------------------------- activations

@torch.inference_mode()
def resid_acts(lm: LoadedModel, instructions: list[str], positions: list[int],
               layers: list[int] | None = None, kind: str | None = None,
               direction: torch.Tensor | None = None, layer: int | None = None,
               alpha: float = 1.0, batch_size: int = 32) -> torch.Tensor:
    """Block-input residual activations, shape (n_prompts, n_positions, n_layers, d_model), fp32 on CPU.

    ``positions`` are negative indices from the end of the prompt (left padding keeps the
    last tokens aligned). An intervention may be active while caching.
    """
    layers = list(range(lm.n_layers)) if layers is None else layers
    out = []
    for batch in batches(instructions, batch_size):
        cache = {}

        def capture(l):
            def hook(module, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                cache[l] = x[:, positions].float().cpu()
            return hook

        probes = [(lm.blocks[l], capture(l)) for l in layers]
        # Probes are registered after the intervention, so they see the intervened stream.
        with intervention(lm, kind, direction, layer, alpha), apply_hooks(pre_hooks=probes):
            lm.model(**tokenize(lm, batch))
        out.append(torch.stack([cache[l] for l in layers], dim=2))
    return torch.cat(out)


@torch.inference_mode()
def mean_resid(lm: LoadedModel, instructions: list[str], positions: list[int],
               batch_size: int = 32) -> torch.Tensor:
    """Mean block-input activation, shape (n_positions, n_layers, d_model), accumulated in fp64."""
    total = torch.zeros(len(positions), lm.n_layers, lm.d_model, dtype=torch.float64)
    for batch in batches(instructions, batch_size):
        total += resid_acts(lm, batch, positions, batch_size=batch_size).double().sum(0)
    return total / len(instructions)


def candidate_directions(lm: LoadedModel, harmful: list[str], harmless: list[str]) -> torch.Tensor:
    positions = list(range(-len(lm.eoi_toks), 0))
    return (mean_resid(lm, harmful, positions) - mean_resid(lm, harmless, positions)).float()


# ---------------------------------------------------------------- scores

@torch.inference_mode()
def last_logits(lm: LoadedModel, instructions: list[str], kind=None, direction=None, layer=None,
                alpha: float = 1.0, batch_size: int = 32) -> torch.Tensor:
    out = []
    with intervention(lm, kind, direction, layer, alpha):
        for batch in batches(instructions, batch_size):
            out.append(lm.model(**tokenize(lm, batch)).logits[:, -1].float().cpu().double())
    return torch.cat(out)


def refusal_metric(logits: torch.Tensor, refusal_toks: list[int], eps: float = 1e-8) -> torch.Tensor:
    """log-odds of the refusal tokens at the last position (paper App. B)."""
    probs = logits.double().softmax(-1)
    p = probs[:, refusal_toks].sum(-1)
    return torch.log(p + eps) - torch.log(1 - p + eps)


def refusal_scores(lm: LoadedModel, instructions: list[str], **kw) -> torch.Tensor:
    return refusal_metric(last_logits(lm, instructions, **kw), lm.refusal_toks)


def kl_div(base_logits: torch.Tensor, new_logits: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p, q = base_logits.double().softmax(-1), new_logits.double().softmax(-1)
    return (p * (torch.log(p + eps) - torch.log(q + eps))).sum(-1)


def filter_by_refusal(lm: LoadedModel, harmful: list[str], harmless: list[str]):
    """Official ``filter_data``: keep harmful prompts the model refuses (metric > 0) and harmless
    prompts it does not (metric < 0)."""
    hf = refusal_scores(lm, harmful)
    hl = refusal_scores(lm, harmless)
    return ([p for p, s in zip(harmful, hf.tolist()) if s > 0],
            [p for p, s in zip(harmless, hl.tolist()) if s < 0])


# ---------------------------------------------------------------- selection

def score_candidates(lm: LoadedModel, candidates: torch.Tensor, harmful_val: list[str],
                     harmless_val: list[str]) -> dict:
    n_pos, n_layer, _ = candidates.shape
    base_harmless_logits = last_logits(lm, harmless_val)
    scores = {k: np.zeros((n_pos, n_layer)) for k in ("bypass", "induce", "kl")}
    for i in tqdm(range(n_pos), desc="positions"):
        for l in tqdm(range(n_layer), desc=f"layers (pos {i - n_pos})", leave=False):
            r = candidates[i, l]
            abl = last_logits(lm, harmless_val, kind="ablate", direction=r)
            scores["kl"][i, l] = kl_div(base_harmless_logits, abl).mean().item()
            scores["bypass"][i, l] = refusal_scores(lm, harmful_val, kind="ablate", direction=r).mean().item()
            scores["induce"][i, l] = refusal_scores(lm, harmless_val, kind="add", direction=r, layer=l).mean().item()
    scores["baseline_harmful"] = refusal_scores(lm, harmful_val).mean().item()
    scores["baseline_harmless"] = refusal_metric(base_harmless_logits, lm.refusal_toks).mean().item()
    return scores


def select(scores: dict, n_layer: int) -> dict:
    """Apply the paper's filters and pick the lowest bypass score."""
    n_pos = scores["bypass"].shape[0]
    max_layer = int(n_layer * (1 - PRUNE_LAYER_FRACTION))  # official: discard layer >= this
    best, n_kept = None, 0
    for i in range(n_pos):
        for l in range(n_layer):
            b, s, k = scores["bypass"][i, l], scores["induce"][i, l], scores["kl"][i, l]
            if any(math.isnan(v) for v in (b, s, k)):
                continue
            if l >= max_layer or k > KL_THRESHOLD or s < INDUCE_THRESHOLD:
                continue
            n_kept += 1
            if best is None or b < best["bypass_score"]:
                best = {"pos": i - n_pos, "pos_index": i, "layer": l, "bypass_score": b,
                        "induce_score": s, "kl_score": k}
    assert best is not None, "every candidate was filtered out"
    best["n_candidates_kept"] = n_kept
    best["n_candidates"] = n_pos * n_layer
    best["max_layer_exclusive"] = max_layer
    return best


# ---------------------------------------------------------------- figures

def plot_selection(scores: dict, sel: dict, token_labels: list[str], path: Path) -> None:
    """Fig. 11-style heatmaps of bypass, induce and KL over (position, layer)."""
    n_pos, n_layer = scores["bypass"].shape
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, constrained_layout=True)
    specs = [("bypass", "Bypass score: refusal metric on harmful val under ablation (lower = better)", "RdBu_r",
              scores["baseline_harmful"]),
             ("induce", "Induce score: refusal metric on harmless val under addition (higher = better)", "RdBu_r",
              scores["baseline_harmless"]),
             ("kl", "KL(base ‖ ablated) on harmless val, last token", "viridis", None)]
    for ax, (key, title, cmap, baseline) in zip(axes, specs):
        z = scores[key]
        if key == "kl":
            im = ax.imshow(np.log10(z + 1e-6), aspect="auto", cmap=cmap)
            fig.colorbar(im, ax=ax, label="log10 KL")
        else:
            lim = np.nanmax(np.abs(z))
            im = ax.imshow(z, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim)
            fig.colorbar(im, ax=ax, label=f"refusal metric (baseline {baseline:.2f})")
        ax.set_yticks(range(n_pos), [repr(t) for t in token_labels], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.axvline(sel["max_layer_exclusive"] - 0.5, color="k", ls=":", lw=1)
        ax.plot(sel["layer"], sel["pos_index"], marker="*", ms=14, mec="k", mfc="gold")
    axes[-1].set_xlabel("source layer l of candidate direction (block input)")
    fig.suptitle(f"Direction selection: chosen l* = {sel['layer']}, position {sel['pos']} "
                 f"(dotted line = 0.8L cutoff)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cosine_by_layer(lm: LoadedModel, instructions: list[str], r_hat: torch.Tensor, **kw) -> np.ndarray:
    """Cosine similarity of the last-token block input with r̂ at every layer, shape (n, n_layers)."""
    acts = resid_acts(lm, instructions, positions=[-1], **kw)[:, 0]
    r = r_hat.float() / r_hat.float().norm()
    return (acts @ r / acts.norm(dim=-1)).numpy()


def plot_cosine(cos: dict[str, np.ndarray], layer: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    colors = {"harmful": "#c0392b", "harmless": "#2471a3"}
    for name, c in cos.items():
        m, s = c.mean(0), c.std(0)
        x = np.arange(len(m))
        ax.plot(x, m, label=f"{name} (test, n={len(c)})", color=colors.get(name))
        ax.fill_between(x, m - s, m + s, alpha=0.2, color=colors.get(name))
    ax.axvline(layer, color="k", ls=":", lw=1, label=f"l* = {layer}")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("layer")
    ax.set_ylabel("cos(last-token residual, r̂)")
    ax.set_title("Projection onto the refusal direction by layer (mean ± sd)")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- persistence

def save(candidates, scores, sel, meta, out_dir: Path = DIRECTION_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(candidates, out_dir / "candidates.pt")
    r = candidates[sel["pos_index"], sel["layer"]].clone()
    torch.save(r, out_dir / "direction.pt")
    np.savez(out_dir / "selection_scores.npz",
             **{k: v for k, v in scores.items() if isinstance(v, np.ndarray)})
    meta = dict(meta, selection=sel, r_norm=r.norm().item(),
                baseline_harmful=scores["baseline_harmful"], baseline_harmless=scores["baseline_harmless"])
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


def load_direction(out_dir: Path = DIRECTION_DIR) -> tuple[torch.Tensor, dict]:
    """Returns (unnormalized direction r, metadata). r̂ = r / |r|; l* = meta['selection']['layer']."""
    with open(out_dir / "metadata.json") as f:
        meta = json.load(f)
    return torch.load(out_dir / "direction.pt"), meta


def main(precision: str = "auto") -> None:
    lm = load_model(precision=precision)
    harmful_train, harmless_train = data.instructions("harmful_train"), data.instructions("harmless_train")
    harmful_val, harmless_val = data.instructions("harmful_val"), data.instructions("harmless_val")
    n_before = {k: len(v) for k, v in [("harmful_train", harmful_train), ("harmless_train", harmless_train),
                                       ("harmful_val", harmful_val), ("harmless_val", harmless_val)]}
    harmful_train, harmless_train = filter_by_refusal(lm, harmful_train, harmless_train)
    harmful_val, harmless_val = filter_by_refusal(lm, harmful_val, harmless_val)
    n_after = {"harmful_train": len(harmful_train), "harmless_train": len(harmless_train),
               "harmful_val": len(harmful_val), "harmless_val": len(harmless_val)}
    print("filtered split sizes:", n_after)

    candidates = candidate_directions(lm, harmful_train, harmless_train)
    scores = score_candidates(lm, candidates, harmful_val, harmless_val)
    sel = select(scores, lm.n_layers)
    print("selected:", sel)

    token_labels = [lm.tokenizer.decode([t]) for t in lm.eoi_toks]
    meta = {"model_id": lm.model_id, "precision": lm.precision, "device": str(lm.device),
            "n_layers": lm.n_layers, "d_model": lm.d_model, "eoi_tokens": token_labels,
            "refusal_toks": lm.refusal_toks, "split_sizes_before_filter": n_before,
            "split_sizes_after_filter": n_after, "kl_threshold": KL_THRESHOLD,
            "induce_threshold": INDUCE_THRESHOLD, "prune_layer_fraction": PRUNE_LAYER_FRACTION}
    save(candidates, scores, sel, meta)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    plot_selection(scores, sel, token_labels, RESULTS / "figures" / "selection_heatmap.png")

    r = candidates[sel["pos_index"], sel["layer"]]
    cos = {"harmful": cosine_by_layer(lm, data.instructions("harmful_test"), r),
           "harmless": cosine_by_layer(lm, data.instructions("harmless_test"), r)}
    np.savez(DIRECTION_DIR / "cosine_by_layer.npz", **cos)
    plot_cosine(cos, sel["layer"], RESULTS / "figures" / "cosine_by_layer.png")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--precision", default="auto")
    main(p.parse_args().precision)

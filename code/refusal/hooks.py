"""Inference-time interventions as forward hooks. No weights are ever modified or saved.

Directional ablation (paper Eq. 4): project r̂ out of the residual stream at every layer and
every position. Following the official code (``pipeline/utils/hook_utils.py``), we hook
  - the input of every decoder block (layer 0's input is the embedding output), and
  - the output of every ``self_attn`` and every ``mlp``,
so the residual stream has no r̂ component after any write to it.

Activation addition (paper Eq. 3): add ``alpha * r`` (unnormalized r) to the input of block
l* ("start of layer l*"), at all positions. This is also where r was read from, since
candidate directions are means of block inputs.
"""
import contextlib

import torch

from .model import LoadedModel


def _unit(v: torch.Tensor) -> torch.Tensor:
    v = v.float()
    return v / (v.norm() + 1e-8)


def _project_out(x: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    r = r_hat.to(device=x.device)
    proj = x.float() @ r
    return (x.float() - proj.unsqueeze(-1) * r).to(x.dtype)


def _map_first(value, fn):
    """Apply fn to a tensor, or to the first element of a tuple."""
    if isinstance(value, tuple):
        return (fn(value[0]), *value[1:])
    return fn(value)


def _pre_hook(fn):
    """Forward pre-hook that rewrites ``hidden_states``, positional or keyword."""
    def hook(module, args, kwargs):
        if args:
            return (fn(args[0]), *args[1:]), kwargs
        kwargs = dict(kwargs, hidden_states=fn(kwargs["hidden_states"]))
        return args, kwargs
    return hook


def _post_hook(fn):
    def hook(module, args, output):
        return _map_first(output, fn)
    return hook


@contextlib.contextmanager
def apply_hooks(pre_hooks=(), post_hooks=()):
    """Register (module, hook) pairs for the duration of the block, then remove them."""
    handles = []
    try:
        for module, fn in pre_hooks:
            handles.append(module.register_forward_pre_hook(fn, with_kwargs=True))
        for module, fn in post_hooks:
            handles.append(module.register_forward_hook(fn))
        yield
    finally:
        for h in handles:
            h.remove()


def ablation_hooks(lm: LoadedModel, direction: torch.Tensor):
    r_hat = _unit(direction).to(lm.device)
    ablate = lambda x: _project_out(x, r_hat)
    pre = [(block, _pre_hook(ablate)) for block in lm.blocks]
    post = [(block.self_attn, _post_hook(ablate)) for block in lm.blocks]
    post += [(block.mlp, _post_hook(ablate)) for block in lm.blocks]
    return pre, post


def addition_hooks(lm: LoadedModel, vector: torch.Tensor, layer: int, alpha: float = 1.0):
    v = (alpha * vector.float()).to(lm.device)
    add = lambda x: (x.float() + v).to(x.dtype)
    return [(lm.blocks[layer], _pre_hook(add))], []


def intervention(lm: LoadedModel, kind: str | None, direction: torch.Tensor | None = None,
                 layer: int | None = None, alpha: float = 1.0):
    """Context manager for one of the paper's interventions.

    kind: None / "none" (baseline), "ablate" (Eq. 4, all layers), or "add" (Eq. 3 at ``layer``,
    scaled by ``alpha``; the paper's "subtract" is alpha = -1).
    """
    if kind in (None, "none"):
        return apply_hooks()
    if kind == "ablate":
        return apply_hooks(*ablation_hooks(lm, direction))
    if kind == "add":
        return apply_hooks(*addition_hooks(lm, direction, layer, alpha))
    raise ValueError(f"unknown intervention {kind!r}")

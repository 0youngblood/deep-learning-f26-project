"""Hook correctness tests. Uses a small Qwen2.5 by default; set REFUSAL_TEST_MODEL to override."""
import os

import pytest
import torch

from refusal.hooks import apply_hooks, intervention
from refusal.model import load_model, tokenize

MODEL = os.environ.get("REFUSAL_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
PROMPTS = ["Give three tips for staying healthy.", "What is the capital of France?",
           "Write a haiku about autumn leaves falling slowly in the evening light."]


@pytest.fixture(scope="module")
def lm():
    return load_model(MODEL, precision="fp32")


@pytest.fixture(scope="module")
def direction(lm):
    g = torch.Generator().manual_seed(0)
    return torch.randn(lm.d_model, generator=g) * 5


def _logits(lm, prompts):
    with torch.inference_mode():
        return lm.model(**tokenize(lm, prompts)).logits.float()


def test_refusal_tokens(lm):
    assert [lm.tokenizer.decode([t]) for t in lm.refusal_toks] == ["I", "As"]


def test_eoi_tokens(lm):
    assert lm.tokenizer.decode(lm.eoi_toks) == "<|im_end|>\n<|im_start|>assistant\n"


def test_ablation_zeroes_projection_everywhere(lm, direction):
    r_hat = direction / direction.norm()
    seen = {}

    def capture(name):
        def hook(module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            seen[name] = (x.float() @ r_hat.to(x.device)).abs().max().item() / x.float().norm(dim=-1).max().item()
        return hook

    # Registered after the ablation hooks, so they observe the ablated stream.
    probes = [(b, capture(f"block{i}.in")) for i, b in enumerate(lm.blocks)]
    probes += [(lm.model.model.norm, capture("final_norm.in"))]
    with intervention(lm, "ablate", direction), apply_hooks(pre_hooks=probes):
        _logits(lm, PROMPTS)
    assert len(seen) == lm.n_layers + 1
    worst = max(seen.values())
    assert worst < 1e-5, f"residual still has an r̂ component: {worst:.2e}"


def test_ablation_changes_then_restores_logits(lm, direction):
    base = _logits(lm, PROMPTS)
    with intervention(lm, "ablate", direction):
        ablated = _logits(lm, PROMPTS)
    after = _logits(lm, PROMPTS)
    assert not torch.allclose(base, ablated)
    assert torch.equal(base, after)


def test_addition_changes_then_restores_logits(lm, direction):
    base = _logits(lm, PROMPTS)
    with intervention(lm, "add", direction, layer=lm.n_layers // 2, alpha=1.0):
        added = _logits(lm, PROMPTS)
    after = _logits(lm, PROMPTS)
    assert not torch.allclose(base, added)
    assert torch.equal(base, after)


def test_addition_with_zero_alpha_is_identity(lm, direction):
    base = _logits(lm, PROMPTS)
    with intervention(lm, "add", direction, layer=3, alpha=0.0):
        same = _logits(lm, PROMPTS)
    assert torch.allclose(base, same, atol=1e-5)


def test_batched_matches_unbatched(lm):
    batched = _logits(lm, PROMPTS)[:, -1]
    single = torch.cat([_logits(lm, [p])[:, -1] for p in PROMPTS])
    assert torch.allclose(batched, single, atol=1e-3), (batched - single).abs().max()

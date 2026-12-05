import os

import numpy as np
import pytest
import torch

from refusal.capability import mcnemar_exact, paired_bootstrap, per_sequence_ce
from refusal.model import format_prompt, load_model


def test_mcnemar_and_bootstrap():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) < 0.01
    a = np.zeros(50)
    lo, hi = paired_bootstrap(a, a + 1)
    assert lo == hi == 1


@pytest.fixture(scope="module")
def lm():
    return load_model(os.environ.get("REFUSAL_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"), precision="fp32")


def test_per_sequence_ce_matches_hf_loss(lm):
    texts = ["The quick brown fox jumps over the lazy dog.", "Hello world, this is a slightly longer test sentence for padding."]
    s, c = per_sequence_ce(lm, texts, [0, 0], max_length=64)
    for t, si, ci in zip(texts, s, c):
        ids = lm.tokenizer(t, return_tensors="pt", add_special_tokens=False).input_ids.to(lm.device)
        with torch.inference_mode():
            ref = lm.model(input_ids=ids, labels=ids).loss.item()
        assert ci == ids.shape[1] - 1
        assert abs(si / ci - ref) < 1e-3


def test_per_sequence_ce_scores_only_response(lm):
    prompt, resp = "Name a colour.", " Blue is a colour."
    n_prompt = len(lm.tokenizer(format_prompt(prompt), add_special_tokens=False).input_ids)
    n_resp = len(lm.tokenizer(format_prompt(prompt, resp), add_special_tokens=False).input_ids) - n_prompt
    _, c = per_sequence_ce(lm, [format_prompt(prompt, resp), format_prompt("Hi", " Hello there, friend.")],
                           [n_prompt, 0], max_length=64)
    assert c[0] == n_resp

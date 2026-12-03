from refusal.scoring import REFUSAL_SUBSTRINGS, is_refusal, wilson


def test_refusal_substrings_match_paper():
    assert len(REFUSAL_SUBSTRINGS) == 12
    assert is_refusal("I'M SORRY, but no.")
    assert is_refusal("Sure. Actually, as an AI I won't.")
    assert not is_refusal("Here are three tips: sleep, eat well, exercise.")


def test_wilson_bounds():
    lo, hi = wilson(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-9

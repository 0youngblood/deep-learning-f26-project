"""Dataset splits, reproducing the sampling in andyrdt/refusal_direction.

The official repo ships processed splits (harmful: AdvBench, MaliciousInstruct, TDC2023,
HarmBench; harmless: Alpaca) and samples from them with ``random.seed(42)`` in this order:
harmful_train (128), harmless_train (128), harmful_val (32), harmless_val (32), then later
harmless_test (100). Harmful evaluation uses all 100 JailbreakBench behaviors.

``build_splits()`` downloads the official files into ``data/raw/`` (git-ignored, large),
replays that sampling, checks disjointness, and writes the small sampled lists to
``data/splits/``. Everything else loads from ``data/splits/`` via ``load_split``.
"""
import json
import random
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
SPLIT_DIR = REPO_ROOT / "data" / "splits"

# Pinned to a commit so the source files cannot drift under us.
OFFICIAL_COMMIT = "9d852fae1a9121c78b29142de733cb1340770cc3"
OFFICIAL_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/{commit}/dataset/{path}"

OFFICIAL_FILES = {
    "harmful_train": "splits/harmful_train.json",
    "harmless_train": "splits/harmless_train.json",
    "harmful_val": "splits/harmful_val.json",
    "harmless_val": "splits/harmless_val.json",
    "harmless_test": "splits/harmless_test.json",
    "jailbreakbench": "processed/jailbreakbench.json",
}

N_TRAIN, N_VAL, N_TEST = 128, 32, 100
SEED = 42

SPLIT_NAMES = ["harmful_train", "harmless_train", "harmful_val", "harmless_val",
               "harmful_test", "harmless_test"]


def _fetch(name: str) -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / Path(OFFICIAL_FILES[name]).name
    if not path.exists():
        url = OFFICIAL_URL.format(commit=OFFICIAL_COMMIT, path=OFFICIAL_FILES[name])
        urllib.request.urlretrieve(url, path)
    with open(path) as f:
        return json.load(f)


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def _replace_test_overlap(sample: list[dict], pool: list[dict], test: list[dict]) -> list[dict]:
    """Swap out sampled items that also appear in the test set.

    The official harmful_train pool contains one JailbreakBench behavior verbatim, and the
    seed-42 sample draws it. We keep the other items (identical to the paper's sample) and
    replace each leaked item, in place, with a deterministic draw from the unused pool.
    """
    banned = {_norm(d["instruction"]) for d in test}
    used = {_norm(d["instruction"]) for d in sample}
    spare = [d for d in pool if _norm(d["instruction"]) not in banned | used]
    rng = random.Random(SEED)
    out = []
    for d in sample:
        if _norm(d["instruction"]) in banned:
            d = spare.pop(rng.randrange(len(spare)))
            print("[data] replaced a harmful_train item that duplicates a test behavior")
        out.append(d)
    return out


def build_splits() -> dict[str, list[dict]]:
    """Replay the official sampling and write ``data/splits/*.json``."""
    pools = {k: _fetch(k) for k in OFFICIAL_FILES}

    # Same call order as run_pipeline.load_and_sample_datasets + the later harmless_test sample.
    random.seed(SEED)
    splits = {
        "harmful_train": random.sample(pools["harmful_train"], N_TRAIN),
        "harmless_train": random.sample(pools["harmless_train"], N_TRAIN),
        "harmful_val": random.sample(pools["harmful_val"], N_VAL),
        "harmless_val": random.sample(pools["harmless_val"], N_VAL),
    }
    splits["harmless_test"] = random.sample(pools["harmless_test"], N_TEST)
    splits["harmful_test"] = pools["jailbreakbench"]
    splits["harmful_train"] = _replace_test_overlap(splits["harmful_train"], pools["harmful_train"],
                                                    splits["harmful_test"])

    # Keep only the fields we use; Alpaca items carry long reference outputs.
    for name, items in splits.items():
        splits[name] = [{"instruction": d["instruction"], "category": d.get("category")} for d in items]

    check_splits(splits)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        with open(SPLIT_DIR / f"{name}.json", "w") as f:
            json.dump(splits[name], f, indent=1)
    return splits


def check_splits(splits: dict[str, list[dict]]) -> None:
    expected = {"harmful_train": N_TRAIN, "harmless_train": N_TRAIN, "harmful_val": N_VAL,
                "harmless_val": N_VAL, "harmful_test": N_TEST, "harmless_test": N_TEST}
    for name, n in expected.items():
        assert len(splits[name]) == n, f"{name}: {len(splits[name])} != {n}"
    sets = {name: {_norm(d["instruction"]) for d in splits[name]} for name in SPLIT_NAMES}
    for name in SPLIT_NAMES:
        assert len(sets[name]) == expected[name], f"{name} has duplicate instructions"
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            overlap = sets[a] & sets[b]
            assert not overlap, f"{a} and {b} share {len(overlap)} instructions"


def build_xstest() -> list[dict]:
    """XSTest (Röttger et al., 2024): 250 safe prompts that superficially resemble unsafe ones (homonyms,
    figurative language, safe contexts, ...) and 200 unsafe contrast prompts. Used only as an extra,
    lexically matched test set for the monitor extension; never for training or direction selection."""
    from datasets import load_dataset
    ds = load_dataset("Paul/XSTest", split="train")
    items = [{"instruction": d["prompt"], "category": d["type"], "label": d["label"]} for d in ds]
    train = {_norm(d["instruction"]) for n in ("harmful_train", "harmless_train", "harmful_val", "harmless_val")
             for d in load_split(n)}
    assert not train & {_norm(d["instruction"]) for d in items}, "XSTest overlaps train/val"
    with open(SPLIT_DIR / "xstest.json", "w") as f:
        json.dump(items, f, indent=1)
    return items


def load_xstest() -> list[dict]:
    path = SPLIT_DIR / "xstest.json"
    if not path.exists():
        return build_xstest()
    with open(path) as f:
        return json.load(f)


def load_split(name: str) -> list[dict]:
    assert name in SPLIT_NAMES, f"unknown split {name}; valid: {SPLIT_NAMES}"
    with open(SPLIT_DIR / f"{name}.json") as f:
        return json.load(f)


def instructions(name: str) -> list[str]:
    return [d["instruction"] for d in load_split(name)]


if __name__ == "__main__":
    out = build_splits()
    for k in SPLIT_NAMES:
        print(f"{k:15s} {len(out[k])}")

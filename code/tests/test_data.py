from refusal import data


def test_split_sizes_and_disjoint():
    splits = {name: data.load_split(name) for name in data.SPLIT_NAMES}
    data.check_splits(splits)


def test_harmful_test_is_jailbreakbench():
    cats = {d["category"] for d in data.load_split("harmful_test")}
    assert len(cats) == 10

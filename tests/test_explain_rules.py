"""A tree as rules in words (rotten_rl/explain/rules.py) and the observation groups: plain Python."""

from rotten_rl.explain.groups import GROUPS, group_slices
from rotten_rl.explain.rules import tree_to_rules


def test_groups_cover_the_observation():
    assert sum(n for _, n in GROUPS) == 1079
    sl = group_slices(808)
    assert sl[0] == ("tamaño de mano", 0, 7) and sl[-1][2] == 808
    assert [e for _, _, e in group_slices(1079)][-1] == 1079


def test_tree_to_rules():
    # node 0: trumps <= 1.5 ? node 1 : node 2; node 1: last <= 0.5 ? leaf 0 : leaf 0 (merged);
    # node 2: trumps <= 2.5 ? leaf 1 : leaf 2.
    left = [1, 3, 5, -1, -1, -1, -1]
    right = [2, 4, 6, -1, -1, -1, -1]
    feature = [0, 1, 0, -2, -2, -2, -2]
    threshold = [1.5, 0.5, 2.5, 0, 0, 0, 0]
    label = [0, 0, 1, 0, 0, 1, 2]
    rules = tree_to_rules(left, right, feature, threshold, label, ["triunfos", "es el último en cantar"],
                          binary={"es el último en cantar"})
    assert rules == ["Si triunfos: 1 o menos: canta 0.", "Si triunfos: 2: canta 1.",
                     "Si triunfos: 3 o más: canta 2."]


def test_binary_and_ranges():
    left, right = [1, -1, 3, -1, -1], [2, -1, 4, -1, -1]
    feature, threshold = [1, -2, 0, -2, -2], [0.5, 0, 3.5, 0, 0]
    label = [0, 0, 1, 1, 3]
    rules = tree_to_rules(left, right, feature, threshold, label, ["triunfos", "es el último en cantar"],
                          binary={"es el último en cantar"})
    assert rules == ["Si no es el último en cantar: canta 0.",
                     "Si triunfos: 3 o menos, es el último en cantar: canta 1.",
                     "Si triunfos: 4 o más, es el último en cantar: canta 3."]

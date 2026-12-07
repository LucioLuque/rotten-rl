"""
rotten_rl/explain/rules.py  —  A decision tree (sklearn) as rules in Spanish, for the bids in words
(scripts/explain/probes.py writes them to data/agents/<n>p/bid_rules.json; play.py shows them).

Leaves of the same parent that bid the same are merged, the conditions on each feature along a path are
joined into one range of whole numbers ("2 o más", "entre 1 y 3"), and yes/no features read as words
("es el último en cantar" / "no es el último en cantar"). Plain Python.
"""

from __future__ import annotations

import math


def _leaves(left, right, feature, threshold, label, node=0, path=()):
    """[(path, label)] of the tree below `node`, merging two leaves with the same label."""
    if left[node] < 0:
        return [(path, label[node])]
    f, t = feature[node], threshold[node]
    a = _leaves(left, right, feature, threshold, label, left[node], path + ((f, "le", t),))
    b = _leaves(left, right, feature, threshold, label, right[node], path + ((f, "gt", t),))
    if len(a) == 1 and len(b) == 1 and a[0][1] == b[0][1]:
        return [(path, a[0][1])]
    return a + b


NEGATIONS = {"ronda sin triunfo": "ronda con triunfo"}


def _condition(name, lo, hi, binary):
    """The condition lo <= x <= hi (whole numbers, None = open) in words."""
    if binary:
        return name if lo == 1 else NEGATIONS.get(name, f"no {name}") if hi == 0 else None
    if lo is not None and hi is not None:
        return f"{name}: {lo}" if lo == hi else f"{name}: entre {lo} y {hi}"
    if lo is not None:
        return f"{name}: {lo} o más"
    if hi is not None:
        return f"{name}: {hi} o menos" if hi > 0 else f"{name}: 0"
    return None


def tree_to_rules(left, right, feature, threshold, label, names, binary=()):
    """Rules ["si <condiciones>: canta <x>.", ...] of a tree given by its arrays (sklearn's tree_:
    children_left, children_right, feature, threshold; `label` = the bid of each node). Features of
    whole numbers; those in `binary` are yes/no."""
    rules = []
    for path, bid in _leaves(list(left), list(right), list(feature), list(threshold), list(label)):
        bounds = {}
        for f, op, t in path:
            lo, hi = bounds.get(f, (None, None))
            if op == "le":
                v = math.floor(t)
                hi = v if hi is None else min(hi, v)
            else:
                v = math.floor(t) + 1
                lo = v if lo is None else max(lo, v)
            bounds[f] = (lo, hi)
        conds = [c for f, (lo, hi) in sorted(bounds.items())
                 if (c := _condition(names[f], lo, hi, names[f] in binary))]
        when = ", ".join(conds) if conds else "siempre"
        rules.append(f"Si {when}: canta {bid}.")
    return rules

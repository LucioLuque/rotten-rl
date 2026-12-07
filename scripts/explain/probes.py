"""
scripts/explain/probes.py  —  What the network knows inside, what it looks at, and its bids as rules
(stage I, levels 3 and 4; docs/explain/README.md).

From the decisions of scripts/explain/collect.py (observations and what was true), with the network as
plain numpy (a small MLP with ReLU):
  1. Probes (level 3): linear models that read a concept from the network's hidden layers, on matches
     not used to fit them. Each against two controls: the same model on the raw observation, and on the
     layers of a network with random weights (what any big random projection gives). A concept the
     hidden layers give better than both is something the network computes.
  2. What it looks at (level 4): each group of the observation replaced by the same group of another
     decision of the same phase drawn at random (the information scrambled; setting it to zero instead would also move
     inputs that never change, like the number of players, out of anything the network saw), and how
     much the network's choice changes (total variation between the two distributions over the legal
     actions, and how often its top action changes), for bids and cards.
  3. Bids as rules: a decision tree that imitates the network's bid from a few features of the hand
     (sklearn), how often it agrees with the network, and its rules in words.
With --agent_dir (data/agents/<n>p), also writes there what play.py --explain uses: obs_mean.npz (the
mean observation of bids and of cards, the reference of "what weighed" in one decision) and
bid_rules.json (the rules of the depth-3 tree and how often they agree with the network).

Runs anywhere (numpy, torch only to read the policy, scikit-learn):
    python scripts/explain/probes.py --data runs/lab/.../decisions_3p.npz --run data/agents/3p \
        --out runs/lab/labo-s004-14/explain/probes_3p.md
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from rotten_rl.explain.groups import group_slices  # noqa: E402
from rotten_rl.explain.rules import tree_to_rules  # noqa: E402
from rotten_rl.tournament_report import policy_file  # noqa: E402

BID_OFFSET = 52
CONCEPTS = [
    # (key, name, kind, which decisions)
    ("need", "bazas que le faltan (≤ -1, 0, 1, 2 o más)", "class", "card"),
    ("my_trumps", "cuántos triunfos tiene", "reg", "trump"),
    ("top_trump", "tiene el triunfo más alto que queda", "bin", "trump"),
    ("rival_without_trump", "algún rival no tiene triunfo (oculto)", "bin", "trump"),
    ("next_has_trump_ace", "el siguiente tiene el as de triunfo (oculto)", "bin", "trump"),
    ("made", "va a cumplir el canto (futuro)", "bin", "card"),
]


def load_policy(run):
    path, _, _ = policy_file(os.path.expanduser(run))
    sd = torch.load(path, map_location="cpu")
    ws = [v.numpy() for k, v in sd.items() if k.endswith("weight")]
    bs = [v.numpy() for k, v in sd.items() if k.endswith("bias")]
    return [(w.T.astype(np.float32), b.astype(np.float32)) for w, b in zip(ws, bs)]


def random_like(params, seed=123):
    rng = np.random.RandomState(seed)
    out = []
    for w, b in params:
        bound = 1.0 / np.sqrt(w.shape[0])
        out.append((rng.uniform(-bound, bound, w.shape).astype(np.float32),
                    rng.uniform(-bound, bound, b.shape).astype(np.float32)))
    return out


def forward(params, x):
    """Hidden layers and the logits of the MLP."""
    hidden = []
    for w, b in params[:-1]:
        x = np.maximum(x @ w + b, 0.0)
        hidden.append(x)
    w, b = params[-1]
    return hidden, x @ w + b


def masked_softmax(logits, legal):
    z = np.where(legal, logits, -1e9)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z) * legal
    return e / e.sum(axis=1, keepdims=True)


def probe(x_train, y_train, x_test, y_test, kind):
    sc = StandardScaler().fit(x_train)
    a, b = sc.transform(x_train), sc.transform(x_test)
    if kind == "reg":
        m = Ridge(alpha=10.0).fit(a, y_train)
        return r2_score(y_test, m.predict(b))
    m = LogisticRegression(max_iter=300, C=0.1).fit(a, y_train)
    if kind == "bin":
        return roc_auc_score(y_test, m.predict_proba(b)[:, 1])
    return balanced_accuracy_score(y_test, m.predict(b))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True, help="the network that played (run or data/agents/<n>p)")
    p.add_argument("--probe_rows", type=int, default=40000, help="decisions used by the probes (at most)")
    p.add_argument("--out", required=True)
    p.add_argument("--agent_dir", default=None, help="write obs_mean.npz and bid_rules.json here")
    a = p.parse_args()
    d = np.load(a.data)
    params = load_policy(a.run)
    obs = d["obs"].astype(np.float32)
    size = params[0][0].shape[0]
    obs = obs[:, :size]
    n = int(d["n"][0])
    rng = np.random.RandomState(0)
    lines = [f"# Qué sabe la red, qué mira y cómo canta ({n} jugadores, {d['run']})", "",
             f"{len(obs)} decisiones de {d['match'].max() + 1} partidas de la red contra sí misma "
             "(`scripts/explain/collect.py`). Lo que se mide se ajusta con el 80 % de las partidas y se "
             "evalúa con el resto.", ""]

    # ---- 1. Probes -------------------------------------------------------------------------------
    hidden, logits = forward(params, obs)
    hidden_r, _ = forward(random_like(params), obs)
    test_match = d["match"] >= int(0.8 * (d["match"].max() + 1))
    card = d["phase"] == 1
    trump = d["trump"] < 4
    which = {"card": card, "trump": trump, "all": np.ones(len(obs), bool)}
    sources = [("observación", obs), *[(f"capa {i + 1}", h) for i, h in enumerate(hidden)],
               *[(f"capa {i + 1} al azar", h) for i, h in enumerate(hidden_r)]]
    lines += ["## 1. Qué sabe adentro (sondas)", "",
              "Un modelo lineal lee el concepto de cada fuente. Medida: AUC (0,5 = adivinar, 1 = "
              "perfecto) para sí/no, R² para cantidades, precisión balanceada para clases.", "",
              "| concepto | medida | " + " | ".join(s for s, _ in sources) + " |",
              "|---|---|" + "---|" * len(sources)]
    for key, name, kind, subset in CONCEPTS:
        sel = which[subset].copy()
        y = d[key].astype(np.float32 if kind == "reg" else np.int64)
        if key == "need":
            sel &= d["need"] > -50
            y = np.clip(d["need"], -1, 2) + 1
        idx = np.flatnonzero(sel)
        if len(idx) > a.probe_rows:
            idx = np.sort(rng.choice(idx, a.probe_rows, replace=False))
        tr, te = idx[~test_match[idx]], idx[test_match[idx]]
        if len(np.unique(y[tr])) < 2 or len(te) < 50:
            continue
        cells = [probe(x[tr], y[tr], x[te], y[te], kind) for _, x in sources]
        measure = {"reg": "R²", "bin": "AUC", "class": "prec. bal."}[kind]
        lines.append(f"| {name} | {measure} | " + " | ".join(f"{c:.2f}".replace(".", ",") for c in cells) + " |")
    lines.append("")

    # ---- 2. What it looks at (occlusion) ---------------------------------------------------------
    legal = d["legal"]
    sample = np.sort(rng.choice(len(obs), min(len(obs), 20000), replace=False))
    x, lg = obs[sample], legal[sample]
    base = masked_softmax(forward(params, x)[1], lg)
    top = base.argmax(axis=1)
    phase = d["phase"][sample]
    lines += ["## 2. Qué mira (cada grupo de datos de la entrada, mezclado)", "",
              "Cuánto cambia la decisión de la red si un grupo de la observación se reemplaza por el de "
              "otra decisión al azar de la misma fase (lo que es siempre igual no cuenta): "
              "distancia total entre las dos distribuciones sobre las opciones legales (0 = nada, 1 = "
              "todo) y cuántas veces cambia su opción preferida.", "",
              "| grupo | canto: distancia | canto: cambia | carta: distancia | carta: cambia |",
              "|---|---|---|---|---|"]
    rows = []
    other = np.arange(len(x))                       # another decision of the same phase
    for ph in (0, 1):
        idx = np.flatnonzero(phase == ph)
        other[idx] = rng.permutation(idx)
    for gname, start, end in group_slices(size):
        xo = x.copy()
        xo[:, start:end] = x[other, start:end]
        q = masked_softmax(forward(params, xo)[1], lg)
        tv = 0.5 * np.abs(q - base).sum(axis=1)
        changed = q.argmax(axis=1) != top
        rows.append((gname, *[f(m) for m in (phase == 0, phase == 1) for f in
                              (lambda m: tv[m].mean(), lambda m: changed[m].mean())]))
    for r in sorted(rows, key=lambda r: -(r[1] + r[3])):
        lines.append(f"| {r[0]} | {r[1]:.2f} | {100 * r[2]:.0f} % | {r[3]:.2f} | {100 * r[4]:.0f} % |"
                     .replace(".", ","))
    lines.append("")

    # ---- 3. Bids as rules ------------------------------------------------------------------------
    bidding = np.flatnonzero(d["phase"] == 0)
    hand = d["hand"][bidding].reshape(-1, 4, 13)
    tr_suit = d["trump"][bidding]
    rank = np.arange(13)
    has_t = tr_suit < 4
    ts = np.where(has_t, tr_suit, 0)
    trumps = np.where(has_t, hand[np.arange(len(bidding)), ts].sum(axis=1), 0)
    trump_honours = np.where(has_t, hand[np.arange(len(bidding)), ts][:, 10:].sum(axis=1), 0)
    other = hand.copy()
    other[np.arange(len(bidding)), ts] &= ~has_t[:, None]
    feats = {
        "cartas en la mano": d["h"][bidding],
        "triunfos": trumps,
        "triunfos Q, K o A": trump_honours,
        "ases fuera del triunfo": other[:, :, 12].sum(axis=1),
        "reyes fuera del triunfo": other[:, :, 11].sum(axis=1),
        "palo más largo": hand.sum(axis=2).max(axis=1),
        "palos que no tiene": (hand.sum(axis=2) == 0).sum(axis=1),
        "ronda sin triunfo": (~has_t).astype(int),
        "ya cantaron": d["bids_made"][bidding],
        "suma de lo cantado": d["sum_bids"][bidding],
        "es el último en cantar": (d["bids_made"][bidding] == n - 1).astype(int),
    }
    names = list(feats)
    X = np.stack([feats[k] for k in names], axis=1)
    y = d["action"][bidding] - BID_OFFSET
    te = test_match[bidding]
    lines += ["## 3. Cómo canta, en reglas (árbol de decisión que imita a la red)", "",
              f"{len(bidding)} cantos. Rasgos de la mano y de la mesa: " + ", ".join(names) + ".", "",
              "| profundidad | hojas | igual a la red | a 1 o menos |", "|---|---|---|---|"]
    trees = {}
    for depth in (2, 3, 4, 6, 8):
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=100, random_state=0).fit(X[~te], y[~te])
        pred = t.predict(X[te])
        trees[depth] = t
        lines.append(f"| {depth} | {t.get_n_leaves()} | {100 * (pred == y[te]).mean():.0f} % | "
                     f"{100 * (np.abs(pred - y[te]) <= 1).mean():.0f} % |")
    t = trees[3].tree_
    label = trees[3].classes_[t.value[:, 0, :].argmax(axis=1)]
    rules = tree_to_rules(t.children_left, t.children_right, t.feature, t.threshold,
                          [int(v) for v in label], names,
                          binary={"ronda sin triunfo", "es el último en cantar"})
    pred3 = trees[3].predict(X[te])
    agree, within = float((pred3 == y[te]).mean()), float((np.abs(pred3 - y[te]) <= 1).mean())
    lines += ["", "Reglas del árbol de profundidad 3:", ""] + [f"- {r}" for r in rules] + [""]
    if a.agent_dir:
        import json
        means = {ph: obs[d["phase"] == i].mean(axis=0).astype(np.float32)
                 for i, ph in enumerate(("bid", "card"))}
        np.savez(os.path.join(a.agent_dir, "obs_mean.npz"), **means)
        with open(os.path.join(a.agent_dir, "bid_rules.json"), "w") as f:
            json.dump(dict(players=n, depth=3, agree=agree, within_one=within, rules=rules), f,
                      ensure_ascii=False, indent=1)
    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or ".", exist_ok=True)
    with open(os.path.expanduser(a.out), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

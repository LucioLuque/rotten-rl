"""
scripts/explain/check.py  —  Are the explanations reliable? (stage I, docs/explain/README.md)

The network plays whole matches in every seat (JAX engine, formats as in training). At some of its
decisions with more than one option, the explanation (rotten_rl/explain/core.explain) is computed twice
with different deals, and the real match goes on. Measured:
  - stability: the two explanations agree on the best option, on the first decisive feature, and how
    much the value of the chosen option moves;
  - calibration: the chance of making the bid the explanation gives the chosen option, against whether
    the player made it in the real round (by bins);
  - agreement: how often the network's choice is the simulated best, by phase.

    python scripts/explain/check.py --run ~/scratch/runs/w30_... --players 3 --matches 20 \
        --out ~/scratch/explain/check_3p.md
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import jax
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from rotten_rl.explain.core import explain  # noqa: E402
from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.jax_engine.ppo import from_torch_state_dict  # noqa: E402
from rotten_rl.search.agent import recipe  # noqa: E402
from rotten_rl.search.policy import greedy_action  # noqa: E402
from rotten_rl.tournament_report import policy_file  # noqa: E402

BINS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--run", required=True)
    p.add_argument("--players", type=int, required=True)
    p.add_argument("--matches", type=int, default=20)
    p.add_argument("--every", type=int, default=2, help="explain one of every k decisions with options")
    p.add_argument("--deals", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    path, _, name = policy_file(os.path.expanduser(a.run))
    params = from_torch_state_dict(torch.load(path, map_location="cpu"))
    n = a.players
    temperature = recipe(n)[2]
    step = jax.jit(lambda st, ac: jg.step(st, ac, "raw"))
    greedy = jax.jit(lambda st: greedy_action(params, st))
    key = jax.random.PRNGKey(a.seed)
    rows, pending = [], []
    t0 = time.perf_counter()
    for m in range(a.matches):
        key, k = jax.random.split(key)
        s = jg.format_game(k, n)
        i = 0
        while not bool(jg.is_terminal(s)):
            legal = np.flatnonzero(np.asarray(jg.legal_mask(s)))
            if len(legal) > 1:
                if i % a.every == 0:
                    key, k1, k2 = jax.random.split(key, 3)
                    e1 = explain(params, s, k1, a.deals, temperature)
                    e2 = explain(params, s, k2, a.deals, temperature)
                    v1 = {o["action"]: o for o in e1["options"]}
                    v2 = {o["action"]: o for o in e2["options"]}
                    c = e1["choice"]
                    f1 = e1["decisive"][0] if e1["decisive"] else None
                    f2 = e2["decisive"][0] if e2["decisive"] else None
                    key_f = (lambda f: None if f is None else (f["kind"], f["rival"], f["suit"], f["rank"]))
                    rows.append(dict(
                        phase=e1["phase"], best_same=e1["options"][0]["action"] == e2["options"][0]["action"],
                        clear=abs(e1["options"][0]["value"] - e1["options"][1]["value"]) > 2 * max(e1["se"], 0.05),
                        dvalue=abs(v1[c]["value"] - v2[c]["value"]),
                        dmade=abs(v1[c]["made"] - v2[c]["made"]),
                        feat_same=(f1 is not None and f2 is not None and key_f(f1) == key_f(f2)),
                        feat_suit=(f1 is not None and f2 is not None and f1["suit"] == f2["suit"]),
                        feat_top3=(f1 is not None and key_f(f1) in [key_f(g) for g in e2["decisive"]]),
                        has_feat=f1 is not None,
                        net_is_best=c == e1["options"][0]["action"],
                        p_made=0.5 * (v1[c]["made"] + v2[c]["made"]), made=None))
                    pending.append((len(rows) - 1, int(s.current)))
                i += 1
            before = int(s.round_ptr)
            s, r = step(s, greedy(s))
            if int(s.round_ptr) != before or bool(jg.is_terminal(s)):     # the round closed
                points = np.asarray(r) * jg.ROUND_SCORE_NORM
                for row, player in pending:
                    rows[row]["made"] = bool(points[player] >= 10)
                pending = []
        print(f"partida {m + 1}/{a.matches}: {len(rows)} decisiones ({time.perf_counter() - t0:.0f} s)",
              flush=True)

    rows = [r for r in rows if r["made"] is not None]
    out = [f"# ¿Las explicaciones son confiables? ({n} jugadores, {name})", "",
           f"{a.matches} partidas de la red contra sí misma; {len(rows)} decisiones explicadas dos veces "
           f"con repartos distintos ({a.deals} cada vez, temperatura {temperature:g}).", "",
           "## Estabilidad", "",
           "| | canto | carta | todas |", "|---|---|---|---|"]

    def stat(f, rs):
        return f(rs) if rs else float("nan")

    def by_phase(f, fmt):
        parts = [stat(f, [r for r in rows if r["phase"] == ph]) for ph in ("bid", "card")]
        return " | ".join(fmt(x) for x in parts + [stat(f, rows)])

    pct = lambda x: f"{100 * x:.0f} %"      # noqa: E731
    num = lambda x: f"{x:.2f}".replace(".", ",")      # noqa: E731
    out.append("| decisiones | " + by_phase(len, lambda x: f"{x:.0f}") + " |")
    out.append("| misma mejor opción | " + by_phase(lambda rs: np.mean([r["best_same"] for r in rs]), pct) + " |")
    out.append("| misma mejor opción, cuando la diferencia es clara | " + by_phase(
        lambda rs: np.mean([r["best_same"] for r in rs if r["clear"]]) if any(r["clear"] for r in rs) else float("nan"), pct) + " |")
    out.append("| diferencia media en el valor de la elegida (puntos) | " + by_phase(lambda rs: np.mean([r["dvalue"] for r in rs]), num) + " |")
    out.append("| diferencia media en la prob. de cumplir | " + by_phase(lambda rs: np.mean([r["dmade"] for r in rs]), pct) + " |")
    out.append("| tiene un motivo claro | " + by_phase(lambda rs: np.mean([r["has_feat"] for r in rs]), pct) + " |")
    out.append("| mismo primer motivo (cuando hay) | " + by_phase(
        lambda rs: np.mean([r["feat_same"] for r in rs if r["has_feat"]]) if any(r["has_feat"] for r in rs) else float("nan"), pct) + " |")
    out.append("| primer motivo del mismo palo (cuando hay) | " + by_phase(
        lambda rs: np.mean([r["feat_suit"] for r in rs if r["has_feat"]]) if any(r["has_feat"] for r in rs) else float("nan"), pct) + " |")
    out.append("| primer motivo entre los 3 del otro cálculo (cuando hay) | " + by_phase(
        lambda rs: np.mean([r["feat_top3"] for r in rs if r["has_feat"]]) if any(r["has_feat"] for r in rs) else float("nan"), pct) + " |")
    out.append("| la red elige la mejor según la simulación | " + by_phase(lambda rs: np.mean([r["net_is_best"] for r in rs]), pct) + " |")
    out += ["", "## Calibración de \"cumple X %\" (la opción elegida, contra la ronda real)", "",
            "| dice | decisiones | cumplió de verdad |", "|---|---|---|"]
    p_made = np.array([r["p_made"] for r in rows])
    made = np.array([r["made"] for r in rows])
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = (p_made >= lo) & (p_made < hi)
        if sel.sum():
            out.append(f"| {round(100 * lo)}–{min(round(100 * hi), 100)} % (media {pct(p_made[sel].mean())}) "
                       f"| {sel.sum()} | {pct(made[sel].mean())} |")
    brier = float(np.mean((p_made - made) ** 2))
    out += ["", f"Brier: {num(brier)} (0 = perfecto; decir siempre la tasa media daría "
            f"{num(float(made.mean() * (1 - made.mean())))}).", "",
            f"({time.perf_counter() - t0:.0f} s)"]
    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or ".", exist_ok=True)
    with open(os.path.expanduser(a.out), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

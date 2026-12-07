"""
scripts/explain/demo.py  —  Explanations of a match, written to markdown (stage I, docs/explain/).

The network plays a whole match in every seat (JAX engine, a format drawn as in training); for some of
its decisions with more than one option, the explanation (rotten_rl/explain/) in words.

    python scripts/explain/demo.py --run ~/scratch/runs/w30_... --players 3 --decisions 12 \
        --out ~/scratch/explain/demo_3p.md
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
from rotten_rl.explain.critic import load_value  # noqa: E402
from rotten_rl.explain.text import describe  # noqa: E402
from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.jax_engine.ppo import from_torch_state_dict  # noqa: E402
from rotten_rl.search.agent import recipe  # noqa: E402
from rotten_rl.search.policy import greedy_action  # noqa: E402
from rotten_rl.tournament_report import policy_file  # noqa: E402

NAMES = ["Vos", "Ana", "Beto", "Caro", "Dani", "Eze", "Fito"]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--run", required=True)
    p.add_argument("--players", type=int, required=True)
    p.add_argument("--decisions", type=int, default=12, help="decisions to explain")
    p.add_argument("--deals", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--agent_dir", default=None,
                   help="data/agents/<n>p with obs_mean.npz, to show what weighed in each decision")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    path, _, name = policy_file(os.path.expanduser(a.run))
    params = from_torch_state_dict(torch.load(path, map_location="cpu"))
    value = load_value(a.run)
    obs_mean = None
    if a.agent_dir:
        from rotten_rl.explain.live import load_agent_files
        obs_mean = load_agent_files(a.agent_dir)[0]
    n = a.players
    temperature = recipe(n)[2]
    key = jax.random.PRNGKey(a.seed)
    s = jg.format_game(key, n)
    step = jax.jit(jg.step)
    greedy = jax.jit(lambda st: greedy_action(params, st))
    # Spread the explained decisions over the match: every k-th decision with options.
    total = int(jg.num_rounds(s)) * n * 4
    every = max(total // a.decisions, 1)
    out = [f"# Explicaciones de una partida ({n} jugadores, {name})", "",
           f"La red juega en todos los asientos; {a.deals} repartos por explicación, temperatura "
           f"{temperature:g}. Valores en puntos de la ronda sobre el promedio de los rivales.", ""]
    done = i = 0
    t0 = time.perf_counter()
    while not bool(jg.is_terminal(s)) and done < a.decisions:
        legal = np.flatnonzero(np.asarray(jg.legal_mask(s)))
        if len(legal) > 1:
            if i % every == 0:
                key, k = jax.random.split(key)
                e = explain(params, s, k, num_deals=a.deals, temperature=temperature, value_params=value,
                            obs_mean=obs_mean)
                out += [f"## Ronda {int(s.round_ptr) + 1}", "", "```", *describe(e, NAMES), "```", ""]
                done += 1
            i += 1
        s, _ = step(s, greedy(s))
    out.append(f"({time.perf_counter() - t0:.0f} s)")
    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or ".", exist_ok=True)
    with open(os.path.expanduser(a.out), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

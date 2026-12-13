"""
scripts/search_train/generate.py  —  Decisions of PIMC to teach the network (training with the search;
docs/search_train/README.md).

The network plays whole matches against itself (JAX engine, formats as in training). At every decision
of every seat, PIMC (pimc.decide: the network's action unless it finds a better one with a margin)
computes its action. Saved per decision: the observation the network saw, the legal actions, the
network's action and PIMC's. The matches go on with the network's action, so the states are the ones the
network reaches.

    python scripts/search_train/generate.py --run ~/scratch/runs/w30_... --players 3 --matches 2000 \
        --samples 1024 --out ~/scratch/search_train/data_3p_a.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.jax_engine.ppo import from_torch_state_dict, match_length  # noqa: E402
from rotten_rl.search import pimc  # noqa: E402
from rotten_rl.search.agent import recipe  # noqa: E402
from rotten_rl.search.policy import greedy_action, observation  # noqa: E402
from rotten_rl.tournament_report import policy_file  # noqa: E402

CHUNK_ROLLOUTS = 2 ** 19          # rollout states per chunk of matches (memory)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--run", required=True)
    p.add_argument("--players", type=int, required=True)
    p.add_argument("--matches", type=int, default=1000)
    p.add_argument("--samples", type=int, default=1024, help="fresh deals per PIMC decision")
    p.add_argument("--z", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=None, help="default: the recipe's")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--runs_dir", default=None, help="ignored (run_queue passes it)")
    p.add_argument("--run_name", default=None, help="ignored (run_queue passes it)")
    p.add_argument("--stop_at", default=None, help="ignored (run_queue passes it)")
    a = p.parse_args()
    path, _, name = policy_file(os.path.expanduser(a.run))
    params = from_torch_state_dict(torch.load(path, map_location="cpu"))
    n = a.players
    temperature = recipe(n)[2] if a.temperature is None else a.temperature
    T = match_length(n, True)

    def one_step(state, k):
        live = ~jg.is_terminal(state)
        a_net = greedy_action(params, state)
        a_pimc, info = pimc.decide(params, state, k, a.samples, infer="history", z=a.z,
                                   temperature=temperature, sampler="constrained")
        rec = dict(live=live, obs=observation(params, state, state.current).astype(jnp.float16),
                   legal=jg.legal_mask(state), net=a_net, pimc=a_pimc, gain=info["gain"],
                   se=info["se"], phase=state.phase, h=jg.hand_size(state))
        state, _ = jg.step(state, a_net)
        return state, rec

    def match(k):
        k_deal, k_run = jax.random.split(k)
        s = jg.format_game(k_deal, n)
        _, rec = jax.lax.scan(one_step, s, jax.random.split(k_run, T))
        return rec

    f = jax.jit(jax.vmap(match))
    keys = jax.random.split(jax.random.PRNGKey(a.seed), a.matches)
    chunk = max(1, CHUNK_ROLLOUTS // (a.samples * pimc.MAX_LEGAL))
    parts, t0 = [], time.perf_counter()
    for i in range(0, a.matches, chunk):
        rec = jax.tree_util.tree_map(np.asarray, f(keys[i:i + chunk]))
        live = rec["live"].reshape(-1)
        parts.append({k: v.reshape((-1,) + v.shape[2:])[live] for k, v in rec.items() if k != "live"}
                     | {"match": np.repeat(np.arange(i, i + rec["live"].shape[0]), T)[live]})
        done = min(i + chunk, a.matches)
        print(f"{done}/{a.matches} partidas, {sum(len(q['net']) for q in parts)} decisiones "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)
    data = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    changed = data["net"] != data["pimc"]
    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or ".", exist_ok=True)
    np.savez_compressed(os.path.expanduser(a.out), run=name, players=n, samples=a.samples, **data)
    print(f"{len(changed)} decisiones, PIMC cambia {100 * changed.mean():.1f} % "
          f"(cantos {100 * changed[data['phase'] == 0].mean():.1f} %, cartas "
          f"{100 * changed[data['phase'] == 1].mean():.1f} %); {a.out} "
          f"({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()

"""
scripts/explain/collect.py  —  Decisions of the network for probes, attributions and the bid tree
(stage I, levels 3 and 4; docs/explain/README.md).

The network plays whole matches against itself (JAX engine, formats as in training). For every decision
of every seat it saves the observation the network saw and what is true at that moment (from the
whole state, also what the player cannot see), plus how the round ended for that player. The analysis
(scripts/explain/probes.py) runs anywhere with numpy: the network is a small MLP.

    python scripts/explain/collect.py --run ~/scratch/runs/w30_... --players 3 --matches 300 \
        --out ~/scratch/explain/decisions_3p.npz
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
from rotten_rl.jax_engine.ppo import from_torch_state_dict  # noqa: E402
from rotten_rl.search.policy import greedy_action, observation  # noqa: E402
from rotten_rl.tournament_report import policy_file  # noqa: E402


def facts(state):
    """What is true at the current decision (numpy): the player's hand and its view, and hidden facts."""
    p = int(state.current)
    n = state.hands.shape[0]
    hands = np.asarray(state.hands)
    trump = int(jg.trump_suit(state))
    played = np.asarray(state.played_by) >= 0
    bids = np.asarray(state.bids)
    tricks = np.asarray(state.tricks_won)
    mine = hands[p]
    suit = np.arange(52) // 13
    unseen = ~mine & ~played
    unseen[int(state.trump_card)] = False
    has_trump = trump < 4
    my_trumps = mine & (suit == trump) if has_trump else np.zeros(52, bool)
    unseen_trumps = unseen & (suit == trump) if has_trump else np.zeros(52, bool)
    top_trump = bool(has_trump and my_trumps.any()
                     and (not unseen_trumps.any() or np.flatnonzero(my_trumps).max() > np.flatnonzero(unseen_trumps).max()))
    rivals = [j for j in range(n) if j != p]
    rival_trumps = [int((hands[j] & (suit == trump)).sum()) if has_trump else 0 for j in rivals]
    nxt = (p + 1) % n
    return dict(player=p, n=n, phase=int(state.phase), h=int(jg.hand_size(state)), trump=trump,
                trump_card=int(state.trump_card), hand=mine.copy(),
                bid=int(bids[p]), tricks=int(tricks[p]),
                need=int(bids[p] - tricks[p]) if bids[p] >= 0 else -99,
                bids_made=int((bids >= 0).sum()), sum_bids=int(np.maximum(bids, 0).sum()),
                tricks_done=int(state.tricks_done), trick_len=int(state.trick_len),
                my_trumps=int(my_trumps.sum()), top_trump=top_trump,
                rival_without_trump=bool(has_trump and min(rival_trumps) == 0),
                next_has_trump_ace=bool(has_trump and hands[nxt][trump * 13 + 12] and nxt != p),
                round_ptr=int(state.round_ptr))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--run", required=True)
    p.add_argument("--players", type=int, required=True)
    p.add_argument("--matches", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    path, _, name = policy_file(os.path.expanduser(a.run))
    params = from_torch_state_dict(torch.load(path, map_location="cpu"))
    n = a.players
    step = jax.jit(lambda st, ac: jg.step(st, ac, "raw"))
    greedy = jax.jit(lambda st: greedy_action(params, st))
    obs_of = jax.jit(lambda st: observation(params, st, st.current))
    legal_of = jax.jit(jg.legal_mask)
    key = jax.random.PRNGKey(a.seed)
    rows, obs, legal, pending = [], [], [], []
    t0 = time.perf_counter()
    for m in range(a.matches):
        key, k = jax.random.split(key)
        s = jg.format_game(k, n)
        while not bool(jg.is_terminal(s)):
            f = facts(s)
            act = int(greedy(s))
            f.update(action=act, match=m)
            rows.append(f)
            obs.append(np.asarray(obs_of(s), np.float16))
            legal.append(np.asarray(legal_of(s)))
            pending.append(len(rows) - 1)
            before = int(s.round_ptr)
            s, r = step(s, jnp.int32(act))
            if int(s.round_ptr) != before or bool(jg.is_terminal(s)):         # the round closed
                points = np.asarray(r) * jg.ROUND_SCORE_NORM
                for i in pending:
                    rows[i]["made"] = bool(points[rows[i]["player"]] >= 10)
                    rows[i]["round_points"] = float(points[rows[i]["player"]])
                pending = []
        if (m + 1) % 25 == 0:
            print(f"partida {m + 1}/{a.matches}: {len(rows)} decisiones ({time.perf_counter() - t0:.0f} s)",
                  flush=True)
    out = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "hand"}
    out["hand"] = np.stack([r["hand"] for r in rows])
    out["obs"] = np.stack(obs)
    out["legal"] = np.stack(legal)
    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or ".", exist_ok=True)
    np.savez_compressed(os.path.expanduser(a.out), run=name, **out)
    print(f"{len(rows)} decisiones en {a.out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()

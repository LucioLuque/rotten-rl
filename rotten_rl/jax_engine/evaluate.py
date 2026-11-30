"""
rotten_rl/jax_engine/evaluate.py  —  The evaluation of rotten_rl/evaluation.py, on the device.

`evaluate(policy, opponent, ...)` plays a duplicate evaluation (as evaluation.evaluate with
`deal_seed`): num_games // n deals, each played n times with the evaluated policy in every seat and
the opponent in the others, all matches at once. The evaluated policy plays greedily (the most
probable legal action, like train.py's greedy_batch). Opponents:
  - "random":    a uniformly random legal action
  - "heuristic": `heuristic_action`, the same rules as evaluation.heuristic_opponent
  - "past":      another policy network, greedy (pass its params as `opponent_params`)
`match(agent, opponent, ...)` does the same between any two agents (networks greedy or sampling,
the heuristic, random): scripts/jax_engine/tournament.py uses it.

It returns the same dict as evaluation.evaluate (overall with standard errors over deals, by_h,
win_rate_by_seat, calibration, calibration_by_h, per_deal), so RunLogger.log_eval writes the same
CSVs. The deals are drawn by JAX from `deal_seed`, not by numpy as in evaluation.py: two agents
evaluated here with the same seed play the same cards, but the cards are not those of the pyspiel
evaluation, so the two agree only within their standard errors.
"""

from __future__ import annotations

from collections import defaultdict
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import game as jg
from .ppo import ILLEGAL, match_length, mlp

# Expected tricks per card by number of players (evaluation._BID_WEIGHTS):
#        trump_high  trump_low    A     K     Q     J   others
BID_WEIGHTS = {
    2: (1.00, 0.95, 0.69, 0.58, 0.57, 0.50, 0.23),
    3: (1.00, 0.77, 0.56, 0.45, 0.37, 0.24, 0.06),
    4: (1.00, 0.64, 0.49, 0.31, 0.22, 0.16, 0.00),
    5: (0.99, 0.53, 0.38, 0.22, 0.15, 0.08, 0.00),
    6: (0.95, 0.47, 0.34, 0.14, 0.08, 0.03, 0.00),
    7: (0.92, 0.40, 0.27, 0.12, 0.05, 0.01, 0.00),
}
RANK_J, RANK_Q, RANK_K, RANK_A = 9, 10, 11, 12                 # rank index in engine.RANKS


def heuristic_action(state):
    """evaluation.heuristic_opponent for one state. Bid the rounded sum of the cards' expected
    tricks (the legal bid closest to it, the lower one on ties); when playing, lead the highest card
    if still short of the bid, else the lowest; follow with the cheapest card that wins the trick if
    short of the bid, else with the cheapest that does not (trumps cost more than any other card).
    Ties go to the lowest action id, as Python's min/max over the sorted legal actions."""
    n = state.hands.shape[0]
    mask = jg.legal_mask(state)
    p = state.current
    trump = jg.trump_suit(state)                      # NO_TRUMP (4) in a round without trump
    is_trump = jg.SUIT_OF == trump
    rank = jg.RANK_OF

    w = jnp.asarray(BID_WEIGHTS[min(max(n, 2), 7)], jnp.float32)
    honor = jnp.select([rank == RANK_A, rank == RANK_K, rank == RANK_Q, rank == RANK_J],
                       [w[2], w[3], w[4], w[5]], w[6])
    card_w = jnp.where(is_trump, jnp.where(rank >= RANK_J, w[0], w[1]), honor)
    target = jnp.round(jnp.where(state.hands[p], card_w, 0.0).sum())    # half to even, like round()
    b = jnp.arange(8)
    bid_key = jnp.where(mask[jg.BID_OFFSET:], jnp.abs(b - target) * 16 + b, 1e9)
    bid = jg.BID_OFFSET + jnp.argmin(bid_key)

    card_mask = mask[:jg.BID_OFFSET]
    wants = state.tricks_won[p] < jnp.maximum(state.bids[p], 0)
    lead_high = jnp.argmax(jnp.where(card_mask, rank, -1))
    lead_low = jnp.argmin(jnp.where(card_mask, rank, 99))
    power = jnp.where(is_trump, 200 + rank, jnp.where(jg.SUIT_OF == state.lead_suit, 100 + rank, 0))
    best = state.trick[jg._winner(state.trick, state.lead_suit, trump)]
    beats = power > power[jnp.maximum(best, 0)]
    winners = card_mask & beats
    losers = card_mask & ~beats
    cost = is_trump * 16 + rank
    cheapest_winner = jnp.argmin(jnp.where(winners, cost, 99))
    pool = jnp.where(losers.any(), losers, card_mask)
    cheapest_other = jnp.argmin(jnp.where(pool, cost, 99))
    follow = jnp.where(wants & winners.any(), cheapest_winner, cheapest_other)
    play = jnp.where(state.lead_suit < 0, jnp.where(wants, lead_high, lead_low), follow)
    return jnp.where(state.phase == jg.BIDDING, bid, play).astype(jnp.int32)


# Kinds of agent: "greedy" (a network playing its most probable legal action), "sample" (a network
# sampling from its softmax, as PPO trains), "heuristic" and "random". Networks need params.
AGENT_KINDS = ("greedy", "sample", "heuristic", "random")


def _act(kind, params, obs, mask, states, key):
    if kind == "random":
        return jax.random.categorical(key, jnp.where(mask, 0.0, -jnp.inf)).astype(jnp.int32)
    if kind == "heuristic":
        return jax.vmap(heuristic_action)(states)
    # A network of the plain game in a match with the bid history sees only its first 808 values.
    logits = jnp.where(mask, mlp(params, obs[..., :params[0][0].shape[0]]), ILLEGAL)
    if kind == "sample":
        return jax.random.categorical(key, logits).astype(jnp.int32)
    return jnp.argmax(logits, axis=-1).astype(jnp.int32)


@partial(jax.jit, static_argnames=("num_players", "num_deals", "kind", "opponent_kind",
                                   "reward_scheme", "no_repeat_bid", "formats"))
def _play(params, opponent_params, key, deal_key, num_players, num_deals, kind, opponent_kind,
          reward_scheme, no_repeat_bid=False, formats=False):
    """Plays every evaluation match: the evaluated agent (`kind`, `params`) in one seat, the
    opponent in the others. Returns, per match: final scores [G, n], the evaluated seat's return,
    and its bid and points in each round and the hand size of each round [MAX_ROUNDS, G] (0 past the
    last round). With `formats`, each deal has its format drawn (game.format_game; no_repeat_bid
    comes from it)."""
    n = num_players
    G = num_deals * n
    deal = jnp.arange(G) // n
    seat = jnp.arange(G) % n
    deal_keys = jax.random.split(deal_key, num_deals)[deal]
    if formats:
        states = jax.vmap(lambda k: jg.format_game(k, n))(deal_keys)
    else:
        states = jax.vmap(lambda k: jg.random_game(k, n, no_repeat_bid))(deal_keys)
    step = jax.vmap(lambda s, a: jg.step(s, a, reward_scheme))
    idx = jnp.arange(G)

    R = jg.MAX_ROUNDS

    def body(carry, _):
        states, key, ret, bids_r, points_r = carry
        key, sub = jax.random.split(key)
        # Always with the bid history, the format (in the plain game, the 13-round ladder) and the
        # extra features: each network uses the first values it was trained with (808, + history,
        # + format, + extra), so networks of the plain game and of the variants can all play any
        # game. The extra part is built only if some network uses it.
        extra = any(x is not None and x[0][0].shape[-2] > jg.obs_size(True, True)
                    for x in (params, opponent_params))
        obs = jax.vmap(lambda s, p: jg.observation(s, p, True, True, extra))(states, states.current)
        mask = jax.vmap(jg.legal_mask)(states)
        mine = _act(kind, params, obs, mask, states, jax.random.fold_in(sub, 1))
        theirs = _act(opponent_kind, opponent_params, obs, mask, states, sub)
        action = jnp.where(states.current == seat, mine, theirs)
        bid = states.bids[idx, seat]
        new, rewards = step(states, action)
        points = new.scores[idx, seat] - states.scores[idx, seat]
        closed = (new.round_ptr != states.round_ptr)[:, None] & (jnp.arange(R)[None, :]
                                                                 == states.round_ptr[:, None])
        bids_r = jnp.where(closed, bid[:, None], bids_r)
        points_r = jnp.where(closed, points[:, None], points_r)
        return (new, key, ret + rewards[idx, seat], bids_r, points_r), None

    T = match_length(n, formats)
    zeros = jnp.zeros((G, R), jnp.int32)
    (end, _, ret, bids, points), _ = jax.lax.scan(body, (states, key, jnp.zeros(G), zeros, zeros),
                                                  None, length=T)
    return end.scores, ret, bids.T, points.T, end.round_h.T


def evaluate(policy, opponent, num_players, num_games, deal_seed=1234, opponent_params=None,
             key=None, reward_scheme="relative", no_repeat_bid=False, formats=False):
    """Duplicate evaluation of the greedy `policy` (JAX params) against `opponent` ("random",
    "heuristic" or "past" with `opponent_params`). Same result dict as evaluation.evaluate."""
    n = num_players
    num_deals = max(1, num_games // n)
    opponent_kind = {"random": "random", "heuristic": "heuristic", "past": "greedy"}[opponent]
    if opponent != "past":
        opponent_params = None
    return match(("greedy", policy), (opponent_kind, opponent_params), n, num_deals, deal_seed,
                 key, reward_scheme, no_repeat_bid, formats)


def match(agent, opponent, num_players, num_deals, deal_seed, key=None, reward_scheme="relative",
          no_repeat_bid=False, formats=False):
    """Duplicate evaluation between any two agents, each a (kind, params) pair (see AGENT_KINDS;
    params None for "heuristic" and "random"): `num_deals` deals, each played once with `agent` in
    every seat and `opponent` in the others. Same result dict as evaluation.evaluate. With
    `no_repeat_bid`, the matches follow that rule variant; with `formats`, each deal has its format
    drawn (formats.py)."""
    for kind, params in (agent, opponent):
        if kind not in AGENT_KINDS or (params is None) != (kind in ("heuristic", "random")):
            raise ValueError(f"bad agent: {kind} with params {params is not None}")
    key = jax.random.PRNGKey(0) if key is None else key
    scores, ret, bids, points, h = jax.device_get(_play(
        agent[1], opponent[1], key, jax.random.PRNGKey(deal_seed), num_players, num_deals,
        agent[0], opponent[0], reward_scheme, no_repeat_bid, formats))
    return summarize(np.asarray(scores), np.asarray(ret), np.asarray(bids), np.asarray(points),
                     num_players, np.asarray(h))


def summarize(scores, ret, bids, points, n, h=None):
    """The metrics of evaluation.evaluate from the played matches (match g: deal g // n, evaluated
    seat g % n; bids and points [R, G] of the evaluated seat, h [R, G] the hand size of each round,
    0 where there is no round; by default the 13-round ladder)."""
    G = scores.shape[0]
    seat = np.arange(G) % n
    deal = np.arange(G) // n
    my = scores[np.arange(G), seat]
    top = scores.max(axis=1)
    n_top = (scores == top[:, None]).sum(axis=1)
    win = np.where(my == top, 1.0 / n_top, 0.0)
    diff = my - (scores.sum(axis=1) - my) / (n - 1)
    tricks = np.where(points >= 10, (points - 10) // 2, points)        # made: 10 + 2t, else t
    ladder = (np.asarray(jg.LADDER)[:, None] * np.ones((1, G), int)) if h is None else h
    real = ladder > 0

    def pack(sel):
        e = (bids - tricks)[sel & real]
        m = max(e.size, 1)
        return {"exact_bid_rate": float((e == 0).sum() / m), "mae_bid": float(np.abs(e).sum() / m),
                "bid_bias": float(e.sum() / m), "rounds": int(e.size)}

    def per_deal(x):
        return np.bincount(deal, weights=x) / n

    def se(x):
        d = per_deal(x)
        return float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")

    calib, calib_h = defaultdict(list), defaultdict(list)
    for hh, b, t in zip(ladder[real], bids[real], tricks[real]):
        calib[int(b)].append(t)
        calib_h[(int(hh), int(b))].append(t)
    return {
        "overall": {
            "win_rate": float(win.mean()), "win_rate_se": se(win),
            "mean_score_diff": float(diff.mean()), "mean_score_diff_se": se(diff),
            "mean_return": float(ret.mean()),
            "norm_round_score": float((points / (10 + 2 * ladder))[real].mean()),
            **pack(np.ones_like(bids, bool)),
        },
        "by_h": {int(x): pack(ladder == x) for x in sorted(set(ladder[real].tolist()))},
        "win_rate_by_seat": {s: float(win[seat == s].mean()) for s in range(n)},
        "calibration": {b: float(np.mean(v)) for b, v in sorted(calib.items())},
        "calibration_by_h": {f"h{h}_b{b}": float(np.mean(v)) for (h, b), v in sorted(calib_h.items())},
        "per_deal": {"win": per_deal(win).tolist(), "diff": per_deal(diff).tolist()},
    }

"""
rotten_rl/explain/core.py  —  The numbers behind a decision (stage I, docs/explain/README.md).

For the player to move, one row per legal option (each bid or card), with:
  - what the network says: the probability it gives the option (level 1);
  - what happens with it, simulated with the same network (level 2): deals of the hidden cards that
    respect what is known, weighted by how likely they make what the others did this round (as PIMC),
    and the rest of the round played by the network after the option. From the round's points: the
    mean points over the others' mean, the player's mean points and the chance of making the bid;
  - which hidden cards decided between the chosen option and the best other one: the mean gain of the
    chosen option with and without each feature of the hidden hands (a rival holds a card; a rival,
    or some rival, holds a card of a suit from a rank up), the best few, at most one per suit.

It works with the network alone. When PIMC played (rotten_rl/search/agent.py), the same numbers are
its own accounts (same deals and weights) and its particles can be passed in. Everything comes back as
plain Python (`explain` returns a dict) so the text (text.py) and the game need no JAX.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from rotten_rl.jax_engine import game as jg
from rotten_rl.search import pimc
from rotten_rl.jax_engine.ppo import mlp
from rotten_rl.search.policy import logits
from rotten_rl.search.rollout import action_outcome

MADE_POINTS = 10          # a made bid scores 10 + 2 x tricks; a missed one, the tricks (at most 7)
MIN_Z = 3.0               # a feature of the hidden hands is decisive only if its effect is this clear


def _numbers(params, state, key, num_deals, temperature, particles, choice):
    """The JAX part of `explain` (see there)."""
    p = state.current
    n = state.hands.shape[0]
    actions, valid = pimc.legal_actions(state)
    k_deal, k_roll = jax.random.split(key)
    hands, logw, ok = pimc.draw_deals(params, state, k_deal, num_deals, "history", temperature,
                                      "constrained", particles)
    logw = jnp.where(ok, logw, -jnp.inf)
    w = jax.nn.softmax(logw)

    def per_deal(h, k):
        s = state._replace(hands=h)
        return jax.vmap(lambda a, ka: action_outcome(params, s, a, ka, False, "raw")[0])(
            actions, jax.random.split(k, pimc.MAX_LEGAL))

    points = jax.vmap(per_deal)(hands, jax.random.split(k_roll, hands.shape[0])) * jg.ROUND_SCORE_NORM
    own = points[:, :, p]                                                     # [S, 8]
    rel = own - (points.sum(axis=2) - own) / (n - 1)
    made = own >= MADE_POINTS
    value = jnp.where(valid, w @ rel, -jnp.inf)
    probs = jax.nn.softmax(logits(params, state, p))[actions]

    # The chosen option against the best other one, deal by deal.
    i_choice = jnp.argmax((actions == choice) & valid)
    i_alt = jnp.argmax(jnp.where(valid & (jnp.arange(pimc.MAX_LEGAL) != i_choice), value, -jnp.inf))
    d = rel[:, i_choice] - rel[:, i_alt]
    gain = w @ d
    ess = 1.0 / (w ** 2).sum()
    se = jnp.sqrt((w @ (d - gain) ** 2) / jnp.maximum(ess - 1.0, 1.0))

    # Which hidden cards decided: the mean gain with and without each feature of the hidden hands
    # (FEATURES: a rival holds a card; a rival, or some rival, holds a card of a suit from a rank up).
    # Only features whose effect is clear count: the difference of the two conditional means over its
    # standard error (each mean's weighted variance over its effective number of deals) must reach
    # MIN_Z; among those, the largest effect x sqrt(share) leads (what moves the most decisions).
    x = _features(hands, p)                                                   # [S, F]
    w1, w0 = w[:, None] * x, w[:, None] * (1.0 - x)                           # [S, F]
    has = w1.sum(axis=0)
    gain_has = d @ w1 / jnp.maximum(has, 1e-9)
    gain_not = d @ w0 / jnp.maximum(1.0 - has, 1e-9)

    def var_of_mean(wk, mean, total):
        var = ((d[:, None] - mean[None, :]) ** 2 * wk).sum(axis=0) / jnp.maximum(total, 1e-9)
        n_eff = total ** 2 / jnp.maximum((wk ** 2).sum(axis=0), 1e-18)
        return var / jnp.maximum(n_eff - 1.0, 1.0)

    z = jnp.abs(gain_has - gain_not) / jnp.sqrt(var_of_mean(w1, gain_has, has)
                                                + var_of_mean(w0, gain_not, 1.0 - has) + 1e-12)
    useful = (has > 0.02) & (has < 0.98) & (z >= MIN_Z)
    score = jnp.where(useful, jnp.abs(gain_has - gain_not) * jnp.sqrt(has * (1.0 - has)), -1.0)
    return dict(actions=actions, valid=valid, value=value, points=w @ own,
                made=w @ made.astype(jnp.float32), prob=probs, i_choice=i_choice, i_alt=i_alt,
                gain=gain, se=se, ess=ess, has=has, gain_has=gain_has, gain_not=gain_not,
                score=score)


def _features(hands, player):
    """float[S, F] the features of the hidden hands, in the order of feature_names: for each rival j
    and card c, "j holds c" (n x 52); for each rival j, suit s and rank r, "j holds a card of s of
    rank r or higher" (n x 52); for each suit and rank, the same for "some rival" (52). The player's
    own row is all zero (its hand is no feature)."""
    n = hands.shape[1]
    h = hands & (jnp.arange(n) != player)[None, :, None]                      # [S, n, 52]
    by_suit = h.reshape(h.shape[0], n, 4, 13)
    from_rank = jnp.flip(jnp.cumsum(jnp.flip(by_suit, -1), -1), -1) > 0       # holds rank >= r
    some = from_rank.any(axis=1)                                               # [S, 4, 13]
    s = h.shape[0]
    return jnp.concatenate([h.reshape(s, -1), from_rank.reshape(s, -1),
                            some.reshape(s, -1)], axis=1).astype(jnp.float32)


def feature_names(n):
    """[(kind, rival, suit, rank)] of _features: kind "card" (rival holds that card), "from" (rival
    holds a card of that suit from that rank up) or "some" (some rival does; rival -1)."""
    out = [("card", j, c // 13, c % 13) for j in range(n) for c in range(52)]
    out += [("from", j, c // 13, c % 13) for j in range(n) for c in range(52)]
    out += [("some", -1, c // 13, c % 13) for c in range(52)]
    return out


_numbers_jit = jax.jit(_numbers, static_argnums=(3,))


def critic_value(value_params, state, player):
    """The critic's estimate for `player` in `state`: its round points still to come over the others'
    mean (critic.py)."""
    size = value_params[0][0].shape[0]
    obs = jg.observation(state, player, True, True, size > jg.obs_size(True, True))[:size]
    return mlp(value_params, obs[None, :])[0, 0] * jg.ROUND_SCORE_NORM


_critic_jit = jax.jit(critic_value)


def explain(params, state, key, num_deals=1024, temperature=1.0, particles=None, choice=None,
            top_cards=3, value_params=None):
    """The numbers behind the current player's decision in `state` (a JAX match), as plain Python:
      player, phase ("bid" or "card"), hand_size, bid (the player's bid, None while bidding),
      tricks (won so far), options: [{action, prob, value, points, made}] sorted by value (value =
      mean round points over the others' mean; points = own mean round points; made = chance of
      making the bid; prob = the network's probability), choice (the explained action: `choice`,
      or the network's when None), alt (the best other option), gain and se (choice minus alt and
      its standard error), deals and ess (deals simulated, effective number), and decisive:
      [{kind, rival, suit, rank, card, has, gain_has, gain_not}] what of the hidden hands most changed
      the gain, and critic: with `value_params` (critic.py), the network's own estimate of its round
      points over the others' mean (None without).
    The simulation plays the network in every seat after the option (also for the player)."""
    p = int(state.current)
    net = int(jnp.argmax(logits(params, state, state.current)))
    choice = net if choice is None else int(choice)
    r = jax.tree_util.tree_map(np.asarray, _numbers_jit(params, state, key, num_deals, temperature,
                                                         particles, jnp.int32(choice)))
    options = [dict(action=int(a), prob=float(r["prob"][i]), value=float(r["value"][i]),
                    points=float(r["points"][i]), made=float(r["made"][i]))
               for i, a in enumerate(r["actions"]) if r["valid"][i]]
    options.sort(key=lambda o: -o["value"])
    # The best features, at most one per suit: a card, "from a rank up" and "some rival" on the same
    # suit tell nearly the same story.
    names = feature_names(int(state.hands.shape[0]))
    decisive, seen = [], set()
    for f in np.argsort(-r["score"]):
        if r["score"][f] <= 0 or len(decisive) == top_cards:
            break
        kind, j, suit, rank = names[f]
        if suit in seen:
            continue
        seen.add(suit)
        decisive.append(dict(kind=kind, rival=j, suit=suit, rank=rank, card=suit * 13 + rank,
                             has=float(r["has"][f]), gain_has=float(r["gain_has"][f]),
                             gain_not=float(r["gain_not"][f])))
    bid = int(state.bids[p])
    critic = None
    if value_params is not None:
        vp = [(jnp.asarray(w), jnp.asarray(b)) for w, b in value_params]
        critic = float(_critic_jit(vp, state, state.current))
    return dict(critic=critic, player=p, phase="bid" if int(state.phase) == jg.BIDDING else "card",
                hand_size=int(jg.hand_size(state)), bid=None if bid < 0 else bid,
                tricks=int(state.tricks_won[p]), options=options, choice=choice, net=net,
                alt=int(r["actions"][int(r["i_alt"])]), gain=float(r["gain"]), se=float(r["se"]),
                deals=num_deals + (0 if particles is None else particles.hands.shape[0]),
                ess=float(r["ess"]), decisive=decisive)

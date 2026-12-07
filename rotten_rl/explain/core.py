"""
rotten_rl/explain/core.py  —  The numbers behind a decision (stage I, docs/explain/README.md).

For the player to move, one row per legal option (each bid or card), with:
  - what the network says: the probability it gives the option (level 1);
  - what happens with it, simulated with the same network (level 2): deals of the hidden cards that
    respect what is known, weighted by how likely they make what the others did this round (as PIMC),
    and the rest of the round played by the network after the option. From the round's points: the
    mean points over the others' mean, the player's mean points and the chance of making the bid;
  - what of the hidden hands decided between the chosen option and the best other one: the mean gain
    of the chosen option with and without each feature (a rival, or some rival, holds a card of a
    suit, or one from 10, J, Q, K or A up), only those both halves of the deals agree on (a clear
    effect in each), the best few, at most one per suit.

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
from rotten_rl.search.policy import logits, observation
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
    # What of the hidden hands decided (FEATURES): the mean gain with and without each feature. A
    # feature counts only if both halves of the deals agree on it (each half on its own: clear effect
    # of MIN_Z standard errors, same sign); it is ranked by the weaker half's effect x sqrt(share).
    x = _features(hands, p)                                                   # [S, F]
    has, gain_has, gain_not, z = _effects(w, d, x)
    half = (jnp.arange(hands.shape[0]) % 2 == 0).astype(jnp.float32)
    stats = [_effects(wh / jnp.maximum(wh.sum(), 1e-9), d, x) for wh in (w * half, w * (1.0 - half))]
    effect = [g1 - g0 for _, g1, g0, _ in stats]
    agree = ((stats[0][3] >= MIN_Z) & (stats[1][3] >= MIN_Z) & (effect[0] * effect[1] > 0)
             & (has > 0.02) & (has < 0.98))
    weak = jnp.minimum(jnp.abs(effect[0]), jnp.abs(effect[1]))
    score = jnp.where(agree, weak * jnp.sqrt(has * (1.0 - has)), -1.0)
    return dict(actions=actions, valid=valid, value=value, points=w @ own,
                made=w @ made.astype(jnp.float32), prob=probs, i_choice=i_choice, i_alt=i_alt,
                gain=gain, se=se, ess=ess, has=has, gain_has=gain_has, gain_not=gain_not,
                score=score)


def _effects(w, d, x):
    """For weights w [S] (summing to 1), gains d [S] and features x [S, F]: P(feature), the mean gain
    with it and without it, and how many standard errors apart those two means are."""
    w1, w0 = w[:, None] * x, w[:, None] * (1.0 - x)
    has = w1.sum(axis=0)
    gain_has = d @ w1 / jnp.maximum(has, 1e-9)
    gain_not = d @ w0 / jnp.maximum(1.0 - has, 1e-9)

    def var_of_mean(wk, mean, total):
        var = ((d[:, None] - mean[None, :]) ** 2 * wk).sum(axis=0) / jnp.maximum(total, 1e-9)
        n_eff = total ** 2 / jnp.maximum((wk ** 2).sum(axis=0), 1e-18)
        return var / jnp.maximum(n_eff - 1.0, 1.0)

    z = jnp.abs(gain_has - gain_not) / jnp.sqrt(var_of_mean(w1, gain_has, has)
                                                + var_of_mean(w0, gain_not, 1.0 - has) + 1e-12)
    return has, gain_has, gain_not, z


THRESHOLDS = (0, 8, 9, 10, 11, 12)      # ranks: any card of the suit, or from 10, J, Q, K, A up


def _features(hands, player):
    """float[S, F] the features of the hidden hands, in the order of feature_names: for each rival j,
    suit s and threshold r of THRESHOLDS, "j holds a card of s of rank r or higher" (n x 4 x 6); and
    the same for "some rival" (4 x 6). The player's own row is all zero (its hand is no feature)."""
    n = hands.shape[1]
    h = hands & (jnp.arange(n) != player)[None, :, None]                      # [S, n, 52]
    by_suit = h.reshape(h.shape[0], n, 4, 13)
    from_rank = jnp.flip(jnp.cumsum(jnp.flip(by_suit, -1), -1), -1) > 0       # holds rank >= r
    from_rank = from_rank[..., jnp.array(THRESHOLDS)]                          # [S, n, 4, 6]
    some = from_rank.any(axis=1)                                               # [S, 4, 6]
    s = h.shape[0]
    return jnp.concatenate([from_rank.reshape(s, -1), some.reshape(s, -1)],
                           axis=1).astype(jnp.float32)


def feature_names(n):
    """[(kind, rival, suit, rank)] of _features: kind "from" (the rival holds a card of that suit from
    that rank up; rank 0 = any) or "some" (some rival does; rival -1)."""
    out = [("from", j, s, r) for j in range(n) for s in range(4) for r in THRESHOLDS]
    out += [("some", -1, s, r) for s in range(4) for r in THRESHOLDS]
    return out


_numbers_jit = jax.jit(_numbers, static_argnums=(3,))


def critic_value(value_params, state, player):
    """The critic's estimate for `player` in `state`: its round points still to come over the others'
    mean (critic.py)."""
    size = value_params[0][0].shape[0]
    obs = jg.observation(state, player, True, True, size > jg.obs_size(True, True))[:size]
    return mlp(value_params, obs[None, :])[0, 0] * jg.ROUND_SCORE_NORM


_critic_jit = jax.jit(critic_value)


def weights(params, state, obs_mean, choice, top=3, min_change=0.05):
    """What weighed in this decision (level 4): each group of the observation (groups.py) replaced by
    its mean (`obs_mean`: the mean observation of decisions of this phase, from scripts/explain/
    probes.py), and how much the network's choice changes: total variation over the legal actions and
    the drop of the probability of `choice`. The `top` groups that change it at least `min_change`."""
    from .groups import group_slices
    p = state.current
    obs = observation(params, state, p)
    size = obs.shape[0]
    mean = jnp.asarray(obs_mean[:size])
    slices = group_slices(size)
    mask = np.zeros((len(slices), size), np.float32)
    for i, (_, a, b) in enumerate(slices):
        mask[i, a:b] = 1.0
    mask = jnp.asarray(mask)
    x = jnp.concatenate([obs[None, :], obs[None, :] * (1.0 - mask) + mean[None, :] * mask])
    legal = jg.legal_mask(state)
    probs = jax.nn.softmax(jnp.where(legal[None, :], mlp(params, x), -1e9), axis=1)
    tv = 0.5 * jnp.abs(probs[1:] - probs[0]).sum(axis=1)
    drop = probs[0, choice] - probs[1:, choice]
    tv, drop = np.asarray(tv), np.asarray(drop)
    order = [i for i in np.argsort(-tv) if tv[i] >= min_change][:top]
    return [dict(group=slices[i][0], change=float(tv[i]), drop=float(drop[i])) for i in order]


def explain(params, state, key, num_deals=1024, temperature=1.0, particles=None, choice=None,
            top_cards=3, value_params=None, obs_mean=None):
    """The numbers behind the current player's decision in `state` (a JAX match), as plain Python:
      player, phase ("bid" or "card"), hand_size, bid (the player's bid, None while bidding),
      tricks (won so far), options: [{action, prob, value, points, made}] sorted by value (value =
      mean round points over the others' mean; points = own mean round points; made = chance of
      making the bid; prob = the network's probability), choice (the explained action: `choice`,
      or the network's when None), alt (the best other option), gain and se (choice minus alt and
      its standard error), deals and ess (deals simulated, effective number), and decisive:
      [{kind, rival, suit, rank, card, has, gain_has, gain_not}] what of the hidden hands most changed
      the gain, and critic: with `value_params` (critic.py), the network's own estimate of its round
      points over the others' mean (None without), and weights: with `obs_mean` ({"bid": ..., "card":
      ...}, the mean observations), what of the observation weighed most in the network's choice
      (`weights`; [] without).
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
    w_list = []
    if obs_mean is not None:
        phase = "bid" if int(state.phase) == jg.BIDDING else "card"
        w_list = weights(params, state, obs_mean[phase], choice)
    return dict(weights=w_list, critic=critic, player=p, phase="bid" if int(state.phase) == jg.BIDDING else "card",
                hand_size=int(jg.hand_size(state)), bid=None if bid < 0 else bid,
                tricks=int(state.tricks_won[p]), options=options, choice=choice, net=net,
                alt=int(r["actions"][int(r["i_alt"])]), gain=float(r["gain"]), se=float(r["se"]),
                deals=num_deals + (0 if particles is None else particles.hands.shape[0]),
                ess=float(r["ess"]), decisive=decisive)

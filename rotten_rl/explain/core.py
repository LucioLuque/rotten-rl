"""
rotten_rl/explain/core.py  —  The numbers behind a decision (stage I, docs/explain/README.md).

For the player to move, one row per legal option (each bid or card), with:
  - what the network says: the probability it gives the option (level 1);
  - what happens with it, simulated with the same network (level 2): deals of the hidden cards that
    respect what is known, weighted by how likely they make what the others did this round (as PIMC),
    and the rest of the round played by the network after the option. From the round's points: the
    mean points over the others' mean, the player's mean points and the chance of making the bid;
  - which hidden cards decided between the chosen option and the best other one: for each rival and
    card, the mean gain of the chosen option when that rival holds the card and when not.

It works with the network alone. When PIMC played (rotten_rl/search/agent.py), the same numbers are
its own accounts (same deals and weights) and its particles can be passed in. Everything comes back as
plain Python (`explain` returns a dict) so the text (text.py) and the game need no JAX.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from rotten_rl.jax_engine import game as jg
from rotten_rl.search import knowledge, pimc
from rotten_rl.search.policy import logits
from rotten_rl.search.rollout import action_outcome

MADE_POINTS = 10          # a made bid scores 10 + 2 x tricks; a missed one, the tricks (at most 7)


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

    # Which hidden cards decided: mean gain with and without each (rival, card).
    x = hands.astype(jnp.float32)                                             # [S, n, 52]
    has = jnp.einsum("s,sjc->jc", w, x)                                       # P(rival j holds c)
    gain_has = jnp.einsum("s,s,sjc->jc", w, d, x) / jnp.maximum(has, 1e-9)
    gain_not = jnp.einsum("s,s,sjc->jc", w, d, 1.0 - x) / jnp.maximum(1.0 - has, 1e-9)
    can = knowledge.can_hold(state, p)
    useful = can & (has > 0.02) & (has < 0.98)
    score = jnp.where(useful, jnp.abs(gain_has - gain_not) * jnp.sqrt(has * (1.0 - has)), -1.0)
    return dict(actions=actions, valid=valid, value=value, points=w @ own,
                made=w @ made.astype(jnp.float32), prob=probs, i_choice=i_choice, i_alt=i_alt,
                gain=gain, se=se, ess=ess, has=has, gain_has=gain_has, gain_not=gain_not,
                score=score)


_numbers_jit = jax.jit(_numbers, static_argnums=(3,))


def explain(params, state, key, num_deals=1024, temperature=1.0, particles=None, choice=None,
            top_cards=3):
    """The numbers behind the current player's decision in `state` (a JAX match), as plain Python:
      player, phase ("bid" or "card"), hand_size, bid (the player's bid, None while bidding),
      tricks (won so far), options: [{action, prob, value, points, made}] sorted by value (value =
      mean round points over the others' mean; points = own mean round points; made = chance of
      making the bid; prob = the network's probability), choice (the explained action: `choice`,
      or the network's when None), alt (the best other option), gain and se (choice minus alt and
      its standard error), deals and ess (deals simulated, effective number), and decisive:
      [{rival, card, has, gain_has, gain_not}] the hidden cards that most changed the gain.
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
    order = np.argsort(-r["score"], axis=None)[:top_cards]
    decisive = []
    for flat in order:
        j, c = np.unravel_index(flat, r["score"].shape)
        if r["score"][j, c] <= 0:
            break
        decisive.append(dict(rival=int(j), card=int(c), has=float(r["has"][j, c]),
                             gain_has=float(r["gain_has"][j, c]),
                             gain_not=float(r["gain_not"][j, c])))
    bid = int(state.bids[p])
    return dict(player=p, phase="bid" if int(state.phase) == jg.BIDDING else "card",
                hand_size=int(jg.hand_size(state)), bid=None if bid < 0 else bid,
                tricks=int(state.tricks_won[p]), options=options, choice=choice, net=net,
                alt=int(r["actions"][int(r["i_alt"])]), gain=float(r["gain"]), se=float(r["se"]),
                deals=num_deals + (0 if particles is None else particles.hands.shape[0]),
                ess=float(r["ess"]), decisive=decisive)

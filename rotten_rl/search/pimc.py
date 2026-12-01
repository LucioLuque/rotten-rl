"""
rotten_rl/search/pimc.py  —  PIMC (Perfect Information Monte Carlo) on the JAX engine.

At a decision of player p, PIMC does not know the other hands. It takes many deals of the cards p
cannot see (deals.py; optionally also the particles of a filter that follows the round,
particles.py), and for each deal and each legal action plays the rest of the ROUND with the policy
network in every seat (rollout.py; each player sees the deal through its own observation). Each deal
weighs as much as it makes likely what the others did this round (likelihood.py). The value of an
action is p's weighted mean round reward.

`decide` plays the network's action unless PIMC finds a better one with a margin: half of the deals
pick PIMC's best action, the other half (paired: the same deals for both) must show a gain of `z`
standard errors. Plain PIMC (`pimc_action`) plays its best action. Known limit: inside each deal the
rollouts play as if that deal were the real one ("strategy fusion").

Only legal actions are rolled out: at most MAX_LEGAL = 8 per decision (bids 0..7, or the cards of a
hand of at most 7). docs/search/README.md has the history and the results.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg

from .deals import sample_hands, sample_hands_constrained
from .likelihood import bid_log_likelihood, history_log_likelihood
from .particles import Particles, refresh
from .policy import greedy_action
from .rollout import action_outcome

MAX_LEGAL = 8


def legal_actions(state):
    """(actions int[MAX_LEGAL], valid bool[MAX_LEGAL]): the legal actions of the current player,
    padded."""
    mask = jg.legal_mask(state)
    idx = jnp.nonzero(mask, size=MAX_LEGAL, fill_value=0)[0].astype(jnp.int32)
    valid = jnp.arange(MAX_LEGAL) < mask.sum()
    return idx, valid


def _log_likelihood(params, state, hands, player, infer, temperature):
    if infer == "history":
        return history_log_likelihood(params, state, hands, player, temperature)
    if infer == "bids":
        return bid_log_likelihood(params, state, hands, player, temperature)
    return jnp.float32(0.0)


def draw_deals(params, state, key, num_fresh, infer="history", temperature=1.0,
               sampler="constrained", particles=None):
    """The deals PIMC simulates for the current player and their log weights.
    Returns (hands bool[S, n, 52], logw float[S], ok bool[S]); S = num_fresh (+ the particles).
    - `sampler`: how fresh deals are drawn, "constrained" (deals.sample_hands_constrained, respects
      everything known) or "rejection" (deals.sample_hands, the first sampler).
    - `infer`: what the weight measures, "history" (all the others did this round), "bids" or
      "none".
    - `particles` (particles.Particles): also simulated, repaired to the current state. Fresh deals
      come from (about) the deals that respect what is known, the particles from (about) those deals
      weighted by the likelihood L; with both, each deal weighs L / (a + (1 - a) L / Z) (the
      "balance heuristic" of multiple importance sampling: a = share of fresh deals, Z = the mean L
      of the fresh deals), so a likely deal is not counted twice."""
    p = state.current
    k_fresh, k_part = jax.random.split(key)
    draw = sample_hands_constrained if sampler == "constrained" else sample_hands
    hands, ok = jax.vmap(lambda k: draw(k, state, p))(jax.random.split(k_fresh, num_fresh))
    if particles is not None:
        hands = jnp.concatenate([hands, refresh(k_part, particles, state, p)])
        ok = jnp.concatenate([ok, jnp.ones((particles.hands.shape[0],), bool)])
    loglik = jax.vmap(lambda h: _log_likelihood(params, state, h, p, infer, temperature))(hands)
    if particles is None:
        return hands, loglik, ok
    a = num_fresh / hands.shape[0]
    log_z = jax.nn.logsumexp(loglik[:num_fresh]) - jnp.log(num_fresh)
    log_mix = jnp.logaddexp(jnp.log(a), jnp.log1p(-a) + loglik - log_z)
    return hands, loglik - log_mix, ok


def deal_values(params, state, hands, key, actions, sample_rollouts=False,
                reward_scheme="relative"):
    """float[S, MAX_LEGAL]: for each deal, the current player's round reward after each action
    (the rest of the round played by the network). All actions on the same deals (paired)."""
    p = state.current

    def per_deal(h, k):
        s = state._replace(hands=h)
        return jax.vmap(lambda a, ka: action_outcome(params, s, a, ka, sample_rollouts,
                                                     reward_scheme)[0][p])(
            actions, jax.random.split(k, MAX_LEGAL))

    return jax.vmap(per_deal)(hands, jax.random.split(key, hands.shape[0]))


def sample_values(params, state, key, num_samples=32, sample_rollouts=False,
                  reward_scheme="relative", infer="none", temperature=1.0, sampler="rejection",
                  particles=None):
    """Per deal, the value of each legal action and the deal's log weight. Returns (actions int[8],
    valid bool[8], values float[S, 8], logw float[S], ok bool[S]). See draw_deals."""
    actions, valid = legal_actions(state)
    k_deal, k_roll = jax.random.split(key)
    hands, logw, ok = draw_deals(params, state, k_deal, num_samples, infer, temperature, sampler,
                                 particles)
    vals = deal_values(params, state, hands, k_roll, actions, sample_rollouts, reward_scheme)
    return actions, valid, vals, logw, ok


def action_values(params, state, key, num_samples=32, sample_rollouts=False,
                  reward_scheme="relative", infer_bids=False, infer=None, temperature=1.0,
                  sampler="rejection", particles=None):
    """PIMC values of the current player's legal actions.
    Returns (actions int[8], values float[8] (-inf where not valid), valid bool[8], sampled_ok):
    the weighted mean round reward over the deals (`infer_bids` is the old name of infer="bids")."""
    infer = infer or ("bids" if infer_bids else "none")
    actions, valid, vals, logw, ok = sample_values(params, state, key, num_samples,
                                                   sample_rollouts, reward_scheme, infer,
                                                   temperature, sampler, particles)
    w = jax.nn.softmax(logw)                                     # uniform with infer="none"
    values = jnp.where(valid, (w[:, None] * vals).sum(axis=0), -jnp.inf)
    return actions, values, valid, ok.mean()


def _halves(particles):
    if particles is None:
        return None, None
    h = particles.hands.shape[0] // 2
    return (Particles(particles.hands[:h], particles.logw[:h]),
            Particles(particles.hands[h:2 * h], particles.logw[h:2 * h]))


def decide(params, state, key, num_samples=128, infer="history", z=2.0, margin=0.0,
           sample_rollouts=False, temperature=1.0, sampler="rejection", particles=None):
    """The network's action, unless PIMC finds a better one: half of the deals pick PIMC's best
    action; on the other half (paired: the same deals for both actions) the gain of that action
    over the network's must exceed `z` standard errors plus `margin` (in round reward, points / 24).
    With `particles`, each half also simulates half of them. Returns (action, info dict: gain, se,
    changed, ess = effective number of deals of the check, impossible = share of the check's deals
    that contradict what was played)."""
    a0 = greedy_action(params, state)
    k1, k2 = jax.random.split(key)
    half = max(num_samples // 2, 1)
    p1, p2 = _halves(particles)
    actions, valid, v1, lw1, _ = sample_values(params, state, k1, half, sample_rollouts,
                                               infer=infer, temperature=temperature,
                                               sampler=sampler, particles=p1)
    _, _, v2, lw2, _ = sample_values(params, state, k2, half, sample_rollouts, infer=infer,
                                     temperature=temperature, sampler=sampler, particles=p2)
    w1, w2 = jax.nn.softmax(lw1), jax.nn.softmax(lw2)
    best = jnp.argmax(jnp.where(valid, w1 @ v1, -jnp.inf))
    net = jnp.argmax((actions == a0) & valid)
    d = v2[:, best] - v2[:, net]
    gain = w2 @ d
    ess = 1.0 / (w2 ** 2).sum()
    se = jnp.sqrt((w2 @ (d - gain) ** 2) / jnp.maximum(ess - 1.0, 1.0))
    change = (best != net) & (gain > z * se + margin)
    action = jnp.where(change, actions[best], a0).astype(jnp.int32)
    return action, dict(gain=gain, se=se, changed=change, ess=ess,
                        impossible=(lw2 < -1e3).mean())


def pimc_action(params, state, key, num_samples=32, sample_rollouts=False, infer_bids=False,
                infer=None, temperature=1.0, sampler="rejection", particles=None):
    """The action plain PIMC plays: the legal one with the highest value."""
    actions, values, _, _ = action_values(params, state, key, num_samples, sample_rollouts,
                                          infer_bids=infer_bids, infer=infer,
                                          temperature=temperature, sampler=sampler,
                                          particles=particles)
    return actions[jnp.argmax(values)]

"""
rotten_rl/search/rollout.py  —  Playing the rest of a round with the network (JAX engine).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg

from .policy import policy_action


def rollout_round_full(params, state, key, sample=False, reward_scheme="relative"):
    """Plays from `state` to the end of its round with `params` in every seat (each one sees its own
    observation of `state.hands`). Returns (the round rewards float[n], the state after the round,
    whose scores include it). Zeros and `state` if it is already terminal."""
    n = state.hands.shape[0]
    start = state.round_ptr

    def body(carry, k):
        s, total, done = carry
        s2, r = jg.step(s, policy_action(params, s, k, sample), reward_scheme)
        live = ~done
        s = jax.tree_util.tree_map(lambda x, y: jnp.where(live, y, x), s, s2)
        total = total + jnp.where(live, r, 0.0)
        done = done | (s.round_ptr != start) | jg.is_terminal(s)
        return (s, total, done), None

    init = (state, jnp.zeros((n,), jnp.float32), jg.is_terminal(state))
    steps = n * (1 + jg.MAX_HAND)                                # bids + plays of the largest round
    (end, total, _), _ = jax.lax.scan(body, init, jax.random.split(key, steps))
    return total, end


def rollout_round(params, state, key, sample=False, reward_scheme="relative"):
    """The round rewards float[n] of rollout_round_full."""
    return rollout_round_full(params, state, key, sample, reward_scheme)[0]


def action_outcome(params, state, action, key, sample=False, reward_scheme="relative"):
    """`action` for the current player, then the network to the end of the round. Returns (the
    round rewards float[n], the state after the round). The action may close the round itself."""
    s1, r = jg.step(state, action, reward_scheme)
    closed = s1.round_ptr != state.round_ptr
    rest, end = rollout_round_full(params, s1, key, sample, reward_scheme)
    end = jax.tree_util.tree_map(lambda x, y: jnp.where(closed, x, y), s1, end)
    return jnp.where(closed, r, rest), end

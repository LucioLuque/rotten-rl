"""
rotten_rl/search/policy.py  —  The policy network as the search uses it (JAX engine).

A network sees the observation it was trained with (808 values, or with the bid history, the match
format and the extra features: the first values of the full one), and only legal actions.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg
from rotten_rl.jax_engine.ppo import ILLEGAL, mlp


def observation(params, state, player):
    """The observation `params` was trained with: its first values of the full one (808, + bid
    history, + format, + extra features)."""
    size = params[0][0].shape[0]
    longer = size > jg.OBS_SIZE
    obs = jg.observation(state, player, longer, longer, size > jg.obs_size(True, True))
    return obs[:size]


def logits(params, state, player, dt=None):
    """float[60]: the network's logits for `player` in `state`, ILLEGAL where not legal (legality
    follows state.hands, so with sampled hands it is the sampled player's)."""
    return jnp.where(jg.legal_mask(state),
                     mlp(params, observation(params, state, player)[None, :], dt)[0], ILLEGAL)


def log_prob(params, state, player, action, temperature=1.0):
    """log P(`action` | the network, `player` in `state`), with softmax(logits / temperature)."""
    return jax.nn.log_softmax(logits(params, state, player) / temperature)[action]


def greedy_action(params, state):
    """The current player's most probable legal action."""
    return jnp.argmax(logits(params, state, state.current)).astype(jnp.int32)


def policy_action(params, state, key, sample, dt=None):
    """The current player's action: sampled from the softmax if `sample`, else the most probable."""
    lg = logits(params, state, state.current, dt)
    return jnp.where(sample, jax.random.categorical(key, lg), jnp.argmax(lg)).astype(jnp.int32)

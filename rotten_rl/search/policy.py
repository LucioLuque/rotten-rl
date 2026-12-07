"""
rotten_rl/search/policy.py  —  The policy network as the search uses it (JAX engine).

A network sees the observation it was trained with (808 values, or with the bid history, the match
format and the extra features: the first values of the full one), and only legal actions.

Styles (stage H, docs/styles/README.md): `Styled(net, tilt)` in place of the network's params plays
like the network but with its bids shifted: tilt[j] x bid is added to the logits of seat j's bids
(positive: bids higher, risky; negative: lower, conservative). Everything that takes params takes
either.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg
from typing import NamedTuple

from rotten_rl.jax_engine.ppo import ILLEGAL, mlp

BID_VALUES = jnp.where(jnp.arange(60) >= jg.BID_OFFSET, jnp.arange(60) - jg.BID_OFFSET, 0)


class Styled(NamedTuple):
    net: list                 # the network's params
    tilt: jnp.ndarray         # float[n]  added to the logits of each seat's bids, per bid unit


def styled(params, tilt):
    """`params` (plain or Styled) with these tilts per seat."""
    return Styled(net_of(params), jnp.asarray(tilt, jnp.float32))


def net_of(params):
    return params.net if isinstance(params, Styled) else params


def observation(params, state, player):
    """The observation `params` was trained with: its first values of the full one (808, + bid
    history, + format, + extra features)."""
    size = net_of(params)[0][0].shape[0]
    longer = size > jg.OBS_SIZE
    obs = jg.observation(state, player, longer, longer, size > jg.obs_size(True, True))
    return obs[:size]


def logits(params, state, player, dt=None):
    """float[60]: the network's logits for `player` in `state`, ILLEGAL where not legal (legality
    follows state.hands, so with sampled hands it is the sampled player's)."""
    out = mlp(net_of(params), observation(params, state, player)[None, :], dt)[0]
    if isinstance(params, Styled):
        out = out + params.tilt[player] * BID_VALUES
    return jnp.where(jg.legal_mask(state), out, ILLEGAL)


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

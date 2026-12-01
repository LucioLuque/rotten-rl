"""
rotten_rl/search/likelihood.py  —  How likely a deal makes what the others did (JAX engine).

The round is rebuilt at its start with the deal's hands and what was played is replayed in order,
adding up the log-probability the network gives each move of the other players. A move the deal
makes illegal (a suit the player had to follow, a trump it had to play) gets ~-inf.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg

from .knowledge import round_start
from .policy import log_prob


def _replay(params, state, hands, player, moves, temperature):
    """Replays the first `moves` moves of the round with `hands`; returns the sum of the log-probs
    of the moves of players other than `player`."""
    n = state.hands.shape[0]

    def body(carry, i):
        s, logp = carry
        q = s.current
        live = i < moves
        card = jnp.argmax((state.played_by == q) & (state.played_trick == s.tricks_done))
        a = jnp.where(s.phase == jg.BIDDING, jg.BID_OFFSET + jnp.maximum(state.bids[q], 0),
                      card).astype(jnp.int32)
        lp = log_prob(params, s, q, a, temperature)
        logp = logp + jnp.where(live & (q != player), lp, 0.0)
        s2, _ = jg.step(s, a)
        s = jax.tree_util.tree_map(lambda x, y: jnp.where(live, y, x), s, s2)
        return (s, logp), None

    (_, logp), _ = jax.lax.scan(body, (round_start(state, hands), jnp.float32(0.0)),
                                jnp.arange(n * (1 + jg.MAX_HAND)))
    return logp


def history_log_likelihood(params, state, hands, player, temperature=1.0):
    """log P(everything the other players did this round | their hands are `hands`), under the
    network's policy (softmax of its logits / `temperature`): every bid and card played so far,
    in order (the order of the cards comes from the trick of each one and who led each trick)."""
    moves = (state.bids >= 0).sum() + (state.played_by >= 0).sum()
    return _replay(params, state, hands, player, moves, temperature)


def bid_log_likelihood(params, state, hands, player, temperature=1.0):
    """log P(the other players' bids this round | their hands are `hands`): only the bids."""
    return _replay(params, state, hands, player, (state.bids >= 0).sum(), temperature)

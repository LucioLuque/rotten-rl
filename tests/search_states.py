"""Matches for the search tests (tests/test_search_*.py): random legal play to a point, and small
policy networks."""

import jax
import numpy as np

from rotten_rl.jax_engine import game as jg
from rotten_rl.jax_engine import ppo


def midround_state(n, round_ptr, plays, seed=0):
    """A random match advanced (random legal moves) to round `round_ptr`, then `plays` more moves."""
    rng = np.random.RandomState(seed)
    s = jg.random_game(jax.random.PRNGKey(seed), n)
    step = jax.jit(jg.step)
    while int(s.round_ptr) < round_ptr:
        s, _ = step(s, int(rng.choice(np.flatnonzero(np.asarray(jg.legal_mask(s))))))
    for _ in range(plays):
        s, _ = step(s, int(rng.choice(np.flatnonzero(np.asarray(jg.legal_mask(s))))))
    return s


def plain_net(n, seed, hidden=(32,)):
    return ppo.init(jax.random.PRNGKey(seed), ppo.Config(num_players=n, hidden=hidden)).policy


def format_net(n, seed, hidden=(32,)):
    cfg = ppo.Config(num_players=n, hidden=hidden, formats=True)
    return ppo.init(jax.random.PRNGKey(seed), cfg).policy

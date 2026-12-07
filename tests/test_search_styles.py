"""Styles (rotten_rl/search/policy.Styled, stage H): the network with its bids shifted per seat."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp  # noqa: E402

from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.search import pimc, policy  # noqa: E402
from search_states import format_net, midround_state  # noqa: E402


def _bidding_state(n, seed=0):
    s = midround_state(n, 4, 0, seed=seed)
    assert int(s.phase) == jg.BIDDING
    return s


def test_zero_tilt_is_the_network():
    n = 3
    s = _bidding_state(n)
    params = format_net(n, 1)
    a = policy.logits(params, s, s.current)
    b = policy.logits(policy.styled(params, jnp.zeros(n)), s, s.current)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6)


def test_tilt_moves_only_that_seats_bids():
    n = 3
    s = _bidding_state(n, seed=2)
    params = format_net(n, 1)
    p = int(s.current)
    up = np.zeros(n, np.float32)
    up[p] = 50.0
    other = np.zeros(n, np.float32)
    other[(p + 1) % n] = 50.0
    legal = np.flatnonzero(np.asarray(jg.legal_mask(s)))
    hi = int(policy.greedy_action(policy.styled(params, up), s))
    assert hi == legal.max()                                   # a huge tilt bids the most it can
    np.testing.assert_allclose(np.asarray(policy.logits(policy.styled(params, other), s, s.current)),
                               np.asarray(policy.logits(params, s, s.current)), atol=1e-6)


def test_pimc_runs_with_styled_params():
    n = 3
    s = _bidding_state(n, seed=1)
    params = policy.styled(format_net(n, 1), jnp.array([0.0, 4.0, -6.0]))
    a, info = jax.jit(lambda st, k: pimc.decide(params, st, k, 8, infer="history", z=0.5,
                                                sampler="constrained"))(s, jax.random.PRNGKey(0))
    assert bool(jg.legal_mask(s)[int(a)])

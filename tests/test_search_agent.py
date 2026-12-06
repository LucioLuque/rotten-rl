"""PimcAgent (rotten_rl/search/agent.py) plays the pyspiel game: the JAX match it rebuilds follows the
pyspiel one move by move, with formats and particles, and its actions are legal."""

import random

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
pyspiel = pytest.importorskip("pyspiel")

import rotten_rl.openspiel_game  # noqa: E402,F401  registers "podrida"
from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.search.agent import PimcAgent, recipe, split_history  # noqa: E402
from search_states import format_net  # noqa: E402


def _play(n, fmt, samples, particles, seed, pimc_seats):
    game = pyspiel.load_game("podrida", {"players": n, "format": fmt})
    agent = PimcAgent(format_net(n, 1), game, samples=samples, num_particles=particles,
                      temperature=2.0, seats=pimc_seats)
    rng = random.Random(seed)
    state = game.new_initial_state()
    decisions = 0
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(rng.choice([c for c, _ in state.chance_outcomes()]))
            continue
        legal = state.legal_actions()
        if state.current_player() in pimc_seats:
            action = agent(state, legal)
            # The rebuilt JAX match is at the same decision as the pyspiel one.
            assert int(agent.state.current) == state.current_player()
            assert np.flatnonzero(np.asarray(jg.legal_mask(agent.state))).tolist() == legal
            assert action in legal
            decisions += 1
        else:
            action = rng.choice(legal)
        state.apply_action(action)
    return decisions


@pytest.mark.parametrize("n, fmt, particles", [(2, "1,2,3", 0), (3, "1,2*,3,2", 8),
                                               (5, "2,3,2", 8)])
def test_agent_follows_the_pyspiel_match(n, fmt, particles):
    assert _play(n, fmt, 8, particles, seed=0, pimc_seats=list(range(1, n))) > 0


def test_split_history_gives_the_deals_and_moves():
    game = pyspiel.load_game("podrida", {"players": 3, "format": "1,2"})
    rng = random.Random(1)
    state = game.new_initial_state()
    while not state.is_terminal():
        state.apply_action(rng.choice(state.legal_actions() if not state.is_chance_node()
                                      else [c for c, _ in state.chance_outcomes()]))
    orders, moves = split_history(game, state.history())
    assert len(orders) == 2 and all(sorted(o) == list(range(52)) for o in orders)
    assert len(moves) == (3 + 3 * 1) + (3 + 3 * 2)       # bids + cards of each round


def test_recipe():
    assert recipe(2) == (4096, 0, 1.0) and recipe(4)[0] == 4096
    assert recipe(5) == (512, 512, 4.0) and recipe(7)[1] == 512
    assert recipe(3, gpu=False)[0] == 4096 and recipe(4, gpu=False) == (1024, 0, 1.0)
    assert recipe(7, gpu=False) == recipe(7)


def test_explaining_a_pimc_decision_with_its_particles():
    from rotten_rl.explain.live import Explainer
    n = 5
    game = pyspiel.load_game("podrida", {"players": n, "format": "2,3"})
    params = format_net(n, 1)
    agent = PimcAgent(params, game, samples=8, num_particles=8, temperature=2.0, seats=[1, 2, 3, 4])
    ex = Explainer(params, game, num_deals=8)
    rng = random.Random(3)
    state = game.new_initial_state()
    explained = 0
    while not state.is_terminal() and explained < 4:
        if state.is_chance_node():
            state.apply_action(rng.choice([c for c, _ in state.chance_outcomes()]))
            continue
        legal = state.legal_actions()
        if state.current_player() != 0:
            history = list(state.history())
            action = agent(state, legal)
            if len(legal) > 1:
                assert agent.last_particles is not None
                e = ex.explain(history, choice=action, particles=agent.last_particles)
                assert e["choice"] == action and e["deals"] == 8 + 8
                explained += 1
        else:
            action = rng.choice(legal)
        state.apply_action(action)
    assert explained > 0


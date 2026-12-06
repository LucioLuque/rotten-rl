"""Explainer (rotten_rl/explain/live.py): explanations and critical moments from pyspiel histories."""

import random

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
pyspiel = pytest.importorskip("pyspiel")

import rotten_rl.openspiel_game  # noqa: E402,F401  registers "podrida"
from rotten_rl.explain.live import Explainer  # noqa: E402
from rotten_rl.explain.text import describe, describe_moments  # noqa: E402
from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.search.agent import jax_match  # noqa: E402
from search_states import format_net  # noqa: E402


def test_explainer_on_a_pyspiel_match():
    n = 3
    game = pyspiel.load_game("podrida", {"players": n, "format": "1,2*,3"})
    ex = Explainer(format_net(n, 1), game, num_deals=16)
    rng = random.Random(0)
    state = game.new_initial_state()
    decisions = []
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(rng.choice([c for c, _ in state.chance_outcomes()]))
            continue
        legal = state.legal_actions()
        js = jax_match(game, state.history())
        assert int(js.current) == state.current_player()
        assert np.flatnonzero(np.asarray(jg.legal_mask(js))).tolist() == legal
        action = rng.choice(legal)
        if state.current_player() == 0:
            decisions.append((list(state.history()), action))
            e = ex.explain(state.history(), choice=action)
            assert e["choice"] == action and sorted(o["action"] for o in e["options"]) == legal
            assert describe(e, ["Vos", "Ana", "Beto"], hide_cards=True)[0]
        state.apply_action(action)
    moments = ex.moments(decisions, num_deals=16)
    assert len(moments) <= 4 and all(m[0] > 0 for m in moments)
    assert describe_moments(moments, ["Vos", "Ana", "Beto"])[0]

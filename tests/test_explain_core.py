"""The numbers of an explanation (rotten_rl/explain/core.py) on the JAX engine."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

from rotten_rl.explain.core import explain  # noqa: E402
from rotten_rl.explain.text import describe  # noqa: E402
from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.search import pimc  # noqa: E402
from search_states import midround_state, plain_net  # noqa: E402


@pytest.mark.parametrize("n, round_ptr, plays", [(2, 3, 0), (3, 4, 5), (7, 6, 9)])
def test_explanation_covers_the_legal_options(n, round_ptr, plays):
    s = midround_state(n, round_ptr, plays, seed=n)
    params = plain_net(n, 1)
    e = explain(params, s, jax.random.PRNGKey(0), num_deals=32)
    legal = np.flatnonzero(np.asarray(jg.legal_mask(s))).tolist()
    assert sorted(o["action"] for o in e["options"]) == legal
    assert e["player"] == int(s.current) and e["choice"] == e["net"] and e["choice"] in legal
    values = [o["value"] for o in e["options"]]
    assert values == sorted(values, reverse=True)
    assert all(0.0 <= o["made"] <= 1.0 and 0.0 <= o["prob"] <= 1.0 for o in e["options"])
    assert abs(sum(o["prob"] for o in e["options"]) - 1.0) < 1e-4
    if len(legal) > 1:
        assert e["alt"] in legal and e["alt"] != e["choice"]
    for d in e["decisive"]:
        assert d["rival"] != e["player"] and 0.0 < d["has"] < 1.0 and d["kind"] in ("card", "from", "some")
        assert d["kind"] != "card" or not bool(s.hands[e["player"], d["card"]])   # one the player cannot see
    assert describe(e)[0]


def test_values_are_pimc_values():
    """With the same key and deals, the value of each option is PIMC's (round reward x 24)."""
    n = 3
    s = midround_state(n, 4, 4, seed=1)
    params = plain_net(n, 2)
    key = jax.random.PRNGKey(3)
    e = explain(params, s, key, num_deals=16)
    actions, values, valid, _ = pimc.action_values(params, s, key, num_samples=16, infer="history",
                                                   sampler="constrained")
    ours = {o["action"]: o["value"] for o in e["options"]}
    for a, v, ok in zip(np.asarray(actions), np.asarray(values), np.asarray(valid)):
        if ok:
            assert abs(ours[int(a)] - float(v) * jg.ROUND_SCORE_NORM) < 1e-3


def test_explaining_another_choice():
    n = 2
    s = midround_state(n, 3, 0, seed=4)
    params = plain_net(n, 1)
    legal = np.flatnonzero(np.asarray(jg.legal_mask(s))).tolist()
    other = [a for a in legal if a != explain(params, s, jax.random.PRNGKey(0), 16)["net"]][0]
    e = explain(params, s, jax.random.PRNGKey(0), num_deals=16, choice=other)
    assert e["choice"] == other and e["alt"] != other


def test_critic_value():
    from rotten_rl.jax_engine import ppo
    from search_states import format_net
    n = 3
    s = midround_state(n, 2, 3, seed=5)
    ts = ppo.init(jax.random.PRNGKey(0), ppo.Config(num_players=n, hidden=(32,), formats=True))
    value = [(np.asarray(w), np.asarray(b)) for w, b in ts.value]
    e = explain(format_net(n, 1), s, jax.random.PRNGKey(0), num_deals=8, value_params=value)
    assert isinstance(e["critic"], float) and np.isfinite(e["critic"])
    assert explain(format_net(n, 1), s, jax.random.PRNGKey(0), num_deals=8)["critic"] is None
    assert "La red espera" in describe(e)[0]


def test_weights_of_one_decision():
    from rotten_rl.jax_engine import ppo  # noqa: F401
    from search_states import format_net
    n = 3
    s = midround_state(n, 3, 4, seed=2)
    params = format_net(n, 1)
    size = params[0][0].shape[0]
    mean = {"bid": np.full(size, 0.1, np.float32), "card": np.full(size, 0.1, np.float32)}
    e = explain(params, s, jax.random.PRNGKey(0), num_deals=8, obs_mean=mean)
    assert len(e["weights"]) <= 3
    assert all(0.05 <= w["change"] <= 1.0 for w in e["weights"])
    assert explain(params, s, jax.random.PRNGKey(0), num_deals=8)["weights"] == []


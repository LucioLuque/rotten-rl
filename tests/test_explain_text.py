"""The text of an explanation (rotten_rl/explain/text.py): plain Python, runs without JAX."""

from rotten_rl.explain.text import action_label, card_label, describe


def _explanation(**kw):
    e = dict(player=1, phase="bid", hand_size=3, bid=None, tricks=0,
             options=[dict(action=54, prob=0.7, value=1.8, points=13.0, made=0.55),
                      dict(action=53, prob=0.25, value=0.9, points=10.5, made=0.40),
                      dict(action=52, prob=0.05, value=-0.5, points=6.0, made=0.20)],
             choice=54, net=54, alt=53, gain=0.9, se=0.1, deals=1024, ess=500.0,
             decisive=[dict(kind="card", rival=2, suit=3, rank=12, card=51, has=0.3, gain_has=2.1, gain_not=0.3)])
    e.update(kw)
    return e


def test_labels():
    assert card_label(51) == "A♠" and card_label(0) == "2♥" and card_label(13 + 8) == "10♦"
    assert action_label(54) == "cantar 2" and action_label(51) == "A♠"


def test_describe_a_bid():
    lines = describe(_explanation(), names=["Vos", "Ana", "Beto"])
    text = "\n".join(lines)
    assert lines[0] == "Ana canta (3 cartas)."
    assert "cantar 2: cumple 55 %, +1,8 sobre los rivales (la red: 70 %)  ← elige" in text
    assert "Por qué cantar 2 y no cantar 1: rinde 0,9 más en promedio." in text
    assert "Si Beto tiene el A♠ (30 %): +2,1; si no: +0,3." in text
    assert "La red sola" not in text


def test_noise_and_other_choice():
    e = _explanation(gain=0.1, se=0.2, choice=53, net=54, alt=54)
    text = "\n".join(describe(e, names=["Vos", "Ana", "Beto"]))
    assert "rinden casi lo mismo" in text and "La red sola elegía cantar 2." in text
    assert "Si Beto" not in text                      # no decisive cards for a difference in the noise
    e = _explanation(gain=-0.9, se=0.1, choice=53, alt=54)
    assert "Simulando, cantar 2 rendía 0,9 más que cantar 1." in "\n".join(describe(e))


def test_playing_and_single_option():
    e = _explanation(phase="card", bid=1, tricks=0, options=[dict(action=12, prob=1.0, value=0.4,
                                                                  points=12.0, made=0.8)],
                     choice=12, net=12, alt=12, decisive=[])
    lines = describe(e, names=["Vos", "Ana"])
    assert lines[0] == "Ana juega: cantó 1 y lleva 0." and lines[-1] == "Es la única opción."


def test_same_value_and_small_effects():
    e = _explanation(gain=0.0, se=0.0, hand_size=1,
                     decisive=[dict(kind="card", rival=2, suit=3, rank=12, card=51, has=0.3, gain_has=0.01, gain_not=0.0)])
    lines = describe(e, names=["Vos", "Ana", "Beto"])
    assert lines[0] == "Ana canta (1 carta)."
    assert "Cantar 2 y cantar 1 rinden lo mismo." in lines and not any("Si Beto" in x for x in lines)
    e = _explanation(decisive=[dict(kind="card", rival=2, suit=3, rank=12, card=51, has=0.3, gain_has=0.3, gain_not=0.2)])
    assert not any("Si Beto" in x for x in describe(e, names=["Vos", "Ana", "Beto"]))


def test_feature_labels():
    from rotten_rl.explain.text import feature_label
    names = ["Vos", "Ana", "Beto"]
    assert feature_label(dict(kind="card", rival=2, suit=3, rank=11), names) == "Beto tiene el K♠"
    assert feature_label(dict(kind="from", rival=1, suit=0, rank=9), names) == "Ana tiene un ♥ de J para arriba"
    assert feature_label(dict(kind="from", rival=1, suit=1, rank=0), names) == "Ana tiene algún ♦"
    assert feature_label(dict(kind="some", rival=-1, suit=2, rank=8), names) == "alguien tiene un ♣ de 10 para arriba"


def test_hidden_cards_and_moments():
    from rotten_rl.explain.text import describe_moments
    e = _explanation(phase="card", bid=1, tricks=0,
                     options=[dict(action=12, prob=0.6, value=1.0, points=12.0, made=0.7),
                              dict(action=25, prob=0.4, value=0.2, points=11.0, made=0.5)],
                     choice=12, net=12, alt=25, gain=0.8, se=0.1, decisive=[])
    text = "\n".join(describe(e, names=["Vos", "Ana", "Beto"], hide_cards=True))
    assert "A♥" in text and "A♦" not in text and "su mejor otra carta" in text
    m = describe_moments([(0.8, 3, dict(e, choice=25, alt=12, gain=-0.8))], names=["Vos", "Ana"])
    assert m[1] == "  Ronda 3: Ana jugó A♦; A♥ rendía 0,8 más (cumple 70 % contra 50 %)."
    assert "ninguna" in describe_moments([])[0]


def test_weights_line():
    e = _explanation(weights=[dict(group="cantos", change=0.4, drop=0.3),
                              dict(group="palo de triunfo", change=0.1, drop=0.05)])
    assert describe(e)[-1] == ("Lo que más pesó para la red (cuánto cambia su elección sin ese dato): "
                               "cantos (40 %); palo de triunfo (10 %).")


"""
rotten_rl/explain/text.py  —  An explanation (core.explain) in words, in Spanish, as the game shows it.

Fixed templates, no language model: every sentence comes from a number of the explanation. Plain
Python (no JAX), so it can run and be tested anywhere.
"""

from __future__ import annotations

BID_OFFSET = 52
SUIT_SYMBOLS = "♥♦♣♠"                     # card id = suit * 13 + rank (rotten_rl/engine.py)
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
NOISE_SE = 2.0                            # a gain under this many standard errors is "noise"
SAME = 0.05                               # points: two options closer than this are the same
MIN_EFFECT = 0.5                          # points: a card is decisive if it moves the gain this much


def card_label(card):
    suit, rank = divmod(int(card), 13)
    return f"{RANKS[rank]}{SUIT_SYMBOLS[suit]}"


def action_label(action):
    return f"cantar {action - BID_OFFSET}" if action >= BID_OFFSET else card_label(action)


def feature_label(d, names):
    """"Beto tiene el K♠", "Beto tiene un ♠ de J para arriba", "alguien tiene algún ♠"..."""
    suit = SUIT_SYMBOLS[d["suit"]]
    who = "alguien" if d["kind"] == "some" else names[d["rival"]]
    if d["kind"] == "card":
        return f"{who} tiene el {RANKS[d['rank']]}{suit}"
    if d["rank"] == 0:
        return f"{who} tiene algún {suit}"
    if d["rank"] == 12:
        return f"{who} tiene el A{suit}"
    return f"{who} tiene un {suit} de {RANKS[d['rank']]} para arriba"


def _num(x, decimals=1, sign=False):
    s = f"{x:+.{decimals}f}" if sign else f"{x:.{decimals}f}"
    return s.replace(".", ",")


def _pct(x):
    return f"{round(100 * x)} %"


def describe(e, names=None, max_options=4, hide_cards=False):
    """Lines of text for the explanation `e` (core.explain). `names[i]`: the name of seat i.
    `hide_cards`: a rival's card play during the round: its other cards are not named (they are
    still hidden), only the chosen one against "otra carta"."""
    names = names or [f"jugador {i + 1}" for i in range(64)]
    who = names[e["player"]]
    opts = {o["action"]: o for o in e["options"]}
    if e["phase"] == "bid":
        cards = "1 carta" if e["hand_size"] == 1 else f"{e['hand_size']} cartas"
        head = f"{who} canta ({cards})."
    else:
        head = f"{who} juega: cantó {e['bid']} y lleva {e['tricks']}."
    if e.get("critic") is not None:
        head += f" La red espera {_num(e['critic'], sign=True)} sobre los rivales en la ronda."
    lines = [head]
    hide = hide_cards and e["phase"] == "card"
    shown = [opts[e["choice"]]] if hide else e["options"][:max_options]
    for o in shown:
        mark = "  ← elige" if o["action"] == e["choice"] else ""
        lines.append(f"  {action_label(o['action'])}: cumple {_pct(o['made'])}, "
                     f"{_num(o['value'], sign=True)} sobre los rivales "
                     f"(la red: {_pct(o['prob'])}){mark}")
    if not hide and len(e["options"]) > max_options and e["choice"] not in [o["action"] for o in shown]:
        o = opts[e["choice"]]
        lines.append(f"  {action_label(o['action'])}: cumple {_pct(o['made'])}, "
                     f"{_num(o['value'], sign=True)} sobre los rivales (la red: {_pct(o['prob'])})  ← elige")
    if len(e["options"]) < 2:
        lines.append("Es la única opción.")
        return lines
    c, a = action_label(e["choice"]), ("su mejor otra carta" if hide else action_label(e["alt"]))
    gain, se = e["gain"], e["se"]
    if abs(gain) < SAME:
        lines.append(f"{c.capitalize()} y {a} rinden lo mismo.")
    elif abs(gain) < NOISE_SE * se:
        lines.append(f"{c.capitalize()} y {a} rinden casi lo mismo ({_num(gain, sign=True)}, dentro del ruido).")
    elif gain > 0:
        lines.append(f"Por qué {c} y no {a}: rinde {_num(gain)} más en promedio.")
    else:
        lines.append(f"Simulando, {a} rendía {_num(-gain)} más que {c}.")
    for d in e["decisive"] if abs(gain) >= max(SAME, NOISE_SE * se) else []:
        if abs(d["gain_has"] - d["gain_not"]) < MIN_EFFECT:
            continue
        lines.append(f"  Si {feature_label(d, names)} ({_pct(d['has'])}): "
                     f"{_num(d['gain_has'], sign=True)}; si no: {_num(d['gain_not'], sign=True)}.")
    if e["choice"] != e["net"] and not hide:
        lines.append(f"La red sola elegía {action_label(e['net'])}.")
    if e.get("weights"):
        parts = [f"{w['group']} ({_pct(w['change'])})" for w in e["weights"]]
        lines.append("Lo que más pesó para la red (cuánto cambia su elección sin ese dato): "
                     + "; ".join(parts) + ".")
    return lines


def describe_moments(moments, names=None):
    """Lines for the critical moments (live.Explainer.moments): where the chosen option lost the most
    against the best one."""
    if not moments:
        return ["Momentos críticos: ninguna decisión perdió claramente frente a otra opción."]
    names = names or [f"jugador {i + 1}" for i in range(64)]
    lines = ["Momentos críticos (lo que más costó, según la simulación):"]
    for loss, round_no, e in moments:
        o = {x["action"]: x for x in e["options"]}
        best = e["alt"]
        verb = "cantó" if e["phase"] == "bid" else "jugó"
        lines.append(f"  Ronda {round_no}: {names[e['player']]} {verb} {action_label(e['choice'])[len('cantar ') if e['phase'] == 'bid' else 0:]}"
                     f"; {action_label(best)} rendía {_num(loss)} más "
                     f"(cumple {_pct(o[best]['made'])} contra {_pct(o[e['choice']]['made'])}).")
    return lines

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


def _num(x, decimals=1, sign=False):
    s = f"{x:+.{decimals}f}" if sign else f"{x:.{decimals}f}"
    return s.replace(".", ",")


def _pct(x):
    return f"{round(100 * x)} %"


def describe(e, names=None, max_options=4):
    """Lines of text for the explanation `e` (core.explain). `names[i]`: the name of seat i."""
    names = names or [f"jugador {i + 1}" for i in range(64)]
    who = names[e["player"]]
    opts = {o["action"]: o for o in e["options"]}
    if e["phase"] == "bid":
        cards = "1 carta" if e["hand_size"] == 1 else f"{e['hand_size']} cartas"
        head = f"{who} canta ({cards})."
    else:
        head = f"{who} juega: cantó {e['bid']} y lleva {e['tricks']}."
    lines = [head]
    for o in e["options"][:max_options]:
        mark = "  ← elige" if o["action"] == e["choice"] else ""
        lines.append(f"  {action_label(o['action'])}: cumple {_pct(o['made'])}, "
                     f"{_num(o['value'], sign=True)} sobre los rivales "
                     f"(la red: {_pct(o['prob'])}){mark}")
    if len(e["options"]) > max_options and e["choice"] not in [o["action"] for o in e["options"][:max_options]]:
        o = opts[e["choice"]]
        lines.append(f"  {action_label(o['action'])}: cumple {_pct(o['made'])}, "
                     f"{_num(o['value'], sign=True)} sobre los rivales (la red: {_pct(o['prob'])})  ← elige")
    if len(e["options"]) < 2:
        lines.append("Es la única opción.")
        return lines
    c, a = action_label(e["choice"]), action_label(e["alt"])
    gain, se = e["gain"], e["se"]
    if abs(gain) < SAME:
        lines.append(f"{c.capitalize()} y {a} rinden lo mismo.")
    elif abs(gain) < NOISE_SE * se:
        lines.append(f"{c.capitalize()} y {a} rinden casi lo mismo ({_num(gain, sign=True)}, dentro del ruido).")
    elif gain > 0:
        lines.append(f"Por qué {c} y no {a}: rinde {_num(gain)} más en promedio.")
    else:
        lines.append(f"Simulando, {a} rendía {_num(-gain)} más que {c}.")
    for d in e["decisive"] if abs(gain) >= SAME else []:
        if abs(d["gain_has"] - d["gain_not"]) < MIN_EFFECT:
            continue
        rival = names[d["rival"]]
        lines.append(f"  Si {rival} tiene el {card_label(d['card'])} ({_pct(d['has'])}): "
                     f"{_num(d['gain_has'], sign=True)}; si no: {_num(d['gain_not'], sign=True)}.")
    if e["choice"] != e["net"]:
        lines.append(f"La red sola elegía {action_label(e['net'])}.")
    return lines

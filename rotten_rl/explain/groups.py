"""
rotten_rl/explain/groups.py  —  The groups of the network's observation (rotten_rl/jax_engine/game.py,
`observation`), in order, with the names the game shows. Used by "what it looks at" (level 4): over many
decisions (scripts/explain/probes.py) and for one decision (core.explain, with the mean observation).
Plain Python.
"""

GROUPS = [("tamaño de mano", 7), ("número de ronda", 13), ("cartas que le quedan a cada uno", 7),
          ("fase", 2), ("palo de triunfo", 5), ("palo de salida", 5), ("jugadores activos", 7),
          ("quién reparte", 7), ("es el último en cantar", 1), ("cantos", 63),
          ("bazas ganadas", 7), ("palos que se sabe que faltan", 28), ("puntajes", 7),
          ("bazas que le faltan a cada uno", 7), ("cartas: la mano, las jugadas y el triunfo", 520),
          ("cartas de la baza en curso", 52), ("quién gana la baza", 7), ("cartas jugadas por palo", 4),
          ("cartas vistas por palo", 52), ("jugadores que faltan en la baza", 7),
          ("cantos de las dos rondas anteriores", 126), ("formato: rondas que quedan", 144),
          ("regla de no repetir canto", 1)]


def group_slices(size):
    """[(name, start, end)] of the groups within an observation of `size` values."""
    out, start = [], 0
    for name, n in GROUPS:
        if start >= size:
            break
        out.append((name, start, min(start + n, size)))
        start += n
    return out

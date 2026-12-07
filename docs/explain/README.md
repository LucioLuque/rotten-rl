# Explicabilidad (etapa I)

Explicar por qué canta y juega lo que juega **el jugador que decide**, sea la red sola o la red con
PIMC. Tiene que servir sin PIMC y usar PIMC si está; si PIMC complementa o reemplaza lo de la red, se
decide al verlo andando (`docs/plan.md`, etapa I; bibliografía en `docs/bibliografia.md`, 3b).

## Qué hay (6/12)

| Archivo | Qué hace |
|---|---|
| `rotten_rl/explain/core.py` | `explain(params, state, key, ...)`: por cada opción legal, lo que dice la red (probabilidad) y lo simulado con la misma red (repartos que respetan lo sabido, pesados como en PIMC; el resto de la ronda jugado por la red): puntos sobre el promedio de los rivales, puntos propios y probabilidad de cumplir. Además, la opción elegida contra la mejor otra (diferencia y error) y lo que más la decidió de las manos ocultas: que un rival tenga una carta, o que un rival (o alguno) tenga un palo de cierto valor para arriba; uno por palo. Devuelve un `dict` de Python. Con PIMC, los valores son los de PIMC (mismo cálculo; test) |
| `rotten_rl/explain/text.py` | `describe(e, names)`: la explicación en castellano, con plantillas fijas (sin modelo de lenguaje); `hide_cards` para no nombrar las cartas que un rival todavía tiene; `describe_moments`. Sin JAX |
| `rotten_rl/explain/live.py` | `Explainer`: explicaciones desde un historial de pyspiel (rearma la partida en JAX con `search/agent.jax_match`) y los **momentos críticos** de una lista de decisiones (donde la opción elegida perdió más contra la mejor, si supera 2 errores estándar y medio punto) |
| `scripts/play.py --explain` | **E**: por qué el último rival jugó eso (sin nombrar sus otras cartas mientras dura la ronda), o en tu turno qué haría la red y por qué. **M**: los momentos críticos de tus decisiones en la partida. E o un clic cierra el panel; los rivales esperan mientras está abierto |
| `scripts/explain/collect.py` | En el lab: la red juega partidas contra sí misma y guarda, de cada decisión, la observación y lo que era cierto (también lo oculto y cómo terminó la ronda) |
| `scripts/explain/probes.py` | En cualquier compu (numpy, scikit-learn): **sondas** (nivel 3: qué conceptos se leen de las capas de la red, contra la observación y una red al azar), **qué mira** (nivel 4: cuánto cambia la decisión al borrar cada grupo de la observación) y **el canto en reglas** (un árbol que imita a la red) |
| `scripts/explain/demo.py` | La red juega una partida entera y escribe explicaciones de algunas decisiones en markdown |
| `tests/test_explain_*.py` | Cálculo (opciones legales, valores de PIMC, otra elección), `Explainer` sobre partidas de pyspiel y texto (este, sin JAX) |

Ejemplo (3 jugadores, `runs/lab/labo-s004-14/explain/demo_3p.md`):

```
Vos canta (4 cartas).
  cantar 2: cumple 44 %, +0,6 sobre los rivales (la red: 100 %)  ← elige
  cantar 4: cumple 19 %, -2,3 sobre los rivales (la red: 0 %)
  cantar 1: cumple 7 %, -4,5 sobre los rivales (la red: 0 %)
Por qué cantar 2 y no cantar 4: rinde 2,9 más en promedio.
  Si Beto tiene un ♣ de 6 para arriba (55 %): +8,1; si no: -3,5.
  Si Beto tiene un ♦ de 3 para arriba (74 %): +0,5; si no: +9,4.
```

En `play.py`, cada explicación usa 4096 repartos con GPU (menos de un segundo) y 1024 sin GPU (~1 s);
los momentos críticos, 256 por decisión. Si la red tiene su crítico (`value.npz` en `data/agents/<n>p`,
de `export_agents.py`; o el estado de entrenamiento de la corrida), también dice cuántos puntos espera.

## ¿Son confiables? (6/12, `scripts/explain/check.py`)

La red juega partidas enteras contra sí misma; en la mitad de sus decisiones con más de una opción, la
explicación se calcula **dos veces con repartos distintos** y la partida real sigue. Resultados en
`runs/lab/labo-s004-14/explain/check_*.md`.

**Calibración** ("cumple X %" de la opción elegida, contra si cumplió en la ronda real), 1024 repartos:

| dice | 2 jugadores | 3 | 5 | 7 |
|---|---|---|---|---|
| Brier (0 = perfecto; la tasa media daría) | 0,13 (0,21) | 0,16 (0,25) | 0,14 (0,22) | 0,10 (0,19) |

Por tramos, lo que dice y lo que pasa coinciden (por ejemplo, con 3 jugadores: dice 41 %, cumple 41 %;
dice 60 %, cumple 61 %; dice 80 %, cumple 84 %). **Los números de cada opción son confiables.**

**Estabilidad** (las dos explicaciones de la misma decisión):

- La mejor opción coincide el 97 a 100 % de las veces cuando la diferencia es clara (cuando no, el texto
  dice "dentro del ruido").
- **El motivo** (qué de las manos ocultas decidió) **no era estable**: con cartas sueltas y el máximo
  entre ~800 candidatos, el primer motivo coincidía 12 a 45 %. Cambios: motivos más gruesos (un rival, o
  alguno, tiene algún ♠ o uno de 10, J, Q, K o A para arriba; 6 umbrales por palo) y solo los que las dos
  mitades de los repartos confirman por separado (3 errores estándar cada una, mismo signo). Con 3
  jugadores:

| | motivos sueltos, 1024 | gruesos + dos mitades, 1024 | gruesos + dos mitades, 4096 |
|---|---|---|---|
| tiene un motivo claro | 65 % | 34 % | 50 % |
| mismo primer motivo | 25 % | 56 % | 65 % |
| primer motivo del mismo palo | 60 % | 72 % | 83 % |

  Por eso las explicaciones usan 4096 repartos con GPU. El motivo sigue siendo lo menos firme: el palo
  casi siempre, el umbral exacto (J o Q para arriba) no tanto.
- La red elige la mejor opción según la simulación el 68 a 76 % de las veces (canto: ~90 %; carta:
  ~63 %): en las cartas, muchas opciones rinden casi lo mismo.

## Niveles (del plan)

1. Lo que dice la red: hecho (probabilidad de cada opción y el valor de su crítico, `critic.py`).
2. Consecuencias simuladas con la red: hecho.
3. Sondas sobre la red: más adelante.
4. Qué datos de la entrada pesaron (SHAP, gradientes): más adelante.

## Límites que ya se ven

- **Lo decisivo es una correlación**, no una causa: "si Beto tiene un ♣ de 6 para arriba" es lo que más
  separa los repartos donde gana una opción de los otros, pero puede venir junto con otra cosa.
- **La simulación juega con la red en todos los asientos**, también los rivales: explica las
  consecuencias suponiendo que los demás juegan como la red.

## Próximos pasos

1. Probarlo jugando (`play.py --explain`, en una compu con AVX2 y pygame).
2. Hecho el 6/12: estabilidad y calibración medidas; con `--pimc`, la explicación usa las partículas de
   PIMC; el crítico de la red.
3. Niveles 3 y 4 (sondas, qué datos de la entrada pesaron) y el canto destilado en un árbol.

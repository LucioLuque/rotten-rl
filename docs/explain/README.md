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

En la GPU, una explicación con 1024 repartos tarda menos de un segundo; sin GPU usa 512.

## Niveles (del plan)

1. Lo que dice la red: hecho (probabilidad de cada opción). Falta el valor del crítico: los agentes
   exportados guardan solo la política.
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
2. Comprobar que las explicaciones son estables (otra semilla, mismo resultado) y fieles.
3. Con `--pimc`, pasarle a la explicación las partículas de PIMC (hoy usa solo repartos nuevos).
4. Niveles 3 y 4 (sondas, qué datos de la entrada pesaron) y el canto destilado en un árbol.

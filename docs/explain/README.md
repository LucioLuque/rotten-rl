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
| `scripts/play.py --explain` | **E**: por qué el último rival jugó eso (sin nombrar sus otras cartas mientras dura la ronda), o en tu turno qué haría la red y por qué; incluye qué pesó. **M**: los momentos críticos de tus decisiones en la partida. **T**: cómo canta la red, en reglas. E o un clic cierra el panel; los rivales esperan mientras está abierto |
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

## Qué sabe la red, qué mira y cómo canta (7/12, niveles 3 y 4)

`scripts/explain/collect.py` en la -14 (la red contra sí misma: 65 mil decisiones de 300 partidas con 3
jugadores, 50 mil de 100 con 7) y `scripts/explain/probes.py` en el servidor. Resultados completos en
`runs/lab/labo-s004-14/explain/probes_{3,7}p.md`.

**Sondas (nivel 3).** Un modelo lineal lee un concepto de cada fuente, en partidas que no usó para
ajustarse. Controles: la observación cruda y las capas de una red con pesos al azar.

| concepto (3 jugadores; 7 entre paréntesis) | observación | capa 1 | capa 2 | capa 1 al azar |
|---|---|---|---|---|
| cuántos triunfos tiene (R²) | 0,53 (0,53) | **0,88 (0,88)** | 0,62 (0,59) | 0,34 (0,28) |
| tiene el triunfo más alto que queda (AUC) | 0,91 (0,88) | **0,95 (0,98)** | 0,87 (0,90) | 0,83 (0,77) |
| va a cumplir el canto (futuro; AUC) | 0,65 (0,67) | **0,75 (0,80)** | 0,74 (0,76) | 0,61 (0,64) |
| algún rival no tiene triunfo (oculto; AUC) | 0,91 (0,92) | 0,91 (0,93) | 0,84 (0,82) | 0,86 (0,91) |
| el siguiente tiene el as de triunfo (oculto; AUC) | 0,79 (0,84) | 0,81 (0,74) | 0,72 (0,62) | 0,74 (0,76) |

- **La red calcula su fuerza en triunfos**: cuántos tiene y si tiene el más alto se leen de su primera
  capa mucho mejor que de la observación (donde están repartidos en 52 cartas) y que de una red al azar.
- **Anticipa si va a cumplir** mejor que lo que da la observación.
- **De las manos ocultas no sabe más que lo que ya está en la observación** (los palos que se sabe que
  faltan, lo jugado): no se arma una idea propia de las manos ajenas. Es justo lo que PIMC le agrega.
- ("Bazas que le faltan" está tal cual en la observación: no dice nada.)

**Qué mira (nivel 4).** Cada grupo de la observación se reemplaza por el de otra decisión al azar de la
misma fase, y se mide cuánto cambia su opción preferida (con cero en vez de mezclar, datos que nunca
cambian, como la cantidad de jugadores, parecían importantes: se descartó). Lo que más pesa:

| | canto, 3 jugadores | canto, 7 | carta, 3 | carta, 7 |
|---|---|---|---|---|
| sus cartas, las jugadas y el triunfo | 47 % | 43 % | 23 % | 24 % |
| cantos de la ronda | 24 % | 9 % | 24 % | 17 % |
| bazas que le faltan a cada uno | 20 % | 8 % | 25 % | 17 % |
| cartas vistas por palo | 34 % | 17 % | 9 % | 9 % |
| palo de triunfo | 30 % | 24 % | 13 % | 13 % |
| formato (rondas que quedan) | 26 % | 13 % | 10 % | 9 % |
| **puntajes de la partida** | **0 %** | **1 %** | **0 %** | **2 %** |

**No mira el puntaje de la partida**: juega cada ronda igual vaya ganando o perdiendo (cada ronda es un
episodio del entrenamiento; ya visto el 9/11 en `docs/match_value/`). Al cantar, con 7 jugadores pesa
menos lo que cantaron los demás que con 3.

**El canto en reglas.** Un árbol imita el canto de la red con rasgos simples de la mano y de la mesa:

| profundidad | 3 jugadores: igual a la red | a 1 o menos | 7: igual | a 1 o menos |
|---|---|---|---|---|
| 3 (8 hojas) | 55 % | 90 % | 73 % | 98 % |
| 8 | 62 % | 93 % | 75 % | 99 % |

Las reglas de profundidad 3, en palabras:
- **3 jugadores:** canta tantos como triunfos tenga (hasta 3); con un solo triunfo y un as de otro palo,
  2; sin triunfos, 0 (en una ronda sin triunfo, 1 si es el último en cantar).
- **7 jugadores:** canta 1 si tiene 2 triunfos, o uno solo pero alto (Q, K o A); 2 con 3 triunfos o más;
  si no, 0.

Una regla de 8 casos acierta el canto exacto de la red la mitad de las veces (3 jugadores) o tres de cada
cuatro (7), y casi siempre queda a 1 o menos. El resto depende de detalles que el árbol no ve.

## En `play.py`: qué pesó en esta jugada y el canto en reglas (7/12)

- **Qué pesó en cada decisión** (nivel 4 por decisión, `core.weights`): cada grupo de la observación se
  reemplaza por su valor medio (`data/agents/<n>p/obs_mean.npz`, la observación media de cantos y de
  cartas) y se mide cuánto cambia la elección de la red; se muestran los 3 que más la cambian (5 % o
  más). Ejemplo (`runs/lab/labo-s004-14/explain/demo_3p_weights.md`): con lo cantado ya cumplido, la red
  juega el 3♥ y no el A♥, y lo que más pesa son las bazas que le faltan a cada uno.
- **El canto en reglas, tecla T** (`data/agents/<n>p/bid_rules.json`, de `probes.py --agent_dir`; el
  texto lo arma `rules.py` desde el árbol). Cuánto aciertan las reglas de 8 casos (profundidad 3):

| jugadores | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| canto exacto de la red | 44 % | 55 % | 62 % | 63 % | 66 % | 73 % |
| a 1 o menos | 76 % | 90 % | 95 % | 95 % | 96 % | 98 % |

  La regla de fondo es la misma en todas: **cantar según los triunfos** (con 3 y 4 jugadores, uno por
  triunfo; con 5 a 7, menos: 1 con uno o dos, 2 con tres o más); con 2 jugadores canta más alto (3 con 4
  cartas o más y algún triunfo). Con 5 y 6, el último en cantar en la ronda de 1 carta canta 1 aunque no
  tenga triunfo: es la regla de que la suma no puede dar justo las cartas repartidas.
- `obs_mean.npz` y `bid_rules.json` son chicos y van en git; las redes (`checkpoints/`, `value.npz`), no.

## Niveles (del plan)

1. Lo que dice la red: hecho (probabilidad de cada opción y el valor de su crítico, `critic.py`).
2. Consecuencias simuladas con la red: hecho.
3. Sondas sobre la red: hecho el 7/12 (arriba).
4. Qué datos de la entrada pesaron: hecho el 7/12, en general (mezclando cada grupo) y por decisión
   (con la observación media).

## Límites que ya se ven

- **Lo decisivo es una correlación**, no una causa: "si Beto tiene un ♣ de 6 para arriba" es lo que más
  separa los repartos donde gana una opción de los otros, pero puede venir junto con otra cosa.
- **La simulación juega con la red en todos los asientos**, también los rivales: explica las
  consecuencias suponiendo que los demás juegan como la red.

## Próximos pasos

1. Probarlo jugando (`play.py --explain`, en una compu con AVX2 y pygame).
2. Hecho el 6/12: estabilidad y calibración medidas; con `--pimc`, la explicación usa las partículas de
   PIMC; el crítico de la red.
3. Hecho el 7/12: niveles 3 y 4 (en general y por decisión) y el canto en reglas, en `play.py` (T).
4. Probarlo jugando (pendiente de Lucio). Con eso, la etapa I queda completa.

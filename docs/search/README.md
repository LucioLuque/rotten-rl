# Búsqueda: PIMC

Etapa A del plan del 16/11 (`docs/plan.md`): medir mejor. La heurística ya no distingue entre agentes
buenos y no sabemos cuántas de las partidas que pierde el agente son mala suerte y cuántas errores.
PIMC sirve para las dos cosas: como **rival más fuerte** y como **analizador de decisiones**. Más
adelante (etapa G), como jugador.

## Qué es PIMC

*Perfect Information Monte Carlo*. En cada decisión, el jugador no ve las cartas de los demás. PIMC:

1. **Inventa** muchos repartos posibles de las cartas que no ve, coherentes con lo que sabe: sus
   cartas, las que ya salieron, el triunfo, cuántas cartas tiene cada uno y de qué palos se sabe que
   no tiene (porque no siguió el palo).
2. Para cada reparto inventado y cada jugada legal, **simula el resto de la ronda** con la red de PPO
   en todos los asientos.
3. Juega la jugada que **en promedio** le dio más puntos.

Es lo que usan los mejores programas de bridge y de Skat. Límites conocidos: no deduce nada de los
cantos (solo usa los palos que faltan) y en cada reparto inventado juega como si ese fuera el real
("strategy fusion"). En Wizard la búsqueda dentro del agente no lo mejoró (`docs/bibliografia.md`),
por eso primero va como rival y analizador.

## Código

- `rotten_rl/search/pimc.py`: `sample_hands` (reparto coherente; rechaza los que le dan a alguien un
  palo que se sabe que no tiene, hasta 32 intentos), `rollout_round` (juega hasta el final de la ronda
  con la red), `action_values` (valor de cada jugada legal, como máximo 8) y `pimc_action`. Todo en
  JAX, vectorizado sobre repartos y jugadas.
- `tests/test_search_pimc.py`: los repartos respetan lo que sabe el jugador, la simulación coincide
  con un loop común y los valores cubren exactamente las jugadas legales (6 tests, pasan en la -14).
- `scripts/search/analyze_decisions.py`:
  - `--mode analyze`: el agente juega contra sí mismo y en cada decisión PIMC estima cuánto valía
    cada jugada; reporta cuánto deja el agente contra la mejor según PIMC, por fase (canto o juego) y
    tamaño de mano, y cuánto coinciden.
  - `--mode play`: PIMC en un asiento y la red en los demás, contra la red en ese asiento con los
    mismos repartos: ¿PIMC le gana a la red?

- `bid_log_likelihood` (opción `infer_bids`): pesa cada reparto inventado por la probabilidad de que,
  con esas cartas, los rivales hubieran cantado lo que cantaron (según la red). Es la inferencia de
  los programas de Skat.

## Resultados (16/11, `s20`, 2 jugadores, GPU de la -14)

PIMC jugando en un asiento contra la red en los demás, contra la red en ese asiento con los mismos
repartos (256 por asiento; puntos por partida):

| PIMC decide | Sin pesar por cantos (32 repartos) | Pesando por cantos (64 repartos) |
|---|---|---|
| Solo las cartas (canta la red) | −5,77 ± 0,88 | −3,37 ± 0,79 |
| Solo el canto (juega la red) | −5,52 ± 1,14 | — |
| Canto y cartas | −12,72 ± 2,64 (64 repartos por asiento) | −5,16 ± 1,19 |

**PIMC guiado por la red juega peor que la propia red**, como en Wizard. Pesar por los cantos lo
mejora mucho pero no alcanza. Así que no sirve como rival más fuerte, y su medida de errores tampoco
es confiable (un juez más débil que el agente). El análisis (`--mode analyze`, 64 partidas, 32
repartos, diferencia con dos grupos de repartos) dio −0,03 puntos de media: PIMC no encuentra
jugadas mejores que las del agente. Tiempo: 9 a 45 segundos por corrida con 64 a 256 partidas.

Ideas si se retoma: más repartos y simulaciones que muestreen en vez de jugar la acción más
probable; pesar también por las cartas jugadas; usar PIMC solo en las últimas bazas, donde las manos
están muy restringidas.

## Etapa G: PIMC como jugador (desde el 30/11)

El 16/11 PIMC jugó peor que la red. Creo que por tres cosas, y la versión nueva ataca las tres:

1. **Repartos poco creíbles.** Solo respetaba los palos que faltan; pesar por los cantos ya lo mejoró
   mucho (−12,7 → −5,2). Ahora `history_log_likelihood` pesa cada reparto por la probabilidad de
   **todo** lo que hicieron los demás en la ronda (cantos y cartas, rehechos en orden con la red; el
   orden sale de en qué baza se jugó cada carta y quién salió en cada una). Un reparto que hace ilegal
   una jugada que se vio (no siguió un palo que tenía, no falló teniendo triunfo) queda con peso cero.
2. **Elegir el máximo entre estimaciones ruidosas.** Con 32 a 64 repartos, la mejor jugada según PIMC
   suele ser la que tuvo suerte en la muestra, y la red ya juega casi siempre bien: cambiar su jugada
   por ruido solo puede empeorar. `decide` juega la de la red salvo que PIMC encuentre una mejor
   **con margen**: la mitad de los repartos elige la candidata y la otra mitad mide su ganancia contra
   la de la red, emparejada sobre los mismos repartos; cambia solo si supera `z` errores estándar.
3. **Agentes viejos y sin formatos.** Ahora PIMC usa los agentes actuales (`w20` … `w72`, con
   formatos): arma la observación que cada red espera (`_obs`) y las partidas sortean su formato.

`scripts/search/analyze_decisions.py --mode play --formats`, con `--infer none|bids|history`, `--z`,
`--margin` y `--temperature`; procesa las partidas por tandas para que entren en memoria. Tests en
`tests/test_search_pimc.py` (13, pasan en la -14).

Prueba rápida (30/11, 22:40, GPU de la -14; pocas partidas, mucho ruido): con 2 jugadores, PIMC
común −8,3 ± 5,2 por partida (16 repartos por asiento); con los repartos pesados por la ronda y
`z = 2`, +0,97 ± 1,13, cambiando el 1 % de las jugadas. Con 7 jugadores (32 repartos por asiento),
+0,97 ± 0,43, cambiando el 1,3 %. Unos 7 s por partida con 7 jugadores.

**Cola `queue46` en la -14 (lanzada el 30/11 a las 22:55),** todas con los mismos repartos:

| | jugadores | partidas por asiento | repartos | pesado por | decide |
|---|---|---|---|---|---|
| `g20a` | 2 | 1024 | 64 | nada | PIMC común (el del 16/11) |
| `g20b` | 2 | 1024 | 128 | la ronda | PIMC común |
| `g20c` | 2 | 1024 | 128 | la ronda | `z = 2` |
| `g20d` | 2 | 1024 | 128 | la ronda | `z = 1` |
| `g20e` | 2 | 1024 | 128 | nada | `z = 2` |
| `g20f` | 2 | 1024 | 256 | la ronda | `z = 2` |
| `g72c` | 7 | 256 | 128 | la ronda | `z = 2` |
| `g72d` | 7 | 256 | 128 | la ronda | `z = 1` |
| `g72e` | 7 | 256 | 128 | nada | `z = 2` |
| `g72a` | 7 | 256 | 64 | nada | PIMC común |

Separa qué aporta cada arreglo: pesar los repartos (b contra a, c contra e) y no cambiar por ruido
(c contra b), y cuánto conviene arriesgar (`z`) y muestrear (f contra c).

### Resultados con 2 jugadores (`w20`, 30/11, 1024 partidas por asiento, mismos repartos)

PIMC en un asiento contra la red sola en ese asiento (puntos por partida sobre el rival; win rate del
asiento, empate 50 %):

| | repartos | pesado por | decide | PIMC menos la red | win rate (red sola: 50,0 %) | jugadas cambiadas |
|---|---|---|---|---|---|---|
| `g20a` | 64 | nada | PIMC común | −6,76 ± 0,65 | 42,8 % | 23,9 % |
| `g20b` | 128 | la ronda | PIMC común | +2,58 ± 0,63 | 53,6 % | 22,4 % |
| `g20e` | 128 | nada | `z = 2` | +0,08 ± 0,23 | 50,0 % | 2,6 % |
| `g20c` | 128 | la ronda | `z = 2` | +1,66 ± 0,18 | (sin medir) | 1,0 % |
| `g20d` | 128 | la ronda | `z = 1` | +3,56 ± 0,33 | 53,9 % | 3,8 % |
| `g20h` | 128 | la ronda | `z = 0,5` | +4,28 ± 0,43 | 54,4 % | 6,7 % |
| `g20i` | 128 | la ronda | `z = 0` | +3,75 ± 0,50 | 54,0 % | 10,9 % |
| `g20f` | 256 | la ronda | `z = 2` | +2,87 ± 0,21 | 53,3 % | 1,5 % |
| `g20j` | 256 | la ronda | `z = 1` | +4,81 ± 0,35 | 54,7 % | 4,6 % |
| `g20k` | 256 | la ronda | `z = 0,5` | +5,36 ± 0,41 | 54,7 % | 7,3 % |
| `g20m` | 512 | la ronda | `z = 1` | +5,83 ± 0,36 | 54,8 % | 5,6 % |
| `g20l` | 512 | la ronda | `z = 0,5` | **+6,08 ± 0,42** | **56,0 %** | 8,2 % |

**Con 2 jugadores, PIMC ya le gana a la red**: +6,1 por partida y 56,0 % de win rate con 512 repartos
(win rate ± 0,8 puntos). Repartos efectivos: la mitad de los del control (64 de 128, 127 de 256).
Lo esencial es pesar los repartos por todo lo jugado en la ronda (sin eso, con o sin margen, no gana:
`g20a`, `g20e`). Cambiar la jugada solo con margen ayuda (`g20d`/`g20h` contra `g20b`), y más repartos
también (`g20j` contra `g20d`). El margen justo está entre `z = 0,5` y `z = 1`. Tiempo: con 128 repartos,
1024 partidas por asiento en 3 minutos de GPU (todas a la vez); una sola partida en vivo, mucho menos.
Sigue 1024 repartos (`g20n`).

### Resultados con 7 jugadores (`w72`, 256 partidas por asiento)

| | repartos | pesado por | decide | PIMC menos la red | win rate (red sola: 14,3 %) | jugadas cambiadas |
|---|---|---|---|---|---|---|
| `g72c` | 128 | la ronda | `z = 2` | −0,38 ± 0,16 | 14,1 % | 1,4 % |
| `g72d` | 128 | la ronda | `z = 1` | −0,57 ± 0,20 | 14,5 % | 2,2 % |

**Con 7 jugadores todavía no gana** (33 minutos cada una). El peso se concentra en pocos repartos (12
efectivos de 64 en una prueba chica, contra 34 con 2 jugadores): siguen `z = 0,5`, el peso suavizado
(`--temperature 2`) y 256 repartos (`g72h`, `g72t`, `g72s`, `g72u`).

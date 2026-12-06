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

## Código (`rotten_rl/search/`, reorganizado el 1/12)

Todo en JAX, vectorizado sobre repartos y jugadas:

| Módulo | Qué hace |
|---|---|
| `knowledge.py` | Qué sabe el jugador: cartas que no ve, cuántas tiene cada uno, palos que se sabe que no tiene (`known_voids`: no siguió, o no tiró triunfo teniendo que fallar) y qué cartas puede tener cada uno (`can_hold`) |
| `policy.py` | La red como la usa la búsqueda: la observación con la que se entrenó, logits legales, probabilidad de una jugada |
| `deals.py` | Inventar y arreglar repartos. `complete_hands` es la base de todo: completa las manos con cartas que cada uno puede tener, primero el más restringido. Sobre eso, `sample_hands_constrained` (reparto nuevo) y `repair` (arreglar una partícula). `sample_hands` es el muestreador del 16/11, para comparar |
| `likelihood.py` | Qué tan probable hace un reparto lo que hicieron los demás en la ronda (`history_log_likelihood`, `bid_log_likelihood`) |
| `rollout.py` | Jugar el resto de la ronda con la red |
| `particles.py` | El filtro de partículas sobre las manos ocultas a lo largo de la ronda |
| `agent.py` | `PimcAgent`: PIMC como jugador del juego de pyspiel (`play.py --pimc`): rearma la partida en JAX desde el historial (repartos de las acciones de azar, formato, jugadas) y lleva un filtro de partículas por asiento; `recipe(n)` da la receta final |
| `pimc.py` | PIMC: `draw_deals` (repartos nuevos y partículas, con sus pesos), `deal_values`, `decide` (cambia la jugada de la red solo con margen), `pimc_action` |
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
| `g20l` | 512 | la ronda | `z = 0,5` | +6,08 ± 0,42 | 56,0 % | 8,2 % |
| `g20n` | 1024 | la ronda | `z = 0,5` | **+7,39 ± 0,45** | **57,4 %** | 9,3 % |

**Con 2 jugadores, PIMC le gana a la red**: +7,4 por partida y 57,4 % de win rate con 1024 repartos
(win rate ± 0,9 puntos), y sigue subiendo con los repartos (128 → 1024: 54,4 → 57,4 %). Repartos efectivos: la mitad de los del control (64 de 128, 127 de 256).
Lo esencial es pesar los repartos por todo lo jugado en la ronda (sin eso, con o sin margen, no gana:
`g20a`, `g20e`). Cambiar la jugada solo con margen ayuda (`g20d`/`g20h` contra `g20b`), y más repartos
también (`g20j` contra `g20d`). El margen justo está entre `z = 0,5` y `z = 1`. Tiempo: con 128 repartos,
1024 partidas por asiento en 3 minutos de GPU (todas a la vez); una sola partida en vivo, mucho menos.
1024 repartos: 23 minutos de GPU para 2048 partidas a la vez.

### Resultados con 7 jugadores (`w72`, 256 partidas por asiento)

| | repartos | pesado por | decide | PIMC menos la red | win rate (red sola: 14,3 %) | jugadas cambiadas |
|---|---|---|---|---|---|---|
| `g72c` | 128 | la ronda | `z = 2` | −0,38 ± 0,16 | 14,1 % | 1,4 % |
| `g72d` | 128 | la ronda | `z = 1` | −0,57 ± 0,20 | 14,5 % | 2,2 % |
| `g72h` | 128 | la ronda | `z = 0,5` | −1,02 ± 0,23 | 14,5 % | 3,0 % |
| `g72t` | 128 | la ronda, temperatura 2 | `z = 1` | −0,13 ± 0,18 | 14,9 % | 1,9 % |
| `g72s` | 256 | la ronda | `z = 1` | −0,23 ± 0,18 | 14,4 % | 1,9 % |
| `g72u` | 256 | la ronda, temperatura 2 | `z = 1` | +0,17 ± 0,17 | 15,0 % | 1,7 % |

**Con 7 jugadores todavía no gana**: lo mejor (`g72u`, 256 repartos y peso suavizado) empata (+0,17 ±
0,17; win rate +0,7 ± 0,5 puntos). Más repartos y suavizar ayudan, arriesgar más (`z = 0,5`) empeora.
Los repartos efectivos son pocos (12 a 25 de 64 a 128, contra la mitad con 2 jugadores) y la temperatura
casi no los sube: creo que muchos repartos inventados son imposibles por lo ya jugado (con 6 rivales hay
muchas más restricciones), así que se desperdician. 33 minutos cada una con 128 repartos, 64 con 256.

### Próximos pasos (1/12)

1. **Repartir mejor con 7 jugadores**: inventar los repartos respetando lo ya jugado (por ejemplo,
   repartir de a una carta pesando por la red, o descartar los imposibles antes de simular) para no
   desperdiciarlos; después, más repartos.
2. **2 jugadores**: ver dónde se estanca (2048 repartos) y medir cuánto tarda una jugada en vivo, para
   usarlo en `play.py`.
3. **3 a 6 jugadores**: con la mejor receta de 2 (`z = 0,5`, 512 repartos), para ver hasta cuántos
   jugadores sirve.

## 1/12: repartos que respetan todo lo jugado y cada cambio juzgado con las cartas reales

**Repartos (`--sampler constrained`, `sample_hands_constrained`).** Antes se inventaba un reparto al
azar y se descartaba si le daba a alguien un palo que no siguió; tras 32 intentos fallidos se usaba
uno imposible igual. Además no usaba "no tiró triunfo teniendo que fallar, así que no tiene triunfo".
Ahora `known_voids` deduce los dos (de en qué baza se jugó cada carta y quién salió) y cada rival recibe
solo cartas que puede tener: las que no vio nadie, menos las de palos que se sabe que no tiene. Se
reparte primero al más restringido. Lo que dijo con los cantos no es seguro (es probable, no
obligatorio), así que eso sigue entrando como peso, no como restricción. Con 7 jugadores, el reparto
viejo tenía 11,6 % de repartos imposibles; el nuevo, 0 %. Los repartos efectivos casi no cambian (12 →
14 de 64): la concentración viene sobre todo de pesar por los cantos y las jugadas.

**Cada cambio, juzgado con las cartas reales.** En cada jugada en que PIMC cambia lo que hacía la red,
la ronda se juega dos veces desde ahí, con las cartas reales: con la jugada de PIMC y con la de la red
(el resto, la red en los dos casos). Se reporta cuántos cambios mejoraron o empeoraron los puntos de la
ronda, y si cumplió el canto solo con PIMC, solo con la red o con las dos, separado en cantos y cartas
(y cartas cuando le faltaban bazas o cuando ya no quería más).

**Tiempo de una jugada** (`--mode time`, una decisión por vez, GPU de la -14, repartos que respetan
todo, `z = 0,5`):

| | 128 repartos | 512 | 1024 |
|---|---|---|---|
| 2 jugadores, carta | 4 ms | 6 ms | 7 ms |
| 2 jugadores, canto | 8 ms | 9 ms | 10 ms |
| 7 jugadores, carta | 16 ms | 20 ms | 25 ms |
| 7 jugadores, canto | 17 ms | 22 ms | 27 ms |

Jugando en vivo sobra tiempo para muchos más repartos que en las pruebas (que juegan miles de partidas
a la vez). Necesita JAX: en la GPU del lab; el servidor no puede correr JAX (CPU sin AVX2).

**Cola `queue47` (lanzada el 1/12 a las 08:44):** `g20o` (2 jugadores, 1024 repartos, contra `g20n`),
`g72v`/`g72x` (7, 256 repartos, temperatura 2 y 4, contra `g72u`), `g30` … `g60` (3 a 6 jugadores),
`g20p` (2, 2048 repartos) y `g72w` (7, 1024 repartos).

### Ideas para simular mejor (anotadas el 1/12, sin probar)

- **Resolver exacto el final de la ronda**: con 1 o 2 cartas por jugador, en cada reparto inventado se
  pueden probar todas las jugadas de todos (cada uno elige lo mejor para él) en vez de que la red juegue
  el resto. El último turno no hace falta: cada uno tiene una carta, no hay nada que decidir.
- **Repartos equivalentes**: dos repartos que solo cambian cartas que no pueden afectar ninguna baza
  (por ejemplo, cartas consecutivas del mismo palo en la misma mano) dan lo mismo; se podrían juntar.
  Entre manos distintas no siempre: si esos dos jugadores tiran ese palo en la misma baza, cambia quién
  gana. Más útil: sortear primero cuántas cartas de cada palo tiene cada uno (lo que más importa) y
  después cuáles.

## 1/12: filtro de partículas

Un PIMC que vuelve a inventar todos los repartos en cada jugada desperdicia la mayoría con 7 jugadores
(los que no encajan con lo que cantaron y jugaron los rivales casi no cuentan). El filtro
(`particles.py`) los sigue a lo largo de la ronda, como el de un robot que se localiza:

- **Partícula** = un reparto posible (las manos de los rivales). Al empezar la ronda, repartos nuevos
  que respetan lo que se sabe, todos con el mismo peso.
- **Cada jugada de un rival es una medición.** Primero se **arregla** cada partícula para que
  coincida con lo que se sabe después de esa jugada (la carta que tiró pasa a su mano; si mostró que
  no tiene un palo, esas cartas salen de su mano), cambiando lo menos posible (`deals.repair`). Después
  su peso se multiplica por la probabilidad que la red le da a esa jugada con esa mano.
- **Remuestreo**: cuando el peso se concentra en pocas, se copian las pesadas y se descartan las
  livianas; cada copia cambia un par de cartas al azar (respetando lo que se sabe) para no quedar
  iguales.
- **Al decidir**, PIMC simula las partículas **más** los repartos nuevos de siempre. Como las
  partículas ya están concentradas en los repartos probables, el peso de cada reparto se calcula con
  la "heurística de balance" (muestreo de importancia con varias fuentes): así un reparto probable no
  cuenta dos veces. El filtro solo decide qué repartos se simulan, no cuánto pesa cada uno.

Prueba chica (7 jugadores, 128 repartos + 128 partículas, 8 partidas por asiento): repartos efectivos
44 de 128 en el control (34 %), contra ~22 % sin partículas. Actualizar las partículas tras cada
jugada de un rival: 2 ms; decidir con 512 repartos + 512 partículas: 48 ms (GPU).

Tests (`tests/test_search_deals.py`, `test_search_pimc.py`, `test_search_particles.py`, 33, pasan en la
-14): las partículas siempre respetan lo que se sabe; una partícula con las manos reales nunca queda
descartada; arreglar conserva lo que encaja y fuerza la carta que se va a tirar.

## 1/12: resultados de `queue47` (repartos que respetan todo lo jugado)

| | jugadores | repartos | decide | PIMC menos la red | win rate (red sola) | jugadas cambiadas |
|---|---|---|---|---|---|---|
| `g20o` | 2 | 1024 | `z = 0,5` | +7,40 ± 0,45 | 57,3 % (50,0 %) | 9,3 % |
| `g20p` | 2 | 2048 | `z = 0,5` | +8,07 ± 0,47 | 58,8 % (50,0 %) | 10,4 % |
| `g20w` | 2 | 4096 (512 partidas) | `z = 0,5` | **+9,26 ± 0,70** | **59,8 %** (50,0 %) | 11,4 % |
| `g20t` | 2 | 1024, temperatura 2 | `z = 0,5` | +6,15 ± 0,45 | 55,2 % (50,0 %) | 9,4 % |
| `g20q` | 2 | 512 + 512 partículas | `z = 0,5` | +5,95 ± 0,45 | 56,5 % (50,0 %) | 9,8 % |
| `g20r` | 2 | 1024, solo cartas | `z = 0,5` | +6,15 ± 0,35 | 56,5 % (50,0 %) | 9,3 % |
| `g20u` | 2 | 1024, simulaciones que sortean | `z = 0,5` | +6,18 ± 0,43 | 56,3 % (50,0 %) | 8,5 % |
| `g20v` | 2 | 1024 | `z = 0,25` | +7,48 ± 0,49 | 56,9 % (50,0 %) | 10,6 % |
| `g72v` | 7 | 256, temperatura 2 | `z = 1` | +0,15 ± 0,17 | 15,1 % (14,3 %) | 1,7 % |
| `g72x` | 7 | 256, temperatura 4 | `z = 1` | **+0,80 ± 0,16** | **15,8 %** (14,3 %) | 1,6 % |
| `g72q` | 7 | 256, temperatura 2, solo cartas | `z = 1` | +0,45 ± 0,14 | 15,1 % (14,3 %) | 1,8 % |
| `g72p` | 7 | 256 + 256 partículas, temperatura 2, solo cartas | `z = 1` | **+0,85 ± 0,14** | **16,0 %** (14,3 %) | 3,0 % |
| `g72y` | 7 | 256, temperatura 8 | `z = 1` | +0,78 ± 0,16 | 15,7 % (14,3 %) | 1,9 % |
| `g72z` | 7 | 256 + 256 partículas, temperatura 4 | `z = 1` | **+1,07 ± 0,18** | **16,4 %** (14,3 %) | 3,2 % |
| `g72r` | 7 | 512, temperatura 2, solo cartas | `z = 1` | +0,68 ± 0,13 | 15,4 % (14,3 %) | 1,8 % |
| `g72sr` | 7 | 256 + 256 partículas, temperatura 4, simulaciones que sortean (128 partidas) | `z = 1` | +0,91 ± 0,25 | 15,6 % (14,3 %) | 3,3 % |
| `g72za` | 7 | 256 + 256 partículas, temperatura 4 (128 partidas) | `z = 0,5` | **+1,16 ± 0,31** | **17,6 %** (14,3 %) | 4,9 % |
| `g72aa` | 7 | 512 + 512 partículas, temperatura 4 (96 partidas) | `z = 1` | +1,05 ± 0,29 | 17,8 % (14,3 %) | 3,6 % |
| `g30` | 3 | 512, temperatura 2 | `z = 0,5` | **+2,40 ± 0,36** | **37,7 %** (33,3 %) | 5,7 % |
| `g40` | 4 | 512, temperatura 2 | `z = 0,5` | +1,57 ± 0,35 | 26,7 % (25,0 %) | 4,3 % |
| `g50` | 5 | 256, temperatura 4 | `z = 1` | +0,84 ± 0,24 | 20,3 % (20,0 %) | 2,1 % |
| `g60` | 6 | 256, temperatura 4 | `z = 1` | +0,64 ± 0,19 | 17,8 % (16,7 %) | 1,8 % |

Cada cambio, juzgado con las cartas reales:

- **2 jugadores (`g20o`)**: de 13.855 cambios, 24 % mejoró la ronda y 15 % la empeoró (el resto, igual);
  la ganancia está en las cartas (+1,21 puntos de ronda por cambio; 20 % mejor, 9 % peor), tanto cuando
  le faltaban bazas como cuando ya no quería más. Los cantos, casi neutros (+0,49; 38 % y 36 %).
- **7 jugadores (`g72v`)**: las cartas mejoran (+0,38 ± 0,12; cuando le faltaban bazas, +0,68) y **los
  cantos empeoran** (−0,80 ± 0,42: cumple solo con la red el 31 %, solo con PIMC el 20 %). Por eso se
  agregaron `g72q` (PIMC solo en las cartas, canta la red) y `g72p` (lo mismo con partículas).

**12:30, primera ganancia clara con 7 jugadores (`g72x`): suavizar más el peso** (temperatura 4)
da +0,80 ± 0,16 por partida y 15,8 % de win rate contra 14,3 % (+1,5 ± 0,5 puntos). Los repartos
efectivos suben a 34 de 128, los cantos dejan de empeorar (−0,10 por cambio, neutro) y las cartas
mejoran más (+0,80; +1,20 cuando le faltaban bazas). PIMC solo en las cartas con temperatura 2
(`g72q`) da menos (+0,45). Siguen temperatura 8 (`g72y`), temperatura 4 con partículas (`g72z`) y 2
jugadores con temperatura 2 (`g20t`).

**14:45, primera corrida con partículas (`g72p`)**: +0,85 ± 0,14 por partida y 16,0 % de win rate,
contra +0,45 y 15,1 % de lo mismo sin partículas (`g72q`); repartos efectivos 29 % del total contra
17 %. Pero simula el doble de repartos (512 contra 256): el control justo, 512 repartos sin
partículas (`g72r`), quedó en la cola.

**15:50, temperatura 8 (`g72y`) = temperatura 4**: +0,78 y 15,7 % (repartos efectivos 46 de 128). Suavizar
ayuda hasta 4 y ahí se estabiliza.

**18:05, partículas con temperatura 4 (`g72z`): la mejor con 7 jugadores**: +1,07 ± 0,18 por partida y
16,4 % de win rate (+2,1 ± 0,6 puntos), contra +0,80 y 15,8 % sin partículas (`g72x`). Repartos efectivos
116 de 256 (45 %). Los cantos, neutros (+0,08 por cambio); las cartas, +0,53. Falta el control justo
(`g72r`, 512 repartos sin partículas, solo cartas, temperatura 2) para separar partículas de cantidad.

**19:13, con 2 jugadores nada mejora `g20o`** (1024 repartos nuevos, temperatura 1, canto y cartas:
+7,40 y 57,3 %): suavizar (`g20t`, 55,2 %), partículas a igual cantidad de repartos (`g20q`, 56,5 %) y
solo cartas (`g20r`, 56,5 %) quedan un poco abajo. Con un solo rival los repartos ya cuentan casi todos
(la mitad o más del control), así que no hay nada que arreglar; con 7 jugadores, al revés, suavizar y
las partículas son lo que más suma. Los cantos de PIMC aportan poco pero algo con 2 jugadores.

**21:24, el control justo de las partículas (`g72r`, 512 repartos nuevos, temperatura 2, solo cartas)**:
+0,68 y 15,4 %, contra +0,45 y 15,1 % con 256 (`g72q`) y +0,85 y 16,0 % con 256 + 256 partículas
(`g72p`). A igual cantidad de repartos, las partículas suman ~0,2 por partida y ~0,6 puntos de win rate
(cerca de un error estándar) y casi duplican los repartos efectivos (29 % contra 17 %). Más o menos la
mitad de la mejora de `g72p` es cantidad y la otra mitad, partículas.

**22:10, 3 y 4 jugadores por primera vez:** PIMC también gana. Con 3, +2,40 por partida y 37,7 % de
win rate contra 33,3 % (+4,4 ± 1,0 puntos); con 4, +1,57 y 26,7 % contra 25,0 % (+1,7 ± 1,0). Como
con 2 y 7, la ganancia está en las cartas (+0,71 y +0,48 puntos de ronda por cambio); los cantos de
PIMC, neutros.

**23:10, 5 y 6 jugadores (confirmación, temperatura 4, sin partículas):** positivos en puntos (+0,84 y
+0,64 por partida); en win rate, 5 jugadores empata (20,3 % contra 20,0 %) y 6 gana un poco (17,8 % contra
16,7 %, +1,2 ± 0,6 puntos). Con 6, ronda por ronda: con el mismo canto que la red (98 % de las rondas)
PIMC mejora el 1,3 % y empeora el 1,0 %; cuando cambia el canto (2 %), mejora el 49 % y empeora el 39 %.
Con partículas (como `g72z`) probablemente den más; se decide cuando 7 llegue a su meseta.

**00:00, 2 jugadores con 2048 repartos (`g20p`): +8,07 y 58,8 %**, y sigue subiendo con los repartos
(128: 54,4 %; 256: 54,7 %; 512: 56,0 %; 1024: 57,3 %; 2048: 58,8 %). Con el mismo canto que la red (88 %
de las rondas) mejora el 6,1 % y empeora el 3,9 % (cumple 39,4 % contra 37,3 %). Sigue 4096 (`g20w`).

**00:40, 2 jugadores: sortear las jugadas en las simulaciones empeora** (`g20u`, 56,3 % contra 57,3 %
jugando la más probable) y **`z = 0,25` da lo mismo que `z = 0,5`** (`g20v`, 56,9 %). Con 2 jugadores lo
único que sigue sumando es la cantidad de repartos.

**01:25, 2 jugadores con 4096 repartos (`g20w`): +9,26 y 59,8 %** (± 1,3 puntos de win rate). Sigue
subiendo pero más despacio (2048 → 4096: +1 punto, dentro del error). Jugando en vivo, con hasta 5 segundos
por jugada, entran muchos más.

**02:33, 7 jugadores: sortear las jugadas en las simulaciones tampoco ayuda** (`g72sr`, +0,91 y 15,6 %,
contra +1,07 y 16,4 % de `g72z` sin sortear; con 128 partidas, dentro del error).

**03:42, 7 jugadores con `z = 0,5` sobre la mejor receta (`g72za`): +1,16 y 17,6 %** (+3,3 ± 0,9 puntos;
con `z = 1`, 16,4 %). La noche anterior `z = 0,5` empeoraba (repartos mal pesados: cambiaba por ruido);
con los repartos bien pesados conviene arriesgar más, como con 2 jugadores.

**05:24, 7 jugadores con 512 repartos + 512 partículas (`g72aa`, `z = 1`): +1,05 y 17,8 %** (+3,5 ± 1,0
puntos), contra 16,4 % con 256 + 256 (`g72z`): con 7 jugadores, más repartos también ayudan.

### Dónde estamos (2/12, 05:30)

| Jugadores | Mejor receta hasta ahora | PIMC menos la red | Win rate (red sola) |
|---|---|---|---|
| 2 | 4096 repartos nuevos, `z = 0,5`, sin suavizar, sin partículas, canto y cartas (`g20w`) | +9,26 ± 0,70 | 59,8 % (50,0 %) |
| 3 | 512, temperatura 2, `z = 0,5` (`g30`, confirmación) | +2,40 ± 0,36 | 37,7 % (33,3 %) |
| 4 | 512, temperatura 2, `z = 0,5` (`g40`, confirmación) | +1,57 ± 0,35 | 26,7 % (25,0 %) |
| 5 | 256, temperatura 4, `z = 1` (`g50`, confirmación) | +0,84 ± 0,24 | 20,3 % (20,0 %) |
| 6 | 256, temperatura 4, `z = 1` (`g60`, confirmación) | +0,64 ± 0,19 | 17,8 % (16,7 %) |
| 7 | 256 + 256 partículas, temperatura 4, `z = 0,5` (`g72za`) / 512 + 512, `z = 1` (`g72aa`) | +1,16 / +1,05 | 17,6 % / 17,8 % (14,3 %) |

- **Qué no sirvió** (con 2 y 7): sortear las jugadas en las simulaciones; PIMC solo en las cartas (los
  cantos aportan poco pero algo); con 2 jugadores, suavizar o partículas; temperatura 8 en vez de 4.
- **Qué sigue sumando**: la cantidad de repartos, con 2 y con 7. **Ninguno llegó a su meseta.** Jugando en
  vivo (hasta 5 s por jugada) entran muchos más que en estas pruebas.
- **Ronda por ronda**: en las rondas con el mismo canto que la red, PIMC mejora más de las que empeora
  (2 jugadores, 4096: 6,0 % contra 4,2 %; 7, `g72za`: 2,2 % contra 1,7 %), y cuando cambia el canto,
  también (2: 38 % contra 31 %; 7: 52 % contra 37 %).

### Próximos pasos

1. **7 jugadores**: juntar lo mejor (`z = 0,5` + 512 repartos + 512 partículas) y subir hasta 1024 + 1024;
   con 256 partidas para bajar el error.
2. **2 jugadores**: 8192 repartos, para ver la meseta.
3. Con las recetas finales de 2 y 7, una corrida por cada 3 a 6 (con partículas para 5 y 6).
4. Después: el tiempo real por jugada con muchos repartos, para elegir cuántos usar al jugar en vivo.
### Forma de trabajo de la etapa G (acordado el 1/12)

Las variantes de PIMC se prueban **solo con 2 y 7 jugadores** (los extremos), hasta llegar a la meseta en
cada uno. Con 3 a 6 jugadores, **una sola corrida de confirmación** por cantidad, con la receta del
extremo más parecido (o una intermedia); solo si una da mal o queda en el ruido se prueba ahí otra
receta. Cuando 2 y 7 lleguen a su meseta, se decide qué receta final llevar a 3–6. Es la misma regla de
la etapa C (4, 5 y 6 entrenados con la receta encontrada con 2, 3 y 7).

## 5/12: tiempo por jugada con las recetas finales

`scripts/search/time_recipes.sh gpu|cpu` (`--mode time`, una decisión por vez a lo largo de una partida,
en la -14). CPU: 4 núcleos (`taskset -c 0-3`) sin GPU, como en una compu sin GPU. Promedio por jugada
(el máximo da casi lo mismo; canto y carta tardan igual):

| Jugadores | Receta | GPU (RTX 4090) | CPU, 4 núcleos | Actualizar partículas (CPU) |
|---|---|---|---|---|
| 2 | 4096 repartos | 15 ms | 2,4 s | — |
| 3 | 4096 repartos | 23 ms | 3,6 s | — |
| 4 | 4096 repartos | 31 ms | 4,8 s | — |
| 5 | 512 + 512 partículas | 16 ms | 1,3 s | 0,1 s |
| 6 | 512 + 512 partículas | 19 ms | 1,6 s | 0,1 s |
| 7 | 512 + 512 partículas | 23 ms | 1,9 s | 0,1 s |

Con menos repartos (CPU, 4 núcleos; `time_recipes.sh cpu 2048 "3 4"`): 3 jugadores, 1,7 s (2048) y 0,8 s
(1024); 4 jugadores, 2,2 s y 1,0 s. El tiempo baja casi en proporción a los repartos. Cuánto se pierde en
calidad: `queue52` (2048, 1024 y 512 con 3 y 4 jugadores).

- **En GPU sobra todo**: menos de 35 ms por jugada.
- **En CPU todas entran en 5 s**, pero 4 jugadores queda justo (4,8 s): en una compu más lenta se pasa.
  Si hace falta, 2048 repartos tardarían ~2,4 s (con 2 jugadores, 2048 dio +8,07 contra +9,26 con 4096).
- El tiempo crece en proporción a los repartos y a los jugadores (2 → 4 jugadores: el doble).
- Resultados en `runs/lab/labo-s004-14/pimc/time_{gpu,cpu}_<n>p.md`.

## 5/12: PIMC en `play.py`

`python scripts/play.py --players 4 --pimc`: los rivales juegan con su red (por defecto el agente de
`data/agents/<n>p`) más PIMC con la receta final (`search/agent.py`, `recipe`); `--pimc_samples N` usa
menos repartos (más rápido en CPU). Al empezar compila (hasta un minuto); después, cada jugada de un
rival tarda lo de la tabla de arriba. Necesita JAX, que no corre en el servidor (CPU sin AVX2): en una
compu con AVX2, o en el lab. Tests: `tests/test_search_agent.py` (la partida que rearma sigue a la de
pyspiel jugada por jugada, con formatos y partículas; 5, pasan en la -14). Probado en la -14 con las redes
reales (CPU, 4 núcleos): partidas enteras de 2 y 5 jugadores, compilación de 5 a 10 s.

## 5–6/12: menos repartos con 3 y 4 jugadores (`queue52`)

Receta de 2 (`z = 0,5`, sin suavizar), mismas partidas y repartos que `g31` y `g41`; tiempo en CPU de 4
núcleos del i7-14700K del lab (512, estimado en proporción):

| Repartos | 3 jugadores | win rate (33,3 %) | CPU | 4 jugadores | win rate (25,0 %) | CPU |
|---|---|---|---|---|---|---|
| 4096 | +4,05 ± 0,39 | 40,0 % | 3,6 s | +2,87 ± 0,39 | 27,0 % | 4,8 s |
| 2048 | +3,24 ± 0,37 | 37,6 % | 1,7 s | +2,09 ± 0,36 | 27,2 % | 2,2 s |
| 1024 | +3,33 ± 0,35 | 36,8 % | 0,8 s | +2,10 ± 0,36 | 27,2 % | 1,0 s |
| 512 | +2,35 ± 0,35 | 37,4 % | ~0,4 s | +1,04 ± 0,35 | 24,8 % | ~0,5 s |

- **2048 y 1024 dan lo mismo**; solo 4096 se despega en puntos (+0,8). En CPU, 1024 conserva ~75 % de la
  ventaja en 1 s por jugada.
- **Con 512, 4 jugadores pierde la ventaja en win rate** (24,8 %); la receta vieja con 512 y temperatura 2
  (`g40`) daba +1,57 y 26,7 %: con pocos repartos, suavizar compensa (como con 7). Con 3 jugadores, 512
  todavía da +2,35 y 37,4 %.
- **Qué usar en vivo:** con GPU, la receta final; en CPU como la del lab, 4096 con 2 y 3 jugadores y 1024
  con 4 (4096 tarda 4,8 s); en una compu más lenta (Raspberry Pi 5, sin medir: estimo 4 a 6 veces más
  lenta), 1024 con 2 y 3 y 512 con temperatura 2 con 4.

## Etapa G terminada (6/12)

Recetas finales en `rotten_rl/search/agent.py` (`recipe`): con 2 a 4 jugadores, 4096 repartos sin
suavizar; con 5 a 7, 512 + 512 partículas con temperatura 4; `z = 0,5`. Sin GPU, 4 jugadores usa 1024
(`play.py --pimc` lo elige solo; `--pimc_samples` para otra cantidad). Resumen en `docs/plan.md`
("Avance por etapa", G).


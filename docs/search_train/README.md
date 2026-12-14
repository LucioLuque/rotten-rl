# Entrenar con la búsqueda

La red aprende de PIMC (idea anotada en `docs/plan.md`; antecedente: AlphaZe**, `docs/bibliografia.md`,
sección 3). PIMC le gana a la red sola con todas las cantidades de jugadores, porque en cada decisión
simula miles de repartos posibles y a veces encuentra una jugada mejor. Las sondas (`docs/explain/`)
mostraron que a la red le falta justo eso: no se arma una idea propia de las manos ajenas. Si la red
aprende a elegir lo que elige PIMC, debería mejorar sola, también con 7 jugadores, y sin el costo de PIMC
al jugar.

## Código (`scripts/search_train/`)

| Archivo | Qué hace |
|---|---|
| `generate.py` | La red juega partidas contra sí misma; en cada decisión de cada asiento, PIMC (`pimc.decide`, `z = 0,5`) calcula su jugada. Guarda la observación, las jugadas legales, la de la red y la de PIMC |
| `distill.py` | La red, desde la actual, aprende a elegir lo de PIMC (entropía cruzada sobre las jugadas legales; `--changed_weight` pesa más las decisiones que PIMC cambió). Valida en partidas aparte: cuánto elige lo de PIMC donde PIMC cambió y cuánto mantiene lo suyo en el resto. Guarda una corrida (`config.json` y `checkpoints/`) que los torneos usan tal cual |

## Piloto (13/12, `queue55`)

Lo que podría invalidar la idea: PIMC cambia la jugada de la red en solo ~5 a 12 % de las decisiones, y
esos cambios salen de simulaciones que la red no ve: puede que no sean aprendibles. Piloto chico, antes
de escalar: datos de ~3 h por cantidad de jugadores (3 y 7), dos variantes de ajuste y un torneo de la red
nueva sola contra la vieja sola con los mismos repartos. Si la red nueva no le gana a la vieja, no se
escala.

## Resultado del piloto (13/12): copiar las jugadas de PIMC no mejora a la red

Datos: 260 mil decisiones con 3 jugadores (1200 partidas, 29 min; PIMC cambia el 6,1 %) y 130 mil con 7
(260 partidas, 37 min; 3,9 %). Generar es barato. Torneos de 4000 repartos por par, contra la red original
(puntos por partida; resultados en `runs/lab/labo-s004-14/search_train/`):

| 3 jugadores | correcciones usadas | aprende (validación) | mantiene lo suyo | contra la original |
|---|---|---|---|---|
| `d30w1` | todas (6,1 %) | 9 % | 97,4 % | −0,24 ± 0,08 |
| `d30w4` | todas, peso 4 | 15 % | 95,1 % | −0,86 ± 0,11 |
| `d30z2` | seguras, ≥ 2 errores estándar (1,5 %) | 10 % | 97,0 % | −0,26 ± 0,08 |
| `d30z3` | muy seguras, ≥ 3 (0,6 %) | 13 % | 96,9 % | −0,28 ± 0,08 |
| `d30self` | ninguna (control: solo sus jugadas) | — | 96,7 % | −0,25 ± 0,08 |
| `d30lr` | seguras, lr 1e-5 (10 veces menor) | 4 % | 98,4 % | −0,08 ± 0,06 |

Con 7 jugadores, `d72w1` y `d72w4`: −0,06 ± 0,04 (iguales a la original).

- **El problema no es el ruido de PIMC sino el ajuste**: entrenando solo hacia sus propias jugadas
  (`d30self`) la red cambia el 3 % de sus decisiones y pierde lo mismo. El aprendizaje supervisado sobre
  esta red, entrenada con PPO, la desarma; las correcciones de PIMC (pocas, de 1 a 6 %) no lo compensan.
- Las correcciones casi no se aprenden (4 a 15 % en partidas aparte): dependen de simulaciones que la red
  no ve.

Qué queda, si se retoma: meter a PIMC dentro del entrenamiento por refuerzo en vez de un ajuste aparte
(PPO con un término que acerque a la red a la jugada de PIMC, sin dejar el objetivo de RL, que es lo que
evita la deriva), o usar a PIMC para el valor (el crítico) en vez de la política. Las dos son más caras de
implementar y de correr.

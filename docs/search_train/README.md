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

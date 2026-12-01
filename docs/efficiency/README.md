# Eficiencia: una red más chica

Etapa F del plan del 16/11 (`docs/plan.md`): cuánta velocidad se gana con una red más chica sin perder
calidad. Importa para jugar rápido y, sobre todo, si después se busca al jugar (PIMC, etapa G), que
evalúa la red muchas veces por jugada.

## Experimento (26/11)

Especialistas con formatos con dos capas de 256 en vez de 512 (`--hidden 256,256`), misma receta y 24M:
`w20` (2 jugadores) contra `m20` y `w72` (7 jugadores, con `--obs_bf16`) contra `m72`, torneo con
formatos. Vale si pierde menos de 0,3 por partida. Cola `queue42` en la -14. Si sirve, sigo con 3 a 6.

## Resultados

**`w20` (26/11, 2 jugadores, red de 256): empata con `m20` y entrena 1,65 veces más rápido.** Torneo con
formatos (1000 repartos por cruce): `w20` contra `m20` **+0,13 por partida, 49,8 %, 11/16 cruces**
(empate, dentro del ruido); contra la heurística 86,5 % (`m20` 86,2 %). Curvas iguales (win rate,
cantos exactos, entropía, varianza explicada); la KL y los pasos recortados, más bajos (con menos
parámetros, cada actualización cambia menos la política). Velocidad: 4.850 partidas/s por semilla contra
2.940 de la red de 512 con el mismo código (`m20c`; `m20` va a 2.542 porque se entrenó con relleno).

Repetido con 5000 repartos por cruce (otra semilla de repartos, 26/11): `w20` contra `m20` **+0,13 por
partida** (error estándar ~0,05, aproximado: los 16 cruces comparten repartos), 50,3 %, 11/16;
contra la heurística 86,1 % y 85,9 %. La diferencia se mantiene y es más grande que el error, pero es
chica (menos de la mitad del umbral de 0,3 que usamos para "gana"): la red de 256 es igual o apenas
mejor con 2 jugadores, no peor.

**`w72` (26/11, 7 jugadores, red de 256, 1.641 partidas/s por semilla contra ~905 de `m72`, 1,8 veces más
rápido): empate.** Torneo con formatos: `w72` contra `m72` −0,02 (5/16), `m72` contra `w72` −0,06 (5/16);
contra la heurística 43,1 % y 42,8 %.

**Conclusión: la red de 256 alcanza con 2 y con 7 jugadores** (empata, y entrena 1,65 a 1,8 veces más
rápido; al jugar, cada evaluación cuesta ~4 veces menos). Siguiente (26/11, de noche): `w30` … `w60`, para
tener los seis especialistas de 256.

**`w30` … `w60` (26 al 27/11, cola `queue42` y `queue43` en la -14; `w60` cortado a las 06:55 en 20,7M y
retomado a las 08:05): empatan los cuatro.** Torneos con formatos (1000 repartos por cruce, logs
`t_w30` … `t_w60` en `runs/lab/labo-s004-14/logs/`):

| jugadores | `w` contra `m` | `m` contra `w` | win rate contra la heurística (`w` / `m`) | velocidad (partidas/s por semilla, `w` / `m`) |
|---|---|---|---|---|
| 3 | +0,17 (33,5 %, 12/16) | −0,22 (33,1 %, 3/16) | 67,5 % / 67,5 % | 3.344 / 2.017 (1,66×) |
| 4 | −0,08 (25,1 %, 4/16) | +0,03 (24,9 %, 8/16) | 59,2 % / 58,8 % | 2.576 / 1.521 (1,69×) |
| 5 | −0,01 (20,1 %, 5/16) | +0,00 (19,9 %, 8/16) | 54,0 % / 54,2 % | 2.077 / 1.219 (1,70×) |
| 6 | +0,05 (16,7 %, 9/16) | −0,12 (16,6 %, 3/16) | 49,8 % / 49,9 % | 1.729 / 1.023 (1,69×) |

(Empate 1/n: 33,3 %, 25 %, 20 % y 16,7 %.) Todo dentro de 0,3; con 3 jugadores la de 256 queda apenas
arriba, como con 2. Curvas de entrenamiento iguales (win rate, cantos exactos, entropía); la varianza
explicada, apenas más baja con 256, y la KL, más baja al principio, como con `w20`.

**Conclusión de la F: la red de 256 alcanza con 2 a 7 jugadores** (empata en los seis y entrena 1,66 a
1,8 veces más rápido). Los seis especialistas de 256 (`w20`, `w30`, `w40`, `w50`, `w60`, `w72`) quedan
como candidatos a reemplazar a `m20` … `m72` en `data/agents/` para jugar (pendiente decidirlo).

**Red de 128 (decidido el 30/11): no por ahora.** Contra la de 256 ganaría menos en entrenamiento (pesa
cada vez más el motor del juego; estimo 1,2 a 1,4 veces, sin medir) y al jugar ya no hace falta. Se
prueba solo si en la etapa G PIMC necesita más velocidad y lo que cuesta es evaluar la red: primero
`w20` y `w72` con `--hidden 128,128` (~5 a 6 horas de lab), con el mismo criterio de empate (0,3).

**30/11: los de 256 pasan a ser los agentes para jugar** (`data/agents/<n>p`, semilla 0 de `w20` …
`w72`, `scripts/agents/export_agents.py`): empatan o quedan apenas arriba de los de 512 y cuestan ~4
veces menos por jugada.

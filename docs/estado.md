# Estado del proyecto

**Una foto, no un diario:** al terminar algo, se reemplaza lo que cambió (no se agregan notas arriba).
La historia está en `docs/reportes/` (una noche por archivo) y en `docs/historia.md` (el estado.md
viejo, hasta el 2/12/2026). El plan, en `docs/plan.md`.

Actualizado: 3/12/2026 10:15.

## Dónde estamos

- **Etapa G del plan: búsqueda al jugar (PIMC)**, desde el 30/11 (`docs/search/README.md`). Las etapas A
  a F están terminadas (`docs/plan.md`, "Avance por etapa"). Después vienen H (estilo de cada rival) e
  I (explicabilidad), más ideas anotadas en el plan.
- **Forma de trabajo de G:** las variantes de PIMC se prueban solo con 2 y 7 jugadores hasta su meseta;
  con 3 a 6, una corrida de confirmación cada uno.

## Lo mejor que hay

**Agentes para jugar** (`data/agents/<n>p`, los que carga `scripts/play.py`): semilla 0 de `w20` …
`w72`, una red por cantidad de jugadores (2 capas de 256), PPO en JAX con self-play, 24M partidas, con
formatos de partida (`--formats`, observación de 1079 valores). Receta: tasa 3e-4 que baja a 0, 2 épocas,
minilote 1024, lotes de 512 partidas, entropía 0,06 (2–4 jugadores), 0,08 (5) y 0,1 (6–7), 4 semillas
por proceso; con 7, `--obs_bf16`. Corridas en `runs/lab/labo-s004-14/runs/`.

**PIMC sobre esos agentes** (PIMC en un asiento contra la red sola en ese asiento, mismos repartos):

| Jugadores | Mejor receta hasta ahora | Puntos por partida | Win rate (red sola) |
|---|---|---|---|
| 2 | 4096 repartos, `z = 0,5`, sin suavizar, sin partículas | +9,26 | 59,8 % (50,0 %) |
| 3 | 512, temperatura 2, `z = 0,5` (confirmación) | +2,40 | 37,7 % (33,3 %) |
| 4 | 512, temperatura 2, `z = 0,5` (confirmación) | +1,57 | 26,7 % (25,0 %) |
| 5 | 256, temperatura 4, `z = 1` (confirmación) | +0,84 | 20,3 % (20,0 %) |
| 6 | 256, temperatura 4, `z = 1` (confirmación) | +0,64 | 17,8 % (16,7 %) |
| 7 | 512 + 512 partículas, temperatura 4, `z = 1` | +1,05 | 17,8 % (14,3 %) |

Con 2 y con 7, sigue subiendo con más repartos: ninguno llegó a su meseta. Al jugar en vivo, hasta 5 s
por jugada está bien (en la GPU, una jugada con 1024 repartos tarda 7 a 25 ms; en 4 núcleos de CPU, 0,5 a
1,9 s). Resultados de cada corrida: `runs/lab/labo-s004-14/pimc/`.

**Descartado (no mejoró):** red de 512 frente a la de 256 (empata, `docs/efficiency/`); red de 1024;
observación con datos derivados y orden de la ronda (`--obs_extra`, `docs/observation/`); modelo único
de 2 a 7 (`docs/single_model/`); premio por ganar la partida (`docs/match_value/`); tarea auxiliar,
canto y juego separados, liga con varios asientos (etapa B). En PIMC: sortear las jugadas en las
simulaciones, temperatura 8, y con 2 jugadores suavizar o usar partículas.

## Qué corre

- **Nada todavía; `queue48` se lanza hoy a las 15:35.** Después de la reserva del 2/12 no hubo acceso
  (la conexión autenticaba y se cerraba, en los dos slots, hasta el 3/12 a las 08:06). A las 10:04 del
  3/12 la -14 volvió (encendida desde las 09:53), con `~/scratch` intacto. Pero apareció en el
  calendario un evento nuevo, **hoy de 11:00 a 15:00** (lab cerrado de 10:30 a 15:30), y la cola no
  lanzó nada (`--no_launch_after lab`). La lanza el temporizador `podrida-launch-1535` (archivo en
  `/etc/systemd/system`) con `scripts/lab/relaunch_queue.sh queue48 queue48b`, que levanta también el
  vigilante y el respaldo. Log en `runs/lab/launch_1535.log`.
- **`queue48`** (`docs/search/queue48.txt`): `g20x` (2 jugadores, 8192 repartos), `g72b1` (7,
  `z = 0,5` + 512 + 512 partículas, 256 partidas) y `g72b2` (7, 1024 + 1024, 128 partidas). ~10 h 30 min
  en total: termina alrededor de las 02:00 del 4/12, antes del cierre de las 07:00.

## Próximos pasos

1. `queue48` (meseta de 2 y 7 jugadores).
2. Con las recetas finales de 2 y 7, una confirmación por cada 3 a 6 (con partículas en 5 y 6).
3. Elegir cuántos repartos usar en vivo (hasta 5 s por jugada) y llevar PIMC a `play.py`.
4. Después de G: etapa I (explicar las decisiones con las cuentas de PIMC), H (estilo de cada rival) y
   la idea de entrenar con la búsqueda (como AlphaZero). Ver `docs/plan.md`.

## Cómo retomar

- **Desde dónde:** el servidor (`luqo-server`). VPN con `vpn on` / `vpn off` (apagarla al terminar).
- **Máquina:** `labs004b` (slot 2) entra a la **labo-s004-14** (RTX 4090), la nuestra. `labs004` (slot 1)
  entra a la -13, que dejamos para otro usuario: no usarla. Verificar `hostname` antes de lanzar.
- **Horario:** `env -u PYTHONPATH python3 -m rotten_rl.lab_hours` (ventana según el calendario del aula).
  Nada se conecta con el lab cerrado (`docs/tecnico/lab-s004.md`).
- **Lanzar una cola:** copiarla a `~/scratch/<cola>.txt` y `bash ~/rotten-rl/scripts/lab/start_queue.sh
  <cola>` (tmux, log en `~/scratch/logs/<cola>.log`). Lo que quede cortado se retoma con
  `scripts/lab/relaunch_queue.sh <cola vieja> <cola nueva>`.
- **Vigilar:** `scripts/lab/watch_queue.sh` como unidad de systemd (`podrida-watch`); respaldo de
  entrenamientos con `scripts/lab/backup_loop.sh` (`podrida-backup`). Temporizadores, como archivos en
  `/etc/systemd/system` (los de `systemd-run --on-calendar` se pierden si el servidor se reinicia).
- **Tests de JAX:** solo en el lab (el servidor no tiene AVX2): `~/scratch/work/venvs/jax/bin/python -m
  pytest -p no:anyio tests/` con `CUDA_VISIBLE_DEVICES=`.

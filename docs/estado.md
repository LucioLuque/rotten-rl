# Estado del proyecto

**Una foto, no un diario:** al terminar algo, se reemplaza lo que cambió (no se agregan notas arriba).
La historia está en `docs/reportes/` (una noche por archivo) y en `docs/historia.md` (el estado.md
viejo, hasta el 2/12/2026). El plan, en `docs/plan.md`.

Actualizado: 8/12/2026 16:00.

## Dónde estamos

- **Etapa H del plan: estilo de cada rival**, desde el 7/12 (`docs/styles/README.md`). La I
  (explicabilidad) está hecha salvo mi prueba jugando; la G terminó el 6/12. Las etapas, en `docs/plan.md`.
- **Diseño de la I** (`docs/plan.md`): sirve sin PIMC (explica la red sola) y usa PIMC si está; si lo
  complementa o lo reemplaza, se decide al verlo andando.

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
| 3 | 4096, `z = 0,5`, sin suavizar (`g31`, receta de 2) | +4,05 | 40,0 % (33,3 %) |
| 4 | 4096, `z = 0,5`, sin suavizar (`g41`, receta de 2; la de 7, `g41b`: +1,77) | +2,87 | 27,0 % (25,0 %) |
| 5 | 512 + 512 partículas, temperatura 4, `z = 0,5` (`g51`, receta de 7) | +1,60 | 23,0 % (20,0 %) |
| 6 | 512 + 512 partículas, temperatura 4, `z = 0,5` (`g61`, receta de 7) | +1,11 | 18,2 % (16,7 %) |
| 7 | 512 + 512 partículas, temperatura 4, `z = 0,5` (`g72b1`) | +1,20 | 16,7 % (14,3 %) |

Con 2 jugadores llegó a la meseta: con 8192 repartos (`g20x`, 3/12) da +9,78 ± 0,71 y 59,2 %, lo mismo que con 4096 dentro del ruido y al doble de tiempo; queda 4096. La receta de 7 (temperatura 4 + partículas) con 2 es mucho peor: +3,53 (`g20y`, 512 + 512) y +4,19 (`g20z`, 2048 + 2048, contra +9,26 con 4096 sin suavizar). Con 7, `g72b1` (`z = 0,5` + 512 + 512 partículas, temperatura 4, 256 partidas) da +1,20 ± 0,20 y 16,7 % (red sola 14,3 %): en puntos, a la par de `g72za` y `g72aa` (+1,16 y +1,05, con la mitad de error), pero no más; `g72b2` (1024 + 1024, 128 partidas) da +1,34 ± 0,31 y 16,5 %: sigue en la misma zona, el doble de cómputo no la mueve claramente. La receta de 2 con 7 (4096 repartos sin suavizar) da lo mismo: +1,17 ± 0,31 y 16,3 % (`g72c4k`, 128 partidas, 8 h 36 min; el adelanto de 32 partidas, +1,55, era ruido). **Con 7, todas las recetas quedan en +1,2 a +1,3**: es la meseta, y la más barata es `g72b1` (512 + 512, temperatura 4). Al jugar en vivo, hasta 5 s
por jugada está bien. Con las recetas finales (5/12, `scripts/search/time_recipes.sh`): en la GPU, 15 a
31 ms; en 4 núcleos de CPU, 2,4 / 3,6 / 4,8 s con 2 / 3 / 4 jugadores y 1,3 a 1,9 s con 5 a 7 (4 queda
justo; tabla en `docs/search/README.md`). Resultados de cada corrida: `runs/lab/labo-s004-14/pimc/`.

**Descartado (no mejoró):** red de 512 frente a la de 256 (empata, `docs/efficiency/`); red de 1024;
observación con datos derivados y orden de la ronda (`--obs_extra`, `docs/observation/`); modelo único
de 2 a 7 (`docs/single_model/`); premio por ganar la partida (`docs/match_value/`); tarea auxiliar,
canto y juego separados, liga con varios asientos (etapa B). En PIMC: sortear las jugadas en las
simulaciones, temperatura 8, y con 2 jugadores suavizar o usar partículas.

## Qué corre

- **`queue54` en la -14 desde las 15:54 del 8/12** (`docs/styles/queue54.txt`): la inferencia de
  estilos, completa. `h3dni` (rivales conservadores), `h3c0`/`h3c0i` (control: rivales como la red),
  `h3mx`/`h3mxi`/`h3mxo` (mesa mezclada: un rival +4 y otro −6; no lo sabe / lo infiere / lo conoce),
  todas de 3 jugadores, 256 partidas, ~1 h 15 min; y `h7upi` (7 jugadores, ~2 h 15 min). Termina ~01:00.
  Corre desde `~/scratch/rr-sync`. Vigilante y respaldo activos; VPN prendida.

## Pendiente de mí (Lucio)

Pruebas que necesitan pantalla y una compu con AVX2 (el servidor no tiene; ver si la notebook tiene:
`grep -o avx2 /proc/cpuinfo | head -1`), con JAX y pygame instalados. Antes, copiar `data/agents/`
desde el servidor (las redes no están en git: `checkpoints/` y `value.npz` se ignoran), por ejemplo
`rsync -a luqo-server:Documents/PodridaRL/data/agents/ data/agents/`:

- `python scripts/play.py --players 3 --pimc`: los rivales juegan con PIMC. Ver que compile (hasta un
  minuto al empezar) y que cada jugada de un rival tarde lo esperado (1 a 4 s sin GPU).
- `python scripts/play.py --players 3 --explain`: tecla **E** (por qué jugó eso el último rival, o en mi
  turno qué haría la red), **M** (mis momentos críticos) y **T** (cómo canta la red, en reglas). Ver si
  se entienden y si sirven.
- Las dos juntas (`--pimc --explain`) y con 7 jugadores.
- Juntar partidas mías con `--profile` (para la etapa H).

## Próximos pasos

1. **Etapa H** (`docs/styles/README.md`). Con 3 jugadores, conocer el estilo de canto de los rivales
   duplica lo que gana PIMC (+3,2 → +6,2 con arriesgados; +3,0 → +6,8 con conservadores), y la
   inferencia durante la partida (`--infer_style`) recupera dos tercios (+5,1). Con 7, conocerlo no
   ayuda. Sigue: inferencia con conservadores y con 7, rivales como la red (control), mesas mezcladas, y
   llevarlo a `play.py`.
2. **Etapa I** (`docs/explain/README.md`). Hecho: explicaciones por decisión (`rotten_rl/explain/`,
   `play.py --explain`), medidas (calibradas; el motivo, lo menos firme), el crítico de la red, y el 7/12
   los niveles 3 y 4 y el canto en reglas: la red calcula su fuerza en triunfos y si va a cumplir, no se
   arma idea propia de las manos ajenas, no mira el puntaje de la partida, y un árbol de 8 casos imita su
   canto (55 % exacto y 90 % a 1 o menos con 3 jugadores; 73 % y 98 % con 7). También en `play.py`:
   qué pesó en cada decisión y el canto en reglas (T), para 2 a 7 jugadores. **Falta solo probarlo
   jugando** (abajo); con eso la I queda completa.
3. Mis pruebas (arriba).
4. Después: H (estilo de cada rival) y la idea de entrenar con la búsqueda (como AlphaZe**). Ver
   `docs/plan.md`.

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

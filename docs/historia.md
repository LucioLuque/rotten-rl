# Historia del proyecto (el estado.md viejo)

Hasta el 2/12/2026 este era `docs/estado.md`: cada novedad se agregaba arriba de la anterior y nunca se
borraba nada. Lo dejo tal cual, como registro. El estado actual está en `docs/estado.md` (una foto que
se reemplaza) y el detalle de cada noche, en `docs/reportes/`.

## Hecho

- Motor del juego, wrapper de OpenSpiel (observación de 808, 2 a 7 jugadores) y entrenamiento NFSP.
- Evaluación contra random, heurística y la versión anterior del agente, rotando asiento.
- Heurística con pesos de canto calibrados según la cantidad de jugadores.
- Entorno funcionando en el laboratorio S004 (`labo-s004-04`), unas 6 veces más rápido que la laptop.

## Corridas

| Corrida | Dónde | Config | Estado | Resultado |
|---|---|---|---|---|
| `baseline2p_20260726-230529` | otra máquina | 2 jugadores, 1M episodios | Solo llegó a la evaluación del episodio 0 | — |
| `nfsp2p_50k_20261025-175802` | lab | NFSP, 2 jugadores, 50k episodios, **con los dos bugs** | Terminada (49 min) | Plana: vs random 0.51, vs heurística 0.22, acierto de canto 0.25, igual que sin entrenar |
| `diag_dqn2p` | lab | DQN solo vs random, 2 jugadores, 20k episodios, reward arreglado | Terminada (20 min) | vs random 0.71, vs heurística 0.44 (de 0.14), acierto de canto 0.37 (de 0.26); canta de más (sesgo +0.8 vs heurística) |
| `nfsp2p_50k_fix_20261025-184740` | lab, `~/rotten-rl/runs/` | NFSP, 2 jugadores, 50k episodios, con los dos arreglos, lr 0.01 | Terminada | Estancada: vs random 0.57, vs heurística 0.27 (diff −19.7), acierto de canto 0.24, sesgo +0.64 |
| `nfsp2p_50k_lr1e-3_20261025-191935` | lab, `~/scratch/runs/` | Igual, con lr 0.001 (RL y SL), loop propio | Terminada (~35 min) | vs random 0.70, vs heurística **0.46 (diff −4.6)**, acierto de canto 0.33, sesgo +0.24 (vs random) / +0.40 (vs heurística) |
| `nfsp2p_50k_lr3e-4_20261025-191935` | lab, `~/scratch/runs/` | Igual, con lr 0.0003 (RL y SL), loop propio | Terminada (~35 min) | vs random 0.69, vs heurística 0.41 (diff −7.7), acierto de canto 0.34, sesgo +0.28 / +0.47 |

### En curso desde el 25/10/2026 20:00 (cortan solas a las 06:55)

- `nfsp2p_1M_lr1e-3` (tmux `long`): NFSP 2 jugadores, 1M episodios, lr 0.001, eval cada 25k con
  500 partidas, checkpoint cada 25k. No termina en una noche: seguir con `--resume`.
- Cola de experimentos (tmux `queue`, `scripts/run_queue.py`, cola en `~/scratch/queue.txt`, 5 a la
  vez): barrido 1, todos 50k episodios con lr 0.001 y eval de 500 partidas, cambiando una cosa por
  vez: `e00_base`, `e01_seed1`, `e06_seed2` (para medir el ruido entre semillas),
  `e02_antic0.2`, `e03_antic0.3`, `e04_relative` (reward relativo), `e05_h512` (capas de 512),
  `e07_rl3e-4` (lr del DQN 0.0003), `e08_batch256`, `e09_learn32`.
- Comparar con `python scripts/eval/summarize_runs.py --runs_dir ~/scratch/runs --filter e0`.

Resultados del barrido 1 (promedio de las últimas 3 evaluaciones de 500 partidas, vs heurística):

| Experimento | win | diff | acierto de canto | sesgo |
|---|---|---|---|---|
| `e00_base` (semilla 0) | 0.389 | −9.0 | 0.313 | +0.36 |
| `e01_seed1` | 0.399 | −8.6 | 0.306 | +0.45 |
| `e02_antic0.2` | 0.391 | −8.7 | 0.312 | +0.37 |
| `e03_antic0.3` | 0.403 | −7.9 | 0.313 | +0.48 |
| `e04_relative` | **0.428** | **−6.3** | 0.316 | +0.36 |

- Ruido entre semillas: ~±0.01 de win y ±0.5 de diff.
- `anticipatory_param` casi no cambia nada. El reward relativo parece ayudar (a confirmar con
  otras semillas). Todas cantan de más y rondan 0.40 vs heurística a los 50k.
- Barrido 2, agregado a la cola: `e10_relative_seed1`, `e11_relative_seed2`,
  `e12_relative_antic0.3`, `e13_eps0.2` (ε inicial 0.2) y `e14_relative_200k` (200k episodios).
- Desde las 21:36 hay una segunda cola (tmux `queue2`, `~/scratch/queue2.txt`) con
  `--max_total 11`: cuenta todos los entrenamientos de la máquina y solo lanza si hay menos de 11
  (el límite se cambia en caliente en `~/scratch/queue2.txt.max_total`). La primera cola sigue con
  sus 5 hasta terminar su lista. Barrido 3 en `queue2`: `e15_relative_lr3e-4`, `e16_sl1e-4`,
  `e17_antic0.05`, `e18_relative_eps0.2`, `e19_3p_base` y `e20_3p_relative` (primeras pruebas con
  3 jugadores), `e21_relative_h512`.

Resultados del barrido 1 completo y parte del 2 y 3 (vs heurística, promedio de las últimas 3
evaluaciones):

| Configuración | Corridas | win | diff |
|---|---|---|---|
| Base | `e00`, `e01`, `e06` | 0.39 / 0.40 / 0.42 | −9.0 / −8.6 / −8.7 |
| Reward relativo | `e04`, `e10`, `e11` | 0.43 / 0.42 / 0.42 | −6.3 / −6.8 / −6.1 |
| Capas de 512 | `e05` | 0.42 | −6.6 |
| lr del DQN 0.0003 | `e07` | 0.43 | −6.3 |
| Batch 256 | `e08` | 0.43 | −7.1 |
| Aprender cada 32 pasos | `e09` | 0.41 | −7.7 |
| Corrida larga a los 100k | `nfsp2p_1M_lr1e-3` | 0.43 | −6.1 |

- **Reward relativo confirmado** con 3 semillas: ~2.4 puntos mejor (el ruido entre semillas de la
  base es de ±0.2 puntos de diff).
- Capas de 512, lr del DQN 0.0003 y batch 256 mejoran 1.5–2.5 puntos (una semilla cada uno).
- La corrida larga sigue mejorando con más episodios.
- 3 jugadores (`e19`, a los 20k): vs random 0.64 (empate 0.33), vs heurística solo 0.12, y canta de
  menos (sesgo −0.15 a −0.24).
- Barrido 4, agregado a `queue2`: combinar reward relativo + lr del DQN 0.0003 + capas de 512 +
  batch 256, con 3 semillas (`e22`–`e24`, 50k) y una de 200k (`e25_combo_200k`).

### Cuántas corridas en paralelo (25/10/2026 ~23:00)

Con 11 entrenamientos a la vez, cada uno va a ~106 ms/episodio; con 6, a ~50. **11 es peor incluso
en total** (11/106 = 0.104 episodios/ms contra 6/50 = 0.120). Fijar la corrida larga a un núcleo
exclusivo no la aceleró (~96 → ~109 ms/ep), así que el freno no es compartir núcleo sino recursos
comunes (caché, memoria, frecuencia). Se bajó `~/scratch/queue2.txt.max_total` a 6 (las que ya
corren terminan; no se lanzan reemplazos hasta bajar de 6).

**Medido el 26/10/2026 con la máquina libre** (`scripts/dev/bench_parallel.py --ns
1,2,4,6,8,12,16,20,24 --episodes 2000`, NFSP de 2 jugadores, buffers chicos):

| A la vez | ms/episodio (mín / media / máx) | Episodios/s en total | Cuánto se frena cada una |
|---|---|---|---|
| 1 | 35.3 / 35.3 / 35.3 | 28.3 | 1.00× |
| 2 | 36.6 / 36.7 / 36.8 | 54.5 | 1.04× |
| 4 | 38.6 / 38.9 / 39.1 | 102.7 | 1.10× |
| 6 | 41.9 / 42.3 / 42.8 | 141.8 | 1.20× |
| 8 | 46.6 / 47.4 / 48.2 | 168.8 | 1.34× |
| 12 | 52.6 / 57.2 / 65.1 | 211.7 | 1.62× |
| 16 | 58.0 / 68.1 / 80.4 | 237.3 | 1.93× |
| 20 | 64.2 / 80.8 / 96.9 | 251.2 | 2.29× |
| 24 | 72.8 / 107.1 / 134.4 | 233.4 | 3.03× |

El total sube hasta ~20 a la vez y con 24 baja. Hasta 8 cada corrida se frena poco; con 12 o más
el total crece cada vez menos y cada corrida tarda mucho más. Con buffers grandes (NFSP con
reservoir de millones) se frena antes: la noche del 25, con 11 a la vez, iban a ~106 ms/episodio.
Criterio: **hasta 8 a la vez** si importa que terminen rápido (comparaciones para la mañana);
**12–16** si son muchos experimentos independientes y no importa cuándo termina cada uno.

### Plan a partir de la bibliografía (ver `docs/bibliografia.md`)

Probar, en orden y con 3 semillas cada uno:
1. Cada ronda como episodio (Wizard; Suphx).
2. Una red compartida por todos los asientos (Wizard).
3. DQN compartido y PPO en self-play contra la política actual, como alternativas a NFSP (Wizard,
   Big 2 2026, DouZero; NFSP no tiene garantías con más de 2 jugadores).
4. Canto y juego separados (Wizard, Judgement, AlphaDou; el canto es la decisión que más pesa).
5. Evaluación con repartos espejo (menos varianza).

**Hecho (25/10/2026 ~23:30):** `rotten_rl/algorithms/` con una interfaz común (`base.py`), NFSP
movido ahí (`nfsp.py`) y DQN con red compartida por todos los asientos (`dqn.py`, implementación
propia), y un solo `scripts/train.py --algo nfsp|dqn` con `--round_episodes` (1 y 2 del plan).
`train_nfsp.py` quedó como alias. Validado en el lab: `train.py --algo nfsp` da CSVs idénticos byte
a byte al código anterior; retoma checkpoints del formato viejo; DQN compartido con rondas como
episodios pasa de 0.49 a 0.71 vs random en 1.500 episodios.

**PPO (~23:40):** `rotten_rl/algorithms/ppo.py`, política y crítico compartidos, self-play contra
la política actual, entropía 0.01, 5 épocas por lote de 32 partidas (Big 2 2026; MAPPO). Se
retoma idéntico desde un checkpoint aunque corte con un lote a medio juntar. 29 tests. Prueba
corta en el lab (2 jugadores, relativo, rondas como episodios): a los 2.000 episodios, 0.69 vs
random y 0.42 vs heurística (diff −6.5), lo mismo que NFSP a los 50k. Barrido 6 en `queue2`:
`p10`–`p12` (PPO + rondas como episodios, 3 semillas) y `p20_ppo_game_s0` (sin rondas).

Barrido 5 en `queue2` (arranca a medida que se liberan lugares, límite 6), todo 2 jugadores, 50k,
reward relativo:
- `r00`–`r02`: NFSP con la combinación (lr DQN 0.0003, capas 512, batch 256) + `--round_episodes`.
  Comparar con `e22`–`e24` (lo mismo sin rondas como episodios).
- `r10`–`r12`: DQN compartido + `--round_episodes` (lr 0.0005, capas 512, batch 256, replay 300k).
- `r20_dqn_game_s0`: DQN compartido sin rondas como episodios (para separar los dos efectos).

`e14_relative_200k` se cortó a los 52.5k (redundante con `e25_combo_200k` y la corrida larga;
tiene checkpoint si hiciera falta).

PSRO no se descarta, pero baja de prioridad: con más de 2 jugadores no tiene garantías, y en Big 2
el self-play contra la política actual le ganó a entrenar contra un conjunto de versiones
anteriores. Entra después, para medir y mejorar la robustez de un agente ya fuerte.

### Lunes 26/10/2026

Resultados finales de la noche del 25 en `docs/reportes/2026-10-25.md` ("Resultados finales"). En resumen:
DQN y PPO compartidos con rondas como episodios le ganan a la heurística con 2 jugadores (3
semillas cada uno, diferencia entre ellos dentro del ruido) y empatan con ella con 3 jugadores;
NFSP queda atrás.

Decidido:
- NFSP queda como referencia; la corrida larga `nfsp2p_1M_lr1e-3` no se retoma (375k episodios:
  0.53 vs heurística, diff +3.0).
- Se sacó la compatibilidad con el código viejo: el alias `train_nfsp.py`, la lectura de
  checkpoints del formato anterior a `rotten_rl/algorithms/` y `past_nets`. Las corridas lanzadas
  antes de ese cambio ya no se retoman (sus métricas y redes siguen en `~/scratch/runs/`).
- Se pasa a 3 jugadores, con DQN y PPO compartidos en paralelo, para elegir algoritmo. 2
  jugadores queda como banco de pruebas rápido para los cambios de código.

**Partidas en lote y GPU** (`--vector_games 32 --device cuda`, `rotten_rl/vector.py`): DQN y PPO
juegan 32 partidas a la vez y la red decide en lote en la RTX 4090 del lab; la evaluación también
juega sus partidas a la vez y DQN tiene el replay buffer espejado en la GPU. PPO de 3 jugadores
pasa de ~210 a ~16–37 ms por partida, DQN de ~400 a ~30. Validado contra `q10`/`q20`: aprende
igual (ver `docs/reportes/2026-10-26.md`). En la GPU conviene **8 corridas a la vez** (~220 partidas/s en
total). `run_queue.py` le deja la GPU visible a las corridas con `--device cuda`. Lo que queda por
optimizar: `docs/tecnico/optimizacion.md`.

El barrido 7 (`t10`–`t22`, `u10`/`u20`, de a una en CPU) se cortó a las 23:19 para pasar al modo
en lote (tienen checkpoint). Lo reemplaza el barrido 8 (`w*`, en lote, `~/scratch/queue4.txt`).

### Resultados de la noche del 26 al 27/10 (detalle en `docs/reportes/2026-10-26.md`)

- **PPO le gana a DQN** con 3 y 4 jugadores (3 semillas, 200k) y tarda la mitad: se sigue con
  PPO compartido (`--algo ppo --round_episodes --reward_scheme relative --vector_games 32
  --device cuda`, capas 512,512). DQN y NFSP quedan como referencia.
- PPO contra la heurística, 200k, 3 semillas: 3 jugadores 0.426–0.431 (empate 0.333), 4
  jugadores 0.364–0.387 (empate 0.25), 5 jugadores 0.332–0.346 (empate 0.20). 7 jugadores
  (`y70`, una semilla) ya le gana a los 50k; quedó con checkpoint.
- Con lotes de 32 partidas, PPO con 3 jugadores se estanca en ~0.43. 128 partidas por
  actualización dio 0.458 (una semilla, sin confirmar); 64, igual que 32. Capas de 1024 y
  entropía 0.005 no ayudan.

Corridas con checkpoint para retomar (`--resume`): `y70_ppo_7p_s0` (7 jugadores), `x11` (= `w10`
seguida hacia 1M; con lotes de 32 ya no mejora, no hace falta), `x26`, `x27` (lotes de 64). Están
en `/scratch` de la labo-s004-04; desde el 27/10 07:32 el lab nos asigna la labo-s004-17 (ver
`docs/reportes/2026-10-26.md`), así que solo se pueden retomar si volvemos a la -04.

### Noche del 27 al 28/10 (detalle en `docs/reportes/2026-10-27.md`)

En la labo-s004-17 (entorno armado de cero; lo de la -04 no se puede retomar). Cola `queue5`,
8 a la vez en la GPU: PPO de 3 jugadores (`z10` base, `z11`–`z13` lotes de 128, `z14` tasa que
baja, `z15` inicialización ortogonal), `z40` (4 jugadores, lotes de 128) y `z70`–`z72` (7
jugadores). En CPU, la ronda de 2 cartas: 3 jugadores exacta y 4 agrupada. Perfil de 7
jugadores: el juego en Python es ~25% del tiempo, así que el C++ no es urgente.

Resultados hasta la 01:15: **PPO con lotes de 128 partidas por actualización** confirmado con 3
semillas (3 jugadores, 0.441–0.447 vs heurística contra 0.421 de la base; en el torneo le gana a
la base por 1.4–1.9 puntos por partida) y con 4 jugadores (0.393 contra 0.364–0.387). La tasa que
baja ayuda casi igual (una semilla); la inicialización ortogonal, no. Jugar la acción más probable
le gana a muestrear. En la ronda de 1 carta, todos los agentes cantan casi como el equilibrio
(pierden 0.01–0.08 puntos por ronda, la heurística 0.37). Recomendación: usar en PPO
`--ppo_rollout_episodes 128`.

Cierre de la noche (06:30): **lotes de 128 + tasa que baja** (`--ppo_anneal_lr`) da 0.463–0.467
con 3 jugadores (3 semillas) y 0.423 con 4 (antes 0.393); lotes de 128 también mejoran 5 (0.359)
y 7 jugadores (0.289). Con lotes de 256 o 512, 3 jugadores llega a ~0.50 (600k / 400k) y sigue
subiendo. Para retomar (en la -17, o desde el respaldo en `runs/lab/`): `z16r2`, `z18r2` (hacia
1M), `z21` (tasa que baja con horizonte 400k), `z51`, `z74`, `z75`. Próximo paso sugerido:
lotes de 256–512 + tasa que baja con horizonte largo, y llevarlo a 4–7 jugadores.

### Noche del 28 al 29/10 (detalle en `docs/reportes/2026-10-28.md`)

En la labo-s004-19 (otra vez entorno de cero; se subieron `z16`, `z18`, `z21` y `n3_exact` desde
el respaldo). Cola `queue6`, 8 en la GPU: `z21r` (hasta 400k), lotes de 512 + tasa que baja con 3
jugadores y 3 semillas (`a10`–`a12`, 400k), 4 jugadores (`a40`) y 7 (`a70`) con lotes de 256 +
tasa que baja, y `z16r2`/`z18r2` hacia 1M. En CPU, la ronda de 2 cartas exacta de 3 jugadores.
Probado: cortar la VPN no afecta a las corridas.
Todo terminó antes del corte (recuperado la noche del 29, otra vez en la -19): **3 jugadores
llega a un techo de ~0.52** contra la heurística con cualquier variante (lotes de 128 a 1024, con
o sin tasa que baja, 400k o 1M); con lotes de 256 + tasa que baja, 4 jugadores 0.45–0.46 (300k),
5 jugadores 0.40–0.41 (300k) y 7 jugadores 0.30–0.31 (200k), todas todavía subiendo al final.

### Noche del 29 al 30/10 (detalle en `docs/reportes/2026-10-29.md`)

Cola `queue7`, 8 en la GPU, todo con tasa que baja: horizontes largos para 7 (`b70`–`b72`,
375k), 5 (`b50`, 550k), 4 (`b40`, 700k) y 3 jugadores (`c10`, 900k); y la primera prueba del
**crítico centralizado** (`--ppo_critic central`, MAPPO: el crítico ve las manos ajenas al
entrenar) con 3 (`d10`) y 7 jugadores (`d70`), con la misma receta que `a10` y `a70`. En CPU,
torneo de 3 jugadores entre las variantes de anoche.
Resultados: **la tasa que baja con horizonte largo mejora en todos los tamaños de mesa** (3
jugadores 0.546 a los 900k, 4 0.485 a los 700k, 5 0.433 a los 550k, 7 0.330–0.333 a los 375k;
`c10` le gana a todas las variantes de 3 jugadores por +2.2 puntos por partida). El crítico
central no cambia nada por ahora (falta confirmarlo con `d11`/`d12`). Para retomar: `d11`, `d12`,
`e70` (7 jugadores hacia 750k).
Torneo (23:10): entre variantes con tasa que baja, las diferencias son del tamaño del ruido
entre semillas; la tasa fija hasta 1M queda apenas arriba. **La heurística ya no mide el progreso
con 3 jugadores** (`z18` de 400k a 1M le saca +2.5 puntos por partida a su versión anterior, pero
contra la heurística pasa de 0.50 a 0.52): desde ahora, 3 jugadores se compara en torneo.

Crítico central con 3 semillas (torneo del 30/10): ventaja chica de ~0.4 puntos por partida, a ~2
errores estándar y con semillas que se pisan; mucho menos que alargar el horizonte. Detalle en
`docs/reportes/2026-10-30.md`.

2 jugadores con la receta actual (`f20`, `f22`, 1M, 31/10): 0.73 contra la heurística (+22.5 puntos
por partida; antes 0.55–0.58). Lotes de 256 y 512 no se distinguen y sigue subiendo.

## Perfiles (30/10/2026)

Medir modelos contra formas de jugar, incluida la mía, y jugarles en la interfaz, empezando por
2 jugadores. Ya están la interfaz sobre el estado de OpenSpiel (`scripts/play.py`), el guardado de
decisiones, los perfiles `conservative`, `risky` y `play_to_lose`, y las situaciones elegidas
(`--spots`). El 31/10 las descarté (corté a las 6 respuestas): mi perfil sale de partidas enteras
contra el mejor modelo de 2 jugadores, y `f20`/`f22` están en la -19. Ver `docs/profiles/README.md`.

## Bugs encontrados (25/10/2026)

1. **Reward perdido entre turnos.** El juego da reward al cerrar cada ronda, pero cada agente solo
   ve los TimeSteps de sus turnos y `rl_environment` no acumula: el reward le llegaba solo al que
   jugaba justo después del cierre. Se perdía el 46% del reward con 2 jugadores, 69% con 4 y 74% con
   7. Arreglado con `rotten_rl.training.with_pending_reward`; lo cubre un test.
2. **Exploración del DQN de NFSP.** OpenSpiel 2.x usa por defecto ε de 1.0 a 0.1 en 1M pasos: la
   best-response jugaba casi al azar y la avg-policy lo imitaba. Ahora el script usa 0.06 → 0.001
   (valores del paper).

## Próximos pasos

### Qué sigue (16/11/2026 07:00)

> **2/12 05:30: segunda noche de la etapa G** (`docs/search/README.md`, reporte `docs/reportes/2026-12-01.md`).
> PIMC le gana a la red con 2 a 7 jugadores: con 2, 59,8 % de win rate (4096 repartos); con 7, 17,8 %
> contra 14,3 % (temperatura 4, partículas, 512 + 512). Sigue subiendo con los repartos: ni 2 ni 7 en
> meseta. Próximo: 7 con lo mejor junto y más repartos; 2 con 8192; después confirmar 3 a 6. Lab libre
> hasta las 17:30 (aula reservada), VPN apagada.

> **1/12 04:47: primera noche de la etapa G** (`docs/search/README.md`). Con 2 jugadores PIMC le gana a
> la red: +7,4 por partida y 57,4 % de win rate (1024 repartos pesados por la ronda, cambia la jugada solo
> con margen). Con 7, empata (pocos repartos efectivos). Próximo: repartir mejor con 7, ver el techo con 2
> y probar 3 a 6. Lab libre, VPN apagada.

> **30/11 22:55: empieza la etapa G** (PIMC como jugador, `docs/search/README.md`). Los agentes para
> jugar pasan a ser los de 256 (`data/agents/`). Corre `queue46` en la -14: PIMC con los repartos pesados
> por todo lo jugado en la ronda y que solo cambia la jugada de la red con margen, contra la red sola,
> con 2 y 7 jugadores.

> **30/11 22:30: observación cerrada.** `o20`, `o20l` (512) y `o72` con `--obs_extra` (datos
> derivados y orden de la ronda) empatan con `w20`, `m20` y `w72`: la observación nueva no aporta
> (`docs/observation/`, reporte `docs/reportes/2026-11-30.md`). Queda la de 1079 valores. Lab libre,
> VPN apagada. Próximo: decidir si los `w` (256) reemplazan a los `m` en `data/agents/` y empezar la
> etapa G (PIMC; si necesita velocidad, probar la red de 128).

> **30/11: la F terminó el 27/11 a las 08:38** (la sesión se había cortado sin anotarlo; todo estaba
> respaldado en `runs/lab/labo-s004-14/`). `w30` … `w60` (red de 256) empatan con `m30` … `m60` y
> entrenan ~1,7 veces más rápido: la red de 256 alcanza con 2 a 7 jugadores (`docs/efficiency/`).
> Desde el 28/11 07:15 el lab no corre nada. Pendiente: decidir si los `w` reemplazan a los `m` en
> `data/agents/` y seguir con la etapa G del plan.

> **20/11 05:20: termina la etapa C, empieza la D.** `f40`, `f50` y `f60` (4, 5 y 6 jugadores, de cero
> a 24M) entrenaron bien: contra la heurística 54,0 %, 47,4 % y 40,9 % (empates 25, 20 y 16,7 %), y
> cantan la ronda de 1 carta en equilibrio, como los de 2, 3 y 7 (`docs/players_456/`,
> `docs/primera-ronda/`). La D empieza con "no cantar lo mismo 3 rondas seguidas" (`--no_repeat_bid`,
> solo en el motor JAX): cola `queue33` en la -14 con `d20`, `d30`, `d72` (2, 3 y 7 de cero a 24M) y un
> torneo con la variante después de cada uno (`docs/rule_variants/`). Lo que corte el cierre de las
> 06:55 se retoma solo a las 08:05 (`queue34`, timer `podrida-launch-0805e`).

> **18/11 02:20: termina la etapa B, empieza la C.** Canto y juego en redes separadas (`h20`) no
> mejora (−0,28 contra `s20full`, 4/16); con la tarea auxiliar y la liga de varios asientos, ninguna
> idea de la B cambió la receta. `s20full` y `s30full` empataron con `s20` y `s30` (retomar con
> `--resume` equivale a entrenar de una vez). Cola de la -14: `u72full` y después `f40`, `f50`, `f60`
> (4, 5 y 6 jugadores de cero a 24M; `docs/players_456/`); lo que corte el cierre de las 07:00 se
> retoma solo a las 08:05 (`queue30`).

> **17/11 15:30: sigue la etapa B** (a las 14:00 había empezado la C antes de tiempo; la saqué,
> `docs/plan.md`, "Estado al 17/11"). Cola de la -14 (`queue26`): liga de 7 con 4 asientos y su
> explotador; `s30full`, `s20full` y `u72full` (3, 2 y 7 jugadores de cero a 24M de una vez); y `h20`,
> canto y juego en redes separadas con 2 jugadores, contra `s20full` (`docs/split_policy/`). El 18/11 a
> las 08:05 se arma y lanza sola `queue30` con lo que haya quedado. MMD descartado por ahora; el estudio
> de la tasa al retomar, también (`docs/resume/`).

> **17/11 02:00.** Explotadores a 48M: no crecen (3 jugadores: agujero chico y estable; 7: ninguno).
> La liga solo ayuda con 2 jugadores. Ya están programados la tarea auxiliar (`--aux_hands`) y la liga
> con varios asientos (`--league_seats`). Corre `a20` → `a30` → `a70` (`docs/aux_hands/`) en la -14.
> Reporte: `docs/reportes/2026-11-16.md`.
> **17/11 09:00: la tarea auxiliar no mejora** (2: +0,10; 3: +0,12 a +0,15; 7: −0,01, todo empate o
> ruido); descartada. Corre `queue26` en la -14: liga con varios asientos (`l30m`, `l70m`) y explotadores.

> **16/11 14:00, etapa A en marcha.** Ronda de 1 carta contra el equilibrio: `s20`, `s30` y `u72`
> cantan en equilibrio (pierden 0,001–0,003 puntos por ronda; `docs/primera-ronda/README.md`). PIMC
> escrito y con tests (`rotten_rl/search/`, `docs/search/`): **juega peor que la red** (−5,2 por partida
> con 2 jugadores, aun pesando los repartos por los cantos), así que no sirve como rival fuerte. Ronda
> de 2 cartas (18:44, CPU de la -14): `s20` y `s30` juegan en equilibrio (+0,02 por ronda, 97 % del
> mismo canto; `docs/segunda-ronda/README.md`); la tabla de 2 jugadores se calculó por primera vez.

> **16/11 08:35 (programado):** `queue22` en la -14 (liga desde cero con 2 jugadores, `lz20`, 48M;
> torneo `t_lz20`; explotador `e20xz`) y `queue23` en la -13 solo para terminar `e70xc`. **Después la
> -13 no se usa más por ahora** (se la dejo al otro usuario); todo lo nuevo va a la -14.
> 12:25: `queue22` terminada. **La liga desde cero aprende mucho más lento** (a 48M = `s20` a 12M);
> la liga sirve como etapa final sobre un agente entrenado. VPN apagada hasta las 18:25.

1. ~~Terminar `e70xc`~~ (16/11 09:27): +0,02 contra `c70`. Con 7 jugadores no hay agujero (ni en la
   liga ni en el control) y la liga no aporta. La -13 quedó libre.
   **Pero** los explotadores de 3 y 7 jugadores seguían subiendo al cortarse a las 24M (reciben 1/n
   de los datos por partida): `queue24` (programada el 16/11 a las 18:25 en la -14) los retoma hasta
   48M (`e30xc`, `e30xl`, `e70xc`, `e70xl`; ~7 h 30 min). Si el del control crece más que el de la
   liga, la liga sirve también con 3 o 7.
2. **Liga con el que aprende en varios asientos**: con 3 y 7 jugadores la liga rinde menos que el
   control, probablemente porque el que aprende recibe 1/n de los datos. Cambiar `train_ppo --league`
   para que ocupe varios asientos (y que los demás sean rivales de la liga) y repetir `l30`/`l70`.
3. **Decidir si la liga pasa a ser la forma normal de entrenar** (con 2 jugadores cierra el agujero de
   ~1 punto de `s20` sin perder fuerza; con 3 y 7, todavía no).
4. Descartado por ahora: red más grande (1024 no mejora con 2, 3 ni 7) y premio por ganar la partida.
5. Pendiente con IT (Stefano): si el límite de 2 conexiones SSH es por usuario o por máquina.

### Para retomar desde otra sesión (13/11/2026 08:50)

> **16/11 06:50: noche terminada; VPN apagada.** Reporte en `docs/reportes/2026-11-15.md`. La liga
> no aporta con 3 jugadores y con 7 queda apenas por debajo del control. Falta `e70xc` (cortado a las
> 06:55 en 15,7M de 24M, estado respaldado; retomar con `--resume`). A las 06:28 una consulta al slot 1 cayó en la
> -09, pero a las 06:47 volvió a la -13, que no se había reiniciado: fue momentáneo. `c70` (24M)
> respaldado.
>
> **15/11 21:15: liga con 7 jugadores en la -13** (la GPU estaba libre desde el 14/11 18:54), en
> paralelo con la de 3 en la -14: `queue21` (`docs/robustness/queue21.txt`): `l70` (desde `u72`, liga
> de `u72` final y a 12M, `e70i` y `e70z`), `c70`, `t_l70`, `e70xl`, `e70xc`, todo a 24M. No entra en
> una noche: corta a las 06:55 y se retoma con `--resume`. `~/scratch/queue21_start.sh` tiene un guardia:
> si otro usuario usa la GPU, corta la cola (el entrenamiento guarda su estado) y hay que pasar lo que
> falte a la -14. Vigilante y respaldo de la -13: `podrida-watch13`, `podrida-backup13` (cada 2 h).
> Reparto (21:30): `e70xl` pasó al final de `queue20` (-14, en lugar de `e70il`, que medía lo mismo
> que `e70xc`); `podrida-copy-l70` (servidor) copia `l70` de la -13 a la -14 cuando termina.
>
> **15/11 20:51: liga con 3 jugadores en la -14** (agregada a `queue20`): `l30` (desde `s30`, 24M,
> liga de `s30` final y a 12M, `e30i`, `e30z`), control `c30`, torneo `t_l30`, explotadores
> `e30xl`/`e30xc` (tasa 5e-5, 24M) y al final `e70il` (tasa 5e-5 contra `u72`, para saber si el de 7
> jugadores tiene agujero antes de armar su liga). Corta sola a las 06:55 del 16/11.
>
> **15/11 20:18: `queue20` terminada en la -14; VPN apagada.** Reporte en `docs/reportes/2026-11-14.md`.
> **La liga funciona con 2 jugadores:** `l20` (desde `s20`, 24M contra una liga) empata con su control
> `c20` (self-play, mismas partidas) y los dos le ganan a `s20` por ~+0,5, pero un explotador nuevo le
> saca +0,99 a `c20` y nada a `l20` (0,00). `s20` tenía un agujero de ~1 punto (`e20il`, tasa 5e-5) que
> la liga cierra. La red de 1024 no mejora con 2, 3 ni 7 jugadores (la meseta no es de capacidad).
> Próximo a decidir: liga con 3 y 7 jugadores, y si la liga pasa a ser la forma de entrenar.
>
> **15/11 03:40: `e20il` (tasa 5e-5) le gana a `s20`: 51,6 % y +0,82** (primer agujero, chico).
> `e20zl` (de cero, 36M) empata. `queue20` sigue en la -14: `k20` → `e20il_to48M` → `k30` → `k70` →
> liga con 2 jugadores (`l20`, control `c20`, torneo `t_l20`, explotadores `e20xl`/`e20xc`;
> `docs/robustness/README.md`). `train_ppo` acepta patrones con `*` en `--init_from`, `--opponent`,
> `--league` y `--resume`.
>
> **14/11 20:18: `e70i` terminó y también empata** (14,1 % contra 14,3 %, −0,24). Las tres `i`
> empatan, pero perdieron la primera mitad cayendo (~−3 por arrancar con tasa 3e-4) y se recuperaron
> cuando la tasa ya iba a 0. **Decidido:** esperar a `e20z`/`e30z`/`e70z`; si también empatan, agregar
> antes de la red de 1024 una `i` con tasa baja (5e-5) y más partidas (24M); si alguna le gana, pasar a
> la liga. Aunque empaten todas, después quiero probar la liga igual (`train_ppo --league`).
>
> **14/11 19:45: todo pasó a la -14 (segunda máquina); la -13 quedó libre para el otro usuario.**
> Stefano me asignó una segunda máquina: `ssh -o SetEnv=LAB_SLOT=2 ...` (alias `labs004b` en
> `~/.ssh/config` del servidor) entra a la labo-s004-14; `labs004` sigue entrando a la -13. Home
> compartido, `~/scratch` propio de cada una. En la -14 armé el entorno `jax` (mismas versiones,
> `~/jax-venv-requirements.txt`) y copié `s20`/`s30`/`u72` (configs, estado y checkpoints de 12M y
> finales). En la -13 terminaron `e20i` y `e30i` (**los dos empatan contra el agente congelado**:
> 50,1 % / −0,47 con 2 jugadores, 32,9 % / −0,46 con 3) y corté `e70i` a las 158k partidas. Cola
> `queue20` en la -14 (tmux `queue20`, log `~/scratch/logs/queue20.log` por `tee`): `e70i` de cero,
> `e20z`, `e30z`, `k20`/`k30`/`k70` y sus torneos. Respaldo y vigilante con `LAB_SSH=labs004b`
> (eventos en `runs/lab/labo-s004-14/logs/watch_queue20.out`). Los scripts del lab toman `LAB_SSH`.
>
> **14/11 18:45: `queue19` esperando en la -13 (tmux `queue19`) a que se libere la GPU.** Desde las
> ~18:02 otro usuario del lab (`fsandri`) tiene la GPU al 100 % con 22,6 de 24 GB; las pruebas de
> velocidad de la red de 1024 fallaron por memoria. `~/scratch/queue19_start.sh` espera a que la GPU
> use menos de 2 GB durante 3 minutos seguidos y lanza `run_queue` (corta a las 06:55 del lunes 16/11,
> no lanza después de las 06:00). Cola (`docs/robustness/queue19.txt`): explotadores `e20i`/`e30i`/
> `e70i` contra `s20`/`s30`/`u72` congelados (`train_ppo --opponent`, nuevo, `docs/robustness/`),
> `e20z`/`e30z` (explotadores de cero, 12M) y después la red de 1024 (`k20`/`k30`/`k70` de cero a 12M con torneos contra 12M, `docs/net_size/`).
> Respaldo (`podrida-backup`, hasta el 16/11 06:50) y vigilante (`podrida-watch`, espera el arranque
> y después `watch_queue.sh`; eventos en `runs/lab/labo-s004-13/logs/watch_queue19.out`). Para correr
> los tests de JAX: el servidor no puede (su procesador no tiene AVX2); van en el lab, en
> `~/scratch/dev-rotten-rl` con `JAX_PLATFORMS=cpu` (le instalé `pytest` al entorno `jax` con `uv`).
> También quedó lista la liga (`train_ppo --league`, `docs/robustness/README.md`) para usarla si los
> explotadores encuentran agujeros.
>
> **14/11 15:24: `queue18` terminada; el lab quedó libre (-13), VPN apagada.** Resultado
> (`docs/reportes/2026-11-13.md`): **el premio por probabilidad de ganar no aporta ni con 3 ni con 7
> jugadores** (con 2 tampoco, `queue17`). Ningún λ le gana al control λ 0, y `z30`/`z70` de cero quedan
> un poco abajo de `s30`/`u72` con 24M. El control empata con `s30`/`u72`: las dos están en meseta.
> Línea cerrada. Falta decidir el próximo punto del plan. `watch_queue.sh` ahora cuenta también los
> torneos y confirma un minuto después antes de avisar `NADA_CORRE` (dos falsas alarmas el 14/11).
>
> **13/11 17:30: terminaron `z30` y el torneo `t_x30` (`runs/lab/labo-s004-13/torneo_x30.md`); corre
> `x70mb0`.** Con 3 jugadores el premio por probabilidad de ganar tampoco aporta: entre `s30` 24M,
> `x30a`/`x30b` (λ 0; 0,5; 1; 2) y `z30` de cero (λ 1, 2; 24M) todas las diferencias quedan entre −0,3 y
> +0,3 puntos y los win rates entre 33,1 % y 33,7 % (empate 33,3 %). Todas le ganan a la heurística por
> ~+19,6 (62–63 %). λ 1 es apenas la mejor (+0,06 a +0,32), λ 2 apenas la peor; `z30` de cero queda
> −0,2 contra `s30`. Falta 7 jugadores (`x70`, `z70`, `t_x70`).
>
> **13/11 17:20: el servidor se apagó de golpe a las 11:45 y `queue18` siguió bien en el lab.** El
> registro del sistema se corta sin apagado ordenado (no hubo `reboot` ni actualización; temperatura y
> carga normales) y vuelve a las 11:46: corte de luz o del enchufe, sin confirmar. Se perdieron la sesión
> de Claude, el respaldo y el vigilante; Claude no volvió solo porque `claude-podrida` no arrancaba con el
> sistema (ahora sí: `systemctl enable`). En el lab: `x30a` y `x30b` terminaron (código 0), `z30` corre
> desde las 13:07. Respaldo y vigilante relanzados (vigilante desde 2 terminadas) como unidades propias de
> systemd (`podrida-backup`, `podrida-watch`, con `sudo systemd-run --uid=luqo`): lanzados con `setsid
> nohup` desde Claude quedan dentro de `claude-podrida.service` y mueren si ese servicio se reinicia. Ya no hace falta reiniciar el servidor al final de `queue18`: el arranque de las 11:46 ya
> cargó la `libc6` nueva.
>
> **13/11 08:43: `queue18` corriendo en la -13 (tmux `queue18`), lab abierto hasta el lunes 16/11
> 07:00 sin eventos.** La misma prueba de `queue17` con 3 y 7 jugadores (cola en
> `docs/match_value/queue18.txt`): `x30a`/`x30b` retoman `s30` 24M, λ 0/0,5 y 1/2 × 4 semillas, 12M;
> `z30` de cero, λ 1/2, 24M; torneo `t_x30`; `x70mb0`…`x70mb2` retoman `u72` 24M, un proceso por λ;
> `z70mb1`/`z70mb2` de cero, 24M; torneo `t_x70`. **Memoria de la GPU (24 GB):** con 16 copias no
> entran ni 3 ni 7 jugadores, ni 8 copias con 7; entran 8 copias con 3 jugadores (12.000 partidas/s
> en total) y 4 con 7 (4.750). Estimado: 3 jugadores ~9 h (`t_x30` ~18:00 del 13/11), 7 jugadores
> ~22 h más (`t_x70` ~sábado 14/11 15:30–16:00, medido: 1.224 partidas/s por copia). Respaldo (`backup_loop.sh "2026-11-16 06:50"`) y
> vigilante con avisos sueltos en el servidor; eventos en `runs/lab/labo-s004-13/logs/watch_queue18.out`.
> Si se corta, retomar con `--resume` de las carpetas a medio hacer.
> **Al terminar `queue18` (después de `t_x70`):** analizar los torneos y `vpn off`. Lo hace Claude.

> **13/11 01:51: `queue17` terminada; el lab quedó libre (-13).** Resultado (`docs/reportes/2026-11-12.md`):
> **el premio por probabilidad de ganar no aporta con 2 jugadores.** `x20` con λ > 0 empata con λ 0
> (+0,02 a +0,11, 49,8–50,2 % de win rate) y `z20` de cero pierde con `s20` 24M (−0,36 / −0,24).
> Falta decidir si se prueba con 3 y 7 jugadores (`s30`, `u72`), donde ganar y sumar puntos se
> separan más, o se pasa a otro punto del plan. Desde el servidor: push a GitHub por SSH (clave
> `luqo-server` cargada en la cuenta); respaldo y vigilante como procesos sueltos (`setsid nohup`),
> con avisos al celular, registro en `runs/lab/labo-s004-13/logs/watch_queue17.out`.
>
> **12/11: `queue17` relanzada de cero a las 19:55, desde el servidor (`luqo-server`).** Volvió el
> acceso a la -13 (IT la arregló; se había reiniciado el 12/11 ~08:56 y no quedaba nada en `tmux`).
> El 10/11 `x20` había llegado a 1M de 12M antes de que se cayera (a 1M, todas, también λ 0, bajaban
> un poco: ~0,80 contra la heurística desde ~0,815 y 0,44–0,48 contra `past`; sin diferencia entre
> λ). Decidí no retomar ese checkpoint: borré las 16 carpetas de `x20` (lab y respaldo) y guardé los
> logs viejos como `~/scratch/logs/*.crashed-20261110.log`. Corta sola a las 06:55 del 13/11 y no
> lanza nada después de las 06:00. Vigilancia y respaldo desde el servidor: `backup_loop.sh
> "2026-11-13 06:50"` y `WATCH_HOST=labo-s004-13 watch_queue.sh queue17.log <terminadas>`; VPN con
> `vpn on` (apagarla con `vpn off` al terminar). Lo de abajo sobre la notebook quedó viejo.
>
> **Sin acceso al lab desde las ~10:04 del 10/11 hasta el 12/11.** `ssh labs004` autentica en la entrada pero el
> comando no llega a la máquina: a los ~22 s sale con código 1 sin ningún mensaje (con la conexión
> compartida, con una nueva y con `ControlPath=none`; la VPN anda). El servidor no tenía conexiones
> abiertas, así que no es el límite de 2. Último intento: 11:28, igual. Lo más probable es que la
> -13 esté apagada o colgada; no sé si `queue17` sigue viva. Paré `backup_loop` y `watch_queue`
> (salió con `FALLA` a las 10:08) para no seguir conectando: si la -13 está apagada, cada conexión
> puede hacer que el lab nos fije en otra máquina. Último respaldo bueno: 09:46
> (`runs/lab/labo-s004-13/`, `x20` recién arrancada). Antes de volver a probar, preguntarle a
> Stefano Ruberto (IT) por la -13. Si vuelve el acceso: `hostname`, `tmux ls`, `tail
> ~/scratch/logs/queue17.log`, y relanzar `backup_loop.sh` y `watch_queue.sh` como dice abajo.

- **Corriendo en el lab (`labo-s004-13`, RTX 4090): `queue17`**, en `tmux` (sesión `queue17`),
  lanzada el 10/11 a las 09:44 desde la notebook, con `--stop_at lab --no_launch_after lab` (corta a
  las 06:55 del 11/11, no lanza nada después de las 06:00). Log de la cola:
  `~/scratch/logs/queue17.log`; de cada corrida: `~/scratch/logs/<nombre>.log`. Cola:
  `~/scratch/queue17.txt` (copia en `docs/match_value/queue17.txt`), en este orden:
  1. `x20`: retoma `s20` 36M con la recompensa de probabilidad de ganar (`--win_prob
     ~/scratch/win_prob_2p.json`), λ 0 / 0,5 / 1 / 2 × 4 semillas (16 copias), 12M; λ 0 es el control.
  2. `z20`: lo mismo de cero, λ 1 / 2 × 4 semillas, 24M (se compara con `s20` a 24M).
  3. `t_x20`: torneo de todas, más `s20` 24M y 36M, `w20r` y la heurística → `~/scratch/torneo_x20.md`.
  Duración estimada (sin medir con 16 copias): ~3 h `x20`, ~5–6 h `z20`. Si algo queda cortado a las
  06:55, se retoma después de las 08:00 con `--resume <carpetas>` (ver `docs/jax_engine/README.md`).
- **Vigilancia, desde la notebook** (el servidor solo hace pruebas cortas de lectura, sin tocar las
  corridas): `udesa-vpn-watch` (reconecta la VPN, hasta el 11/11 07:00), `scripts/lab/backup_loop.sh
  "2026-11-11 06:50"` (cada hora a `runs/lab/labo-s004-13/`) y `scripts/lab/watch_queue.sh queue17.log
  <terminadas>` (sale con cada `terminó`, con `FALLA` si el lab no responde ~5 min o con `HORA` 25
  min antes del cierre; se relanza con la cantidad nueva). La notebook usa una conexión compartida
  (ControlMaster); `watch_queue.sh` abre además una propia unos segundos cada 5 minutos.
- **Para mirar cómo va** (solo lectura): `ssh labs004 'bash -lc "tail -3 ~/scratch/logs/queue17.log;
  grep games/s ~/scratch/logs/x20_jaxppo2p_winprob_ft12M.log | tail -1"'`. Nunca `pkill -f` /
  `pgrep -f` desde un `ssh labs004 '...'`.
- **Analizar un torneo por grupo** (las 4 semillas juntas, diferencia y win rate):
  `python scripts/jax_engine/tournament_groups.py ~/scratch/torneo_x20.md`. Mostrar siempre el
  win rate con el empate (1/n) al lado de la diferencia.
- Qué mirar en `t_x20`: si `x20` λ > 0 le gana a `x20` λ 0 y a `s20` 36M en win rate (el objetivo es
  ganar partidas); si `z20` le gana a `s20` 24M. Si sirve con 2 jugadores, repetir con 3 (`s30`) y 7
  (`u72`) con `win_prob_3p.json` / `win_prob_7p.json` (ya validados, `docs/match_value/README.md`).

**Estado al 9/11/2026 05:15** (detalle en `docs/reportes/2026-11-06.md`):

- Todo se entrena en JAX en la GPU (`scripts/jax_engine/train_ppo.py`), varias copias por proceso
  (`--seeds`, y `--learning_rate`/`--ent_coef` con listas para barrer hiperparámetros en un solo
  proceso), una corrida a la vez. Los torneos también van en JAX (`scripts/jax_engine/tournament.py`,
  segundos) y corren en la cola entre corridas. pyspiel queda para `play.py`, el entrenamiento viejo
  en PyTorch, `rotten_rl/exact/` y como referencia de los tests.
- **Receta actual (barridos del 8–9/11):** tasa 3e-4, 2 épocas, minilote 1024 (confirmados con 2, 3
  y 7 jugadores) y **entropía más alta que antes**: 0,06 con 2 y 3 jugadores, 0,1 con 7 (antes
  0,01). Lote de 512 partidas con 2, 3 y 7 (con 7 antes era 256; más grande no ayuda con 2 y 3).
  Ganancia sobre la receta anterior a igual cantidad de partidas: 2p +1,85 (6M), 3p +0,74 (6M),
  7p +0,52 (3M); confirmado con 4 semillas a 12M: 2p `s20` +1,17 a `o22`, 3p `s30` +1,15 a `o32`
  (16/16 cada uno), más de lo que daba duplicar a 24M con la receta vieja.
- Mejores hasta ahora: 2 jugadores `s20` (12M); 3 jugadores `s30` (12M); 7 jugadores `r70`/`s70`
  con entropía 0,1 (3M, +0,52 a `o71`). Con la receta vieja, 7 jugadores llegaba a la meseta entre
  12M y 24M; falta ver dónde queda la meseta con la nueva.
- Ojo al comparar: con 3 jugadores, dos corridas de la misma receta difirieron +0,30; lo confiable
  es comparar dentro de una misma corrida o con 4 semillas.
- `u72` (7p, receta nueva, 4 semillas) llegó a 24M el 9/11.

Fases que siguen (plan del 9/11, detalle en `docs/plan.md`):

1. Hecho (9/11): `s20`, `s30` y `u72` de 12M a 24M. Win rate de 24M contra 12M: 51,4 % con 2
   jugadores (empate 50 %), 33,9 % con 3 (33,3 %), 14,3 % con 7 (14,3 %). `s20` de 24M a 36M: 50,0 %
   contra 24M. Meseta con el reward por ronda.
2. Objetivo de partida en el motor JAX. Primer intento (9/11): partida entera como episodio, reward
   por ronda + λ × premio final por ganar (y algo por puesto); no sirvió (punto 3). Segundo (10/11):
   episodio por ronda + λ × cambio en la probabilidad de ganar (`docs/match_value/`). Pendiente:
   arranques en situaciones al azar.
3. 2 jugadores, currículo contra directo (torneo `t_w20`, 10/11): **el objetivo de partida no
   mejoró nada**. `s20` (reward por ronda) les gana a todas: 52,0–53,8 % de win rate, 16/16. Retomar
   `s20` con partida entera (`w20a`) pierde lo mismo con λ 0 que con 0,5 o 1, así que el premio no es
   lo que empeora; de cero a 36M (`w20b`) queda peor todavía, y λ 1 peor que 0,5. Falta separar si
   lo que empeora es la tasa que vuelve a 3e-4 al retomar o el episodio de partida entera: **es el
   episodio de partida entera** (10/11: `w20r`, retoma con 3e-4 y episodios de una ronda, empata
   con `s20`; `w20c`, partida entera con tasa 5e-5, pierde −0,61; `w20a`, partida entera con 3e-4,
   −2,43). También sube la entropía de 0,34 a 0,47. Próximo: pasar el premio de partida sin
   alargar el episodio: λ × cambio en la probabilidad de ganar en cada ronda (`docs/match_value/`,
   validado con 2, 3 y 7 jugadores). Cola `queue17` armada sin lanzar: `x20` (retoma `s20`) y
   `z20` (de cero), solo 2 jugadores; 3 y 7 después de ver el resultado. **Resultado (13/11): no
   aporta con 2 jugadores** (`docs/reportes/2026-11-12.md`).
4. 4, 5 y 6 jugadores directamente con el objetivo nuevo (cambia el orden del 30/10).
5. Robustez: entrenar un rival que solo busque ganarle a una versión congelada; si lo explota,
   entrenar contra versiones anteriores. Red más grande y entropía decreciente, después del
   objetivo nuevo.
6. Ronda de 2 cartas con 5–7 jugadores (`rotten_rl/exact/round2/`): primero la agrupación C en
   C++ (validada con 3 y 4 contra B); JAX no sirve para el MCCFR actual (tabla que crece, recorrido
   en árbol: el límite es la memoria), pero si la agrupación C deja un número fijo de situaciones,
   un CFR denso en la GPU podría ser ×10–100. La ronda de 1 carta ya está resuelta (en JAX sería más
   rápida, pero no hace falta). Para cuando lleguemos a 5–7 jugadores.

**6/11/2026 noche: varias semillas por proceso y evaluación en la GPU** (`docs/jax_engine/README.md`,
etapa 5): 4 semillas en un proceso dan ×1,75 partidas/s en total y la evaluación tarda 0,4 s. Fin de
semana: `queue14` en la -13, 4 semillas por pregunta, una pregunta a la vez (detalle en
`docs/reportes/2026-11-06.md`).

**6/11/2026: el juego y PPO ya corren en JAX y están validados** (`docs/jax_engine/README.md`): `j23`
repite a `f23` (2 jugadores, 1M) en 12 minutos en vez de 5 horas y le gana +1.1 en torneo. Falta
validar 3 y 7 jugadores (`j30`) y medir con la GPU libre. **Decidido (6/11/2026): pasar el juego y PPO a JAX para entrenar todo en la GPU.** Plan por
etapas en `docs/tecnico/optimizacion.md`, "Elegido para hacer". Empezar por la prueba chica (bazas
con 2 jugadores, medir partidas por segundo) y seguir solo si da más de ~10 veces.

**Prioridad desde el 30/10/2026 (decisión mía): 2, 3 y 7 jugadores hasta llegar a una meseta;
recién ahí 4, 5 y 6, con lo aprendido.** Fin de semana del 30/10 al 2/11, **en curso desde el viernes
22:22 en la -19; el sábado una reserva del aula, hasta las 17:00, cortó todo y nos pasó a la -22.
`queue9` se relanzó ahí el sábado a las 18:00, pero desde las 18:00:30 el lab rechaza las conexiones
(`Permission denied` desde `172.18.145.22`): sin vigilante ni respaldo, y sin saber si sigue corriendo.
Detalle en "Relanzado en la labo-s004-22" de `docs/reportes/2026-10-30.md`**.
**El martes 3/11 a las 22:52 la conexión volvió a andar, pero en otra máquina, la -13** (sin
`tmux`, sin nada de `queue9`). La -13 sale a internet; `setup_machine.sh` armó el entorno (torch
2.15.0, CUDA visible, 94 tests pasan y 1 se saltea). A las 23:21 se relanzó `queue9` ahí, desde
los respaldos de la -01 (`docs/reportes/2026-11-03.md`). Desde el 3/11 el lab se usa también de
día, fuera de los eventos del calendario (`docs/tecnico/lab-s004.md`, "Horarios"). De la -22 no se
respaldó nada (`runs/lab/labo-s004-22/` está vacía).

**Al 4/11 12:30** (`docs/reportes/2026-11-03.md` y `2026-11-04.md`): todo en la -13, cortado con
checkpoint y respaldado en `runs/lab/labo-s004-13/`. El reinicio de las 07:30 sigue pasando. Para
retomar: `~/scratch/queue10.txt` con `--resume` de `f21`, `f26`, `f30`, `f31`, `f32`, `e70s`, `e71`
y `e72`. Conclusiones nuevas:
- **Crítico central (`d73`–`d75`, 7 jugadores): no aporta** (0.337 contra ~0.33 de `b70`–`b72`).
  Seguir con el local.
- **2 jugadores:** `f23`/`f25` (1M, semilla 1) repiten a `f20`/`f22` (~0.74). Torneo a las 09:35:
  `f21` con 1.375M apenas le saca +0.3/+0.8 a las de 1M, pero después siguió subiendo contra la
  heurística (0.767 a los 1.86M): repetir el torneo más adelante antes de hablar de meseta.
- **7 jugadores:** `e70s` sube despacio (0.331 a los 690k); `e71`/`e72` (de cero a 1.5M) van parejas.

Pasos que siguen:

- Primero, sin métricas nuevas ni observación nueva: retomar `d11`, `d12` y `e70` con el código del
  commit anterior a las métricas.
- Todas las corridas siguientes llevan las métricas nuevas de PPO (`approx_kl`,
  `explained_variance`, `grad_norm`, `learning_rate`).
- La deducción "no tiene triunfo" (`--infer_trump_void`, apagada por defecto) se midió con `g70`–`g72`
  contra `b70`–`b72` (31/10): no aporta con 7 jugadores (0.336 contra 0.332 vs heurística; ~0.1 puntos
  en contra en el torneo). Recomendación: dejarla apagada; falta que lo decida y lanzar `f21`.
- `--resume` puede extender el horizonte (la tasa se recalcula): `e70` va a 1.5M y `h10` extiende
  `c10` a 3M, contra `f30` de cero. Falta saber si conviene extender o empezar de cero.
- 2 jugadores no corre la receta actual desde el 25/10 (mejor hasta ahora: DQN `r10`–`r12`,
  0.546–0.576, y PPO `p10`–`p12`, 0.526–0.571, dentro del ruido; esas redes solo están en la -04).

1. ~~Que NFSP aprenda con 2 jugadores~~ Hecho (arreglos de reward y exploración, barridos 1–4).
2. ~~Loop de entrenamiento propio y checkpoints~~ Hecho: `rotten_rl/training.py`
   (`EpisodeRunner`, 1.65× más rápido) y `rotten_rl/checkpoint.py`; `--resume`, `--stop_at` y
   corte prolijo por señal. Cortar y retomar da resultados idénticos.
3. ~~Varios algoritmos~~ Hecho: NFSP, DQN y PPO compartidos con `--round_episodes`.
4. ~~Bajar la memoria de los buffers~~ Hecho: `--compact_buffers` (sin pérdida, resultados
   idénticos, ~7 veces menos RAM por agente). Ver `docs/tecnico/optimizacion.md`.
5. ~~DQN vs PPO compartidos~~ Hecho: gana PPO (26–27/10).
5b. ~~Observación más rápida~~ Hecho (27/10): idéntica bit a bit (`tests/test_observation.py`
   contra `tests/data/info_states.npz`), 31% más rápida con 3 jugadores y 47% con 7; la partida
   completa, ~8–10%. El historial de la ronda (quién jugó cada carta, voids, quién va ganando la
   baza) lo lleva el estado jugada a jugada. Ver `docs/tecnico/optimizacion.md`.
5c. ~~Revisar `ppo.py` contra la receta estándar~~ Hecho (27/10, contra los detalles de PPO de
   CleanRL). Sin errores: GAE por asiento, rewards entre turnos, máscara de acciones, recortes y
   ventajas normalizadas están bien; no recortar la pérdida del valor es a propósito (Andrychowicz
   et al. 2021: no ayuda). Diferencias que vale probar: (1) la tasa de aprendizaje fija, cuando la
   receta la baja hasta 0 (podría explicar el estancamiento con lotes de 32) → `--ppo_anneal_lr`;
   (2) la inicialización por defecto, cuando la receta es ortogonal con la última capa de la
   política ×0.01 → `--ppo_init orthogonal`; (3) el crítico ve solo lo del jugador (MAPPO usa uno
   que ve todas las manos al entrenar): hecho el 29/10 (`--ppo_critic central`). Menores: `eps` de Adam, sin KL objetivo. Aparte:
   se evalúa con la acción más probable aunque se entrena muestreando; medir también la política
   muestreada.
5d. ~~Validar la evaluación~~ Hecho (27/10). Sin sesgo: con jugadores idénticos da el empate
   (azar 4 jugadores, 6.000 partidas: 0.247 contra 0.250 ± 0.006; heurística 7 jugadores, 2.800:
   0.142 contra 0.143 ± 0.007). Pero **500 partidas son pocas**: el win rate tiene ±0.022 y la
   diferencia entre dos corridas (promediando 3 evaluaciones) ±0.018, así que 0.458 (lotes de 128)
   contra 0.43 no es significativo. El asiento pesa mucho (heurística, 3 jugadores: 0.27 en el
   asiento 0, 0.42 en el 2) por la rotación del reparto y la restricción del último en cantar; se
   rota, así que no sesga. Cambios: evaluación duplicada (`--eval_deal_seed`, los mismos repartos
   con el agente en cada asiento, en todas las evaluaciones y corridas), error estándar en cada
   evaluación (`*_se`), `--eval_games` 1500 por defecto, `paired_diff` para comparar dos agentes
   reparto a reparto, y `scripts/eval/tournament.py` (todos contra todos: variantes, versiones
   anteriores, heurística). Medido: el duplicado baja poco el error en este juego (~15% al comparar
   dos agentes; lo que más pesa es clavar o no el canto, no las cartas), así que la palanca es jugar
   más partidas.
5e. ~~Resolver la ronda de 1 carta sin RL~~ Hecho (27/10): equilibrio con CFR+ de 2 a 7
   jugadores (`rotten_rl/exact/`, `docs/primera-ronda/`). Cantar último cuesta ~4 a ~6 puntos
   por ronda; con 7 jugadores nadie canta 1 sin triunfo; escuchar los cantos ajenos vale 0.07 a
   0.49 puntos por ronda; la heurística canta casi como el equilibrio salvo con 2 jugadores.
   Comparado con el agente (27/10, `scripts/exact/compare_round1_agent.py`): canta casi como el
   equilibrio.
5f. ~~Ronda de 2 cartas~~ Hecho para 3 jugadores (27/10): solver en C++ con MCCFR y agrupación de
   las cartas jugadas (`rotten_rl/exact/round2/`, `docs/segunda-ronda/`), verificado contra el
   motor. Converge en 8 minutos; la estrategia le saca ~1 punto por ronda a la heurística.
   Comparada con la exacta (29/10): la agrupación no pierde nada medible. Pendiente: 5 a 7
   jugadores (no entra en memoria con B): agrupación C, validada con 3 y 4 contra B y
   corrida para 5, 6 y 7 (plan en `docs/segunda-ronda/README.md`). Agente contra la tabla (30/10):
   con 3 y 4 jugadores pierde 0.04–0.06 puntos por ronda (la heurística, 0.8–1.2): casi en equilibrio.
6. **Siguiente (noche del 27/10):** PPO, 8 a la vez: 3 jugadores con lotes de 128 (semillas 1 y 2,
   para confirmar el 0.458 de `x21`); 3 jugadores con lotes de 32 y `--ppo_anneal_lr`; 3 jugadores
   con lotes de 32 y `--ppo_init orthogonal`; 4 jugadores con lotes de 128; 7 jugadores con 3
   semillas (retomando `y70` si volvemos a la -04, si no de cero). Medir también cómo se reparte el
   tiempo con 7 jugadores (si la simulación pesa mucho, optimizar el motor antes de las largas).
   Al terminar las de 3 jugadores: torneo (`scripts/eval/tournament.py`, 2.000 repartos) entre la base,
   lotes de 128, tasa que baja, inicialización ortogonal, la heurística y la versión muestreada de
   la mejor, para decidir con números confiables; y comparar cómo canta el agente de 3 jugadores
   en la ronda de 1 carta con el equilibrio (`round1.policy_tables`).
   En paralelo, en los procesadores libres (si el lab tiene `g++`): ronda de 2 cartas con 3
   jugadores **exacta** (sin agrupar, para medir cuánto pierde la agrupación B) y con 4 jugadores
   agrupada, guardando cada 10 millones de iteraciones y cortando antes de las 06:55.
7. PSRO simétrico con 3 jugadores, para medir y mejorar la robustez de un agente ya fuerte.
8. Un modelo para n de 2 a 4; después escalar a 7.

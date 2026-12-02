# rotten-rl

RL para La Podrida (Oh Hell) sobre OpenSpiel. Estructura y uso en `README.md`; plan y métricas en
`docs/plan.md`; estado actual en `docs/estado.md` (leerlo al empezar; al terminar algo, reemplazar lo que
cambió: es una foto, no un diario, y la historia va a los reportes); bibliografía y qué aplicar en `docs/bibliografia.md`; un reporte
por noche de corridas en `docs/reportes/<fecha en que empieza la noche>.md`; índice de todo en
`docs/README.md`. Mantener actualizados todos los `.md` que cambien con el trabajo.

Orden del repo: cada tema nuevo en su carpeta (código en `rotten_rl/<tema>/`, scripts en
`scripts/<tema>/`, docs en `docs/<tema>/` con un `README.md` que explique qué es), no como
archivos sueltos. Arriba de `scripts/` solo lo principal (`train.py`, `run_queue.py`, `play.py`).

Entrenamiento: `scripts/train.py --algo nfsp|dqn|ppo`; cada algoritmo en `rotten_rl/algorithms/`
implementa la interfaz de `base.py` (evaluación, logging, checkpoints y cola son comunes).

## Dónde se corre

- **No entrenar en la laptop.** Las corridas van al laboratorio S004; todo el detalle está en
  `docs/tecnico/lab-s004.md`.
- La VPN la levanta Claude, sin pedírsela al usuario: `~/.local/bin/udesa-vpn-connect` (~3 s, no
  pide nada) y después `setsid nohup ~/.local/bin/udesa-vpn-watch > /dev/null 2>&1 &`, que la
  reconecta si se cae y corre hasta la hora que se le pase (por defecto 07:00; pasarle cuándo cierra
  el lab, ver abajo; detalle en `NOTAS_LOCALES.md`, fuera de git). Con
  la VPN arriba, `ssh labs004` entra sin contraseña (alias en `~/.ssh/config` de la laptop).
- Cada noche ver `hostname`: desde el 14/11 la nuestra es la **-14**, por el slot 2 (`ssh labs004b`;
  `labs004` entra a la -13, que no usamos). El lab puede asignar otra máquina si la nuestra no
  responde. Si cambió, armar el entorno de cero (`docs/tecnico/lab-s004.md`, "Entorno") y subir
  desde `runs/lab/<máquina anterior>/` lo que haya que retomar.
- Las corridas viven en `tmux` en el lab: siguen aunque se corte la VPN o se apague la laptop.
- Comandos remotos siempre como `ssh labs004b 'bash -lc "..."'`: sin shell de login no se cargan
  los cachés en `~/scratch` y se llena la cuota de 2 GB del home.
- Entrenar con `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=` (más rápido con estas
  redes; sin GPU visible torch no reserva VRAM ni ~90 MB de RAM por corrida) y dentro de
  `tmux`, con `--runs_dir ~/scratch/runs`, `--stop_at lab` y el log en
  `~/scratch/logs/<corrida>.log`. Las corridas largas se retoman con `--resume <corrida>`.
- Nunca buscar procesos por patrón de texto (`pkill -f`, `pgrep -f`) desde un `ssh labs004 '...'` (ni en la laptop):
  el patrón aparece también en el comando de la propia sesión y coincide con ella (pasó dos veces:
  un `pkill` mató la sesión y un `pgrep` dejó una espera infinita). Usar el PID, o
  `run_queue.count_training_processes()` para contar entrenamientos.
- Si `ssh labs004` empieza a devolver `Cannot find current user: user: unknown userid`, la conexión
  compartida (ControlMaster) quedó rota del lado del lab: `ssh -O exit labs004` y reconectar.
- **Vigilar una noche siempre con `scripts/lab/watch_queue.sh`**, nunca con un loop propio que
  descarte errores: consulta con conexión propia (no la compartida), sale con `FALLA` si el lab
  no responde ~5 minutos y con `HORA` 25 minutos antes de que cierre el lab. Ante `FALLA`, arreglar la conexión y relanzarlo
  en el momento. Nunca dar por "no pasó nada" una consulta que falló. (El 29/10 un vigilante con
  `2>/dev/null` estuvo 3 horas ciego por la conexión compartida rota y no se reemplazaron 7
  corridas.)
- Horario (desde el 3/11/2026): a cualquier hora, de día también, salvo alrededor de los eventos del
  calendario del aula: cortar 30 minutos antes de que empiecen y volver 30 minutos después (si
  terminan a las 21:00 o más tarde, a las 22:20). El reinicio de las 07:30 de lunes a viernes se
  trata como un evento (07:00 a 08:00): sigue pasando (el 4/11 la -13 arrancó a las 07:31). Lo calcula `rotten_rl/lab_hours.py`
  (`env -u PYTHONPATH python3 -m rotten_rl.lab_hours` muestra la ventana); `--stop_at lab` y
  `--no_launch_after lab` cortan 5 minutos y 1 hora antes de que cierre. Lanzar el vigilante de VPN
  con esa hora: `udesa-vpn-watch "$(env -u PYTHONPATH python3 -m rotten_rl.lab_hours closes)"`.
  Máximo 2 conexiones simultáneas. El primero de cada mes hay mantenimiento nocturno.
- **Mirar siempre el calendario del aula antes de planear o lanzar** (portada de
  <https://it-ing-udesa.github.io/>; también como iCal público). El acceso "todo el día" del fin de
  semana no vale si el aula está reservada: el lab pasa las máquinas a Windows y se pierde todo lo que
  corre. El calendario puede estar incompleto (el 31/10 faltaba un tramo hasta las 17:00), así que
  dejar margen y confirmarlo con Stefano Ruberto (IT) si hay dudas. Ajustar el plan y los respaldos.
- **Respaldar siempre durante las corridas, desde el primer lanzamiento**: `scripts/lab/backup_loop.sh
  "<hasta>"` en segundo plano (cada hora), no "más tarde". El 31/10 un reinicio sin aviso dejó ~10
  horas de corridas en una máquina a la que no se pudo volver.
- **Si cambia la máquina, no se puede elegir volver**: el lab fija cada usuario a una máquina y, si
  está apagada o reiniciando al conectarse, lo mueve a otra y lo deja ahí (hasta dos días). Por eso
  no conectarse durante un reinicio ni cerca de una reserva del aula, tampoco desde vigilantes o
  respaldos. Para rearmar el entorno: `scripts/lab/setup_machine.sh`, que vive en `$HOME`.
- **Nada se conecta al lab con el lab cerrado**: toda espera o monitor que haga `ssh labs004` tiene
  que terminar antes de que cierre (`lab_hours closes`). El 27/10 una espera siguió y a las 07:32, con la -04
  reiniciando, el lab nos asignó otra máquina (la -17) y quedamos sin acceso a `~/scratch` de la -04.

## En el laboratorio

- Repo en `~/rotten-rl`, entorno en `~/scratch/work/venvs/rotten-rl` (`open_spiel` 2.0.2).
- NFSP de OpenSpiel 2.x es una reescritura de enero de 2026; sus defaults de exploración del DQN
  (ε de 1.0 a 0.1 en 1M pasos) no sirven para NFSP. El script los fija con `--epsilon_*`.

## Convenciones

- Código en inglés: nombres de archivos y carpetas, identificadores, opciones, datos guardados y
  comentarios. Solo los docs van en castellano, igual que los textos que se ven en el juego. El código
  viejo todavía tiene comentarios en castellano.
- `runs/` y `checkpoints/` no se commitean.
- Tests con `pytest` (los de OpenSpiel se saltean si no está `pyspiel`). En la laptop hay un
  entorno en `.venv` (OpenSpiel y torch de CPU, sin GPU): `.venv/bin/python -m pytest -p no:anyio`
  (el pytest del sistema choca con el plugin de anyio). Sirve para tests y para medir código de
  CPU, no para entrenar.

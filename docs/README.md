# Documentación

| Qué | Dónde |
|---|---|
| Plan del proyecto, objetivo final, diseño de observación, recompensa y métricas | `plan.md` |
| Estado actual (una foto: dónde estamos, lo mejor que hay, qué corre, próximos pasos, cómo retomar) | `estado.md` |
| Historia: el estado.md viejo, con todas las novedades hasta el 2/12/2026 | `historia.md` |
| Trabajos sobre juegos parecidos y qué tomar de cada uno | `bibliografia.md` |
| Un reporte por noche de corridas (nombrado por la fecha en que empieza la noche) | `reportes/` |
| La ronda de 1 carta resuelta sin RL: qué es, cómo se calcula y resultados | `primera-ronda/` |
| La ronda de 2 cartas resuelta sin RL (C++, MCCFR) | `segunda-ronda/` |
| Perfiles de juego (conservador, el mío, otras personas), interfaz y cómo medir contra ellos | `profiles/` |
| Cómo correr en el laboratorio S004 (VPN, SSH, horarios, velocidad) | `tecnico/lab-s004.md` |
| Dónde se va el tiempo y qué queda por optimizar | `tecnico/optimizacion.md` |
| El juego y PPO en JAX para correr todo en la GPU: avance y mediciones | `jax_engine/` |
| Objetivo de ganar la partida: probabilidad de ganar como recompensa, validación y resultados (no aporta) | `match_value/` |
| Robustez: un explotador entrenado contra el agente congelado (`train_ppo --opponent`) | `robustness/` |
| Tamaño de la red: prueba con 1024 | `net_size/` |
| Búsqueda al jugar (etapa G): PIMC, filtro de partículas, resultados y próximos pasos | `search/` |
| Explicabilidad (etapa I): por qué canta y juega lo que juega, con la red sola o con PIMC | `explain/` |
| Estilos de los rivales (etapa H): la red con el canto corrido y PIMC que los conoce | `styles/` |
| Entrenar con la búsqueda: la red aprende de las decisiones de PIMC | `search_train/` |
| Tarea auxiliar: adivinar las manos ajenas (`train_ppo --aux_hands`) | `aux_hands/` |
| Cómo retomar un agente entrenado (tasa al retomar, de cero contra en tramos) | `resume/` |
| Canto y juego en redes separadas (etapa B) | `split_policy/` |
| Variantes de reglas y formatos de partida (etapa D) | `rule_variants/` |
| Panel fijo de rivales (etapa A) | `panel/` |
| Un solo modelo de 2 a 7 jugadores (etapa E) | `single_model/` |
| Eficiencia: red más chica (etapa F) | `efficiency/` |
| Observación: datos derivados y orden de la ronda (`--obs_extra`) | `observation/` |
| 4, 5 y 6 jugadores (etapa C) | `players_456/` |
| Bugs de OpenSpiel que encontramos y qué contribuir | `tecnico/openspiel-upstream.md` |

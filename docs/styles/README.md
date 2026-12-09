# Estilos de los rivales (etapa H)

**Pausada el 9/12/2026**: sirve con 3 jugadores, no con 7 (ni con el oráculo). Ver `docs/plan.md`.

Identificar el estilo de cada rival y usarlo al jugar (`docs/plan.md`, etapa H; idea anotada: "un modelo
de cada rival dentro de PIMC"). Hoy PIMC supone que todos juegan como la red, al pesar los repartos y al
simular. Si un rival canta más alto o más bajo que la red, sus cantos dicen otra cosa de su mano.

## Estilos (`rotten_rl/search/policy.Styled`)

La red con su canto corrido: a los logits de los cantos de cada asiento se les suma `tilt × canto`.
Los perfiles hechos a mano (`docs/profiles/`) también difieren solo en el canto, pero corren en pyspiel;
estos corren en el motor JAX, dentro de PIMC. Cuánto mueve el canto (datos de `scripts/explain/collect.py`):

| tilt | 3 jugadores | 7 jugadores |
|---|---|---|
| −6 ("conservador") | 0,69 × (cambia 29 % de los cantos) | 0,75 × (13 %) |
| +4 ("arriesgado") | 1,38 × (30 %) | 1,34 × (13 %) |

(La red está muy segura de sus cantos: con ±2 el canto medio se mueve apenas ~12 %.)

## Primer paso: ¿vale la pena? (7/12, `queue53`)

Antes de inferir el estilo de cada rival durante la partida, medir cuánto ganaría PIMC si lo **supiera**
(un oráculo). Rivales con estilo +4 o −6; PIMC con la receta final, o suponiendo que juegan como la red,
o sabiéndolo (`analyze_decisions.py --rival_tilt X [--oracle]`). Mismos repartos en los dos: la
diferencia entre las dos corridas es lo que vale conocer el estilo. Si es chica, la inferencia no vale
la pena.

Resultados con 3 jugadores (256 partidas, mismos repartos; win rate de PIMC, la red sola entre
paréntesis):

| rivales | PIMC no lo sabe | PIMC lo conoce |
|---|---|---|
| arriesgados (+4) | +3,18 ± 0,51, 40,6 % (33,6 %) | **+6,16 ± 0,66, 43,2 %** |
| conservadores (−6) | +3,02 ± 0,53, 43,9 % (40,5 %) | **+6,79 ± 0,71, 47,1 %** |

**Con 3 jugadores, conocer el estilo duplica lo que gana PIMC.** Con 7 no (128 partidas):

| 7 jugadores, rivales arriesgados (+4) | PIMC no lo sabe | PIMC lo conoce |
|---|---|---|
| puntos, win rate (red sola 16,1 %) | +1,82 ± 0,34, 18,4 % | +1,95 ± 0,37, 17,0 % |

Posibles razones, sin verificar: con 7 el estilo cambia menos cantos (13 % contra 30 %), y la receta de 7
lee los cantos con temperatura 4, así que ya les da poco peso.

## Segundo paso: inferir el estilo durante la partida (8/12)

`analyze_decisions.py --infer_style`: cinco estilos posibles (−6, −3, 0, +2, +4) con la misma
probabilidad al empezar. Al cerrar cada ronda se jugaron todas las cartas, así que se conoce la mano de
cada rival: cada uno de sus cantos da la probabilidad exacta de cada estilo, P(canto | esa mano, estilo),
que se acumula en toda la partida. PIMC juega con el estilo medio de cada rival. En una prueba chica (16
partidas) el estilo estimado al final fue +3,76 ± 0,32 con rivales +4 y −5,67 ± 0,48 con −6.

Con 3 jugadores y rivales arriesgados (`h3upi`, mismos repartos que `h3up` y `h3upo`):

| PIMC | puntos por partida | win rate (red sola 33,6 %) |
|---|---|---|
| no lo sabe | +3,18 ± 0,51 | 40,6 % |
| **lo infiere** | **+5,12 ± 0,64** | **42,6 %** |
| lo conoce | +6,16 ± 0,66 | 43,2 % |

**La inferencia recupera dos tercios de lo que vale conocer el estilo** (+1,9 de +3,0), y al final de
cada partida estima +3,72 ± 0,32 (real +4).

## Tercer paso: la inferencia, completa (8/12, `queue54`)

Puntos por partida de PIMC sobre la red sola en ese asiento (3 jugadores, 256 partidas, mismos repartos en
cada fila; win rate de PIMC, y de la red sola entre paréntesis):

| rivales | PIMC no lo sabe | **lo infiere** | lo conoce |
|---|---|---|---|
| arriesgados (+4) | +3,18, 40,6 % (33,6 %) | **+5,12, 42,6 %** | +6,16, 43,2 % |
| conservadores (−6) | +3,02, 43,9 % (40,5 %) | **+6,43, 46,5 %** | +6,79, 47,1 % |
| mezclados (uno +4, otro −6) | +3,06, 42,7 % (40,4 %) | **+5,12, 46,7 %** | +5,96, 47,5 % |
| como la red (control) | +3,67, 38,9 % (33,3 %) | **+3,83, 39,3 %** | — |

(Errores: ±0,5 a ±0,7 puntos, ±1,5 % de win rate.)

- **La inferencia recupera del 65 al 90 % de lo que vale conocer el estilo**, y con la mesa mezclada
  distingue a cada rival (estima +3,75 y −5,59 con +4 y −6 reales).
- **Con rivales como la red no empeora nada** (estima −0,04 y −0,06, real 0).
- Solo mira el canto contra lo que correspondía cantar con esa mano y en esa situación (posición, cantos
  anteriores); no usa cuántas bazas ganó (la suerte de la ronda no cuenta).
- **Con 7 jugadores no sirve**: no sabiendo +1,82, infiriendo +1,46, conociéndolo +1,95 (±0,35; 128
  partidas). Con 7 estima +3,2 en vez de +4 (el estilo cambia pocos cantos: hay menos evidencia).
- Límite: los estilos son "la red con el canto corrido" (cinco valores). Una persona puede tener un
  estilo que no sea solo cantar más o menos; eso se ve con partidas de personas.

Pasos siguientes: llevar la inferencia a `play.py` (PIMC lee el estilo de cada jugador real, con los
cantos de cada ronda al cerrarla) y medirla con partidas de personas; ver de 4 a 6 jugadores dónde deja
de servir.

Ideas anteriores: inferir el estilo de cada rival con sus cantos (la misma cuenta del filtro de
partículas, acumulada en toda la partida), probarlo contra estos rivales y después contra perfiles y
personas.

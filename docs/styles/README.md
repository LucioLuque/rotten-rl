# Estilos de los rivales (etapa H)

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

**Conocer el estilo duplica lo que gana PIMC.** Vale la pena inferirlo.

## Segundo paso: inferir el estilo durante la partida (8/12)

`analyze_decisions.py --infer_style`: cinco estilos posibles (−6, −3, 0, +2, +4) con la misma
probabilidad al empezar. Al cerrar cada ronda se jugaron todas las cartas, así que se conoce la mano de
cada rival: cada uno de sus cantos da la probabilidad exacta de cada estilo, P(canto | esa mano, estilo),
que se acumula en toda la partida. PIMC juega con el estilo medio de cada rival. En una prueba chica (16
partidas) el estilo estimado al final fue +3,76 ± 0,32 con rivales +4 y −5,67 ± 0,48 con −6.

Pasos siguientes, si vale: inferir el estilo de cada rival con sus cantos (la misma cuenta del filtro de
partículas, acumulada en toda la partida), probarlo contra estos rivales y después contra perfiles y
personas.

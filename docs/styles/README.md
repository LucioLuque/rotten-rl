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

Pasos siguientes, si vale: inferir el estilo de cada rival con sus cantos (la misma cuenta del filtro de
partículas, acumulada en toda la partida), probarlo contra estos rivales y después contra perfiles y
personas.

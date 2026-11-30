# Observación: datos derivados y orden de la ronda

Antes de la etapa G (PIMC), quiero ver si a la red le sirve ver más cosas. La observación es casi la
misma desde el 25/10 (los 808 valores de `docs/plan.md`, "Observación (V1)"); el 20/11 se le sumaron
los cantos de las dos rondas anteriores (126) y el formato (145), que usan los especialistas con
formatos (1079 en total). Lo que se probó para darle más información o capacidad empató (red de 1024,
deducción de "no tiene triunfo", tarea auxiliar de predecir manos), así que espero poco, pero es
barato de medir.

## Qué se agrega (`--obs_extra`, 520 valores más: 1599)

Va después de los 1079 (solo con `--formats`), en el motor JAX (`rotten_rl/jax_engine/game.py`,
`observation(..., extra=True)`) y en pyspiel (`full_info_state_tensor`), iguales jugada por jugada
(`tests/test_formats_pyspiel.py`). Las redes viejas siguen jugando: cada una usa los primeros valores
con los que entrenó.

1. **Datos derivados** (la red los podría calcular, pero dárselos ayuda a una red chica):
   - por cada carta de mi mano, cuántas más altas de su palo faltan salir (ni jugadas, ni mías, ni
     el triunfo dado vuelta), dividido 12, y si es la más alta que queda (104);
   - la suma de los cantos hechos sobre las cartas de la ronda; las bazas que les faltan a todos
     los que ya cantaron (suma de lo que le falta a cada uno); las bazas que quedan (3).
2. **Orden de la ronda en curso**: hasta ahora se sabía quién jugó cada carta, pero no en qué baza ni
   quién salió en cada una (se perdía, por ejemplo, "tiró una baja pudiendo ganar").
   - por cada carta jugada en la ronda, en qué baza (52 × 7);
   - por cada baza, quién salió, en posición relativa (7 × 7). Quién ganó cada baza es quién sale
     en la siguiente.

## Experimento (30/11)

`o20` y `o72`: la receta de `w20` y `w72` (red de 256, formatos, 24M, 4 semillas) con
`--obs_extra`. Torneo con formatos contra `w20` y `w72` (`queue44.txt`). Vale si gana por más de 0,3
por partida; si empata, la observación queda como está y sigue la G. Agregado el 30/11 a las 08:30, antes de `o72`: `o20l`, la misma
observación con la red de 512 (receta de `m20`), por si la de 256 no alcanza para aprovecharla;
torneo con `m20`, `w20`, `o20` y `o20l`. Con 1079 valores, la de 256 empataba con la de 512
(`docs/efficiency/`), pero con 520 valores más puede no alcanzar. La historia de cada rival en la
partida (cuánto canta de más, cuántas cumplió) no entra: en self-play todos los rivales son el
mismo agente; queda para cuando se entrene contra rivales con estilos distintos.

## Resultados

Pendiente.

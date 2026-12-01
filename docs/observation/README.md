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

**`o20` (30/11, 2 jugadores, red de 256, 08:12–09:57): empata con `w20`.** Torneo con formatos (1000
repartos por cruce; con 2 jugadores cada cruce se juega una vez): `o20` contra `w20` **−0,15 por
partida, 50,0 %, 7/16 cruces** (empate 50 %); contra la heurística 86,5 % los dos (+41,1 y +41,0 por
partida). Curvas iguales (win rate, cantos exactos, entropía, varianza explicada); ni siquiera aprende
más rápido al principio. Entrena 0,80 veces más rápido (3.761 partidas/s por semilla contra 4.727).
Con 2 jugadores, la información nueva no aporta con la red de 256.

**`o20l` (30/11, 2 jugadores, red de 512, 09:57–12:48, 2.354 partidas/s por semilla): tampoco.**
Torneo con formatos con `m20`, `w20`, `o20` y `o20l` (1000 repartos por cruce, una vez por cruce):

| | diferencia por partida | win rate | cruces ganados |
|---|---|---|---|
| `o20l` contra `m20` (512 sin lo nuevo) | −0,39 | 50,0 % | 3/16 |
| `o20l` contra `w20` | −0,43 | 50,0 % | 2/16 |
| `o20l` contra `o20` | −0,17 | 49,9 % | 5/16 |
| `o20` contra `m20` | −0,15 | 49,9 % | 5/16 |
| `w20` contra `m20` | +0,13 | 49,8 % | 11/16 |

Contra la heurística: `m20` 86,2 %, `w20` 86,5 %, `o20` 86,5 %, `o20l` 86,1 %. El win rate entre ellos
es 50 % en todos los cruces; en puntos, `o20l` queda apenas abajo (en el borde del umbral de 0,3, con
error de ~0,4 por cruce). Curvas iguales a las de `m20`. **Con 2 jugadores no es falta de tamaño: la
información nueva no aporta, ni con 256 ni con 512.**

**`o72` (30/11, 7 jugadores, red de 256, 12:48–14:05 y 18:37–22:27, 1.310 partidas/s por semilla
contra 1.647 de `w72`): empata con `w72`.** Torneo con formatos: `o72` contra `w72` **+0,02 por
partida, 14,3 %, 9/16 cruces**; `w72` contra `o72` −0,04, 14,2 %, 5/16 (empate 1/7 = 14,3 %). Contra la
heurística 42,7 % y 43,0 % (+18,7 y +18,8 por partida). Curvas iguales; la varianza explicada del
crítico, apenas más baja con los datos nuevos.

**Conclusión (30/11): la observación nueva no aporta ni con 2 ni con 7 jugadores, ni con red de 512.**
Queda la observación de 1079 valores (`--obs_extra` sigue disponible, apagado por defecto) y sigue la
etapa G (PIMC). Lo que se probó para darle a la red más información o capacidad (red de 1024, deducción
de triunfo, tarea auxiliar, esto) empató siempre: lo que falta no parece estar en lo que la red ve.

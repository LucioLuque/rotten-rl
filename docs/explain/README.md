# Explicabilidad (etapa I)

Explicar por qué canta y juega lo que juega **el jugador que decide**, sea la red sola o la red con
PIMC. Tiene que servir sin PIMC y usar PIMC si está; si PIMC complementa o reemplaza lo de la red, se
decide al verlo andando (`docs/plan.md`, etapa I; bibliografía en `docs/bibliografia.md`, 3b).

## Qué hay (6/12)

| Archivo | Qué hace |
|---|---|
| `rotten_rl/explain/core.py` | `explain(params, state, key, ...)`: por cada opción legal, lo que dice la red (probabilidad) y lo simulado con la misma red (repartos que respetan lo sabido, pesados como en PIMC; el resto de la ronda jugado por la red): puntos sobre el promedio de los rivales, puntos propios y probabilidad de cumplir. Además, la opción elegida contra la mejor otra (diferencia y error) y las cartas ocultas que más cambian esa diferencia. Devuelve un `dict` de Python. Con PIMC, los valores son los de PIMC (mismo cálculo; test) y se le pueden pasar sus partículas |
| `rotten_rl/explain/text.py` | `describe(e, names)`: la explicación en castellano, con plantillas fijas (sin modelo de lenguaje). Sin JAX |
| `scripts/explain/demo.py` | La red juega una partida entera y escribe explicaciones de algunas decisiones en markdown |
| `tests/test_explain_core.py`, `tests/test_explain_text.py` | Cubren las opciones legales, que los valores sean los de PIMC, otra elección, y el texto (el de texto corre sin JAX) |

Ejemplo (3 jugadores, ronda 7, `runs/lab/labo-s004-14/explain/demo_3p.md`):

```
Vos juega: cantó 3 y lleva 2.
  K♣: cumple 54 %, +6,4 sobre los rivales (la red: 100 %)  ← elige
  7♥: cumple 29 %, +1,7 sobre los rivales (la red: 0 %)
  4♥: cumple 26 %, +1,4 sobre los rivales (la red: 0 %)
Por qué K♣ y no 7♥: rinde 4,7 más en promedio.
  Si Ana tiene el 2♥ (34 %): -0,4; si no: +7,3.
```

En la GPU, una explicación con 1024 repartos tarda menos de un segundo.

## Niveles (del plan)

1. Lo que dice la red: hecho (probabilidad de cada opción). Falta el valor del crítico: los agentes
   exportados guardan solo la política.
2. Consecuencias simuladas con la red: hecho.
3. Sondas sobre la red: más adelante.
4. Qué datos de la entrada pesaron (SHAP, gradientes): más adelante.

## Límites que ya se ven

- **Cartas decisivas de a una:** en rondas de 1 carta, cada carta ajena tiene ~2 % y la explicación
  lista cartas sueltas ("si Beto tiene el K♠") cuando lo que importa es "si alguien tiene un ♠ más
  alto". Falta agruparlas (por palo y rango, "una más alta que la mía").
- **La simulación juega con la red en todos los asientos**, también los rivales: explica las
  consecuencias suponiendo que los demás juegan como la red.

## Próximos pasos

1. Agrupar las cartas decisivas.
2. Mostrarlo en `play.py` (una tecla explica la última jugada de un rival, o en tu turno qué haría la red
   y por qué); con `--pimc`, la explicación de la decisión de PIMC.
3. Momentos críticos de una partida (resumen al final).
4. Comprobar que las explicaciones son estables (otra semilla, mismo resultado) y fieles.

# Caso de depuración: "¿Cuánto corrió el compañero de A?"

Un caso real, de punta a punta, de cómo se encuentra una falla del agente con
las trazas de Langfuse. La corrida es de **dev**, así que mirarla no contamina
test.

- Corrida: `20261203T231203Z-agent-dev` (dev, `ollama:qwen3.5:9b`, git
  `80fe6c2`, con tracing). Desde la iteración 2 (`d02561a`) no cambiaron
  prompts, grafo, planificación ni verificación: solo se agregó el tracing.
  Los hashes son los registrados en la corrida; `evals/sha_map.csv` da el
  commit equivalente en el historial publicado.
  Dio las mismas métricas y los mismos tokens que la iteración 2.
- Pregunta: `q-quant-017`, subtipo `resolvable_reference`, partido
  `synthetic-01`.
- Sesión de Langfuse: `20261203T231203Z-agent-dev:q-quant-017`.
- Traza: `808447d7bb7c2ab42a8f819b16c2272e`.

![Span interpret de la traza: la salida tiene player = D](img/trace-q-quant-017.png)

## 1. El síntoma

El eval marca la respuesta como incorrecta: se esperaban 2000 m y el agente
respondió 2200 m. Pero las otras señales están en verde:

- `unsupported_value` es falso: el valor está respaldado por evidencia del
  mismo turno.
- `first_draft_verified` es verdadero: el borrador pasó `verify` al primer
  intento.
- La llamada a la herramienta es válida.

Es decir, el agente no inventó nada y aun así respondió mal. Mirando solo la
respuesta final no se sabe en qué paso estuvo el error.

## 2. La traza

La traza tiene un span por nodo del grafo. Leyendo las salidas en orden:

| nodo | salida (resumida) | ¿correcto? |
|---|---|---|
| `interpret` | `intent=metric, metric=distance, player="D"` | **no**: el compañero de A es B |
| `decide` | `decision=answer` | sí, dado lo que recibió |
| `plan_tools` | `distance_covered(match_id=synthetic-01, player=D)` | sí, traducción 1 a 1 |
| `run_tools` | evidencia `E1`: D, minutos 0 a 20, 2200,0 m, cobertura 1,0 | sí, es la distancia de D |
| `draft` | "El compañero de A es D y corrió 2200,0 m [E1] …" | número correcto, afirmación falsa |
| `verify` | `passed=true` | sí: el número y la cita están en la evidencia |
| `finalize` | `value=2200.0, unit=m` | consecuencia del primer paso |

La falla está en el primer span. El prompt de `interpret` incluye
"equipo 1: A y B" en el contexto del partido, y aun así el modelo eligió a D.
Todo lo que viene después es determinístico y se comportó como fue diseñado.

## 3. Por qué `verify` no lo atrapó

`verify` comprueba que cada número del borrador coincida con un valor de la
evidencia y que cada `[E#]` exista. No comprueba de qué jugador habla el
texto. Acá la evidencia es correcta para la pregunta que el agente *creyó*
recibir. El borrador agrega además una afirmación falsa ("el compañero de A
es D"), copiada de la interpretación. Respaldar el valor en la evidencia evita
números inventados, no errores de interpretación. Por eso el eval mide las
dos cosas por separado: *unsupported values* y *answer accuracy*.

## 4. Causa y arreglo propuesto (no aplicado)

**Causa:** resolver "el compañero de A" exige un paso de razonamiento (buscar
el equipo de A y tomar al otro jugador) que el modelo de 9B no siempre hace.
Es la misma causa que la falla de test con "la pareja de D".

**Arreglo propuesto:** aplicar la regla de diseño del proyecto: el LLM lee
lenguaje y el código decide. `ParsedQuestion` tendría un campo
`partner_of: Player | None`. El modelo solo marca "el compañero de A" como
`partner_of="A"`, y `plan_tools` resuelve al jugador con `meta.teams`. El
modelo deja de hacer la búsqueda, y el caso se puede testear sin LLM.

**Por qué no se aplica ahora:** cambia el prompt de `interpret`. El eval set
v1 ya se usó en test, y cualquier cambio en el comportamiento del agente
después de ver test se reporta como una versión nueva: eval set v2 y una
corrida de test nueva (ver D-23). Queda como el primer candidato para esa
versión.

## 5. Cómo reproducirlo

```bash
# .env con LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY y LANGFUSE_BASE_URL
set -a && . ./.env && set +a
python -m evals.run_eval --system agent --split dev
```

En Langfuse, filtrar por el tag `run:<run_id>` y abrir la sesión
`<run_id>:q-quant-017`.

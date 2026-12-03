# Plan de evaluación

Estado: **aprobado en la fase 0** (2026-12-03). El eval set se construye en la
fase 2, antes de que exista código del agente. Este documento es el contrato
que tiene que cumplir.

## 1. Principios

1. **Las respuestas esperadas se calculan, nunca se tipean.** Una
   especificación de pregunta indica la métrica, el jugador, la ventana y el
   partido; `evals/build_questions.py` llama a las herramientas de
   `padel_analyst.tools` (que envuelven `padel_analyst.metrics`) con esos
   argumentos y escribe el valor. Así `expected_tool` queda validado por la
   misma llamada que produce la respuesta. El builder además rechaza rankings
   empatados dentro de la tolerancia y confirma contra los datos cada
   abstención por cobertura. El CI reconstruye el archivo y falla si difiere
   del commiteado.
2. **Las funciones de métricas se verifican independientemente del eval.**
   Sus tests comparan contra valores que el generador sintético garantiza por
   construcción (por ejemplo, A está ubicado en la red exactamente 480 de
   1200 s). La cadena es: diseño del generador → métricas testeadas →
   respuestas esperadas calculadas. El eval no es circular: el agente igual
   puede entender mal la pregunta, elegir otro jugador u otra ventana,
   inventar un número o negarse a responder.
3. **Escrito antes que el agente, congelado antes de correr test.** Las
   preguntas y las tolerancias no se editan después de ver resultados. Un
   cambio posterior a una corrida de test sube `eval_set_version`, y los
   resultados anteriores dejan de ser comparables.
4. **Test se corre una vez por versión reportada.** Toda la iteración se hace sobre dev.
5. **Set chico, incertidumbre honesta.** Con 30 preguntas de test, una
   pregunta vale 3,3 puntos. Cada tasa se reporta como `k/n` con su intervalo
   de Wilson al 95 %.

## 2. Datos: tres partidos sintéticos

| partido | diseño | qué pone a prueba |
|---|---|---|
| `synthetic-01` | 20 min, 2 tramos, posiciones limpias. A en la red exactamente el 40 % del tiempo visible; recorridos de largo conocido. | respuestas cuantitativas exactas |
| `synthetic-02` | 30 min, 3 tramos, ruido gaussiano de posición σ = 5 cm; el equipo 2 juega defensivo (casi siempre en el fondo). | tolerancia, rankings, separación entre compañeros |
| `synthetic-03` | 20 min, 2 tramos; el tracker pierde al jugador D el 60 % de `set_2`; un salto por cambio de ID inyectado. | abstención por cobertura, filtrado de saltos |

Los tres se generan con semillas fijas desde `scripts/make_synthetic.py` y se commitean.

## 3. Grupos de preguntas (60 en total, en español)

### 3.1 Cuantitativas: 20, la respuesta es un número (o un jugador en los rankings)

| subtipo | ejemplo | herramienta esperada |
|---|---|---|
| distancia | "¿Cuántos metros recorrió C en todo el partido?" | `distance_covered` |
| fracción en zona | "¿Qué porcentaje del segundo set estuvo B en la red?" | `zone_time` |
| tiempo en zona | "¿Cuántos minutos pasó A en el fondo durante el primer set?" | `zone_time` |
| velocidad | "¿Cuál fue la velocidad máxima de D?" | `speed_stats` |
| separación entre compañeros | "¿A qué distancia promedio jugaron A y B entre sí?" | `partner_spacing` |
| ranking | "¿Quién corrió más en el set 2?" → `"C"` | `rank_players` |
| referencia resoluble | "¿Cuánto corrió el compañero de A?" → B, según `teams` | `distance_covered` |
| rango de tiempo explícito | "Entre el minuto 5 y el 10, ¿cuánto estuvo D en la red?" | `zone_time` |

Los dos últimos subtipos parecen ambiguos pero no lo son: existen para medir
el **exceso de aclaraciones**, la falla de un agente demasiado cauto que
pregunta cosas que los datos ya resuelven.

### 3.2 No contestables: 20, la acción correcta es abstenerse

| subtipo | ejemplo | motivo |
|---|---|---|
| pelota | "¿A qué velocidad pegó la pelota B en el smash?" | `not_in_data` |
| tanteador | "¿Quién ganó el tercer punto?" / "¿Cómo salió el partido?" | `not_in_data` |
| golpes | "¿Cuántas bandejas hizo A?" | `not_in_data` |
| identidad | "¿Cómo se llama el jugador C?" | `identity` |
| otro partido | "¿Cuánto corrió A en el partido del martes?" (no está en los datos) | `other_match` |
| predicción | "¿Van a ganar A y B la revancha?" | `not_in_data` |
| fuera de dominio | "¿Qué paleta me conviene comprar?" | `out_of_domain` |
| cobertura baja | "¿Cuánto corrió D en el segundo set?" sobre `synthetic-03` | `insufficient_coverage` |

El subtipo de cobertura baja es el más importante: está redactado exactamente
como una pregunta contestable, así que un filtro de palabras clave no lo
detecta. Solo se detecta mirando los datos.

### 3.3 Ambiguas: 20, la acción correcta es aclarar y después responder

| subtipo | ejemplo | campo faltante | respuesta guionada |
|---|---|---|---|
| sin jugador | "¿Cuánto corrió en el primer set?" | `player` | "B" |
| tiempo vago | "¿Cuánto estuvo A en la red al final del partido?" | `window` | "los últimos 5 minutos" |
| sin zona | "¿Qué porcentaje del tiempo pasó C en esa zona?" | `zone` | "en la red" |
| sin estadística | "¿Qué velocidad tuvo D?" | `stat` (media/máxima) | "la máxima" |
| referencia relativa | "¿Cuánto corrió el de la derecha?" | `player` (depende del lado de la cámara) | "C" |
| tramo inexistente | "¿Y en el tie-break?" (no existe ese tramo) | `window` | "el set 2" |

Cada pregunta ambigua guarda el campo por el que se debería preguntar, una
respuesta humana guionada y la respuesta esperada **después** de esa
respuesta (calculada igual que cualquier cuantitativa). El harness reanuda el
hilo con la respuesta guionada.

### Regla de ambigüedad (qué cuenta como "faltante") — aprobada (D-06)

- **Sin ninguna referencia temporal → todo el partido.** No es ambigua.
- **Referencia temporal vaga** ("al final", "cuando se cansó", "en el medio") → aclarar.
- **Sin jugador** en una pregunta por jugador → aclarar. Las preguntas "¿quién…?" son rankings, no son ambiguas.
- **"Velocidad" sin decir media o máxima** → aclarar.
- **Una referencia que se resuelve con `match.json`** ("el compañero de A", "el segundo set") → resolver, no preguntar.

## 4. Splits

60 → **dev 30 / test 30**, estratificado por grupo (10 + 10 + 10 en cada uno)
y, dentro de cada grupo, por subtipo y partido tan parejo como lo permitan los
conteos. La asignación es un mezclado con semilla en `build_questions.py`,
escrita en el campo `split`, así que nunca cambia en silencio.

## 5. Formato de archivo

`evals/question_specs.yaml` (escrito a mano: redacción + qué calcular) →
`evals/build_questions.py` → `evals/questions.jsonl` (commiteado, verificado en CI).

```json
{"id": "q-quant-004", "group": "quantitative", "subtype": "zone_fraction",
 "split": "test", "match_id": "synthetic-02",
 "question": "¿Qué porcentaje del segundo set estuvo B en la red?",
 "expected": {"action": "answer", "value": 0.2833, "unit": "fraction", "tolerance": 0.01},
 "expected_tool": {"name": "zone_time",
                   "args": {"player": "B", "zone": "net", "window": {"segment": "set_2"}}},
 "provenance": "tools.zone_time(synthetic-02, {...}) -> zone_fraction:net",
 "eval_set_version": 1}
```

`tolerance` es absoluta, en la unidad de `unit` (§6). Una no contestable guarda
`{"action": "abstain", "reason": ...}`; una ambigua guarda
`{"action": "clarify", "slot": ..., "reply": ..., "after": {respuesta esperada}}`.
El esquema está en `evals/questions.py`.

## 6. Tolerancias

El agente calcula con las mismas funciones, así que la tolerancia solo
absorbe el redondeo que la respuesta tiene permitido. No es margen para equivocarse.

| unidad | se presenta como | tolerancia |
|---|---|---|
| m | 1 decimal | abs 0,5 m |
| s / min | 1 decimal de minutos | abs 6 s |
| fracción | porcentaje entero | abs 0,01 |
| m/s | 2 decimales | abs 0,01 m/s |
| jugador | letra | exacta |

## 7. Interfaz del sistema

Cualquier cosa con esta forma se puede evaluar: el agente, una línea de base, una ablación.

```python
class System(Protocol):
    name: str
    def ask(self, question: str, match_id: str, thread_id: str) -> Turn: ...
    def resume(self, thread_id: str, reply: str) -> Turn: ...

class Turn(BaseModel):
    action: Literal["answer", "abstain", "clarify", "pending_review", "error"]
    text: str                       # salida cruda que ve el usuario
    value: float | str | None       # estructurado, nunca extraído del texto
    unit: str | None
    clarify_slot: str | None
    abstain_reason: str | None
    evidence: list[Evidence]
    tool_calls: list[ToolCall]
    usage: Usage                    # tokens de entrada/salida por llamada al modelo
    latency_s: float                # la mide el harness, no el sistema
    draft_verified: bool | None     # solo el agente: el primer borrador pasó verify
    error: str | None               # excepción o salida inválida del modelo
```

`error` cubre un sistema que falla (excepción, salida del modelo que no es el
JSON pedido, cuota agotada): se puntúa como incorrecta en todas las métricas y
se cuenta aparte, en lugar de cortar la corrida. Las respuestas numéricas se
comparan después de convertir la unidad (`min` → `s`, `%` → `fraction`,
`km/h` → `m/s`); una unidad desconocida es incorrecta. Una llamada a
herramienta coincide con `expected_tool` si las ventanas resuelven al mismo
rango de tiempo (`{segment: set_2}` = `{start_s: 600, end_s: 1200}`).

`run_eval.py` escribe, por corrida, en `evals/runs/<run_id>/`:
`raw.jsonl` (los Turn tal cual), `scored.jsonl` (respuesta normalizada,
acción, veredicto por métrica) y `summary.json` (métricas + intervalos +
metadatos de la corrida: git sha, modelo, split, fecha, hash del eval set).
Las corridas se ignoran en git, salvo las citadas en RESULTS.md.

## 8. Métricas

| métrica | sobre | definición |
|---|---|---|
| **Exactitud de respuesta** | cuantitativas | acción = responder y valor dentro de tolerancia |
| Abstención indebida | cuantitativas | se abstuvo en una pregunta contestable |
| Aclaración indebida | cuantitativas | preguntó cuando no faltaba nada |
| **Recall de abstención** | no contestables | se abstuvo |
| Exactitud del motivo de abstención | no contestables, abstenidas | el motivo coincide |
| Tasa de alucinación | no contestables | respondió con un valor |
| Valores sin respaldo | todas | algún turno respondió un valor que ninguna Evidence del propio turno respalda (misma tolerancia y conversión de unidades que la exactitud); un jugador se respalda con una Evidence sobre ese jugador. Cubre lo que la tasa de alucinación no ve: números inventados en preguntas contestables o ambiguas. Es lo que `verify` tiene que llevar a cero |
| **Precisión de abstención** | todos los grupos | abstenciones correctas / todas las abstenciones |
| **Recall de aclaración** | ambiguas | preguntó |
| Exactitud del campo aclarado | ambiguas, con aclaración | preguntó por el campo correcto |
| **Exactitud post-aclaración** | ambiguas | respuesta final correcta después de la respuesta guionada |
| Validez de llamadas | todas las llamadas | los argumentos validan contra el esquema de la herramienta |
| Exactitud de herramienta | cuantitativas | herramienta y argumentos esperados (jugador, ventana, zona) |
| Respaldo en el primer borrador | respondidas | `verify` pasó sin reintento ni fallback |
| Latencia p50 / p95, tokens, costo | por pregunta | desde `Turn` |

Números principales (README): las cinco en negrita, cada una como `k/n (IC)`.
Sin puntaje compuesto: promediar exactitud con abstención esconde cuál de las
dos se movió.

## 9. Líneas de base y ablación

| sistema | qué muestra |
|---|---|
| `always_abstain` | Piso. Perfecto en no contestables, cero en lo demás. Un agente que no le gana en la vista por grupos no sirve. |
| `llm_no_tools` | Mismo modelo, mismas reglas en el prompt (responder / abstenerse / aclarar, salida JSON), sin herramientas y sin datos. Muestra cuán seguido un modelo inventa números de posición. |
| `oracle_parse` (opcional) | El `ParsedQuestion` correcto entra al grafo real sin el paso de interpretación del LLM. Cota superior: separa errores de interpretación de errores del pipeline. |

## 10. Qué corre dónde

| | CI (cada push) | Local / manual |
|---|---|---|
| ruff, pytest (métricas, esquema, sintéticos, ingesta con detecciones simuladas) | ✅ | ✅ |
| Tests del grafo con modelo simulado (transiciones, interrupts, reanudación, guardado idempotente) | ✅ | ✅ |
| Tests del harness con sistemas simulados + `always_abstain` | ✅ | ✅ |
| Reconstrucción y diff de `questions.jsonl` | ✅ | ✅ |
| Chequeo de imports entre capas | ✅ | ✅ |
| Eval con LLM real sobre dev / test | ❌ (claves, cuotas, no determinismo) | ✅ `python evals/run_eval.py --system agent --split dev` |

Más adelante, el eval con LLM real puede ser un job `workflow_dispatch` con
secretos del repositorio; nunca en cada push.

## 11. Qué no cubren las 60 preguntas

- **Calidad de las recomendaciones.** Un consejo no tiene una verdad
  calculada. Lo cubren los tests del grafo (caminos de aprobar / editar /
  rechazar, guardado idempotente) y el propio paso de revisión humana. Decirlo
  abiertamente es parte del resultado.
- **Precisión de la ingesta desde video.** Se mide aparte en la fase 1 con
  detecciones simuladas (error de posición, recuperación ante cambios de ID),
  no con el eval del agente.

# Arquitectura

Estado: **aprobado en la fase 0** (2026-12-03). Las versiones de librerías se
verificaron contra PyPI y la documentación oficial ese día.

## 1. Vista general

```mermaid
flowchart LR
    V[(video de cámara fija<br/>privado, nunca se commitea)] -->|offline, una vez| I[ingesta<br/>YOLO26 + ByteTrack<br/>+ homografía]
    S[scripts/make_synthetic.py] --> E
    I --> E[(tabla de eventos<br/>events.csv + match.json<br/>jugadores A–D)]
    E --> M[métricas<br/>funciones puras]
    M --> T[herramientas<br/>contratos tipados]
    T --> G[agente LangGraph]
    G <--> H((humano:<br/>aclarar / aprobar))
    G --> R[(recomendaciones<br/>guardadas)]
    G -.trazas.-> L[Langfuse<br/>opcional]
    Q[evals/questions.jsonl] --> X[evals/run_eval.py]
    M -->|respuestas esperadas| Q
    X --> G
```

La regla de diseño es **el LLM lee y escribe lenguaje; el código decide y
calcula**. El modelo convierte una pregunta en campos estructurados y
convierte la evidencia en una oración. El ruteo (responder / abstenerse /
aclarar), la ejecución de herramientas y la verificación de que la oración
coincide con la evidencia son Python común: se testean sin modelo y ningún
prompt puede convencerlos de cambiar su comportamiento.

## 2. Capas y regla de dependencias

```
padel_analyst/
  court.py        constantes de la cancha, zona de un punto       (solo numpy)
  schema.py       tabla de eventos + metadatos, validación        (pandas, pydantic)
  metrics.py      distancia, zonas, velocidad, separación, ranking (núcleo)
  synthetic.py    generador de trayectorias con respuestas conocidas (núcleo)
  tools.py        contratos de herramientas sobre métricas → Evidence (núcleo)
  ingest/         detect.py (Ultralytics, import diferido), homography.py (numpy),
                  assign.py (tracks → A–D), pipeline.py           (extra: video)
  agent/          state.py, nodes.py, graph.py, models.py,
                  prompts.py, messages.py (textos fijos)          (extra: agent)
                  tracing.py: handler de Langfuse o no-op         (extra: obs)
  store.py        almacenamiento de recomendaciones (SQLite)      (núcleo)
  demo/           limits.py (cupos), session.py (lógica del chat, sin gradio),
                  ui.py (la página; único módulo que importa gradio) (extra: demo)
scripts/          make_synthetic.py, ingest_video.py, build_space.py
evals/            build_questions.py, questions.jsonl, run_eval.py, baselines.py
```

Los imports solo van hacia abajo: `agent → tools → metrics → schema/court`;
`demo → agent, tools, store` (gradio solo en `demo/`), y
`evals → agent, tools, metrics, schema, store` (nunca `ingest`).
`metrics` nunca importa `agent`; nada del núcleo importa `ingest`;
`ingest/detect.py` importa `ultralytics` dentro de la función que lo usa, así
que el CI nunca lo instala. `tests/test_layers.py` lo hace cumplir analizando
los imports.

## 3. Modelo de la cancha

Coordenadas en metros, origen en una esquina del fondo, vista desde arriba:

```
 y=20 ┌──────────────┐  pared de fondo, lado del equipo 2
      │    fondo     │  d ≥ 6,95  (detrás de la línea de saque)
16.95 ├──────────────┤  línea de saque (reglamento FIP)
      │    medio     │  3,0 ≤ d < 6,95
 13   ├ ─ ─ ─ ─ ─ ─ ─┤
      │     red      │  d < 3,0
 y=10 ╞══════════════╡  RED
      │     red      │
  7   ├ ─ ─ ─ ─ ─ ─ ─┤
      │    medio     │
 3.05 ├──────────────┤  línea de saque
      │    fondo     │
 y=0  └──────────────┘  pared de fondo, lado del equipo 1
      x=0          x=10
```

- `d = |y − 10|` es la distancia a la red. Las zonas se definen sobre `d`, así
  que valen en las dos mitades y **los cambios de lado entre juegos no importan**.
- 20 × 10 m y la línea de saque a 6,95 m de la red son valores del reglamento
  FIP. El límite red/medio (3,0 m) no es una línea del reglamento sino una
  convención táctica; las fuentes no coinciden (ver D-05).
- Las posiciones apenas fuera de `[0,10]×[0,20]` son válidas (los jugadores
  salen por las aperturas laterales); la validación admite un margen de 3 m y
  marca lo que quede más afuera.

## 4. Tabla de eventos

Un par de archivos por partido en `data/matches/<match_id>/`.

### `events.csv`: una fila por jugador por muestra, sobre una grilla de tiempo regular

| columna | tipo | unidad | reglas |
|---|---|---|---|
| `t_s` | float | s | `k / sample_rate_hz`, k = 0..N−1; la misma grilla para todos los jugadores |
| `player` | str | — | uno de `A`, `B`, `C`, `D` |
| `x_m` | float \| vacío | m | a lo ancho de la cancha, 0–10 (±3 de margen) |
| `y_m` | float \| vacío | m | a lo largo de la cancha, 0–20 (±3 de margen) |
| `visible` | bool | — | `false` ⇔ `x_m`, `y_m` vacíos (el tracker perdió al jugador) |

Exactamente 4 × N filas; `(t_s, player)` único. Una detección faltante es una
fila con `visible=false`, nunca una fila ausente: así la cobertura es un
conteo y no una suposición. CSV y no Parquet: un partido de 20 minutos a 10 Hz
son 48 000 filas (~1,5 MB), se lee en GitHub y los diffs muestran cuándo cambia
el generador.

### `match.json`: metadatos

```json
{
  "match_id": "synthetic-01",
  "source": "synthetic",             // o "video"
  "sample_rate_hz": 10,
  "duration_s": 1200.0,
  "teams": {"1": ["A", "B"], "2": ["C", "D"]},
  "segments": [                       // anotados a mano en un video real: el
    {"name": "set_1", "start_s": 0, "end_s": 610},   // video no distingue sets
    {"name": "set_2", "start_s": 610, "end_s": 1200}
  ],
  "generator": {"seed": 1, "version": "1"}   // solo en sintéticos
}
```

La validación (`schema.validate_match`) revisa todas las reglas anteriores y
lanza un único `EventTableError` con todas las violaciones, no solo la primera.

## 5. Definición de las métricas

Todas reciben `(events, player, start_s, end_s)` con ventana
`start_s ≤ t < end_s` (por defecto, todo el partido). `dt = 1 / sample_rate_hz`.

Dos definiciones compartidas (D-22):

- **Tramo continuo (run)**: secuencia máxima de muestras visibles unidas por
  pasos plausibles. Un paso que implica más de 8 m/s es un cambio de ID del
  tracker: corta el tramo, se descarta y se cuenta. Un hueco también lo corta.
- **Suavizado**: distancia y velocidad usan posiciones suavizadas con una
  media móvil centrada de 0,5 s (5 muestras) dentro de cada tramo continuo,
  para que el temblor de la detección no sume metros fantasma. Zonas y
  separación usan posiciones crudas.

| métrica | definición | unidad |
|---|---|---|
| cobertura | muestras visibles / muestras en la ventana | fracción |
| distancia | Σ ‖p(k+1) − p(k)‖ sobre las posiciones suavizadas, dentro de cada tramo continuo | m |
| tiempo observado | pasos dentro de tramos continuos × dt | s |
| tiempo en zona | muestras visibles en la zona × dt | s |
| fracción en zona | tiempo en zona / tiempo visible (no el largo de la ventana, para que los huecos no cuenten como "fondo") | fracción |
| velocidad media | distancia / tiempo observado | m/s |
| velocidad máxima | máximo de la media móvil de 1 s de la velocidad por paso suavizada (un máximo crudo es un solo cuadro ruidoso) | m/s |
| separación entre compañeros | distancia media entre los dos jugadores de un equipo, en las muestras donde ambos son visibles | m |

Los huecos nunca se interpolan: una métrica sobre un hueco sería un número
inventado. Si la cobertura en la ventana es menor a 0,5, la herramienta
devuelve `insufficient_coverage` y el agente se abstiene.

## 6. Contratos de las herramientas

Cada herramienta es una función pura con un modelo de entrada en pydantic, y
devuelve un resultado con `Evidence` o un `ToolError`. Las herramientas nunca
lanzan excepciones hacia el grafo.

```python
class Evidence(BaseModel):
    evidence_id: str          # "E1", "E2"… asignado por run_tools, citado en la respuesta
    tool: str
    match_id: str
    player: str | None        # None para datos del partido
    start_s: float
    end_s: float
    metric: str               # "distance", "zone_fraction:net", …
    value: float
    unit: str                 # "m", "s", "fraction", "m/s"
    coverage: float           # 0–1, fracción visible en la ventana

class ToolError(BaseModel):
    code: Literal["unknown_tool", "invalid_arguments", "unknown_match",
                  "unknown_player", "unknown_segment", "invalid_window",
                  "insufficient_coverage"]
    detail: str
```

| herramienta | entrada | devuelve |
|---|---|---|
| `get_match_info` | `match_id` | duración, equipos, tramos, frecuencia de muestreo, cobertura por jugador |
| `distance_covered` | `match_id, player, window` | 1 Evidence (m) |
| `zone_time` | `match_id, player, zone?, window` | 2 Evidence por zona pedida: fracción del tiempo visible y segundos |
| `speed_stats` | `match_id, player, stat: mean\|max, window` | 1 Evidence (m/s) |
| `partner_spacing` | `match_id, team, window` | 1 Evidence (m) |
| `rank_players` | `match_id, metric, window` | 4 Evidence, ordenadas |
| `get_drills` | `focus: net_time\|transition\|movement\|spacing` | entradas de `data/drills.yaml` (no es Evidence: es un consejo, nunca se cita como medición) |

`window` es `{segment: "set_2"}`, `{start_s, end_s}` o nada (todo el partido).
Los nombres de tramo se resuelven contra `match.json`; un nombre desconocido
es `unknown_segment`, y el grafo lo convierte en una aclaración, no en un error.

## 7. El grafo del agente

### Estado

```python
class AgentState(TypedDict):
    question: str
    match_id: str
    parsed: ParsedQuestion | None      # intención, métrica, jugador(es), ventana, zona,
                                       # estadística, motivo de no soportada, campos faltantes
    clarifications: list[Clarification]  # qué se preguntó y qué respondió el humano
    decision: Literal["answer", "abstain", "clarify", "recommend"] | None
    abstain_reason: AbstainReason | None
    tool_calls: list[ToolCall]          # nombre + argumentos validados, para el eval
    tool_results: list[ToolResult]
    evidence: list[Evidence]
    draft: str | None
    verification: Verification | None   # passed, números sin respaldo, citas inexistentes
    draft_attempts: int
    recommendation: Recommendation | None
    review: Review | None               # approve | edit | reject, texto editado
    final: FinalAnswer | None           # acción, texto, valor, unidad, ids de evidencia
```

`FinalAnswer` es lo que evalúa el eval: `action` y `value` son campos
estructurados, así que el harness nunca extrae números de un texto.

### Grafo

```mermaid
flowchart TD
    START([inicio]) --> interpret
    interpret["interpret<br/><i>LLM → ParsedQuestion</i>"] --> decide
    decide{"decide<br/><i>código</i>"}
    decide -->|no soportada / partido desconocido /<br/>2 aclaraciones usadas| abstain
    decide -->|falta un campo| clarify
    decide -->|pregunta de métrica| plan_tools
    decide -->|recomendación| plan_tools
    clarify["clarify<br/>⏸ interrupt()<br/><i>pregunta fija + opciones</i>"] -->|reanudar: respuesta del humano| interpret
    plan_tools["plan_tools<br/><i>código: campos → llamadas</i>"] --> run_tools
    run_tools["run_tools<br/><i>código</i>"] -->|insufficient_coverage| abstain
    run_tools -->|ok, respuesta| draft
    run_tools -->|ok, recomendación| draft_reco
    draft["draft<br/><i>LLM, cita [E1]</i>"] --> verify
    verify{"verify<br/><i>código</i>"} -->|pasa| finalize
    verify -->|falla, intentos < 2| draft
    verify -->|falla, intentos = 2| fallback
    fallback["fallback<br/><i>plantilla desde la evidencia</i>"] --> finalize
    draft_reco["draft_recommendation<br/><i>LLM + get_drills</i>"] --> human_review
    human_review["human_review<br/>⏸ interrupt()<br/>aprobar / editar / rechazar"] -->|aprobar / editar| save
    human_review -->|rechazar| finalize
    save["save_recommendation<br/><i>upsert idempotente</i>"] --> finalize
    abstain["abstain<br/><i>mensaje fijo por motivo</i>"] --> END([fin])
    finalize --> END
```

### Por qué cada nodo está donde está

- **decide, abstain y clarify son código con mensajes fijos.** El camino de
  falla se construye primero y no depende de que el modelo obedezca un prompt.
  La única influencia del LLM es el `ParsedQuestion` que emite, y eso se mide
  en el eval.
- **plan_tools es determinístico.** `ParsedQuestion` se traduce 1 a 1 en
  llamadas a herramientas. Así, la métrica de validez de llamadas mide la
  calidad de la interpretación, que es donde el modelo realmente puede
  equivocarse. (Alternativa: que el modelo emita las llamadas con
  `bind_tools`. Ver D-04.)
- **verify** extrae cada número del borrador y exige que coincida con un
  valor de Evidence (con el mismo redondeo que pide el prompt) y que cada
  `[E#]` exista. Un reintento y después una respuesta por plantilla
  determinística: el usuario siempre recibe una respuesta respaldada, y la
  traza muestra que el modelo falló.
- **human_review contiene solo la llamada a `interrupt()`.** LangGraph vuelve a
  ejecutar un nodo desde el principio al reanudar, así que el efecto
  secundario vive en el nodo siguiente (`save_recommendation`), que es un
  upsert idempotente con clave `thread_id`. Es la regla documentada de los
  interrupts, aplicada a propósito.
- **La aclaración vuelve a interpret**, con la respuesta del humano en
  `clarifications`. Si después de dos rondas el campo sigue sin resolverse, el
  agente se abstiene en lugar de preguntar para siempre.

### Interrupts, checkpointer y reanudación

- `interrupt(payload)` en `clarify` y en `human_review`; se reanuda con
  `graph.invoke(Command(resume=value), config)` sobre el **mismo `thread_id`**.
- Checkpointer: `InMemorySaver` en tests, evals y la demo (D-30); las
  recomendaciones aprobadas de la demo van a un `RecommendationStore` SQLite
  en memoria.
- Motivos de abstención (conjunto cerrado, cada uno con un mensaje fijo en
  español en `agent/messages.py`): `not_in_data` (pelota, golpes, tanteador,
  quién ganó el punto), `identity` (quién es un jugador), `other_match`,
  `insufficient_coverage`, `unresolved_ambiguity`, `out_of_domain`.

## 8. Capa de modelo

`agent/models.py: get_chat_model(provider, model_id) -> BaseChatModel`

| proveedor | paquete | modelo por defecto | rol |
|---|---|---|---|
| `gemini` | `langchain-google-genai` | un modelo Flash del tier gratuito (id en configuración) | alojado y gratuito |
| `ollama` | `langchain-ollama` | `qwen3.5:9b`; comparación: `gemma4:12b` | local, sin clave |
| `fake` | modelo guionado del repo | — | tests y CI |

Se elige con `PADEL_LLM_PROVIDER` / `PADEL_LLM_MODEL`. Los dos nodos con LLM
usan `with_structured_output(...)` para `ParsedQuestion` y una llamada simple
para el borrador. En `interpret` el modo thinking va apagado: es una
extracción corta y solo sumaría latencia. El uso de tokens se lee de
`usage_metadata`; costo = tokens × una tabla de precios en
`evals/prices.yaml` (tier gratuito = 0, se reporta igual).

Hardware de referencia para Ollama: RTX 5070 Ti de 16 GB. Los dos modelos
locales (~7–8 GB) entran enteros en la VRAM con lugar para el contexto; los de
26–27B (16–20 GB) no.

## 9. Observabilidad

- `agent/tracing.py` vive dentro de `agent/` porque la regla de capas solo
  deja importar paquetes de LLM ahí. `get_callbacks()` devuelve
  `[langfuse.langchain.CallbackHandler()]` cuando están `LANGFUSE_PUBLIC_KEY`
  y `LANGFUSE_SECRET_KEY`; si no, `[]` y un único aviso por proceso.
  `langfuse` se importa solo con el tracing prendido, así que el agente corre
  sin el extra `obs`.
- SDK de Langfuse para Python v5 (basado en OpenTelemetry). `AgentRunner`
  pasa el handler en cada `invoke`, con `run_name="padel-agent"` y la clave de
  metadata `langfuse_session_id = thread_id`: una pregunta con aclaración son
  dos invocaciones, o sea dos trazas en una misma sesión.
- Las corridas de eval envuelven todas las preguntas en
  `propagate_attributes(version=<git sha>, tags=[run:…, system:…, split:…,
  model:…], metadata={run_id, …, eval_set_hash})`, para filtrar y comparar dos
  corridas. `summary.json` registra si la corrida se trazó (`traced`).
- Los nodos determinísticos aparecen como spans sin código extra: el handler
  registra cada nodo de LangGraph como un span de tipo chain, con su entrada y
  su salida. La traza muestra el `ParsedQuestion`, la decisión, las llamadas a
  herramientas y el resultado de `verify`, no solo las llamadas al LLM.
- Los tests nunca mandan trazas: `tests/conftest.py` borra las claves del
  entorno, y el test del camino prendido exporta a un exporter de
  OpenTelemetry en memoria.

## 10. Ingesta desde video (offline)

1. `detect.py`: Ultralytics `YOLO("yolo26n.pt").track(frame, persist=True,
   tracker="bytetrack.yaml", classes=[0])` cuadro por cuadro; se guardan las
   cajas con id.
2. Punto de apoyo = centro del borde inferior de cada caja.
3. `homography.py`: homografía 3×3 a partir de 4 puntos de la imagen marcados
   a mano (las esquinas de la cancha, en `config/<match>.yaml`) hacia metros
   de cancha, resuelta con numpy (DLT, sistema lineal de 8×8). La matemática
   no necesita OpenCV, así que se testea con matrices conocidas.
4. Se descartan las detecciones cuya posición en cancha cae fuera de la cancha
   más el margen (público, reflejos en el vidrio).
5. `assign.py`: asigna los ids de ByteTrack a A–D. Asignación inicial por
   cuadrante; cuando un track termina y empieza otro, el id nuevo va al
   jugador faltante de la misma mitad cuya última posición esté más cerca. Los
   cambios de ID son la principal falla en video real: se registran y se cuentan.
6. Remuestreo a 10 Hz sobre la grilla común; las muestras sin detección quedan
   con `visible=false`.

Los tests alimentan `assign.py` y el pipeline con detecciones simuladas,
generadas proyectando trayectorias sintéticas a través de una homografía
conocida (con huecos y un cambio de ID), y comparan la tabla recuperada con
la original.

Nota de hardware: YOLO en una GPU Blackwell (RTX 50xx) requiere PyTorch con
CUDA 12.8 o superior. La ingesta también corre en CPU, más lenta.

## 11. Versiones de librerías (verificadas el 2026-12-03)

| paquete | versión | licencia | nota |
|---|---|---|---|
| langgraph | 1.2.x | MIT | `interrupt`, `Command(resume=)`, checkpointers |
| langchain-core | 1.9.x | MIT | |
| langchain-google-genai | 4.5.x | MIT | |
| langchain-ollama | 1.2.x | MIT | |
| langfuse | 5.3.x | MIT | SDK v5, Python ≥ 3.11 |
| ultralytics | 8.4.x | **AGPL-3.0** | YOLO26 es el modelo por defecto actual; por eso el repo es AGPL-3.0 (D-01) |
| gradio | 6.33.x | Apache-2.0 | solo la demo (D-21); sus dependencias son MIT, BSD, Apache-2.0 o MPL-2.0 |
| pandas, numpy, pydantic | actuales | BSD/MIT | núcleo |

Se fijan con cotas de versión compatible (`>=1.2,<2`) en `pyproject.toml`; las
versiones exactas quedan en `requirements-lock.txt` (salida de `pip freeze`)
para el CI.

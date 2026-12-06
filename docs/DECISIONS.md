# Registro de decisiones

Una entrada por cada decisión no obvia. Formato: contexto → decisión →
alternativas descartadas y por qué. Estado: **Aceptada**, **Propuesta**
(vale salvo objeción del dueño del repo) o **Abierta** (requiere su decisión).

## Decisiones abiertas

Ninguna al cierre de la fase 0. Ninguna al inicio de la fase 6: las propuestas
que quedaban se aceptaron en bloque el 2026-12-05.

---

## D-01 · Licencia: AGPL-3.0 — **Aceptada** (2026-12-03)

**Contexto.** `ultralytics` es AGPL-3.0 (metadatos de PyPI y
ultralytics.com/license, verificado el 2026-12-03). Su página de licencias
dice que el uso gratuito corresponde a proyectos que publican todo el código
bajo AGPL-3.0. Los otros repos del portfolio son MIT.

**Decisión.** Todo el repositorio es AGPL-3.0. El proyecto va a ser público de
todos modos, no cuesta nada y elimina cualquier discusión sobre si importar
`ultralytics` vuelve al repo una obra derivada. Lo único que se pierde es que
un tercero no puede reutilizar el código en un producto cerrado, lo que en un
portfolio no importa.

**Descartadas.**
- *MIT, con `ultralytics` como extra opcional.* Común en la práctica, pero
  si un import crea una obra combinada bajo AGPL es justo el tipo de pregunta
  que no conviene contestar por suposición.
- *Núcleo MIT + carpeta `ingest/` AGPL.* Más limpio que lo anterior, pero dos
  licencias en un repo chico confunden al lector.
- *Cambiar el detector por uno Apache/MIT* (por ejemplo, RT-DETR con
  `transformers`). Mantiene MIT, pero el brief pide YOLO + ByteTrack y la
  integración de tracking de Ultralytics es lo que permite escribir el tracking
  en pocas líneas.

## D-02 · LangGraph para el agente — **Aceptada**

**Por qué.** El hueco del portfolio es un agente con estado explícito, aristas
condicionales, interrupts y checkpointer. LangGraph 1.2 trae `interrupt()`,
`Command(resume=…)` y checkpointers intercambiables como piezas de primera clase.
**Descartadas.** smolagents (ya está en `multi-provider-agent`; bucle de
agente de código, sin grafo); una máquina de estados escrita a mano (muestra la
idea pero no una herramienta que piden los avisos); grafos de PydanticAI
(ecosistema más chico, humano en el loop más débil).

## D-03 · Proveedores de modelo — **Aceptada** (2026-12-03)

**Decisión.** Alojado: un modelo Flash de Gemini en el tier gratuito, con
`langchain-google-genai` (entrada y salida gratis en los modelos Flash según la
página de precios, verificado el 2026-12-03; con topes diarios de pedidos).
Local: Ollama con **`qwen3.5:9b`** (6,6–7,6 GB; tools y thinking) como
principal y **`gemma4:12b`** (7,7–8,0 GB) como comparación de otra familia.
Los ids de modelo son configuración, no código, porque los nombres del tier
gratuito cambian seguido (aprendido en `multi-provider-agent`, que necesitó un
pool de modelos).
**Criterio de hardware.** RTX 5070 Ti con 16 GB de VRAM, de los que ~3 GB ya
están en uso. El modelo tiene que entrar entero en la VRAM con lugar para el
contexto. `gpt-oss:20b` (~12–13 GB) entra justo; `qwen3.5:27b` y `gemma4:26b`
(16–20 GB) se pasarían a la RAM y serían lentos.
**Descartadas.** Groq por defecto (en `multi-provider-agent` rechazó pedidos
con herramientas en algunos modelos; queda como proveedor opcional si hay
tiempo); modelos gratuitos de OpenRouter (límites bajos y cambiantes); un
modelo pago por defecto (rompe la restricción de correr gratis).

## D-04 · El LLM extrae, el código planifica y ejecuta — **Aceptada**

**Contexto.** Hay dos formas de usar herramientas en LangGraph: (a) el modelo
emite llamadas a herramientas (`bind_tools`) en un bucle ReAct; (b) el modelo
emite un `ParsedQuestion` estructurado y código determinístico lo traduce a
llamadas.
**Decisión.** (b). Cada llamada se deriva de cuatro campos (métrica, jugador,
ventana, zona/estadística), así que dejar que el modelo elija libremente
agrega modos de falla (herramienta equivocada, argumentos inventados, bucles)
sin agregar capacidad. Rutear con código implica que la abstención y la
aclaración no se pueden desactivar con un prompt. La validez de las llamadas
se sigue midiendo: compara la traducción `ParsedQuestion` → herramienta contra
`expected_tool`.
**Descartada.** ReAct con `bind_tools`: parece más "agéntico", es más difícil
de testear, y el eval mediría sobre todo el comportamiento del bucle. Vale la
pena mencionarlo en el README como la alternativa y por qué perdió.

## D-05 · Límites de las zonas — **Aceptada** (2026-12-03), refinable

**Decisión.** Con `d` = distancia a la red: red `d < 3,0 m`; medio
(transición, "tierra de nadie") `3,0 ≤ d < 6,95`; fondo `d ≥ 6,95`.
**Fuentes.** El reglamento FIP define la cancha de 20 × 10 m y la línea de
saque a 6,95 m de la red: ese límite es normativo. El reglamento **no** define
"zona de red", "medio" ni "fondo"; son términos tácticos y las guías de
entrenadores no coinciden (0–2 m, 0–3 m, "hasta ~3 m antes de la red"). Se
toma 3 m por ser el valor más repetido.
**Cómo se refina.** Las constantes viven en `court.py`; cambiarlas regenera
automáticamente las respuestas esperadas. Cambiarlas después de una corrida de
test sube `eval_set_version`.

## D-06 · Regla de ambigüedad — **Aceptada** (2026-12-03)

Sin referencia temporal ⇒ todo el partido; referencia temporal vaga ⇒
preguntar; sin jugador ⇒ preguntar; "velocidad" sin media/máxima ⇒ preguntar;
lo que se resuelve con `match.json` ⇒ resolver. Detalle en EVAL-PLAN §3. Esta
regla define el grupo de preguntas ambiguas, por eso se fija antes de la fase 2.

## D-07 · Sin base vectorial — **Aceptada**

**Por qué.** Los datos son una tabla numérica y las preguntas se resuelven con
cálculos. El único texto libre es un catálogo de ejercicios (~10 entradas,
`data/drills.yaml`) que `get_drills(focus)` devuelve completo. Buscar entre 10
elementos es una consulta directa.
**Quién lo valida.** El dueño del repo, como jugador: que los ejercicios sean
reales y estén bien planteados.
**Validación (2026-12-05).** El dueño aprobó los 10 ejercicios sin cambios.

## D-08 · CSV para la tabla de eventos — **Aceptada**

48 000 filas para 20 min a 10 Hz son ~1,5 MB: se lee en GitHub, se puede
diffear y no requiere `pyarrow`. **Descartadas:** Parquet (más chico y tipado;
irrelevante a este tamaño), SQLite (agrega una capa de consultas que nadie necesita).

## D-09 · Homografía en numpy — **Aceptada**

Cuatro pares de puntos → DLT → sistema lineal de 8×8. ~20 líneas, testeable
con una matriz conocida, explicable en una entrevista. **Descartada:**
`cv2.findHomography` (funciona, pero mete OpenCV en el núcleo y esconde la matemática).

## D-10 · Sin interpolación, umbral de cobertura 0,5 — **Aceptada** (2026-12-05)

Los huecos quedan como huecos. Una métrica sobre una ventana con menos del
50 % de muestras visibles devuelve `insufficient_coverage` y el agente se
abstiene. Interpolar produciría un número para un tiempo que el tracker no
vio. El 0,5 es arbitrario y está documentado; el caso de cobertura baja de
`synthetic-03` queda bien por debajo (40 %).

## D-11 · Muestreo a 10 Hz — **Aceptada** (2026-12-05)

En pádel el movimiento va de caminar a sprint (≤ ~7 m/s). A 10 Hz un paso es
≤ 0,7 m, suficiente para distancia y zonas, y los archivos quedan chicos.
**Descartado:** los fps nativos (3 veces más filas, más ruido en la velocidad por paso).

## D-12 · Velocidad = media móvil de 1 s; saltos > 8 m/s descartados — **Aceptada** (2026-12-05)

Un máximo cuadro a cuadro está dominado por el ruido de la detección. El
máximo de una media móvil de 1 s es estable y sigue siendo exacto en tramos
sintéticos de velocidad constante. 8 m/s supera el sprint de élite en una
mitad de 10 m; un paso más rápido es un cambio de ID, no un jugador. Los pasos
descartados se cuentan y se exponen.

## D-13 · ByteTrack — **Aceptada**

Lo pide el brief; Ultralytics trae `bytetrack.yaml` junto con BoT-SORT y
TrackTrack. ByteTrack no tiene re-identificación por apariencia, así que habrá
cambios de ID cuando los jugadores se crucen; `assign.py` los maneja con la
mitad de cancha y la última posición, más barato y más explicable que ReID
para 4 jugadores.

## D-14 · YOLO26n como detector — **Aceptada** (2026-12-05)

Modelo por defecto actual de Ultralytics (documentación del 2026-12-03). La
versión nano alcanza para 4 personas grandes con cámara fija y corre en CPU
para una ingesta única. Se revisa con el video real: los jugadores del lado
lejano, detrás del vidrio, pueden necesitar la versión `s`.
**Al aceptarla (2026-12-05).** No se validó sobre un video real: la ingesta
se testeó con detecciones simuladas (SCOPE, ítem 4).

## D-15 · Empaquetado: `pyproject.toml`, layout src, extras, pip — **Aceptada** (2026-12-05)

Extras: `agent`, `obs`, `video`, `demo`, `dev`. El CI instala todo menos
`video`. `uv` no está instalado en esta máquina; pip + `requirements-lock.txt`
mantiene una sola herramienta. **Descartado:** layout solo con requirements
(los repos anteriores; sin paquete instalable, con hacks de `sys.path` en los scripts).

## D-16 · Idioma — **Aceptada** (2026-12-03)

- **Código, comentarios, CONTRIBUTING.md y README: inglés.** El README es lo primero
  que ve quien contrata, y los puestos remotos internacionales se evalúan en inglés.
- **Documentos de diseño en `docs/`: español.** Es donde se razonan las
  decisiones, y se defienden mejor en el idioma propio.
- **Producto (preguntas del eval, respuestas del agente, demo): español
  rioplatense**, porque así preguntan los jugadores.

## D-17 · Eval con LLM real fuera del CI — **Aceptada**

Necesita claves, consume la cuota gratuita y no es determinístico; un CI en
rojo porque falló el tier gratuito no enseña nada. El CI verifica todo lo
determinístico, incluido que las respuestas esperadas estén al día.

## D-18 · Efecto secundario después del interrupt, en su propio nodo — **Aceptada**

LangGraph vuelve a ejecutar un nodo desde el principio al reanudar (regla
documentada de los interrupts). `human_review` solo interrumpe;
`save_recommendation` es otro nodo y hace un upsert con clave `thread_id`, así
que una re-ejecución no puede guardar dos veces.

## D-19 · Fuente del video real — **Aceptada** (2026-12-03): opción 2

**Decisión.** Un video de YouTube con licencia Creative Commons (CC BY), con
cámara fija detrás del fondo. El dueño del repo no está jugando ahora, así que
la grabación propia queda descartada por el momento. Antes de usarlo se
verifica la licencia en la descripción del video y se registra la URL, el
autor y la licencia en `data/raw/SOURCE.md` (ignorado por git, igual que el
video). El repo publica solo eventos anonimizados y, si la licencia CC BY lo
requiere, la atribución al autor del video.

**Candidato** (verificado el 2026-12-03): un partido de un canal de YouTube
con licencia "atribución de Creative Commons (permite reutilización)", 1080p,
41 min, cámara fija detrás del fondo, y uno de reserva del mismo canal, con la
misma licencia y el mismo tipo de cámara. El enlace y el canal están en
`data/raw/SOURCE.md`, no en el repo (D-36). Descartados de la misma búsqueda: partidos de menores (privacidad) y uno
filmado con gran angular desde el costado (sin homografía estable).

**Consecuencias técnicas.** La cámara está baja (~2 m), así que las esquinas
del lado cercano quedan fuera del cuadro. La homografía no necesita esquinas:
sirve cualquier conjunto de 4 puntos de posición conocida y sin tres
alineados. Se usan los cruces de las líneas de saque con las laterales
(x = 0 y 10; y = 3,05 y 16,95). Con la cámara baja, los jugadores del lado
lejano se ven chicos y a veces tapados por los cercanos: la precisión será
peor en esa mitad y se documenta en Limitaciones.

### Contexto original

La fase 1 se puede testear completa sin video. Para que la historia de la
ingesta sea real hace falta un partido filmado con cámara fija (detrás del
fondo, en alto, con la cancha completa en el cuadro, ≥ 720p). El video nunca
se commitea; solo se publican eventos anonimizados, después de que el dueño
del repo los revise.

**Opciones, de menor a mayor riesgo:**
1. *Grabación propia*: un partido del dueño del repo, con el celular en
   trípode o con la cámara fija del club, si la tiene. Requiere el
   consentimiento de los otros tres jugadores.
2. *Video de YouTube con licencia Creative Commons* (filtro "Creative Commons"
   de YouTube) o con permiso escrito de quien lo subió.
3. *Cualquier video de YouTube descargado*: los términos de servicio de
   YouTube prohíben descargar sin autorización, y el contenido tiene derechos
   de autor. Riesgo bajo si el video queda privado y en local, pero es una
   zona gris para un proyecto que se publica.

**Descartadas.** Transmisiones en vivo o de TV (la cámara corta a repeticiones
y primeros planos, lo que rompe la homografía; captar el stream suma
complejidad sin beneficio). Datasets académicos de terceros (el dueño del
repo prefiere no depender de ellos).

Si no se consigue video, se aplica el recorte 2 de SCOPE.md.

## D-22 · Suavizado de 0,5 s y tramos continuos para distancia y velocidad — **Aceptada** (2026-12-05, propuesta en fase 1)

**Contexto.** Sumar la distancia cruda entre muestras convierte el temblor de
la detección en metros: un jugador quieto con 5 cm de ruido "recorre"
~0,7 m/s. Hace falta suavizar, pero sin inventar recorrido ni borrar
movimiento real.
**Decisión.** Media móvil centrada de 0,5 s (5 muestras) sobre x e y, aplicada
por separado dentro de cada tramo continuo (sin cruzar huecos ni saltos de
ID). Zonas y separación usan posiciones crudas: el temblor cerca de un límite
se compensa en el tiempo y no acumula.
**Medido (2026-12-03).** En los partidos sintéticos limpios la distancia es
exacta (el generador separa los movimientos con quietudes de ≥ 5 muestras, y
una media móvil preserva el recorrido de un camino monótono entre
quietudes). En `synthetic-02`, con ruido gaussiano de 5 cm, la distancia
queda entre +2,7 % y +4,2 % por encima de la real; además, el ruido sobre un
desplazamiento a 5 m/s produjo 2 descartes falsos de "salto" en 30 min. Ambos
efectos van a Limitaciones; el test fija el sesgo por debajo de +5 % como
protección ante regresiones.
**Descartadas.** Distancia cruda (sesgo de decenas de %); filtro Butterworth
(mejor respuesta en frecuencia, pero más difícil de explicar y de verificar
contra una verdad exacta); interpolar huecos (inventa recorrido, D-10).

## D-20 · Sin código de PeopleFlow-Analytics — **Aceptada**

Trabajo grupal, cuatro autores, "all rights reserved". El tracking se escribe
de nuevo a partir de la documentación de Ultralytics.

## D-21 · Gradio para la demo — **Aceptada** (2026-12-04, fase 5)

Nativo en Hugging Face Spaces, tiene un componente de chat y botones simples
para aprobar / editar / rechazar. **Descartado:** Streamlit (su modelo de
re-ejecución complica manejar el estado al reanudar después de un interrupt).
Versión: Gradio 6.33 (Apache-2.0), en el extra `demo`.

## D-23 · Redacción de las 60 preguntas: aprobada provisoriamente — **Aceptada** (2026-12-03)

**Contexto.** El dueño del repo tiene que validar que las preguntas suenen a
cómo pregunta un jugador (PLAN, fase 2). Decidió no frenar el proyecto por eso.
**Decisión.** Se usan las 60 preguntas de `evals/question_specs.yaml` tal como
están (`eval_set_version: 1`) para iterar sobre dev. La revisión de redacción
y clasificación (sobre todo las ambiguas: "el de la derecha", "el zurdo") se
hace **antes de la primera corrida sobre test**. Si cambia algo después de esa
corrida, sube `eval_set_version` y los resultados anteriores dejan de ser
comparables (EVAL-PLAN §1).
**Riesgo aceptado.** Un cambio de redacción antes de test mueve resultados de
dev ya reportados; por eso los números de dev de la fase 2 se citan con el
hash del eval set.

**Actualización (2026-12-03, fase 3).** El dueño del repo decidió correr test
con `eval_set_version: 1` sin la revisión previa de redacción. Si la revisión
cambia preguntas, sube a la versión 2 y test se corre de nuevo; los números de
v1 quedan citados con su versión y hash, no comparables con v2.

## D-24 · Salida estructurada nativa y modelo guionado propio — **Aceptada** (2026-12-05, propuesta en fase 3)

**Decisión.** `interpret` y `draft_recommendation` piden el objeto con
`with_structured_output(schema, include_raw=True)` (método `json_schema`, el
default de `langchain-ollama` 1.2 y `langchain-google-genai` 4.5): Ollama
restringe la decodificación al esquema, así que un modelo de 9B no puede
devolver un JSON con otra forma. Un error de parseo vuelve como
`parsing_error` y el grafo se abstiene (`unresolved_ambiguity`), sin
excepción. Para tests, `agent/fake.py` implementa un modelo guionado que
responde en orden y soporta tanto `invoke` como `with_structured_output`.
**Descartadas.** Pedir JSON en el prompt y parsearlo a mano (lo que hace la
línea de base: más simple, pero sin decodificación restringida);
`GenericFakeChatModel` de LangChain (no implementa salida estructurada).

## D-25 · Recomendación: el LLM elige el foco dentro del catálogo; el humano decide — **Aceptada** (2026-12-05, propuesta en fase 3)

**Decisión.** Con el perfil del jugador (zonas, distancia, velocidad media y
máxima, separación con su compañero) y el catálogo completo de
`data/drills.yaml`, el LLM devuelve `{focus, drill_ids, text}`. El código
valida que los ejercicios existan y sean de ese foco; si no, se abstiene. La
recomendación nunca se guarda sin aprobación humana (`human_review`).
**Por qué no una regla fija.** Umbrales del estilo "menos de 20 % en la red →
net_time" serían números mágicos sin respaldo; el juicio táctico es justo lo
que el paso de revisión humana existe para controlar. La calidad del consejo
no tiene verdad calculada (EVAL-PLAN §11).

## D-26 · El grafo se usa a través de `AgentRunner`; checkpoints con lista blanca — **Aceptada** (fase 3)

`agent/runner.py` envuelve el grafo compilado (`start`, `resume` → estado +
payload del interrupt), así evals, una CLI o la demo no importan LangGraph
(regla de capas). El serializador del checkpointer solo reconstruye los tipos
del estado del agente (`checkpoint_serde()`, `allowed_msgpack_modules`):
LangGraph 1.2 avisa que deserializar tipos no registrados se va a bloquear, y
un checkpoint no debería poder instanciar clases arbitrarias. Los tests del
grafo corren con `LANGGRAPH_STRICT_MSGPACK=true`.

## D-27 · La demo pública usa Gemini Flash; los números del eval son de qwen3.5:9b — **Reemplazada por D-31** (2026-12-05)

**Contexto.** El eval se midió con `ollama:qwen3.5:9b`. Un Space gratuito de
Hugging Face corre en CPU y no puede servir un modelo de 9B a una velocidad
usable.
**Decisión.** El Space usa un modelo Flash de Gemini en el tier gratuito
(D-03), elegido por configuración (`PADEL_LLM_PROVIDER=gemini`,
`PADEL_LLM_MODEL`) y con la clave del dueño como secret del Space. Se corre
**dev** una vez con ese modelo para comprobar que el agente se comporta; ese
resultado se reporta como dev y no reemplaza los números de test, que siguen
siendo de qwen3.5:9b. La demo dice qué modelo usa.
**Aviso de privacidad.** En el tier gratuito, Google puede usar los pedidos
para mejorar sus productos (página de precios, columna "Used to improve our
products"). La demo lo avisa antes de la primera pregunta y no pide datos
personales: los jugadores son A, B, C y D de partidos sintéticos.
**Descartadas.** Respuestas pregrabadas (ya no es un agente en vivo); solo
local (recorte 1 de SCOPE, se deja como plan B).

## D-28 · Límite de uso: por sesión y global por día — **Aceptada** (2026-12-04, fase 5)

**Decisión.** Cada mensaje que llega al modelo (una pregunta nueva o la
respuesta a una aclaración) consume uno de dos cupos: **10 por sesión del
navegador** y un **tope global diario** (por defecto 100, configurable con
`PADEL_DEMO_DAILY_LIMIT`), contados en memoria y reiniciados a la medianoche
UTC. Aprobar o rechazar una recomendación no llama al modelo y no consume
cupo. Los eventos corren de a uno (`concurrency_limit=1`). Los mensajes de
límite son fijos, en español, y viven en el código de la demo.
**Por qué.** El tope diario protege la cuota gratuita del proyecto de Google
(los límites del tier gratuito se ven en AI Studio y cambian; por eso es
configuración). El cupo por sesión evita que una sola persona gaste el tope
de todos. Un reinicio del Space pone los contadores en cero: es aceptable para
una demo.
**Descartadas.** Solo tope diario (una persona lo agota); contar por IP (en
Spaces llega por un proxy, es poco confiable y es un dato personal).

## D-29 · El Space se arma con un script; el dueño hace el push — **Aceptada** (2026-12-04, fase 5)

**Decisión.** `scripts/build_space.py` arma `.cache/space/` con el paquete
(`src/padel_analyst`), los partidos sintéticos, `data/drills.yaml`, un
`app.py` mínimo, `requirements.txt` y el README del Space (cabecera YAML de
Spaces). El dueño crea el Space y hace el push de esa carpeta. No depende de
que el repo de GitHub sea público, y el Space nunca recibe datos que no estén
en el repo (ni video ni `data/raw/`).
**Licencia.** AGPL-3.0 §13 pide ofrecer el código fuente a quien usa el
programa por red: la demo muestra el enlace al repo.
**Descartada.** Instalar el paquete en el Space desde GitHub (exige el repo
público, o sea, esperar a la fase 6).

## D-30 · Estado de la demo en memoria — **Aceptada** (2026-12-04, fase 5)

**Decisión.** La demo usa `InMemorySaver` para los hilos y un
`RecommendationStore` SQLite en memoria para las recomendaciones aprobadas. Un
Space gratuito pierde el disco al reiniciar, así que un archivo no agrega
nada, y se evita la dependencia `langgraph-checkpoint-sqlite`. ARCHITECTURE §7
se actualiza en consecuencia.
**Descartada.** `SqliteSaver` en `.cache/` (lo que decía ARCHITECTURE: suma
una dependencia y solo sobrevive reinicios locales).

## D-31 · Demo local y GIF, sin Space público (recorte 1 de SCOPE) — **Aceptada** (2026-12-05, fase 5)

**Contexto.** D-27 suponía que el tier gratuito de Gemini alcanzaba para una
demo pública. El 2026-12-04 se probó con la clave del dueño:
`gemini-3.5-flash` respondió, pero su cuota gratuita es de **20 pedidos por
día por proyecto y por modelo** (error 429,
`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, valor 20). La corrida de
dev con ese modelo se cortó en la pregunta 10 por esa cuota; quedó incompleta
y no se reporta. Con 2 o 3 llamadas por mensaje, el Space atendería unos 7
mensajes por día entre todos los visitantes. Los otros Flash dieron 503
(demanda alta) o 404 (`gemini-2.5-flash` ya no se ofrece a cuentas nuevas).
**Decisión.** Se aplica el recorte 1 de SCOPE: la demo se muestra corriendo en
local con `ollama:qwen3.5:9b`, el modelo del eval, y con un GIF grabado de esa
corrida (guion en `docs/DEMO.md`). Es mejor que la transcripción de la CLI que
pedía el recorte: es la misma página de Gradio que iría al Space. No se
publica un Space. La condición de cierre de la fase 5 pasa a ser «el dueño
graba el GIF».
**Qué queda en el repo.** La app (D-21), los límites (D-28), el script del
Space (D-29) y el estado en memoria (D-30) se mantienen: están probados y
permiten publicar el Space más adelante con una clave paga o con otro
proveedor, sin tocar código. SCOPE ya excluye modelos pagos del camino por
defecto, así que esa publicación sería opcional.
**Descartadas.** Activar facturación en Google (un costo fijo para una demo de
portfolio, y Google solo alerta por presupuesto, no corta); el tier gratuito
con un tope de 6 mensajes por día (la demo se agota enseguida); otro
proveedor con API gratuita (los tiers gratuitos tienen límites parecidos y
suma una dependencia).

## D-32 · El eval v2 va después de publicar — **Aceptada** (2026-12-05, fase 6)

**Contexto.** Las fallas del agente en test tienen tres causas de
interpretación (pareja no resuelta, tiempo vago leído como ventana concreta,
`other_match` aplicado de más; RESULTS.md, *Findings*). Arreglarlas cambia los
prompts, y eso pasa el eval a v2 y obliga a correr test otra vez.
**Decisión.** Se publica v1 tal como salió: las tres causas quedan en
RESULTS.md como limitaciones conocidas. El v2 es trabajo posterior.
**Por qué.** Mostrar test sin retoques es parte de lo que el repo quiere
probar. Corregir antes de publicar no cambia esa regla, pero suma una
iteración y una corrida de test a una fase que es de documentación.
**Descartada.** Iterar en dev y correr test v2 antes del push.

## D-33 · Los números del README los escribe `evals/report.py` — **Aceptada** (2026-12-05, fase 6)

**Decisión.** `python -m evals.report` escribe la tabla principal del README
entre dos marcadores HTML, con los mismos datos y run ids que RESULTS.md. Un
test falla si el bloque del README no coincide con lo que genera el script.
**Por qué.** CONTRIBUTING.md pide que cada número publicado salga de un script con
su run id. El README es lo primero que lee alguien, así que conviene que
muestre resultados, pero no puede tener números escritos a mano.
**Descartada.** Un README sin números, solo con un enlace a RESULTS.md.

## D-34 · Correcciones de la revisión externa, parte 1 — **Aceptada** (2026-12-05)

**Contexto.** La revisión externa (hallazgos 1, 3, 5, 11, 14 y 17) encontró
casos en los que la capa determinística o el verificador dejaban pasar un dato
que no era válido. Arreglarlos obliga a fijar tres reglas que no estaban
escritas.
**Decisión 1: un valor no medible no es evidencia.** Si no hay pasos medibles
(ningún par de muestras visibles seguidas), `metrics.distance_covered` devuelve
NaN, como ya hacía la velocidad. Antes devolvía 0 m. Las herramientas
convierten cualquier NaN en `insufficient_coverage`, aunque la cobertura sea
≥ 0,5. Un ranking con algún jugador no medible se rechaza y nombra a los
jugadores. Quedarse quieto sigue siendo una medición de 0 m.
**Decisión 2: minutos con un segmento.** Los minutos son siempre el reloj del
partido. «Los últimos N minutos» con un segmento se cuentan desde el final del
segmento. Un rango de minutos con un segmento tiene que caer dentro del
segmento. Si no cae, o si el segmento no existe, el agente pide la ventana en
vez de adivinarla.
**Decisión 3: el verificador compara número y unidad.** Un número del borrador
pasa solo si coincide con un valor de la evidencia de la misma clase de unidad
(metros, velocidad, porcentaje, tiempo). Sin unidad escrita, pasa si coincide
con cualquiera. Los números de la pregunta ya no se aceptan. Las únicas
referencias temporales aceptadas son los bordes y el largo de la ventana en
minutos y los números de los segmentos del partido. No se controla a qué
jugador se atribuye un número.
**Además.** Un ranking por segundos en una zona ordena por segundos, no por
fracción. El id de un partido tiene que cumplir `MATCH_ID_PATTERN`. Un
fallback sin evidencia de respuesta termina en una abstención real.
**Descartadas.** Devolver 0 m con una advertencia (el número saldría igual
como dato); interpretar los minutos como relativos al segmento (choca con
q-quant-019, que usa el reloj del partido).

## D-35 · La comparación justa con la línea de base se mide en el eval v2 — **Aceptada** (2026-12-05)

**Contexto.** La revisión externa (hallazgo 2) mostró que `llm_no_tools` no
corrió en igualdad de condiciones. EVAL-PLAN §9 la define con «mismas reglas
en el prompt», pero en v1 recibió solo el texto del dominio, las reglas de
acción y el formato JSON. No recibió el contexto del partido (duración y
tramos con sus minutos) ni las reglas de lectura del nodo `interpret`.
Además respondía con JSON libre (`format="json"`), mientras que el agente usa
un esquema JSON. En test, 4 respuestas se puntuaron como error de formato:
eran aclaraciones con `clarify_slot` como objeto. Tres son preguntas ambiguas
(q-ambig-009, -011 y -015), y son los 3 fallos de su *clarification recall*
(7/10).
**Decisión.** El código de la línea de base se corrige ahora: recibe el mismo
dominio, el mismo contexto del partido y las mismas reglas de lectura que
`interpret`, más las reglas de acción, y responde con salida estructurada y
un esquema tipado (`NoToolsOutput`). Los prompts del agente no cambian: el
texto que recibe `interpret` es idéntico byte a byte. No se vuelve a correr
test con v1. README y RESULTS explican la asimetría de la corrida publicada
con sus números, y la comparación justa se mide en el eval v2, junto con los
demás cambios de esa versión (D-32).
**Por qué.** Correr test otra vez solo para la línea de base rompe la regla
de una corrida de test por versión reportada. Dejar el código como estaba
haría que la próxima corrida repitiera la asimetría.
**Descartadas.** Correr ahora la línea de base corregida sobre test (segunda
corrida de test de v1); reescribir los resultados publicados de la línea de
base (no se tocan corridas ni `summary.json`).

## D-36 · Refs de respaldo fuera del repo y video candidato sin enlace — **Aceptada** (2026-12-05)

**Contexto.** La revisión externa marcó dos cosas para que decida el dueño. La
rama `backup/before-strip-coauthor` y `refs/original` guardaban el historial
anterior a la reescritura, con las líneas Co-Authored-By: un `git push --all`
o `--mirror` las habría publicado (hallazgo 15). D-19 daba el enlace del
video candidato y el nombre del canal, que apuntan a personas identificables,
aunque la licencia lo permita (hallazgo 16).
**Decisión 1.** Las dos refs se guardan en un bundle fuera del repo
(`padel-match-analyst-history-backup.bundle`, verificado con `git bundle
verify`) y se borran del repo. No se corre `gc`: los objetos siguen en el
reflog local hasta que expire.
**Decisión 2.** D-19 describe el video sin enlace ni canal. Esos datos pasan a
`data/raw/SOURCE.md`, que git ignora. El video todavía no se usó: el repo solo
tiene partidos sintéticos, así que no hace falta atribución. El historial ya
pusheado conserva el enlace; sacarlo de ahí obliga a reescribir casi todos los
commits y los 47 hashes de `evals/sha_map.csv`, y no se hace.
**Por qué.** El bundle conserva todo sin dejar en el repo refs que un push
pueda publicar. Para el video, el costo de reescribir el historial es mucho
mayor que el de un enlace a un video público con licencia CC BY.
**Descartadas.** Dejar las refs y confiar en no usar `--all`; un hook
`pre-push` (protege, pero deja las refs); reescribir el historial para sacar
el enlace.

## D-37 · Se reescribe el historial desde el checklist de publicación — **Aceptada** (2026-12-06)

**Contexto.** La revisión externa (hallazgo 4) encontró un nombre que no va en
el repo, escrito en `docs/PUBLICACION.md` por el commit que creó el
checklist, que ya estaba en `origin/main`. Un commit posterior lo enmascaraba,
pero el historial lo conservaba. El dueño confirmó que el nombre no tiene que
estar en el repo.
**Decisión.** Se reescribe `main` desde ese commit con `git filter-branch
--tree-filter`, que en `docs/PUBLICACION.md` reemplaza el nombre por el
patrón enmascarado (`padel[t]racker`). Cambian 16 commits: el contenido solo
en los 4 que tenían el nombre, una línea en cada uno. Autores, fechas y
mensajes no cambian, y el árbol final es idéntico. `evals/sha_map.csv`
actualiza las 2 filas que apuntaban a commits reescritos. Las 45 filas de las
corridas citadas apuntan a commits anteriores y no cambian. Antes de
reescribir, `main` se guardó en un bundle fuera del repo
(`padel-match-analyst-main-before-name-rewrite.bundle`).
**Consecuencias.** El remoto tiene el historial anterior: un push común se
rechaza. El dueño reemplaza el remoto antes de pasar el repo a público
(PUBLICACION.md, paso 4). Una corrida local de dev que no está citada
(`20261205T185522Z-agent-dev`) guarda un sha que ya no existe; su
`summary.json` no se edita.
**Descartadas.** Dejar el nombre en el historial; reescribir solo el remoto
con un repo nuevo sin tocar el historial local (el próximo push lo volvería a
subir).

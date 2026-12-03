# Alcance

Estado: **aprobado en la fase 0** (2026-12-03), salvo D-19 (fuente del video
real), que sigue abierta. Ver [DECISIONS.md](DECISIONS.md).

## Problema

Los jugadores amateurs de pádel filman sus partidos con el celular en un
trípode y después no miran el video, porque ver 90 minutos para contestar
"¿estuve suficiente tiempo en la red en el segundo set?" no vale la pena. Las
preguntas que realmente hacen jugadores y entrenadores son casi todas de
*posicionamiento*: cuánto tiempo en la red, cuánto corrieron, quién cubrió más
cancha, si la pareja retrocedió demasiado. Esas preguntas tienen una respuesta
calculable una vez que se conoce la posición de cada jugador en la cancha a lo
largo del tiempo.

Este proyecto convierte un video de cámara fija en una tabla de posiciones y
pone delante de esa tabla un agente que responde **solo con lo que la tabla
puede probar**, lo dice cuando no puede y pregunta cuando la pregunta está
incompleta.

## Qué tiene que mostrar el portfolio

Los dos proyectos publicados ya cubren un agente con herramientas en un solo
bucle (`multi-provider-agent`, smolagents) y recuperación con compuerta de
abstención (`grounded-faq-rag`). Este tiene que sumar lo que esos no muestran:

1. **Un agente con estado explícito y grafo** (LangGraph), con humano en el
   loop mediante interrupt, checkpointer y reanudación.
2. **Evaluación propia desde el día 1**: un eval set escrito antes que el
   agente, cuyas respuestas esperadas calcula el código, no una opinión.
3. **Observabilidad prendida por defecto** (Langfuse), con corridas de
   evaluación etiquetadas que se pueden comparar entre versiones y modelos.

Lo que no sirva a una de esas tres cosas, o al núcleo determinístico del que
dependen, queda fuera del MVP.

## MVP: entra

| # | Pieza | Terminada cuando |
|---|---|---|
| 1 | **Tabla de eventos**: esquema y validación (una fila por jugador por muestra, coordenadas de cancha en metros) | Las tablas inválidas se rechazan con un error preciso; esquema documentado en ARCHITECTURE.md |
| 2 | **Generador de partidos sintéticos** con trayectorias cuyas métricas se conocen por construcción (por ejemplo, el jugador A pasa exactamente el 40 % del tiempo en la red) | 3 partidos sintéticos commiteados, generados de forma determinística a partir de una semilla |
| 3 | **Métricas determinísticas**: distancia, ocupación por zona (red / medio / fondo), velocidad (media, máxima), por jugador y por tramo; más información del partido y ranking de jugadores | Cada función testeada contra el valor que garantiza el generador |
| 4 | **Ingesta desde video**: YOLO + ByteTrack (Ultralytics) → punto de apoyo → homografía de 4 puntos → asignación de jugadores A–D → tabla de eventos | Testeada con detecciones simuladas; un script para correrla en local sobre un video real |
| 5 | **Eval set**: 60 preguntas en español sobre 3 partidos sintéticos (20 cuantitativas, 20 no contestables, 20 ambiguas), split dev/test, respuestas esperadas calculadas por script | El harness corre cualquier sistema que cumpla la interfaz; dos líneas de base medidas |
| 6 | **Agente en LangGraph**: interpretar → decidir → (aclarar \| abstenerse \| herramientas → verificar → redactar) con estado tipado; las recomendaciones pasan por aprobación humana antes de guardarse | Los tests del grafo con modelo simulado pasan sin claves; resultados de dev/test reportados |
| 7 | **Capa de modelo**: un proveedor alojado gratuito + Ollama, elegidos por configuración | El mismo eval corre en ambos |
| 8 | **Trazas con Langfuse**: prendidas si hay claves, no-op silencioso (un aviso) si no; corridas de eval etiquetadas con versión, modelo y split | Una captura real de una traza en docs/ |
| 9 | **Demo mínima** (Gradio) en un Space de Hugging Face con eventos precalculados y límite de uso | Instrucciones de despliegue escritas; el Space lo crea el dueño del repo |
| 10 | **README + checklist de publicación** | Cada número del README sale de un script del repo |

## Queda afuera, y por qué

| Afuera | Por qué |
|---|---|
| WhatsApp / canal de mensajería | Ya está en `n8n-growth-automation`; suma integración, no señal. |
| Frontend elaborado | Lo que se muestra es el agente y su evaluación. Una página de Gradio alcanza para la demo. |
| Fine-tuning (detector o LLM) | Requiere datos etiquetados que no tenemos; la clase `person` de COCO alcanza para 4 jugadores en una cancha. |
| Base vectorial / RAG | Los datos son una tabla numérica; las preguntas se resuelven con cálculos, no con pasajes. El único texto (un catálogo de ~10 ejercicios) entra en el valor de retorno de una herramienta. Ver D-07. |
| Seguimiento de pelota, detección de golpes, tanteador, quién ganó el punto | Requiere otro modelo y mucho más etiquetado. Esto se convierte en el grupo de preguntas **no contestables** del eval: el agente tiene que decir que no sabe. |
| Identidad de los jugadores (nombres, caras) | Privacidad. Los jugadores son A, B, C y D. Las preguntas sobre quién *es* alguien son no contestables por diseño. |
| Video en tiempo real / streaming | Procesar cada video una vez alcanza para el análisis post-partido. |
| Varias cámaras, cámara móvil, transmisiones de TV | Una cámara fija mantiene la homografía constante todo el partido. Una transmisión corta a repeticiones y primeros planos, y cada corte rompe la homografía. |
| Publicar el video o cualquier cuadro con personas reconocibles | Solo se publican eventos anonimizados. Un GIF con personas requiere el consentimiento escrito de los cuatro jugadores. |
| Reutilizar código de `PeopleFlow-Analytics` | Trabajo grupal con licencia "all rights reserved". El tracking se escribe de nuevo a partir de la documentación de Ultralytics. |
| Modelos pagos en el camino por defecto | El proyecto tiene que correr completo con un proveedor gratuito o en local. Un modelo pago puede aparecer en RESULTS.md como fila extra, nunca como requisito. |

## Lista de recortes: si una fase se pasa del doble de lo estimado

Se recorta en este orden, empezando por arriba. Cada recorte se registra en
DECISIONS.md cuando se aplica.

1. **Demo de la fase 5**: se entrega una transcripción de la CLI y un GIF grabado en lugar de un Space.
2. **Ingesta sobre video real**: se mantienen el módulo y sus tests con
   detecciones simuladas; se deja de correr sobre un video real y se dice en
   Limitaciones.
3. **Herramientas de velocidad**: quedan solo distancia y ocupación por zona
   (la velocidad es la métrica más ruidosa en video real).
4. **Flujo de recomendaciones**: queda una sola interrupción (aclaración) en
   lugar de dos. Debilita la historia de humano en el loop, por eso se recorta tarde.
5. **Segundo modelo en RESULTS.md**: se reporta un solo proveedor.
6. **Herramientas de separación entre compañeros y ranking**: "¿quién corrió
   más?" se responde llamando cuatro veces a la herramienta por jugador.

Nunca se recorta: el eval set, el generador sintético, el CI, los nodos de
abstención y aclaración, las trazas. Son el objetivo del proyecto.

## Criterios de éxito del proyecto

- CI en verde en cada commit, sin claves, sin GPU y sin video.
- Sobre el split de **test** (corrido una sola vez): exactitud cuantitativa
  dentro de tolerancia, precisión y recall de abstención, exactitud de
  aclaración, para al menos dos modelos, con costo y latencia por pregunta. El
  README reporta lo que salió; no hay un número objetivo, porque ajustar un set
  de 60 preguntas hacia un objetivo es la forma de hacer trampa con un eval.
- El dueño del repo puede explicar cada archivo línea por línea (fase 7 aprobada).

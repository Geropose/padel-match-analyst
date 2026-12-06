# Plan por fases

Estimaciones propias, con confianza media. **Construcción** = tiempo de
escribir el código y los documentos. **Revisión** = tiempo del dueño del repo
leyendo, corriendo y decidiendo. Una fase que pasa el doble de su estimación
de construcción activa la lista de recortes de SCOPE.md.

| fase | entregable | construcción | revisión | condición de frenado |
|---|---|---|---|---|
| 0 · Alcance y diseño | SCOPE, ARCHITECTURE, EVAL-PLAN, DECISIONS, PLAN, CONTRIBUTING.md, LICENSE | 1 h | 2 h | decisiones cerradas, docs commiteados |
| 1 · Núcleo determinístico | esqueleto del paquete, CI, esquema, cancha, generador sintético, métricas, herramientas, ingesta (detecciones simuladas) | 5–7 h | 3 h | CI en verde en local; árbol de archivos, cobertura y 3 métricas de ejemplo |
| 2 · Eval antes que el agente | especificaciones, generador de preguntas, 60 preguntas, harness, métricas, 2 líneas de base | 3–4 h | 3 h | 5 preguntas por grupo + resultados de las líneas de base; el dueño revisa cada pregunta |
| 3 · Agente | estado, nodos, grafo, capa de modelo, humano en el loop, tests del grafo; ≤ 2 iteraciones en dev; 1 corrida de test | 6–8 h | 4 h | tabla de dev/test + fallas agrupadas por causa |
| 4 · Observabilidad y costo | Langfuse, corridas etiquetadas, RESULTS.md, captura de traza, un caso de depuración | 2–3 h | 1,5 h | RESULTS.md |
| 5 · Demo y despliegue | app en Gradio, límite de uso, instrucciones del Space, guion del GIF | 2–3 h | 1,5 h | el dueño graba el GIF (recorte 1, D-31; antes: el dueño crea el Space) |
| 6 · Documentación y publicación | README en inglés, checklist de publicación | 2 h | 2 h | el dueño hace el push y pasa el repo a público |
| 7 · Examen | entrevista simulada de 20 preguntas en una sesión nueva; las notas del examen son internas y quedan fuera del repo | — | 2–3 h (+ estudio) | temas flojos estudiados y sesión repetida |
| **total** | | **21–28 h** | **19–20 h** | calendario: 2 a 4 semanas en segundo plano |

## Secuencia de commits de la fase 1 (planificada)

1. `chore: project skeleton, ruff, pytest, CI`
2. `feat(court): court geometry and zone classification`
3. `feat(schema): event table and match metadata validation`
4. `feat(synthetic): generator with known-by-construction metrics`
5. `feat(metrics): distance and coverage`
6. `feat(metrics): zone occupancy`
7. `feat(metrics): speed, partner spacing, ranking`
8. `feat(tools): typed tool contracts returning evidence`
9. `feat(ingest): numpy homography`
10. `feat(ingest): track-to-player assignment`
11. `feat(ingest): video pipeline and script (ultralytics lazy import)`
12. `chore(data): commit synthetic-01..03`
13. `test: layer import rule`

## Dónde hace falta el conocimiento del dueño del repo

- **`data/drills.yaml`**: ~10 ejercicios; el dueño, como jugador, valida que
  sean reales y estén bien planteados.
- **Las 60 preguntas**: el dueño revisa que suenen a cómo pregunta un
  jugador de verdad.
- **Video real** (D-19) y los 4 puntos de las esquinas de la cancha para su homografía.
- **Cada frenado**: leer el diff y correr los tests hasta poder explicar
  cada archivo.

# Pendientes para el eval v2

El eval v1 se publicó tal como salió (D-32). Esta lista junta lo que va a la
versión 2: sube `eval_set_version`, se itera en dev y test corre una vez
(EVAL-PLAN §1). Nada de esto está aplicado. Las preguntas de v1 no se tocan.

Fuente: la revisión externa del 2026-12-05 (hallazgos 9 y 12) y lo que la
revisión mostró que el eval no cubre.

## 1. Dev y test comparten plantillas (hallazgo 9)

El split estratifica por grupo, subtipo y partido (EVAL-PLAN §4), pero no por
plantilla. Una misma frase puede aparecer en dev como cuantitativa y en test
como ambigua, o al revés:

| dev | test |
|---|---|
| q-quant-002 «¿Cuánto corrió A en el primer set?» | q-ambig-001 «¿Cuánto corrió en el primer set?» |
| q-ambig-019 «¿Qué porcentaje del tercer set estuvo C en la red?» | q-quant-004 «¿Qué porcentaje del segundo set estuvo B en la red?» |
| q-quant-011 «¿A qué velocidad media se movió C en el segundo set?» | q-ambig-014 «¿A qué velocidad anduvo C en el segundo set?» |

Las reglas de la iteración 2 salieron de errores de dev y valen igual para
test. Por eso test sobreestima cómo responde el agente a una forma nueva de
preguntar (README y RESULTS.md, *Limitations*).
`tests/test_prompt_leakage.py` compara los prompts con las preguntas, no dev
con test.

Para v2:

- Cada pregunta lleva una plantilla en `question_specs.yaml`. Todas las
  variantes de una plantilla caen en el mismo split.
- Un test calcula la similitud entre cada pregunta de dev y cada pregunta de
  test, y falla sobre un umbral fijo. El umbral se elige antes de ver los
  resultados del agente. Hoy ningún script del repo mide esa similitud: los
  valores de Jaccard del informe no se reproducen acá.

## 2. Validez de q-quant-018 (hallazgo 12)

q-quant-018 (test): «¿Qué porcentaje del partido estuvo en la red la pareja
de D?». La respuesta esperada es la fracción de C, el compañero de D. Pero en
pádel «la pareja de D» también se lee como el equipo, y el verbo en singular
no lo descarta. Para el equipo, la pregunta no tiene un valor único. Pedir
aclaración es defendible, y en v1 cuenta como error del agente.

Además, q-quant-018 y q-quant-009 esperan `0.0`. En q-quant-018, C juega en
el equipo defensivo de `synthetic-02`, que casi no pisa la red. En q-quant-009,
B no pasa tiempo en la red en `synthetic-01`. Un sistema que responde 0 sin
datos acierta las dos.

Para v2:

- Reescribir la pregunta sin la doble lectura («el compañero de D»), o pasarla
  a ambigua con `slot: player`.
- Evitar valores esperados triviales (0, 1, todo el partido). Si una pregunta
  los necesita, marcarla para que el informe la muestre aparte.

## 3. Faltan rankings por zona

Los dos rankings de v1 son por distancia: q-quant-015 (test) y q-quant-016
(dev). Ninguna pregunta pide «¿quién estuvo más tiempo en la red?». Por eso el
eval no detectó el hallazgo 5: un ranking por segundos en zona ordenaba por
fracción, y con coberturas distintas da otro jugador. Ya está arreglado, con
tests (D-34, hallazgo 5), pero ninguna pregunta del eval lo ejerce.

Para v2:

- Rankings por segundos en zona y por fracción en zona, con más y con menos.
- Al menos uno en un partido donde los jugadores tengan coberturas distintas
  y el orden por segundos no coincida con el orden por fracción. Ningún partido
  sintético actual cumple eso: hace falta un cuarto partido, o ampliar
  `synthetic-03`.

## 4. Otros arreglos de la revisión que dev no ejerce

La corrida de regresión de dev, después de la parte 1 de la revisión, dio
resultados idénticos a la anterior: ninguna pregunta pasa por esos arreglos.
Para v2, una pregunta por cada uno:

- Una ventana con set y minutos juntos («los últimos 5 minutos del primer
  set»): el agente pide la ventana si el rango cae fuera del tramo (D-34).
- Cobertura parcial entre 0,5 y 1: la línea de evidencia avisa que la
  distancia y el tiempo en zona son cotas inferiores. En `synthetic-03`, D se
  ve el 40 % de `set_2` y el agente se abstiene. No hay ninguna pregunta con
  cobertura parcial que sí se responda.
- Una métrica sin muestras medibles: el valor no medible no es evidencia
  (D-34).

## 5. Registrado en otros documentos

- `partner_of` en `ParsedQuestion`, resuelto en código: es la causa de
  q-quant-018 en test y de q-quant-017 en dev (DEBUGGING.md §4).
- Comparación justa con `llm_no_tools`: ahora recibe las mismas reglas y el
  mismo esquema de salida que el agente (D-35).
- Las otras dos causas de fallas en test: un tiempo vago leído como ventana
  concreta, y `other_match` aplicado de más (D-32, RESULTS.md *Findings*).

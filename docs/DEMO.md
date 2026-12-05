# Demo: correrla, publicarla y grabar el GIF

La demo es una página de Gradio sobre el mismo agente que mide el eval
(`src/padel_analyst/demo/`). Decisiones: D-21 (Gradio), D-28 (límites), D-29
(armado del Space), D-30 (estado en memoria) y D-31: la demo se muestra en
local y con un GIF; no hay Space público, porque el tier gratuito de Gemini
da 20 pedidos por día por modelo.

## 1. Correrla en tu máquina

```bash
pip install -e ".[agent,demo]"
python -m padel_analyst.demo          # Ollama con qwen3.5:9b, en http://localhost:7860
```

Con Gemini en lugar de Ollama:

```bash
export PADEL_LLM_PROVIDER=gemini PADEL_LLM_MODEL=<id de un modelo Flash> GOOGLE_API_KEY=<clave>
python -m padel_analyst.demo
```

La cabecera de la página dice qué modelo está corriendo y si es el mismo del
eval (`ollama:qwen3.5:9b`). El aviso de privacidad del tier gratuito solo
aparece con Gemini. En el tier gratuito, cada modelo Flash da 20 pedidos por
día: alcanza para probar unos 7 mensajes.

## 2. Publicar un Space (opcional; no se hizo, D-31)

Todo lo necesario está listo y probado. Hace falta un proveedor con cuota
suficiente: con el tier gratuito de Gemini, el Space se agota en unos 7
mensajes por día.

1. Armar la carpeta: `python scripts/build_space.py`. Queda en `.cache/space/`
   (gitignored) con el paquete, los tres partidos sintéticos, los ejercicios,
   `app.py`, `requirements.txt`, la licencia y el README del Space. No copia
   nada derivado de un video.
2. Crear el Space en <https://huggingface.co/new-space>: SDK **Gradio**,
   hardware **CPU basic** (gratis), licencia **AGPL-3.0**. Público o privado,
   a elección.
3. En **Settings → Variables and secrets** del Space:

   | nombre | tipo | valor |
   |---|---|---|
   | `GOOGLE_API_KEY` | secret | clave de Google AI Studio |
   | `PADEL_LLM_PROVIDER` | variable | `gemini` |
   | `PADEL_LLM_MODEL` | variable | id del modelo Flash (antes de publicar, correr dev con ese modelo y reportarlo como dev) |
   | `PADEL_DEMO_DAILY_LIMIT` | variable, opcional | mensajes por día (por defecto 100) |
   | `PADEL_SOURCE_URL` | variable, opcional | enlace al repo, si cambia de dirección |

   El tope diario tiene que quedar por debajo de lo que permite el tier
   gratuito: cada mensaje hace 2 llamadas al modelo (3 si el primer borrador
   no pasa la verificación). Los límites del proyecto se ven en AI Studio →
   *Rate limits*.
4. Subir la carpeta. Con git (el Space es un repo):

   ```bash
   git clone https://huggingface.co/spaces/<usuario>/<space> hf-space
   cp -r .cache/space/* hf-space/
   cd hf-space && git add . && git commit -m "Deploy demo" && git push
   ```

   O con la CLI: `hf upload <usuario>/<space> .cache/space . --repo-type space`.
5. Esperar el build (unos minutos) y probar las cinco preguntas de ejemplo.
   Si algo falla, la pestaña **Logs** del Space muestra el error.

No hace falta configurar Langfuse en el Space: sin claves, el tracing queda
apagado. Si se activa, las preguntas de usuarios públicos quedan en las
trazas; en ese caso hay que agregarlo al aviso de privacidad.

**Sobre el enlace al código.** La AGPL-3.0 (§13) pide ofrecer el código a
quien usa el programa por red; la página muestra el enlace al repo. Mientras
el repo sea privado (hasta la fase 6) ese enlace da 404: conviene publicar el
Space después de hacer público el repo, o dejarlo privado hasta entonces.

## 3. Guion del GIF (≈ 40 s)

Se graba la demo **local** con `ollama:qwen3.5:9b`, el modelo del eval, para
que lo que se ve coincida con los números de RESULTS.md. Solo hay datos
sintéticos y texto: ninguna persona, nada derivado de un video.

Preparación: ventana del navegador a 1280 × 960 (así entran los botones de
revisión), zoom 100 %, partido `synthetic-01`, conversación vacía.
Herramienta sugerida: ScreenToGif (Windows) o `ffmpeg` sobre una captura de
OBS; menos de 5 MB. Guardar como `docs/img/demo.gif`.

**Cómo se grabó el GIF del repo** (2026-12-05, 42 s, 1,7 MB). Un script de
Playwright con Edge sin ventana siguió los seis pasos contra la demo local,
sacó una captura cada 0,15 s y armó el GIF con Pillow (reducido a 960 px de
ancho). Las esperas del modelo se muestran acortadas a 2 s; todo lo demás va
a velocidad real y las respuestas no se editaron. El script no está en el
repo: es una herramienta de grabación y no una dependencia del proyecto.

![Demo: pregunta cuantitativa, aclaración, abstención y recomendación aprobada](img/demo.gif)

| # | acción | lo que tiene que verse | por qué está |
|---|---|---|---|
| 1 | Pausa en la cabecera (2 s) | modelo, datos sintéticos, límites | contexto |
| 2 | Ejemplo «¿Cuántos metros recorrió C en todo el partido?» | respuesta con `[E1]`; abrir «Evidencia usada» | cada número sale de una herramienta |
| 3 | Ejemplo «¿Cuánto corrió?», responder `B` | la pregunta de aclaración y después la respuesta | aclara en vez de adivinar |
| 4 | Ejemplo «¿Quién ganó el partido?» | la abstención con su motivo | sabe qué no puede responder |
| 5 | Ejemplo «¿Qué tendría que entrenar A?» | recomendación con ejercicios y evidencia, recuadro de revisión | humano en el loop |
| 6 | Clic en **Aprobar** (3 s de pausa al final) | «Recomendación guardada.» | nada se guarda sin aprobación |

Si en el paso 5 el modelo se abstiene (pasa: el código rechaza ejercicios que
no están en el catálogo para ese foco), probar con otro jugador o grabar
también ese caso: muestra la validación funcionando. No se edita el GIF para
esconder una falla del agente.

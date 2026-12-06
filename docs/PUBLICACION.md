# Checklist de publicación (fase 6)

El repo se publica cuando el dueño hace el push y lo pasa a público. Esta
lista tiene dos partes: los chequeos automáticos sobre el historial, que se
corren justo antes del push, y los pasos que hace el dueño, en orden.

## 1. Chequeos sobre todo el historial

Se corren desde la raíz del repo, en Git Bash. Resultado del 2026-12-06, sobre
`main` en el commit de este archivo:

| chequeo | comando | esperado | resultado |
|---|---|---|---|
| Claves en el historial (Langfuse, Google) | `git log --all -p \| grep -E -c "sk-lf-[0-9a-f]\|pk-lf-[0-9a-f]\|AIza[0-9A-Za-z_-]{20}"` | `0` | `0` |
| Archivos de secretos alguna vez agregados | `git log --all --diff-filter=A --name-only --format= \| grep -E "(^\|/)\.env$\|credentials\|\.pem$\|\.key$"` | nada | nada |
| Video o imágenes en el historial | `git log --all --diff-filter=A --name-only --format= \| grep -Ei "\.(mp4\|mov\|avi\|mkv\|jpg\|jpeg\|png\|gif\|webp)$"` | solo `docs/img/` sin personas | `docs/img/demo.gif`, `docs/img/trace-q-quant-017.png` |
| Datos crudos | `git log --all --name-only --format= \| grep -c "^data/raw/"` | `0` | `0` |
| Nombres que no van en el repo | `git log --all -p \| grep -i -c "padel[t]racker"` | `0` | `0` en `main` (reescritura de D-37). Con `--all` da `1` mientras `origin/main` tenga el historial anterior: baja a `0` cuando el remoto se reemplaza (paso 4) |
| Archivos grandes (> 2 MB) | `git rev-list --objects --all \| git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' \| awk '$1=="blob" && $2>2000000'` | solo datos sintéticos | `data/matches/synthetic-02/events.csv` (2,2 MB) |
| Emails de autor y committer | `git log --all --format='%ae%n%ce' \| sort -u` | solo la dirección `noreply` de GitHub | solo `noreply` |
| Enlaces relativos de los `.md` | revisión con un script de Python al cerrar la fase 6 (no está en el repo) | todos existen | todos existen |
| Lint, formato y tests | `ruff check . && ruff format --check . && pytest` | todo en verde | en verde |

Las dos imágenes muestran solo la página de la demo y un span de Langfuse, sin
la barra lateral con el nombre de usuario. Ninguna tiene personas.

## 2. Pasos del dueño, en orden

1. ~~**Validar el catálogo de ejercicios**~~ (`data/drills.yaml`, D-07).
   Hecho el 2026-12-05: el dueño aprobó los 10 ejercicios sin cambios.
2. **Rotar las claves** de Langfuse y de Google AI Studio: las dos pasaron por
   el chat de desarrollo. Las nuevas van solo en `.env`, que está en
   `.gitignore`.
3. **Volver a correr la sección 1** si hubo commits después del 2026-12-06.
4. **Reemplazar el historial del remoto**, con el repo todavía privado. La
   reescritura de D-37 cambió commits que ya estaban en `origin/main`, así que
   un push común se rechaza. Dos caminos:
   - **Recomendado:** borrar el repo en GitHub, crearlo de nuevo con el mismo
     nombre y en privado, y hacer `git push -u origin main`. Es la única
     forma de que el commit viejo deje de ser accesible por su hash. Se pierde
     el historial de *Actions*.
   - `git push --force-with-lease origin main`. Conserva el repo, pero GitHub
     puede seguir mostrando el commit viejo a quien tenga su hash.

   En los dos casos, solo `main`: nunca `--all` ni `--mirror`.
5. **Revisar en GitHub, todavía en privado:**
   - la pestaña *Actions*: el CI tiene que quedar en verde;
   - el README: tienen que verse el GIF, la tabla de resultados y el diagrama
     de Mermaid.
6. **Pasar el repo a público:** *Settings → General → Danger Zone → Change
   visibility*. Desde ese momento, el enlace al código de la demo deja de dar
   404 (AGPL-3.0 §13, D-29).
7. **Opcional:** agregar la descripción y los temas del repo (por ejemplo
   `langgraph`, `llm-evaluation`, `agents`, `padel`).

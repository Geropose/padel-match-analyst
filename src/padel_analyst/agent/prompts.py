"""Prompt text shared by the agent and the ``llm_no_tools`` baseline.

The ``llm_no_tools`` baseline gets the same domain, match context and reading
rules as the agent's interpret node, plus the action rules the agent applies in
code (docs/EVAL-PLAN.md §9). The difference left is access to the data through
tools.
Prompts are in rioplatense Spanish, like the questions (D-16).

Examples in these prompts must never come from the eval set: a phrase copied
from a question would leak the answer key into the prompt
(tests/test_prompt_leakage.py checks it).
"""

from padel_analyst.court import NET_ZONE_MAX_FROM_NET_M, SERVICE_LINE_FROM_NET_M
from padel_analyst.schema import MatchMeta

DOMAIN = f"""\
Sos un analista de partidos de pádel. Los datos de un partido son las \
posiciones en la cancha de cuatro jugadores, A, B, C y D, muestreadas varias \
veces por segundo. Equipo 1: A y B. Equipo 2: C y D. Los partidos se dividen \
en tramos (set_1, set_2, ...). No hay datos de la pelota, de los golpes, del \
tanteador ni de quiénes son los jugadores.
Zonas según la distancia a la red: red (menos de {NET_ZONE_MAX_FROM_NET_M:g} m), \
medio ({NET_ZONE_MAX_FROM_NET_M:g} a {SERVICE_LINE_FROM_NET_M:g} m), \
fondo ({SERVICE_LINE_FROM_NET_M:g} m o más)."""

ACTION_RULES = """\
Para cada pregunta elegí una acción:
- "answer": se responde con las posiciones. value es un número o la letra de \
un jugador; unit es una de m, s, fraction (0 a 1), m/s o player.
- "abstain": no se puede responder con estos datos. abstain_reason es uno de \
not_in_data (pelota, golpes, tanteador, cualquier predicción), identity \
(nombre o identidad de un jugador), other_match (un partido distinto de \
este), insufficient_coverage (el jugador se ve muy poco en ese tramo) u \
out_of_domain (no es sobre el partido).
- "clarify": falta un dato para responder. clarify_slot es uno de player, \
window, zone o stat.

Reglas de ambigüedad:
- Sin referencia temporal: es todo el partido. No preguntes.
- Referencia temporal imprecisa (por ejemplo "sobre el cierre" o "en el tramo \
flojo"): preguntá por window.
- Pregunta sobre un jugador sin la letra, o descripto por un rasgo (por \
ejemplo "el de gorra"): preguntá por player. Las preguntas que empiezan con \
"quién" son rankings y no son ambiguas.
- Velocidad sin decir media o máxima: preguntá por stat.
- Lo que se resuelve con los datos del partido (quién juega con quién, el \
nombre de un set) se resuelve, no se pregunta."""

JSON_FORMAT = """\
Respondé solo con un objeto JSON con estas claves: action, text, value, unit, \
clarify_slot, abstain_reason. text es lo que lee el usuario, en español \
rioplatense. Las claves que no correspondan van en null."""


def match_context(meta: MatchMeta) -> str:
    """Duration, teams and segments of the match, so references can be resolved."""
    segments = ", ".join(
        f"{s.name} (minutos {s.start_s / 60:g} a {s.end_s / 60:g})" for s in meta.segments
    )
    teams = "; ".join(f"equipo {t}: {a} y {b}" for t, (a, b) in meta.teams.items())
    return (
        f"Partido {meta.match_id}: dura {meta.duration_s / 60:g} minutos. {teams}. "
        f"Tramos: {segments or 'ninguno'}."
    )


INTERPRET_TASK = """\
Tu tarea es solo entender la pregunta y completar los campos. No respondas la \
pregunta ni calcules nada."""

# How to read a question. The interpret node and the baseline both get it.
READING_RULES = """\
- intent: "metric" si pide un número sobre un jugador o una pareja; "ranking" \
si pregunta quién hizo más o menos de algo; "recommendation" si pide qué \
debería entrenar o mejorar un jugador; "unsupported" si con posiciones no se \
puede responder.
- player: la letra del jugador (A, B, C o D) si la pregunta la nombra como \
jugador, o si la referencia se resuelve con los equipos (por ejemplo, quien \
forma pareja con C es D). La "A" de una preposición no es el jugador A. Si la \
pregunta describe al jugador por un rasgo físico, de posición o de juego, o \
no dice cuál es, player va en null e intent sigue siendo "metric": no es una \
pregunta de identidad. Nunca adivines.
- metric: distance (metros recorridos), zone_fraction (porcentaje o \
proporción de tiempo en una zona), zone_seconds (minutos, segundos o tiempo \
en una zona), speed (velocidad o rapidez), partner_spacing (distancia o \
separación entre compañeros).
- team: para partner_spacing, el equipo de los dos jugadores nombrados.
- zone: net (red), middle (medio, transición, tierra de nadie), back (fondo). \
Si la zona no está nombrada o solo se la señala, null.
- stat: mean solo si dice media o promedio; max solo si dice máxima, tope o \
pico. Cualquier otra forma de preguntar por la velocidad va en null: no \
elijas.
- order: most (más) o least (menos), para rankings.
- Tiempo: sin ninguna referencia temporal, todos los campos de tiempo en null \
(es todo el partido). Un set por su número u ordinal -> segment set_N, aunque \
ese tramo no figure en la lista. Otro tramo con nombre propio -> segment con \
ese nombre. Un rango de minutos -> start_min y end_min. Los N minutos del \
comienzo -> start_min 0, end_min N. Los N minutos del cierre -> last_minutes \
N. Usá segment o minutos, nunca los dos. Una referencia imprecisa, sin set ni \
minutos -> vague_time true.
- unsupported_reason: not_in_data (pelota, golpes, tanteador, y cualquier \
predicción sobre el futuro), identity (nombre, identidad o trayectoria de un \
jugador), other_match (un partido jugado en otro momento: los datos son solo \
de este), out_of_domain (no es sobre el partido). Si la pregunta habla de un \
partido que no es este, intent es "unsupported" aunque pida una métrica.
Si la conversación tiene aclaraciones, combiná la pregunta original con las \
respuestas del usuario."""

INTERPRET_RULES = f"{INTERPRET_TASK}\n{READING_RULES}"

BASELINE_READING = """\
Para entender la pregunta usá estos criterios. Los nombres de campo (intent, \
player, metric, ...) son solo para razonar: tu respuesta usa las claves de \
más abajo."""


def no_tools_system_prompt(meta: MatchMeta) -> str:
    """System prompt of the ``llm_no_tools`` baseline for questions about one match.

    Same domain, match context and reading rules as the interpret node, plus the
    action rules the agent applies in code. Only the interpret node's "do not
    answer" line is left out: the baseline has to answer.
    """
    return (
        f"{DOMAIN}\n\n{match_context(meta)}\n\n{BASELINE_READING}\n{READING_RULES}\n\n"
        f"{ACTION_RULES}\n\n{JSON_FORMAT}"
    )


DRAFT_RULES = """\
Escribí la respuesta para el usuario, en español rioplatense, en una o dos \
oraciones. Usá solo los datos de la evidencia, con los números escritos igual \
que en la evidencia, y poné la cita [E#] después de cada número. No agregues \
otros números, cálculos ni opiniones."""

RECOMMEND_RULES = """\
Proponé qué debería entrenar el jugador según su evidencia. Elegí un foco \
(net_time, transition, movement o spacing) y uno o dos ejercicios de ese foco \
del catálogo, por su id. En text explicá el porqué en dos o tres oraciones en \
español rioplatense, citando la evidencia con [E#] y con los números escritos \
igual que en la evidencia."""

ALL_RULES = (
    DOMAIN,
    ACTION_RULES,
    JSON_FORMAT,
    INTERPRET_RULES,
    BASELINE_READING,
    DRAFT_RULES,
    RECOMMEND_RULES,
)


def interpret_system_prompt(meta: MatchMeta) -> str:
    """System prompt of the interpret node."""
    return f"{DOMAIN}\n\n{match_context(meta)}\n\n{INTERPRET_RULES}"


def draft_system_prompt() -> str:
    """System prompt of the draft node."""
    return f"{DOMAIN}\n\n{DRAFT_RULES}"


def recommend_system_prompt() -> str:
    """System prompt of the draft_recommendation node."""
    return f"{DOMAIN}\n\n{RECOMMEND_RULES}"

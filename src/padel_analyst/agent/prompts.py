"""Prompt text shared by the agent and the ``llm_no_tools`` baseline.

The baseline gets these same rules (docs/EVAL-PLAN.md §9), so the only
difference between it and the agent is access to the data through tools.
Prompts are in rioplatense Spanish, like the questions (D-16).
"""

from padel_analyst.court import NET_ZONE_MAX_FROM_NET_M, SERVICE_LINE_FROM_NET_M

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
- "answer": se responde con las posiciones. value es un número o la letra de un \
jugador; unit es una de m, s, fraction (0 a 1), m/s o player.
- "abstain": no se puede responder con estos datos. abstain_reason es uno de \
not_in_data (pelota, golpes, tanteador, predicciones), identity (quién es un \
jugador), other_match (otro partido), insufficient_coverage (el jugador se ve \
muy poco en ese tramo) u out_of_domain (no es sobre el partido).
- "clarify": falta un dato para responder. clarify_slot es uno de player, \
window, zone o stat.

Reglas de ambigüedad:
- Sin referencia temporal: es todo el partido. No preguntes.
- Referencia temporal vaga ("al final", "cuando se cansó"): preguntá por window.
- Pregunta sobre un jugador sin decir cuál: preguntá por player. Una pregunta \
"¿quién...?" es un ranking y no es ambigua.
- "Velocidad" sin decir media o máxima: preguntá por stat.
- Lo que se resuelve con los datos del partido ("el compañero de A", "el \
segundo set") se resuelve, no se pregunta."""

JSON_FORMAT = """\
Respondé solo con un objeto JSON con estas claves: action, text, value, unit, \
clarify_slot, abstain_reason. text es lo que lee el usuario, en español \
rioplatense. Las claves que no correspondan van en null."""


def no_tools_system_prompt(match_id: str) -> str:
    """System prompt of the ``llm_no_tools`` baseline for questions about ``match_id``."""
    return f"{DOMAIN}\n\nTe preguntan por el partido {match_id}.\n\n{ACTION_RULES}\n\n{JSON_FORMAT}"

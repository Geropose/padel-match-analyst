"""Fixed user-facing messages, in rioplatense Spanish (D-16).

Abstentions and clarifying questions are code, not prompt instructions: the
text is chosen here by reason or slot, so no model can talk its way past them.
"""

ABSTAIN: dict[str, str] = {
    "not_in_data": (
        "Eso no lo puedo responder: solo tengo las posiciones de los jugadores en la "
        "cancha. No hay datos de la pelota, de los golpes ni del tanteador."
    ),
    "identity": (
        "No sé quiénes son los jugadores: en los datos son solo A, B, C y D, sin nombres."
    ),
    "other_match": (
        "Solo tengo datos de este partido. Para otro partido habría que cargarlo primero."
    ),
    "insufficient_coverage": (
        "No te puedo dar ese número: en ese tramo el jugador se ve demasiado poco en el "
        "video y la cifra no sería confiable."
    ),
    "unresolved_ambiguity": (
        "No terminé de entender la pregunta. Probá reformularla indicando jugador, "
        "tramo del partido y qué querés medir."
    ),
    "out_of_domain": (
        "Eso está fuera de lo que puedo analizar: respondo sobre el movimiento de los "
        "jugadores en este partido."
    ),
}

CLARIFY: dict[str, str] = {
    "player": "¿De qué jugador hablás? Opciones: A, B, C o D.",
    "window": "¿En qué parte del partido? Opciones: {segments}, o un rango de minutos.",
    "zone": "¿Qué zona de la cancha? Opciones: la red, el medio (transición) o el fondo.",
    "stat": "¿Qué velocidad querés: la media o la máxima?",
}

REVIEW_PROMPT = "¿Aprobás esta recomendación? Podés aprobarla, editarla o rechazarla."
REJECTED = "Listo, descarté la recomendación. No se guardó nada."
SAVED = "Recomendación guardada."

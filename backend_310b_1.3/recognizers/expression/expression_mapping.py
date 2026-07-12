EXPRESSION_ACTIONS = {"happy", "surprise", "sad", "angry", "fear", "disgust", "neutral"}

EXPRESSION_ALIASES = {
    "far": "fear",
    "fearful": "fear",
    "scared": "fear",
    "surprised": "surprise",
    "smile": "happy",
}

EXPRESSION_TO_ACTION = {label: label for label in EXPRESSION_ACTIONS}


def normalize_expression_label(label):
    value = str(label or "").strip().lower()
    if not value:
        return "unknown"
    return EXPRESSION_ALIASES.get(value, value)


def map_expression_to_action(label):
    normalized = normalize_expression_label(label)
    return EXPRESSION_TO_ACTION.get(normalized, "idle")

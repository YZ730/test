from recognizers.expression.expression_mapping import EXPRESSION_ACTIONS, map_expression_to_action
from recognizers.fusion.state_manager import InteractionStateManager


ACTION_PRIORITY = ["heart", "thumb", "wave"]


def fuse_interaction(source, people, cfg):
    action, confidence = select_action(source)
    manager = cfg.get("_state_manager")
    if manager is None:
        manager = InteractionStateManager(
            hold_seconds=cfg.get("state_hold_seconds", 1.2),
            debounce_seconds=cfg.get("state_debounce_seconds", 0.25),
        )
        cfg["_state_manager"] = manager
    payload = manager.update(action, confidence, source=source, people=people)
    cfg["latest_action_payload"] = payload
    return payload


def force_interaction(cfg, action, confidence=0.95, source=None):
    manager = cfg.get("_state_manager")
    if manager is None:
        manager = InteractionStateManager(
            hold_seconds=cfg.get("state_hold_seconds", 1.2),
            debounce_seconds=cfg.get("state_debounce_seconds", 0.25),
        )
        cfg["_state_manager"] = manager
    source = source or _source_for_action(action, confidence)
    payload = manager.force(action, confidence, source=source, people=cfg.get("latest_people_count", 0))
    cfg["latest_action_payload"] = payload
    return payload


def select_action(source):
    action_candidates = []
    for order, name in enumerate(ACTION_PRIORITY):
        event = source.get(name, {})
        if event.get("active"):
            action_candidates.append((name, float(event.get("confidence", 0.0)), order))

    if action_candidates:
        name, confidence, _order = max(action_candidates, key=lambda item: (item[1], -item[2]))
        return name, confidence

    event = source.get("expression", {})
    if event and event.get("available", True):
        label = event.get("label", "neutral")
        mapped = map_expression_to_action(label)
        if mapped != "idle":
            return mapped, float(event.get("confidence", 0.0))
    return "idle", 0.0


def _source_for_action(action, confidence):
    mapped = map_expression_to_action(action)
    if mapped in EXPRESSION_ACTIONS:
        return {"expression": {"label": mapped, "confidence": float(confidence), "available": True, "face": None}}
    if action == "idle":
        return {}
    return {action: {"active": True, "confidence": float(confidence)}}

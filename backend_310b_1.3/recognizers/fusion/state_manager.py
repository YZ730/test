import time


class InteractionStateManager:
    def __init__(self, hold_seconds=1.2, debounce_seconds=0.25):
        self.hold_seconds = float(hold_seconds)
        self.debounce_seconds = float(debounce_seconds)
        self.current_action = "idle"
        self.current_confidence = 0.0
        self.current_source = {}
        self.current_people = 0
        self.event_id = 0
        self.updated_at = time.time()

    def update(self, action, confidence, source=None, people=0):
        now = time.time()
        incoming_action = action or "idle"
        incoming_confidence = float(confidence or 0.0)
        action = incoming_action
        confidence = incoming_confidence

        if incoming_action == "idle" and self.current_action != "idle":
            if now - self.updated_at < self.hold_seconds:
                action = self.current_action
                confidence = self.current_confidence

        changed = action != self.current_action
        if changed and now - self.updated_at < self.debounce_seconds:
            action = self.current_action
            confidence = self.current_confidence
            changed = False

        if changed:
            self.event_id += 1
            self.updated_at = now
        elif incoming_action != "idle":
            self.updated_at = now

        self.current_action = action
        self.current_confidence = confidence if action != "idle" else 0.0
        self.current_source = source or {}
        self.current_people = int(people or 0)
        return self.payload()

    def force(self, action, confidence=0.95, source=None, people=0):
        self.event_id += 1
        self.updated_at = time.time()
        self.current_action = action or "idle"
        self.current_confidence = float(confidence if self.current_action != "idle" else 0.0)
        self.current_source = source or {}
        self.current_people = int(people or 0)
        return self.payload()

    def payload(self):
        return {
            "status": "ok",
            "action": self.current_action,
            "confidence": round(float(self.current_confidence), 3),
            "id": int(self.event_id),
            "ts": float(self.updated_at),
            "people": int(self.current_people),
            "source": self.current_source,
        }

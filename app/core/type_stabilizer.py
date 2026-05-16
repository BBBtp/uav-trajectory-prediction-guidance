from __future__ import annotations


class TypeStabilizer:
    """Стабилизирует выбранный тип БПЛА, чтобы он не переключался от единичного выброса."""

    def __init__(
        self,
        initial_type: str,
        confidence_threshold: float = 0.6,
        switch_confirmation_count: int = 3,
    ) -> None:
        self.effective_uav_type = initial_type
        self.confidence_threshold = confidence_threshold
        self.switch_confirmation_count = max(1, switch_confirmation_count)
        self.candidate_uav_type = ""
        self.candidate_count = 0

    def update(self, detected_type: str, confidence: float) -> dict[str, object]:
        if not detected_type or detected_type == "unknown":
            return self._state("uncertain")
        if confidence < self.confidence_threshold:
            self.candidate_uav_type = detected_type
            self.candidate_count = 0
            return self._state("uncertain")
        if detected_type == self.effective_uav_type:
            self.candidate_uav_type = ""
            self.candidate_count = 0
            return self._state("stable")
        if detected_type == self.candidate_uav_type:
            self.candidate_count += 1
        else:
            self.candidate_uav_type = detected_type
            self.candidate_count = 1
        if self.candidate_count >= self.switch_confirmation_count:
            self.effective_uav_type = self.candidate_uav_type
            self.candidate_uav_type = ""
            self.candidate_count = 0
            return self._state("changed")
        return self._state("candidate")

    def _state(self, status: str) -> dict[str, object]:
        return {
            "effective_uav_type": self.effective_uav_type,
            "candidate_uav_type": self.candidate_uav_type,
            "candidate_count": self.candidate_count,
            "type_status": status,
        }


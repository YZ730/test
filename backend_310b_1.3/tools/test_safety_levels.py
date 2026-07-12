import time
import unittest

from core.safety_state import build_safety_levels, safety_1_people_status


def _camera(camera_id, people, violation=False, updated_at=None, **extra):
    value = {
        "id": camera_id,
        "people_count": people,
        "violation": violation,
        "violator_count": 1 if violation else 0,
        "detections": [],
        "fences": [],
        "detection_updated_at": updated_at if updated_at is not None else time.time(),
        "updated_at": updated_at if updated_at is not None else time.time(),
        "error_kind": "",
    }
    value.update(extra)
    return value


def _aggregate(cameras, threshold=6):
    safety_1 = next((camera for camera in cameras if camera["id"] == "safety_1"), None)
    people, valid, status = safety_1_people_status(safety_1, time.time(), 3.0)
    danger = any(camera.get("violation") for camera in cameras)
    warning = valid and people >= threshold
    return {
        "levels": build_safety_levels(danger, warning),
        "people_count": people,
        "people_count_valid": valid,
        "people_count_status": status,
        "all_safety_people": sum(camera.get("people_count", 0) for camera in cameras),
    }


class SafetyLevelsTest(unittest.TestCase):
    def test_normal(self):
        result = _aggregate([_camera("safety_1", 5)])
        self.assertEqual(["normal"], result["levels"])
        self.assertTrue(result["people_count_valid"])

    def test_warning_uses_only_safety_1(self):
        result = _aggregate([_camera("safety_1", 5), _camera("safety_2", 9)])
        self.assertEqual(["normal"], result["levels"])
        self.assertEqual(5, result["people_count"])
        self.assertEqual(14, result["all_safety_people"])

    def test_danger_and_warning_are_parallel(self):
        result = _aggregate([_camera("safety_1", 6), _camera("safety_2", 1, violation=True)])
        self.assertEqual(["danger", "warning"], result["levels"])

    def test_missing_safety_1_is_invalid(self):
        result = _aggregate([_camera("safety_2", 2)])
        self.assertEqual(["normal"], result["levels"])
        self.assertFalse(result["people_count_valid"])
        self.assertEqual("missing", result["people_count_status"])

    def test_configured_but_not_started_safety_1_is_waiting(self):
        camera = _camera("safety_1", 0, detection_updated_at=0, updated_at=time.time())
        result = _aggregate([camera])
        self.assertEqual(["normal"], result["levels"])
        self.assertFalse(result["people_count_valid"])
        self.assertEqual("waiting", result["people_count_status"])

    def test_stale_safety_1_is_invalid(self):
        result = _aggregate([_camera("safety_1", 9, updated_at=time.time() - 10)])
        self.assertEqual(["normal"], result["levels"])
        self.assertFalse(result["people_count_valid"])
        self.assertEqual("stale", result["people_count_status"])


if __name__ == "__main__":
    unittest.main()

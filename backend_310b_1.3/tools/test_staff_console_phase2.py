import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fence_store import get_camera_fences, load_all_fences, save_camera_fences  # noqa: E402
from schemas.ws_message import make_ack  # noqa: E402


class FenceStoreTests(unittest.TestCase):
    def test_round_trip_versioned_store(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fence.json"
            fences = [{"id": "a", "points": [{"x": 0.1, "y": 0.2}]}]
            save_camera_fences("safety_1", fences, path)
            self.assertEqual(get_camera_fences("safety_1", path), fences)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["version"], 1)
            self.assertIn("safety_1", payload["cameras"])

    def test_legacy_camera_map_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fence.json"
            path.write_text(json.dumps({"safety_1": {"camera_id": "safety_1", "fences": [{"id": "old"}]}}), encoding="utf-8")
            save_camera_fences("safety_2", [{"id": "new"}], path)
            state = load_all_fences(path)
            self.assertEqual(state["safety_1"]["fences"][0]["id"], "old")
            self.assertEqual(state["safety_2"]["fences"][0]["id"], "new")

    def test_invalid_json_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fence.json"
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                save_camera_fences("safety_1", [], path)
            self.assertEqual(path.read_text(encoding="utf-8"), "{broken")


class AckTests(unittest.TestCase):
    def test_fence_ack_contract(self):
        ack = make_ack("fence-1", True, "saved", action="set_fence", camera_id="safety_1")
        self.assertEqual((ack["request_id"], ack["action"], ack["camera_id"], ack["status"]), ("fence-1", "set_fence", "safety_1", "ok"))
        self.assertTrue(ack["data"]["ok"])


if __name__ == "__main__":
    unittest.main()

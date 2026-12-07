"""Preserve outcome decisions across projection runs and reject source changes."""

import json
import tempfile
import unittest
from pathlib import Path

from stage2.artifacts import (default_outcomes_path, ensure_outcomes,
                             source_provenance, write_new)


class ArtifactTests(unittest.TestCase):
    def test_unknown_initialization_and_preservation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            handoff = root / "session/stage1_output"
            handoff.mkdir(parents=True)
            manifest = {"shots": [{"shot_id": 1, "candidate_id": 4},
                                  {"shot_id": 2, "ground_contact_point": None}]}
            write_new(handoff / "stage1_manifest.json", manifest)
            run = root / "session/stage2_output/runs/first"
            path = default_outcomes_path(run)
            provenance = source_provenance(handoff, manifest, run)
            ensure_outcomes(path, handoff, manifest, "session", provenance["source_manifest_sha256"])
            data = json.loads(path.read_text())
            self.assertEqual(len(data["shots"]), 2)
            self.assertTrue(all(s["outcome"]["label"] == "unknown" for s in data["shots"]))
            self.assertEqual(data["shots"][0]["candidate_id"], 4)
            self.assertEqual((path.parent / data["source_manifest_path"]).resolve(),
                             (handoff / "stage1_manifest.json").resolve())
            data["shots"][0]["attempt_status"] = "valid"
            data["shots"][0]["outcome"].update(label="make", method="manual_review")
            path.write_text(json.dumps(data, indent=4))
            before = path.read_bytes()
            ensure_outcomes(path, handoff, manifest, "session", provenance["source_manifest_sha256"])
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "different Stage 1"):
                ensure_outcomes(path, handoff, manifest, "session", "different-hash")
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "different Stage 1"):
                ensure_outcomes(path, handoff, {"shots": [{"shot_id": 99}]}, "session",
                                provenance["source_manifest_sha256"])

    def test_manifest_changes_and_output_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = {"shots": []}
            write_new(root / "stage1_manifest.json", manifest)
            p = source_provenance(root, manifest, root / "run")
            self.assertEqual(len(p["source_manifest_sha256"]), 64)
            (root / "stage1_manifest.json").write_text('{"shots": [{"shot_id": 1}]}')
            with self.assertRaisesRegex(ValueError, "changed"):
                source_provenance(root, manifest, root / "run")
            self.assertEqual(default_outcomes_path(root / "stage2_output/runs/first"),
                             root / "stage2_output/shot_outcomes.json")
            self.assertEqual(default_outcomes_path(root / "raw"), root / "shot_outcomes.json")


if __name__ == "__main__":
    unittest.main()

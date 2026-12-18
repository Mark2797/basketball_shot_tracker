"""Independent evaluation tests. No inference, model loading or intermediate files."""
import csv
import json
import shutil
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from openpyxl import Workbook
from PIL import Image

from evaluation.evaluate import evaluate
from evaluation.matching import attempt, labels_from_excel, match_shots, read_predictions
from evaluation.metrics import score

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
LOGS = ROOT / "data/annotations"


class EvaluationTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_inclusive_end_and_one_to_one(self):
        label = attempt(2, 3, "Make")
        hits = [attempt(2, 2.1, "make"), attempt(3.2, 4.2, "miss"), attempt(4, 5, "make")]
        result = match_shots(hits, [label])
        self.assertEqual(result["false_positives"], [hits[0], hits[2]])
        self.assertFalse(result["matches"][0]["correct"])
        self.assertAlmostEqual(result["matches"][0]["overlap_seconds"], 0.8)
        self.assertEqual(match_shots(hits[2:], [label])["matches"], [])
        tie = match_shots(hits[:1], [label, attempt(2, 3, "miss")])
        self.assertEqual(tie["matches"][0]["annotation"]["label"], "miss")

    def test_empty_and_pooled_metrics(self):
        a = attempt(0, 1, "miss")
        empty = score([match_shots([], [])])
        self.assertIsNone(empty["f1"])
        self.assertIsNone(empty["classification_accuracy"])
        missed = match_shots([], [a])
        self.assertEqual(score([missed])["end_to_end_accuracy"], 0)
        pooled = score([missed, match_shots([a], [a])])
        self.assertEqual(pooled["classification_accuracy"], 1)
        self.assertEqual(pooled["end_to_end_accuracy"], 0.5)

    def test_coverage_matches_chart_and_dashboard(self):
        from tracker_pipeline.stage2.outcome_report import extrapolated

        for flags, expected in [
            ({"outside_fit_hull": True}, True),
            ({"outside_fit_hull": True, "outside_validation_hull": False}, False),
            ({"outside_fit_hull": True, "outside_validation_hull": True}, True),
            ({"outside_fit_hull": None, "outside_validation_hull": None}, False),
        ]:
            with self.subTest(flags=flags):
                row = dict(shot_id=1, first_source_timestamp=0, last_source_timestamp=1,
                           outcome={"label": "make"}, **flags)
                data = dict(schema_version="1.0", session="practice", shots=[row],
                            calibration_status="test")
                shots, _ = read_predictions(json.dumps(data), "practice")
                self.assertIs(shots[0]["extrapolated"], expected)
                self.assertIs(extrapolated(row), expected)
                for field in flags:
                    self.assertIs(shots[0][field], flags[field])

    def test_malformed_inputs(self):
        book = Workbook()
        book.active.append(["Start Time", "End Time", "Make/Miss"])
        book.active.append([1, 2, "bad"])
        raw = BytesIO()
        book.save(raw)
        with self.assertRaisesRegex(ValueError, "row 2"):
            labels_from_excel(raw.getvalue())
        data = json.loads((OUTPUTS / "session_01/final/shot_results.json").read_bytes())
        data["shots"].append(data["shots"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_predictions(json.dumps(data), "session_01")

    def test_single_session_without_coordinates_or_log(self):
        path = self.root / "predictions/session_01/final/shot_results.json"
        path.parent.mkdir(parents=True)
        data = json.loads((OUTPUTS / "session_01/final/shot_results.json").read_bytes())
        data["calibration_status"] = "failed"
        for shot in data["shots"]:
            shot.update(court_x_relative=None, court_y_relative=None)
        path.write_text(json.dumps(data))
        out = self.root / "reports"
        with self.assertRaises(FileNotFoundError):
            evaluate(self.root / "predictions", self.root, out, "session_01")
        single = evaluate(self.root / "predictions", LOGS, out, "session_01")
        self.assertEqual(single["overall"]["correct"], 14)
        self.assertEqual(list(single["splits"]), ["development"])

    def test_six_published_sessions(self):
        # Restrict the regression fixture to the six known sessions, even if
        # the user has run the tracker on additional practice videos.
        subset = self.root / "predictions"
        for session in json.loads((ROOT / "evaluation/baseline.json").read_bytes())["sessions"]:
            final = subset / session / "final"
            final.mkdir(parents=True)
            shutil.copyfile(OUTPUTS / session / "final/shot_results.json", final / "shot_results.json")
        result = evaluate(subset, LOGS, self.root)
        overall = result["overall"]
        self.assertEqual([overall[k] for k in ("actual", "detected", "tp", "fp", "fn", "correct")],
                         [88, 88, 87, 1, 1, 78])
        self.assertEqual(overall["confusion_matrix"],
                         {"make": {"make": 40, "miss": 3}, "miss": {"make": 6, "miss": 38}})
        self.assertEqual(result["splits"]["held_out"]["classification_accuracy"], 34/40)
        self.assertEqual(result["splits"]["development"]["classification_accuracy"], 44/47)
        self.assertEqual(result["sessions"]["session_02-2"]["correct"], 10)
        published = json.loads((ROOT / "evaluation/results/summary.json").read_bytes())
        self.assertEqual(result, published)
        for name in result["sessions"]:
            if shutil.which("pdftoppm"):
                with Image.open(self.root / name / "handdrawn_comparison.png") as sketch:
                    sketch.verify()
                report = json.loads((self.root / name / "evaluation.json").read_bytes())
                self.assertEqual(report["sketch"]["file"], f"{name}.mp4.pdf")
            with Image.open(self.root / name / "court_outcomes_comparison.png") as chart:
                chart.verify()
        with (self.root / "summary.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 9)
        extra = json.loads((self.root / "session_03/evaluation.json").read_bytes())["false_positives"]
        missed = json.loads((self.root / "session_03-2/evaluation.json").read_bytes())["false_negatives"]
        self.assertEqual(extra[0]["shot_id"], 23)
        self.assertEqual((missed[0]["start"], missed[0]["end"]), (70, 73))

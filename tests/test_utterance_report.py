"""Exercise score_model's optional diagnostics without generating audio."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from normalizer.eval_utils import score_results


class UtteranceReportTest(unittest.TestCase):
    def score(self, language, pairs):
        with tempfile.TemporaryDirectory() as directory:
            name = f"MODEL_org-model_DATASET_test_{language}.jsonl"
            rows = [dict(text=r, pred_text=h, audio_filepath=f"{i}.wav", time=1, duration=1, asr_model="asr")
                    for i, (r, h) in enumerate(pairs)]
            Path(directory, name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            baseline = score_results(directory, language=language, csv_only=True)
            report = io.StringIO()
            actual = score_results(directory, language=language, csv_only=True, utterance_report=report)
            self.assertEqual(actual, baseline)
            (score,) = actual[1].values()
            records = [json.loads(line) for line in report.getvalue().splitlines()]
            self.assertEqual([r["line"] for r in records], list(range(1, len(rows) + 1)))
            self.assertTrue(all(r["manifest"] == name and r["metric"] == score["metric"] for r in records))
            errors = sum(r["capped_errors"] for r in records)
            weight = sum(r["reference_length"] for r in records)
            self.assertEqual(round(100 * errors / weight, 2), score["wer"])
            return records

    def test_word_weights_and_cap(self):
        version, runaway = self.score("en", [("1.2.3", "one two three"), ("cat", "cat dog bird fish")])
        self.assertEqual(version["metric"], "WER")
        self.assertEqual(version["reference_length"], 5)
        self.assertEqual(version["capped_errors"], 2)
        self.assertEqual(runaway["prediction_tokens"], ["cat", "dog", "bird", "fish"])
        self.assertEqual(runaway["ins"], 3)
        self.assertEqual(runaway["capped_errors"], 1)

    def test_alternative_reading_keeps_the_original_weight(self):
        row, = self.score("en", [("The claim is CLM-04-8812.", "The claim is CLM zero four eight eight one two.")])
        self.assertEqual(len(row["reference_tokens"]), 5)
        self.assertEqual(row["reference_length"], 6)
        self.assertEqual(row["capped_errors"], 0)

    def test_only_headline_cer(self):
        # The CJK scorer also computes an unnormalized CER for each manifest.
        row, = self.score("zh", [("天气", "天气")])
        self.assertEqual(row["metric"], "CER")
        self.assertEqual(row["reference_tokens"], row["prediction_tokens"])
        self.assertEqual(row["reference_length"], 2)

    def test_local_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory, "results")
            results.mkdir()
            row = dict(text="cat", pred_text="dog", audio_filepath="a.wav", duration=1, time=1)
            name = "MODEL_org-model_DATASET_test_en.jsonl"
            (results / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
            cli = Path(__file__).resolve().parents[1] / "scripts" / "score_model.py"
            cmd = [sys.executable, str(cli), "--no_sync", "--model_id", "org/model",
                   "--results_dir", str(results), "--utterance_jsonl"]
            report = Path(directory, "audit.jsonl")
            subprocess.run([*cmd, str(report)], check=True, capture_output=True)
            saved = report.read_bytes()
            self.assertEqual(json.loads(saved)["sub"], 1)
            for invalid in (report, results / "audit.jsonl"):
                self.assertEqual(subprocess.run([*cmd, str(invalid)], capture_output=True).returncode, 2)
            self.assertEqual(saved, report.read_bytes())
            self.assertFalse((results / "audit.jsonl").exists())

    def test_character_language(self):
        row, = self.score("th", [("แมว นอน", "แมวนอน")])
        self.assertEqual(row["metric"], "CER")
        self.assertEqual(row["capped_errors"], 0)
        self.assertNotIn(" ", row["reference_tokens"])

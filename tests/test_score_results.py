"""Model identity in per-dataset and composite scoring results."""

import json
import tempfile
import unittest
from pathlib import Path

from normalizer.eval_utils import score_results


class ScoreResultsTest(unittest.TestCase):
    def write_manifest(self, directory, model, suffix=""):
        path = Path(directory) / f"MODEL_{model}_DATASET_seed_en{suffix}.jsonl"
        row = {"text": "hello", "pred_text": "hello", "duration": 1.0, "time": 0.5}
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def test_preserves_requested_namespace_in_both_result_keys(self):
        for suffix in ("", "_wavlm_seed_tts"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as directory:
                self.write_manifest(directory, "k2-fsa-OmniVoice", suffix)
                self.write_manifest(directory, "other-OmniVoice")
                composite, results = score_results(directory, model_id="k2-fsa/OmniVoice", csv_only=True)
                self.assertEqual(dict(composite), {"k2-fsa/OmniVoice": 0})
                self.assertEqual(list(results), ["k2-fsa/OmniVoice | seed_en"])

    def test_unfiltered_scoring_still_decodes_each_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_manifest(directory, "org-first-model")
            self.write_manifest(directory, "org-second")
            composite, results = score_results(directory, csv_only=True)
            self.assertEqual(set(composite), {"org/first-model", "org/second"})
            self.assertEqual(set(results), {"org/first-model | seed_en", "org/second | seed_en"})

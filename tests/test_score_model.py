"""Local manifest discovery must agree with the files the scorer can read."""

import tempfile
import unittest
from pathlib import Path

from scripts.score_model import has_local_results


class LocalResultsTest(unittest.TestCase):
    def test_variant_with_the_same_prefix_does_not_satisfy_the_requested_split(self):
        with tempfile.TemporaryDirectory() as directory:
            stem = "MODEL_org-demo_DATASET_seed_en"
            Path(directory, f"{stem}_hard.jsonl").touch()
            self.assertFalse(has_local_results(directory, "org/demo", [f"{stem}.jsonl"]))

    def test_a_fork_name_also_matches_the_plain_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            stem = "MODEL_org-demo_DATASET_seed_en"
            Path(directory, f"{stem}.jsonl").touch()
            self.assertTrue(has_local_results(directory, "org/demo", [f"{stem}_wavlm_seed_tts.jsonl"]))

    def test_xvector_needs_the_plain_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            stem = "MODEL_org-demo_DATASET_seed_en"
            Path(directory, f"{stem}_wavlm_seed_tts.jsonl").touch()
            self.assertTrue(has_local_results(directory, "org/demo", [stem]))
            self.assertFalse(has_local_results(directory, "org/demo", [stem], sim_backend="xvector"))
            Path(directory, f"{stem}.jsonl").touch()
            self.assertTrue(has_local_results(directory, "org/demo", [stem], sim_backend="xvector"))

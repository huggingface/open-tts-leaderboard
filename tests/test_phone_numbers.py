"""Phone/account numbers: a multi-group digit run normalizes to one token, regardless of grouping
(normalizer.collapse_phone_digit_runs).

The grouping and spacing of a phone number ("020 7946 0018", "+44 20 7946 0018") is a formatting
choice the TTS does not control, and the ASR regroups it freely. Collapsing a run of >=3 digit
groups totalling >=7 digits on both the reference and the hypothesis removes that spurious WER.
Two-number ranges (two groups) and short arithmetic runs (<7 digits) must be left alone.

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import ml_normalizer, normalizer


def norm(lang, text):
    # As score_results compares them: normalized, with hyphens folded to spaces.
    return (normalizer(text) if lang == "en" else ml_normalizer(text, lang=lang)).replace("-", " ")


class PhoneNumbersTest(unittest.TestCase):
    def assertSame(self, lang, reference, *readings):
        expected = norm(lang, reference)
        for reading in readings:
            with self.subTest(lang=lang, reference=reference, reading=reading):
                self.assertEqual(norm(lang, reading), expected)

    def assertDiffer(self, lang, reference, *readings):
        expected = norm(lang, reference)
        for reading in readings:
            with self.subTest(lang=lang, reference=reference, reading=reading):
                self.assertNotEqual(norm(lang, reading), expected)

    def test_grouping_invariant(self):
        # Same digits in >=3 groups, grouped differently (as the ASR regroups a phone number) and as
        # one unbroken run -> one token either way.
        self.assertSame(
            "en",
            "Call 415 555 1234 today.",
            "Call 4155551234 today.",
            "Call 41 55 55 12 34 today.",
        )
        # International prefix split off then regrouped.
        self.assertSame(
            "en",
            "Dial 44 20 7946 1018 from abroad.",
            "Dial 4420 7946 1018 from abroad.",
            "Dial 442079461018 from abroad.",
        )

    def test_two_group_run_not_collapsed(self):
        # The gate needs >=3 groups: a two-group split is left as written, so it does not match the
        # one-token form (a deliberate guard so ranges and two-number pairs are never merged).
        self.assertDiffer("en", "Call 4155551234 today.", "Call 4155 551234 today.")

    def test_two_group_ranges_not_collapsed(self):
        # A two-number range is only two groups, so it is never merged into one number.
        self.assertDiffer("en", "The 2019 2023 figures are shown.", "The 20192023 figures are shown.")
        self.assertDiffer("en", "It grew 1500 2500 units.", "It grew 15002500 units.")

    def test_short_runs_not_collapsed(self):
        # Fewer than seven digits across the run (e.g. an arithmetic expression) stays separate.
        self.assertDiffer("en", "The code is 12 34 56 here.", "The code is 123456 here.")

    def test_multilingual_grouping_preserved(self):
        # The multilingual path spells digits out (num2words), so a same-grouping phone number
        # matches itself but the collapse does not run there; a single unbroken run reads as one
        # cardinal and so does NOT match the grouped reading (a known limit of the English-only fold).
        self.assertSame("fr", "Appelez le 04 15 55 12 34.", "Appelez le 04 15 55 12 34.")
        self.assertDiffer("fr", "Appelez le 04 15 55 12 34.", "Appelez le 0415551234.")


if __name__ == "__main__":
    unittest.main()

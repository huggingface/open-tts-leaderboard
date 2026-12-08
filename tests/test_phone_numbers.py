"""Phone/account numbers read out digit by digit, leading zeros kept (normalizer.expand_phone_runs).

A phone number's grouping and spacing are a formatting choice the TTS does not control, and it is
spoken digit by digit with its leading zeros ("oh two oh ..."). Reading every digit on its own, in
the raw text before int-parsing, makes the comparison grouping-invariant AND keeps the leading
zeros that int-parsing would drop ("020" -> 20) -- so a model that voices the zeros matches the
reference and one that drops them does not. Two-number ranges (dash, not space), short arithmetic
runs (<7 digits) and two-group runs with no space must be left alone.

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

    def test_grouping_invariant_and_zero_preserving(self):
        # Same digits, grouped differently and spoken digit by digit (leading zeros voiced) -> one form.
        self.assertSame(
            "en",
            "Call us on 020 7946 0018.",
            "Call us on 0207 946 0018.",
            "Call us on oh two oh seven nine four six oh oh one eight.",
            "Call us on zero two zero seven nine four six zero zero one eight.",
        )
        # International prefix split off then regrouped (no leading zero here) -> same digit string.
        self.assertSame(
            "en",
            "Dial +44 20 7946 0018 from abroad.",
            "Dial 44 2079 460018 from abroad.",
            "Dial 442079460018 from abroad.",
        )

    def test_dropped_leading_zero_is_an_error(self):
        # A reading that drops the leading zero is a different number and must not match.
        self.assertDiffer("en", "Call us on 020 7946 0018.", "Call us on 20 7946 18.")
        self.assertDiffer("en", "The hotline is 0800 123 4567.", "The hotline is 800 123 4567.")

    def test_ranges_and_arithmetic_untouched(self):
        # A dash-only range never matches (needs a space); a short run has fewer than seven digits.
        self.assertDiffer("en", "The 2019-2023 figures are shown.", "The 20192023 figures are shown.")
        self.assertDiffer("en", "The code is 12 34 56 here.", "The code is 123456 here.")
        # A short arithmetic run is left as separate numbers, never merged into one digit blob.
        self.assertDiffer("en", "It is 2 plus 2 is 4.", "It is 224 is 4.")

    def test_multilingual_does_not_digit_expand(self):
        # The multilingual path does NOT read phone numbers out digit by digit: num2words would
        # spell each digit ("null zwei null ..."), but the models read grouped cardinals, so a
        # digit-by-digit reference mismatches badly. A phone number is read as written, like any
        # other number -- so the digit-by-digit reading is a *different* form here.
        self.assertDiffer(
            "de",
            "Rufen Sie 0 2 0 7 9 4 6 0 0 1 8 an.",
            "Rufen Sie 020 7946 0018 an.",
        )


if __name__ == "__main__":
    unittest.main()

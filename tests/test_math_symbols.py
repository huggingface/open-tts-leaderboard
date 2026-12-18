"""Math operators read out to their spoken words (normalizer.expand_math_symbols).

A math symbol ("−", "×", "÷", "±", "=", "+", "°", "≥", "≤") is stripped from the reference but voiced
by the TTS ("7 − 3 = 4" is read "seven minus three equals four"), so each is expanded to its spoken
words before symbols are stripped. A model that voices the operator then matches the reference and
one that drops it ("seven three four") does not -- dropping an operator is a defect. "<"/">" are left
alone (references and models both drop them), and "°C"/"°F" stay for the unit expansion.

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import normalizer


def norm(text):
    return normalizer(text).replace("-", " ")


class MathSymbolsTest(unittest.TestCase):
    def assertSame(self, reference, *readings):
        expected = norm(reference)
        for reading in readings:
            with self.subTest(reference=reference, reading=reading):
                self.assertEqual(norm(reading), expected)

    def assertDiffer(self, reference, *readings):
        expected = norm(reference)
        for reading in readings:
            with self.subTest(reference=reference, reading=reading):
                self.assertNotEqual(norm(reading), expected)

    def test_operators_match_their_spoken_form(self):
        self.assertSame("7 − 3 = 4.", "seven minus three equals four.")
        self.assertSame("Divide 48 ÷ 6.", "divide forty-eight divided by six.")
        self.assertSame("The photo is 4 × 6 inches.", "the photo is four times six inches.")
        self.assertSame("Rotate by 90° and 45°.", "rotate by ninety degrees and forty-five degrees.")
        self.assertSame("The limit is 10 ± 1 seconds.", "the limit is ten plus or minus one seconds.")
        self.assertSame("Press Ctrl+C and the + button.", "press ctrl plus c and the plus button.")
        self.assertSame("The sum 12 + 8 = 20.", "the sum twelve plus eight equals twenty.")
        # "≥" matches either reading -- with or without the "than".
        self.assertSame("Enter a value ≥ 18.",
                        "enter a value greater than or equal to eighteen.",
                        "enter a value greater or equal to eighteen.")

    def test_dropping_an_operator_is_an_error(self):
        # A model that leaves the operator out no longer matches.
        self.assertDiffer("7 − 3 = 4.", "seven three four.")
        self.assertDiffer("Rotate by 90°.", "rotate by ninety.")
        self.assertDiffer("The sum 12 + 8 = 20.", "the sum twelve eight twenty.")

    def test_untouched(self):
        # "°C" stays a temperature unit; a "+" sign on a number and a phone "+" are not operators.
        self.assertSame("It is 20°C today.", "it is twenty degrees celsius today.")
        self.assertSame("The high is +30°C.", "the high is thirty degrees celsius.")  # sign dropped both sides
        self.assertSame("Call +44 20 7946 0018.", "call four four two zero seven nine four six zero zero one eight.")
        # "<" / ">" are dropped by both reference and model, so the bare-number reading matches.
        self.assertSame("Values > 50 trigger it.", "values fifty trigger it.")


if __name__ == "__main__":
    unittest.main()

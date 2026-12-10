"""Currency readings the Whisper number normalizer does not already fold (normalizer.py).

The normalizer already folds a spoken "$/£/€ + dollars/cents/euros/pounds" to its symbol form. Two
cases it misses are handled here: a cent amount written "N¢" (so it folds to "¢N" like a spoken "N
cents"), and a British amount "£7.50" that is spoken "seven pounds and fifty pence" (folded back to
the "£7.50" decimal). A model that drops the currency symbol ("2.3b" for "$2.3B") still differs.

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import normalizer


def norm(text):
    return normalizer(text).replace("-", " ")


class CurrencyTest(unittest.TestCase):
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

    def test_cent_sign_matches_spoken_cents(self):
        self.assertSame("It costs 50¢ per item.", "it costs fifty cents per item.")

    def test_pounds_and_pence_matches_decimal(self):
        self.assertSame("Tickets are £7.50 each.", "tickets are seven pounds and fifty pence each.")
        self.assertSame("The fee is £3.05.", "the fee is three pounds and five pence.")

    def test_dropped_currency_symbol_is_an_error(self):
        # A model that omits the currency word/symbol is not credited for it.
        self.assertDiffer("Revenue hit $2.3B.", "revenue hit two point three b.")

    def test_existing_currency_folding_still_holds(self):
        self.assertSame("The fee is $250.", "the fee is two hundred fifty dollars.")
        self.assertSame("The coffee was €3.20.", "the coffee was three euros and twenty cents.")


if __name__ == "__main__":
    unittest.main()

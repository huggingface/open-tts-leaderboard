"""Multilingual units, abbreviations and currency expansion (spoken_forms UNITS / ABBREVIATIONS).

These items are written one way in the references and often voiced another way by the TTS: a unit
("250 ml"), an abbreviation ("Str.") or a currency symbol ("119 €"). expand_written_forms maps the
reference AND the hypothesis to one spoken form, so whether the model voices the word or keeps the
symbol/abbreviation, the two match; only a genuine mis-reading still differs.

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import ml_normalizer


def norm(lang, text):
    return ml_normalizer(text, lang=lang).replace("-", " ")


class UnitsAbbrevCurrencyTest(unittest.TestCase):
    def assertSame(self, lang, reference, *readings):
        expected = norm(lang, reference)
        for reading in readings:
            with self.subTest(lang=lang, reference=reference, reading=reading):
                self.assertEqual(norm(lang, reading), expected)

    def test_units(self):
        self.assertSame("de", "250 ml Milch.", "zweihundertfünfzig milliliter milch.")
        self.assertSame("de", "Der Garten ist 120 m² groß.", "der garten ist einhundertzwanzig quadratmeter groß.")
        self.assertSame("fr", "Le canapé fait 220 cm.", "le canapé fait deux cent vingt centimètres.")
        # singular/plural fold: "kg" -> "kilogramos", model says "kilogramo"
        self.assertSame("es", "El paquete pesa 2,4 kg.", "el paquete pesa dos coma cuatro kilogramos.",
                        "el paquete pesa dos coma cuatro kilogramo.")

    def test_abbreviations(self):
        self.assertSame("de", "Bitte beachten Sie Abb. 3.", "bitte beachten sie abbildung drei.")
        self.assertSame("de", "Die Nr. lautet 4471.", "die nummer lautet viertausendvierhunderteinundsiebzig.")
        self.assertSame("es", "Envíalo al dpto. de ventas.", "envíalo al departamento de ventas.")
        self.assertSame("pt", "O nº de ref.", "o número de ref.")

    def test_currency(self):
        # Symbol stripped from the reference before; now read as the spoken word, matching the model.
        self.assertSame("de", "Das Abo kostet 119 € im Jahr.", "das abo kostet einhundertneunzehn euro im jahr.")
        self.assertSame("de", "Das Mittagessen kostete 28 CHF.", "das mittagessen kostete achtundzwanzig franken.")
        self.assertSame("de", "Das Unternehmen wird mit 12 Mrd. bewertet.",
                        "das unternehmen wird mit zwölf milliarden bewertet.")
        self.assertSame("fr", "Le remboursement de 42 € arrive.", "le remboursement de quarante-deux euros arrive.")
        # singular/plural fold: "€" -> "euros", model says "euro"
        self.assertSame("es", "La tarifa es de 250 €.", "la tarifa es de doscientos cincuenta euros.",
                        "la tarifa es de doscientos cincuenta euro.")


if __name__ == "__main__":
    unittest.main()

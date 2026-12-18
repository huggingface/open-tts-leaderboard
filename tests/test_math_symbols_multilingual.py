"""Math operators read out to their spoken words per language (spoken_forms.expand_math_operators).

Like the English expand_math_symbols, each operator ("−", "×", "÷", "±", "=", "+", "°", "≥", "≤", and
"<"/">" in German) is expanded to the words the language's TTS voices, before symbols are stripped --
so a model that voices the operator matches and one that drops or mis-reads it does not. "°C"/"°F"
stay a temperature unit.

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import ml_normalizer


def norm(lang, text):
    return ml_normalizer(text, lang=lang).replace("-", " ")


class MathSymbolsMultilingualTest(unittest.TestCase):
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

    def test_de_operators(self):
        self.assertSame("de", "7 − 3 = 4.", "sieben minus drei gleich vier.")
        self.assertSame("de", "Der Raum misst 3 × 4 Meter.", "der raum misst drei mal vier meter.")
        self.assertSame("de", "Rechne 48 ÷ 6.", "rechne achtundvierzig geteilt durch sechs.")
        self.assertSame("de", "Stellen Sie 90° ein.", "stellen sie neunzig grad ein.")
        self.assertSame("de", "Wert ≥ 18.", "wert größer oder gleich achtzehn.",
                        "wert größer gleich achtzehn.")  # "oder" variant folded
        self.assertSame("de", "Ergebnis < 100.", "ergebnis kleiner als einhundert.")  # German voices "<"

    def test_fr_operators_and_variant(self):
        self.assertSame("fr", "La pièce fait 3 × 4 mètres.",
                        "la pièce fait trois fois quatre mètres.",
                        "la pièce fait trois multipliés par quatre mètres.")  # "multiplié par" -> "fois"
        self.assertSame("fr", "Divisez 48 ÷ 6.", "divisez quarante-huit divisé par six.")

    def test_es_operators(self):
        self.assertSame("es", "La suma 12 + 8 = 20.", "la suma doce más ocho igual veinte.")
        self.assertSame("es", "Gira 45°.", "gira cuarenta y cinco grados.")

    def test_pt_operators_and_degree_variant(self):
        self.assertSame("pt", "A foto tem 4 × 6 polegadas.", "a foto tem quatro vezes seis polegadas.")
        self.assertSame("pt", "Gire 45°.", "gire quarenta e cinco graus.", "gire quarenta e cinco grau.")

    def test_dropping_operator_is_an_error(self):
        self.assertDiffer("de", "7 − 3 = 4.", "sieben drei vier.")
        self.assertDiffer("pt", "A soma 12 + 8 = 20.", "a soma doze oito vinte.")

    def test_temperature_unit_not_broken(self):
        # "°C" / "° C" must still read as the temperature unit, not a bare "degrees".
        self.assertSame("es", "Superiores a +30° C.", "superiores a más treinta grados celsius.")
        self.assertSame("de", "Es sind 20°C.", "es sind zwanzig grad celsius.")


if __name__ == "__main__":
    unittest.main()

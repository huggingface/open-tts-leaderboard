"""The minus sign of a number is read out, so a reading without it is an error ("-18 °C" is not eighteen degrees).

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer import data_utils
from normalizer.eval_utils import capped_error_rate, closest_references, default_multilingual
from normalizer.readings import prepare_components, reading_normalizer


def errors(reference, transcript, lang):
    normalize = data_utils.normalizer if lang == "en" else lambda t: data_utils.ml_normalizer(t, lang=lang)
    reference, transcript = prepare_components(reference, transcript, lang)
    normalize = reading_normalizer(reference, transcript, lang, normalize)
    closest, = closest_references([reference], [transcript], lang, normalize, default_multilingual(lang))
    ref, hyp = (normalize(t).replace("-", " ").split() for t in (closest, transcript))
    result = capped_error_rate([tuple(ref)], [tuple(hyp)], merge_compounds=True)
    return result["ins"] + result["del"] + result["sub"]


# (reference, readings with the sign, readings without it)
NEGATIVE = {
    "en": [
        ("Your freezer should stay at -18°C.",
         ["Your freezer should stay at minus eighteen degrees Celsius.", "Your freezer should stay at -18°C.",
          "Your freezer should stay at negative 18 degrees Celsius."],
         ["Your freezer should stay at 18°C.", "Your freezer should stay at eighteen degrees Celsius."]),
        ("Balance: -€12.50.",
         ["Balance: minus twelve euros and fifty cents.", "Balance: -€12.50.", "Balance: €-12.50."],
         ["Balance: twelve euros and fifty cents.", "Balance: €12.50."]),
        ("Lows of −2°C.", ["Lows of minus two degrees Celsius."], ["Lows of two degrees Celsius."]),
    ],
    "fr": [
        ("Votre congélateur doit rester à -18 °C.",
         ["Votre congélateur doit rester à moins dix-huit degrés Celsius.", "Votre congélateur doit rester à −18 °C."],
         ["Votre congélateur doit rester à 18 °C."]),
        ("Votre solde est de −12,50 €.",
         ["Votre solde est de moins douze virgule cinquante euros.", "Votre solde est de moins douze euros cinquante."],
         ["Votre solde est de douze euros cinquante."]),
    ],
    "es": [
        ("El congelador debe mantenerse a -18 °C.",
         ["El congelador debe mantenerse a menos dieciocho grados centígrados.",
          "El congelador debe mantenerse a -18 grados centígrados."],
         ["El congelador debe mantenerse a dieciocho grados centígrados."]),
        ("Saldo: −12,50 €.",
         ["Saldo menos doce euros con cincuenta.", "Saldo menos doce coma cincuenta euros."],
         ["Saldo doce euros con cincuenta."]),
    ],
    "pt": [
        ("Seu freezer deve ficar a -18 °C.", ["Seu freezer deve ficar a -18°C.", "Seu freezer deve ficar a menos 18°C."],
         ["Seu freezer deve ficar a 18°C."]),
        ("Seu saldo é de -R$ 12,50.", ["Seu saldo é de menos doze reais e cinquenta centavos."],
         ["Seu saldo é de doze reais e cinquenta centavos."]),
    ],
    "de": [
        ("Dein Gefrierschrank sollte bei −18 °C bleiben.",
         ["Dein Gefrierschrank sollte bei minus achtzehn Grad Celsius bleiben."],
         ["Dein Gefrierschrank sollte bei achtzehn Grad Celsius bleiben."]),
        ("Ihr Kontostand beträgt -12,50 €.",
         ["Ihr Kontostand beträgt minus zwölf Euro fünfzig.", "Ihr Kontostand beträgt minus 12,50 Euro."],
         ["Ihr Kontostand beträgt zwölf Euro fünfzig."]),
    ],
}

# A hyphen that is not a sign.
UNSIGNED = {
    "en": [
        ("The battery lasts 8-10 hours.", "The battery lasts eight to ten hours."),
        ("Read pages 10 -12.", "Read pages ten to twelve."),
        ("The variant is COVID-19.", "The variant is covid nineteen."),
        ("The claim is CLM-04-8812.", "The claim is CLM zero four eight eight one two."),
        ("Call 555-0134 now.", "Call five five five zero one three four now."),
        ("Total - 5 items.", "Total five items."),
        ("The error was ±0.5%.", "The error was plus or minus zero point five percent."),
    ],
    "fr": [("Les chambres 201-210 sont là.", "Les chambres 201 à 210 sont là."),
           ("Le total - 5 articles.", "Le total cinq articles.")],
    "es": [("La batería dura 8-10 horas.", "La batería dura ocho a diez horas.")],
    "pt": [("O fax é (11) 3946-0999.", "O fax é um um três nove quatro meia zero nove nove nove.")],
    "de": [("Kinder von 0-2 Jahren.", "Kinder von null bis zwei Jahren.")],
}


class NegativeNumberTest(unittest.TestCase):
    def test_reading_with_the_sign_has_no_error(self):
        for lang, cases in NEGATIVE.items():
            for reference, readings, _ in cases:
                for reading in readings:
                    with self.subTest(lang=lang, reference=reference, reading=reading):
                        self.assertEqual(errors(reference, reading, lang), 0)

    def test_reading_without_the_sign_is_one_error(self):
        for lang, cases in NEGATIVE.items():
            for reference, _, readings in cases:
                for reading in readings:
                    with self.subTest(lang=lang, reference=reference, reading=reading):
                        self.assertEqual(errors(reference, reading, lang), 1)

    def test_added_sign_is_one_error(self):
        for lang, reference, reading in [
            ("en", "Set the oven to 180°C.", "Set the oven to minus 180°C."),
            ("en", "Case #2026-77 is open.", "Case 2026 minus 77 is open."),
            ("es", "Está a 27 °C.", "Está a menos veintisiete grados centígrados."),
            ("de", "Es sind 21 °C.", "Es sind minus einundzwanzig Grad Celsius."),
        ]:
            with self.subTest(lang=lang, reference=reference, reading=reading):
                self.assertEqual(errors(reference, reading, lang), 1)

    def test_other_hyphens_are_not_signs(self):
        for lang, cases in UNSIGNED.items():
            for reference, reading in cases:
                with self.subTest(lang=lang, reference=reference, reading=reading):
                    self.assertEqual(errors(reference, reading, lang), 0)


if __name__ == "__main__":
    unittest.main()

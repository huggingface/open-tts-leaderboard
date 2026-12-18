"""A written item is scored against the correct reading the transcript has (normalizer/readings.py).

Each language lists pairs that must score no error and pairs of a wrong reading that must keep its errors.

Run from the repository root: python -m unittest discover tests
"""

import json
import os
import tempfile
import unittest

from normalizer import data_utils
from normalizer.eval_utils import capped_error_rate, closest_references, default_multilingual, score_results


def errors(reference, transcript, lang):
    normalize = data_utils.normalizer if lang == "en" else lambda t: data_utils.ml_normalizer(t, lang=lang)
    closest, = closest_references([reference], [transcript], lang, normalize, default_multilingual(lang))
    ref, hyp = (normalize(t).replace("-", " ").split() for t in (closest, transcript))
    result = capped_error_rate([tuple(ref)], [tuple(hyp)], merge_compounds=True)
    return result["ins"] + result["del"] + result["sub"]


CORRECT = {
    "en": [
        ("Shipped: 09/10.", "Shipped September tenth."),
        ("Shipped: 09/10.", "Shipped: the ninth of October."),
        ("You were born on 07/04/1990.", "You were born on July fourth, nineteen ninety."),
        ("The policy renews on 2026-12-01.", "The policy renews on December 1st, 2026."),
        ("The claim is CLM-04-8812.", "The claim is CLM zero four eight eight one two."),
        ("Ring 0345 600 0789 now.", "Ring zero three four five six hundred zero seven eight nine now."),
    ],
    "fr": [
        ("Déposé le 12/09/2026.", "Déposé le 12 septembre 2026."),
        ("Déposé le 12/09/2026.", "Déposé le douze neuf deux mille vingt-six."),
        ("L'examen a lieu le 2026-05-22.", "L'examen a lieu le vingt-deux mai deux mille vingt-six."),
        ("Il arrive le 01/10/2026.", "Il arrive le premier octobre 2026."),
        ("Les billets sont à 7,50 €.", "Les billets sont à sept euros cinquante."),
        ("Le contrat vaut 1,5 M€.", "Le contrat vaut 1,5 millions d'euros."),
        ("Le ressenti est de -20 °C.", "Le ressenti est de moins vingt degrés Celsius."),
        ("Les chambres 201-210 sont là.", "Les chambres 201 à 210 sont là."),
        ("Le bus passe à 23:50.", "Le bus passe à 23h50."),
        ("La question n° 6 est facultative.", "La question numéro six est facultative."),
        ("Appelez le 01 46 94 00 18.", "Appelez le zéro un quarante-six quatre-vingt-quatorze zéro zéro dix-huit."),
        ("Le chapitre IV est long.", "Le chapitre quatre est long."),
        ("Ouvrez nginx.conf ici.", "Ouvrez nginx point conf ici."),
        ("Passez de la 1.18 à la 1.21.", "Passez de la un point dix-huit à la un point vingt et un."),
    ],
    "es": [
        ("Nació el 07/04/1990.", "Nació el siete de abril de mil novecientos noventa."),
        ("El plan cuesta 9,99 € al mes.", "El plan cuesta nueve euros con noventa y nueve céntimos al mes."),
        ("Saldo: −12,50 €.", "Saldo menos doce euros con cincuenta."),
        ("Es la 4.ª vez.", "Es la cuarta vez."),
        ("Vive en el 3.er piso.", "Vive en el tercer piso."),
        ("Está a 27 °C.", "Está a veintisiete grados centígrados."),
        ("Se sirve hasta las 10:30.", "Se sirve hasta las diez y media."),
        ("La batería dura 8-10 horas.", "La batería dura ocho a diez horas."),
        ("Mi número es el 611 123 456.", "Mi número es el seis uno uno uno dos tres cuatro cinco seis."),
    ],
    "pt": [
        ("O pedido foi feito em 27/08/2026.", "O pedido foi feito em vinte e sete de agosto de dois mil e vinte e seis."),
        ("O combustível está R$ 5,89 por litro.", "O combustível está cinco reais e oitenta e nove centavos por litro."),
        ("A receita foi de R$ 2,3 bi.", "A receita foi de 2,3 bilhões de reais."),
        ("Vá para a 23ª página.", "Vá para a vigésima terceira página."),
        ("O trem sai às 07:05.", "O trem sai às sete horas e cinco minutos."),
        ("O fax é (11) 3946-0999.", "O fax é um um três nove quatro meia zero nove nove nove."),
    ],
    "de": [
        ("Es beginnt am 01.02.2027.", "Es beginnt am ersten Februar 2027."),
        ("Die Prüfung ist am 2026-05-22.", "Die Prüfung ist am 22. Mai 2026."),
        ("Die Tickets kosten 7,50 €.", "Die Tickets kosten sieben Euro fünfzig."),
        ("Das Budget beträgt 4,2 Mio. US$.", "Das Budget beträgt 4,2 Millionen US-Dollar."),
        ("Es ist im 21. Stock.", "Es ist im einundzwanzigsten Stock."),
        ("Einlass ist um 19.30 Uhr.", "Einlass ist um neunzehn Uhr dreißig."),
        ("Kinder von 0-2 Jahren.", "Kinder von null bis zwei Jahren."),
        ("Am Flughafen waren es −7 °C.", "Am Flughafen waren es minus sieben Grad Celsius."),
        ("Heinrich VIII. hatte sechs Frauen.", "Heinrich der Achte hatte sechs Frauen."),
        ("Die Nummer lautet 71 002 4489.", "Die Nummer lautet 710024489."),
    ],
}

WRONG = {
    "en": [
        ("The claim is CLM-04-8812.", "The claim is CLM zero four eight eight one three."),
        ("It opens on 23/09/2026.", "It opens on October ninth, 2026."),
        ("Shipped: 09/10.", "Shipped October tenth."),
        ("Install build 10.0.19045 today.", "Install build 10,019.045 today."),
    ],
    "fr": [
        ("Les billets sont à 7,50 €.", "Les billets sont à sept euros."),
        ("Le ressenti est de -20 °C.", "Le ressenti est de moins trente degrés Celsius."),
        ("La facture 2026-0417 est due.", "La facture 2026 à 0417 est due."),
        ("Déposé le 12/09/2026.", "Déposé le 12 octobre 2026."),
    ],
    "es": [
        ("Es la 4.ª vez.", "Es la quinta vez."),
        ("El monte mide 8.849 metros.", "El monte mide ocho punto ochocientos cuarenta y nueve metros."),
        ("Mi número es el 611 123 456.", "Mi número es el seis uno uno uno dos tres cuatro cinco."),
    ],
    "pt": [
        ("O pedido é de 250 crachás.", "O pedido é de dois cinco zero crachás."),
        ("O trem sai às 07:05.", "O trem sai às sete horas."),
        ("O total é R$ 500.", "O total é quinhentos."),
    ],
    "de": [
        ("Es ist im 21. Stock.", "Es ist im zwanzigsten Stock."),
        ("Es beginnt am 01.02.2027.", "Es beginnt am ersten März 2027."),
    ],
}


class ReadingsTest(unittest.TestCase):
    def test_correct_readings_have_no_error(self):
        for lang, pairs in CORRECT.items():
            for reference, transcript in pairs:
                with self.subTest(lang=lang, reference=reference, transcript=transcript):
                    self.assertEqual(errors(reference, transcript, lang), 0)

    def test_wrong_readings_keep_their_errors(self):
        for lang, pairs in WRONG.items():
            for reference, transcript in pairs:
                with self.subTest(lang=lang, reference=reference, transcript=transcript):
                    self.assertGreater(errors(reference, transcript, lang), 0)

    def test_other_languages_are_left_alone(self):
        text = "L'esame è il 22/05/2026."
        self.assertEqual(closest_references([text], ["L'esame è il 22 maggio 2026."], "it",
                                            lambda t: data_utils.ml_normalizer(t, lang="it"), True), [text])

    def test_a_row_keeps_the_length_of_its_written_reference(self):
        rows = [{"audio_filepath": f"{i}.wav", "text": text, "pred_text": pred, "time": 1.0, "duration": 1.0, "asr_model": "x"}
                for i, (text, pred) in enumerate([("Votre code est 4471.", "Votre code est quatre quatre sept deux."),
                                                  ("Bonjour à tous.", "Bonjour à tous.")])]
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "MODEL_m_DATASET_d_fr.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            _, results = score_results(directory, language="fr")
        written = len(data_utils.ml_normalizer("Votre code est 4471. Bonjour à tous.", lang="fr").replace("-", " ").split())
        (result,) = results.values()
        word_errors = result["wer"] * written / 100
        self.assertAlmostEqual(word_errors, round(word_errors), places=2)


if __name__ == "__main__":
    unittest.main()

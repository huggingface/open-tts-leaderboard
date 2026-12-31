"""Languages scored per character with spaces removed (eval_utils.CHAR_LANGUAGES).

Burmese and Khmer, like Thai, put spaces between phrases rather than words, and the ASR places them
differently from the reference text. Scored per word, a correct transcript with other spacing would
count as errors; scored per character with spaces removed, it counts as none.

Run from the repository root: python -m unittest discover tests
"""

import json
import os
import tempfile
import unittest

from normalizer.eval_utils import score_results


def score(language, reference, prediction):
    """Score one transcribed row as `language`, the way a manifest of that split is scored."""
    with tempfile.TemporaryDirectory() as directory:
        name = f"MODEL_org-model_DATASET_hf-audio-higgs_multilingual_eval_tts_{language}.jsonl"
        row = {"audio_filepath": "a.wav", "duration": 1.0, "time": 1.0, "text": reference, "pred_text": prediction,
               "asr_model": "asr@main"}
        with open(os.path.join(directory, name), "w", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        _, results = score_results(directory, language=language, csv_only=True)
    (result,) = results.values()
    return result


class CharLanguagesTest(unittest.TestCase):
    SENTENCES = {
        "my": ("မြန်မာနိုင်ငံသည် အရှေ့တောင်အာရှတွင် တည်ရှိသည်။", "မြန်မာနိုင်ငံသည်အရှေ့တောင်အာရှတွင်တည်ရှိသည်"),
        "km": ("ខ្ញុំចូលចិត្តភាសាខ្មែរ។ សួស្តី", "ខ្ញុំ ចូលចិត្ត ភាសាខ្មែរ សួស្តី"),
        "th": ("ผมชอบภาษาไทย มากครับ", "ผม ชอบ ภาษาไทยมากครับ"),
        "umb": ("tete alume vosi vakapa ombota", "tetealume vosi vaka pa ombota"),
    }

    def test_spacing_is_not_an_error(self):
        for language, (reference, respaced) in self.SENTENCES.items():
            with self.subTest(language=language):
                result = score(language, reference, respaced)
                self.assertEqual(result["metric"], "CER")
                self.assertEqual(result["wer"], 0.0)

    def test_a_wrong_character_is_one_error(self):
        for language, (reference, respaced) in self.SENTENCES.items():
            with self.subTest(language=language):
                result = score(language, reference, respaced[1:])
                self.assertEqual(result["metric"], "CER")
                self.assertEqual((result["ins"], result["del"], result["sub"]), (0, 1, 0))

    def test_other_languages_stay_per_word(self):
        result = score("ne", "म नेपाली बोल्छु", "म नेपाली बोल्छु")
        self.assertEqual((result["metric"], result["wer"]), ("WER", 0.0))


if __name__ == "__main__":
    unittest.main()

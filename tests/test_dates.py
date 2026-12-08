"""Numeric dates read out digit by digit, leading zeros kept (normalizer.expand_date_runs).

A date's grouping and separators ("14/03/2026", "2026-03-14", "15.11.2026") are a formatting choice
the TTS does not control, and it is spoken digit by digit with its leading zeros voiced ("fourteen
oh three ..."). Reading every digit on its own, in the raw text before int-parsing, makes the
comparison grouping-invariant AND keeps the leading zeros that int-parsing would drop ("03" -> 3) --
so a model that voices the date correctly matches the reference, while one that reads the "/" or "-"
separator out loud ("fourteen slash zero three ...") or drops a leading zero does not. A year group
anchors the match, so a fraction ("1/4"), a ratio ("24/7"), a version ("0.4.388") and a year range
("2019-2023") are left alone. English only: the multilingual path reads dates as grouped cardinals.

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import ml_normalizer, normalizer


def norm(lang, text):
    # As score_results compares them: normalized, with hyphens folded to spaces.
    return (normalizer(text) if lang == "en" else ml_normalizer(text, lang=lang)).replace("-", " ")


class DatesTest(unittest.TestCase):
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

    def test_grouping_and_separators_invariant(self):
        # Same date, different separators and groupings, voiced digit by digit -> one form.
        self.assertSame(
            "en",
            "Your appointment is on 14/03/2026.",
            "Your appointment is on 14-03-2026.",
            "Your appointment is on fourteen oh three twenty twenty six.",
            "Your appointment is on fourteen zero three two thousand twenty six.",
        )
        # ISO order written vs the same digits read out.
        self.assertSame(
            "en",
            "The warranty expires on 2027-06-30.",
            "The warranty expires on twenty twenty seven zero six thirty.",
        )
        # Dotted date.
        self.assertSame(
            "en",
            "The deadline is 15.11.2026.",
            "The deadline is fifteen eleven twenty twenty six.",
        )

    def test_voicing_the_separator_is_an_error(self):
        # Reading the "/" or "-" aloud ("slash", "dash") is a defect and must not match.
        self.assertDiffer(
            "en",
            "Your appointment is on 14/03/2026.",
            "Your appointment is on fourteen slash zero three slash twenty twenty six.",
            "Your appointment is on fourteen dash zero three dash twenty twenty six.",
        )

    def test_dropped_leading_zero_is_an_error(self):
        # Dropping the leading zero of a group is a different reading and must not match.
        self.assertDiffer("en", "The ticket is valid until 30/06/2026.",
                          "The ticket is valid until thirty six twenty twenty six.")

    def test_non_dates_untouched(self):
        # A year group anchors the rule, so these never expand digit by digit.
        self.assertDiffer("en", "Only 1/4 of the seats are left.", "Only one four of the seats are left.")
        self.assertDiffer("en", "We offer 24/7 support.", "We offer two four seven support.")
        self.assertDiffer("en", "The router runs firmware 3.0.0.4.388.",
                          "The router runs firmware three zero zero zero four three eight eight.")
        self.assertDiffer("en", "The 2019-2023 figures are shown.", "The two zero one nine two zero two three figures are shown.")

    def test_multilingual_does_not_digit_expand(self):
        # The multilingual path reads a date as grouped cardinals (num2words), not digit by digit,
        # so the digit-by-digit reading is a *different* form there (same policy as phone numbers).
        self.assertDiffer(
            "de",
            "Der Termin ist am 14/03/2026.",
            "Der Termin ist am eins vier null drei zwei null zwei sechs.",
        )


if __name__ == "__main__":
    unittest.main()

"""Numeric dates read as numbers, leading zeros NOT voiced (normalizer.expand_date_runs, fold_month_dates).

A date's grouping and separators ("14/03/2026", "2026-03-14", "15.11.2026") are a formatting choice
the TTS does not control, and it is spoken as numbers ("fourteen three twenty twenty six"): a voiced
zero ("fourteen oh three ...") is a different, wrong reading. "fourteenth of March" and "March
fourteenth" fold to the same form. A model that reads the "/" or "-" separator out loud
("fourteen slash three ...") or drops a group does not match. A year group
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
            "Your appointment is on fourteen three twenty twenty six.",
            "Your appointment is on fourteen three two thousand twenty six.",
        )
        # ISO order written vs the same digits read out.
        self.assertSame(
            "en",
            "The warranty expires on 2027-06-30.",
            "The warranty expires on twenty twenty seven six thirty.",
        )
        # Dotted date.
        self.assertSame(
            "en",
            "The deadline is 15.11.2026.",
            "The deadline is fifteen eleven twenty twenty six.",
        )

    def test_leading_zero_is_not_voiced(self):
        # "oh three" / "zero three" voice a zero the date does not have: a different reading.
        self.assertDiffer(
            "en",
            "Your appointment is on 14/03/2026.",
            "Your appointment is on fourteen oh three twenty twenty six.",
            "Your appointment is on fourteen zero three two thousand twenty six.",
        )

    def test_day_month_order_and_ordinals(self):
        # "fourteenth of March" and "March fourteenth" are the same date, as is the numeric form.
        self.assertSame(
            "en",
            "Your appointment is on 14/03/2026.",
            "Your appointment is on the fourteenth of March twenty twenty six.",
            "Your appointment is on March fourteenth, twenty twenty six.",
            "Your appointment is on 14 March 2026.",
            "Your appointment is on March 14, 2026.",
        )
        # Dotted date, read with a cardinal day (no "th"): "November fifteen twenty twenty six".
        self.assertSame(
            "en",
            "The deadline is 15.11.2026.",
            "The deadline is November fifteen twenty twenty six.",
            "The deadline is November fifteenth, twenty twenty six.",
            "The deadline is the fifteenth of November twenty twenty six.",
        )
        self.assertSame("en", "It opens on the 14th of March.", "It opens on March fourteenth.", "It opens on 14 March.")
        self.assertDiffer("en", "It opens on March 14th.", "It opens on March fifteenth.")
        self.assertSame("en", "We may 5 later", "we may 5 later")  # the verb "may" is left alone

    def test_ninth_is_an_ordinal(self):
        self.assertSame("en", "09/10/2026", "the ninth of October 2026", "October ninth 2026")

    def test_voicing_the_separator_is_an_error(self):
        # Reading the "/" or "-" aloud ("slash", "dash") is a defect and must not match.
        self.assertDiffer(
            "en",
            "Your appointment is on 14/03/2026.",
            "Your appointment is on fourteen slash three slash twenty twenty six.",
            "Your appointment is on fourteen dash three dash twenty twenty six.",
        )

    def test_dropped_group_is_an_error(self):
        # Dropping a group (the month) is a different reading and must not match.
        self.assertDiffer("en", "The ticket is valid until 30/06/2026.",
                          "The ticket is valid until thirty twenty twenty six.")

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

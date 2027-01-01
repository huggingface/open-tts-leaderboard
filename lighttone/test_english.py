"""Independent input checks. Run with python -m unittest discover -s lighttone."""

import unittest

from english import normalize_english


class EnglishTest(unittest.TestCase):
    def test_dates(self):
        for form in ("2032-02-29", "29/02/2032", "02/29/2032"):
            self.assertEqual(normalize_english(form), "February twenty ninth twenty thirty two")
        self.assertEqual(normalize_english("11/06/1991"), "November sixth nineteen ninety one")

    def test_times(self):
        self.assertEqual(normalize_english("7:04pm."), "seven oh four P M.")
        self.assertEqual(normalize_english("08:00"), "eight o'clock")

    def test_amounts(self):
        self.assertEqual(normalize_english("€7.01"), "seven euros and one cent")
        self.assertEqual(normalize_english("£0.55"), "fifty five pence")
        self.assertEqual(normalize_english("¥1,000"), "one thousand yen")
        self.assertEqual(normalize_english("$4.7bn"), "four point seven billion dollars")
        self.assertEqual(normalize_english("$1.10"), "one dollar and ten cents")

    def test_numbers(self):
        self.assertEqual(
            normalize_english("Call (202) 555-0163."), "Call two zero two five five five zero one six three."
        )
        self.assertEqual(normalize_english("Rows 5–9, #081."), "Rows five to nine, number zero eight one.")

    def test_preserve(self):
        for text in [
            "It's cloudy.",
            "v3.2.17",
            "24:99",
            "2023-02-29",
            "X2-6",
            "192.168.1.1",
            "2024/02/31",
            "10.2%",
            "5/8",
            "example.org/2020/05/06",
        ]:
            self.assertEqual(normalize_english(text), text)

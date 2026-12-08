"""24-hour clock times and durations read as joined digits (normalizer.expand_times_and_ordinals).

A 24-hour time or a duration "HH:MM(:SS)" is spoken as its parts run together ("14:30" is "fourteen
thirty", "2:03:45" is "two oh three forty-five"), so the colon grouping must not split it -- "14:30"
and "fourteen thirty" should match. An aspect ratio ("16:9"), odds ("2:1") and a map scale
("1:25,000") are not times and stay as written; am/pm times keep their existing reading.

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import normalizer


def norm(text):
    return normalizer(text).replace("-", " ")


class TimesTest(unittest.TestCase):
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

    def test_clock_time_matches_spoken(self):
        self.assertSame("Your call is booked for 14:30.", "your call is booked for fourteen thirty.")
        self.assertSame("Kick-off is at 20:45.", "kick-off is at twenty forty-five.")
        self.assertSame("The webinar is at 17:00 CET.", "the webinar is at seventeen zero zero CET.")
        self.assertSame("The meeting ran from 10:15 to 11:50.",
                        "the meeting ran from ten fifteen to eleven fifty.")

    def test_duration_matches_spoken(self):
        self.assertSame("The recording is 48:12 long.", "the recording is forty-eight twelve long.")
        self.assertSame("The race time was 2:03:45.", "the race time was two oh three forty-five.")

    def test_ampm_still_reads_as_before(self):
        self.assertSame("The store opens at 9:00 a.m.", "the store opens at 9 a.m.")
        self.assertSame("Call at 1:15 p.m.", "call at one fifteen p.m.")

    def test_ratios_and_scales_untouched(self):
        # Not times: the digits must stay grouped as written, so a digit-joined reading differs.
        self.assertDiffer("The aspect ratio is 16:9.", "the aspect ratio is one hundred sixty nine.")
        self.assertDiffer("The odds are 2:1.", "the odds are twenty one.")
        self.assertDiffer("The scale is 1:25,000.", "the scale is one hundred twenty five thousand.")


if __name__ == "__main__":
    unittest.main()

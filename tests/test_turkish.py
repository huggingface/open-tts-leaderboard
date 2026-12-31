"""Turkish readings of the benchmark references.

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import ml_normalizer


def norm(text):
    return ml_normalizer(text, lang="tr")


class TurkishTest(unittest.TestCase):
    def assertSame(self, reference, *readings):
        for reading in readings:
            with self.subTest(reference=reference, reading=reading):
                self.assertEqual(norm(reading), norm(reference))

    def assertDiffers(self, reference, *readings):
        for reading in readings:
            with self.subTest(reference=reference, reading=reading):
                self.assertNotEqual(norm(reading), norm(reference))

    def test_units(self):
        self.assertSame("200 pound (90 kg) gelen", "200 pound 90 kilogram gelen", "200 pound 90 kilo gelen")
        self.assertSame("36 pound (16kg) gelir", "36 pound 16 kilogram gelir")
        self.assertSame("yaklaşık 12.8 km olacak", "yaklaşık 12.8 kilometre olacak")
        self.assertSame("360 km'lik", "360 kilometrelik", "360 kmlik")
        self.assertSame("29 TL ve üzerindeki", "29 lira ve üzerindeki")
        self.assertDiffers("200 pound (90 kg) gelen", "200 pound 90 gelen", "200 pound 80 kilogram gelen")

    def test_percent(self):
        self.assertSame("yüzde 32 ile ikinci oldu", "%32 ile ikinci oldu", "% 32 ile ikinci oldu")
        self.assertDiffers("yüzde 32 ile ikinci oldu", "32 ile ikinci oldu", "yüzde 62 ile ikinci oldu")

    def test_ordinals(self):
        self.assertSame("ayın 1. gününde", "ayın birinci gününde")
        self.assertSame("2. Dünya Savaşı'nda", "ikinci Dünya Savaşı'nda", "İkinci Dünya Savaşı'nda")
        self.assertSame("Osmanlı Devleti'nin 34. padişahı", "Osmanlı Devleti'nin 34. Padişahı",
                        "Osmanlı Devleti'nin otuzdördüncü padişahı")
        # The cardinal is the wrong word here.
        self.assertDiffers("ayın 1. gününde", "ayın bir gününde")
        self.assertDiffers("2. Dünya Savaşı'nda", "iki Dünya Savaşı'nda")

    def test_ordinals_leave_other_stops(self):
        self.assertSame("Evet, 14 Haziran 2019. Başladık.", "Evet, 14 Haziran 2019 başladık")
        self.assertSame("yaklaşık 30.000 geyik", "yaklaşık otuzbin geyik")

    def test_times(self):
        self.assertSame("yerel saat (15.00 UTC)", "yerel saat 15 UTC", "yerel saat 15:00 UTC")
        self.assertSame("saat 20:30'da", "saat 20 30'da")

        self.assertSame("saat 15.00. Program başladı", "saat 15 program başladı")

    def test_dotted_capital_i(self):
        self.assertSame("İtfaiye şefi", "itfaiye şefi")
        self.assertEqual(norm("Io'da yaklaşık"), "io da yaklaşık")


if __name__ == "__main__":
    unittest.main()

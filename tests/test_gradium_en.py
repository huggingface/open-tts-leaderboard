"""English readings of the Gradium hard sentences: units, abbreviations, ranges, "#"/"No.", fractions, "o'clock",
comparison signs and addresses (normalizer.spoken_forms, normalizer.normalizer).

Each correct reading of a reference (as Qwen3-ASR writes it) normalizes to the same string as the reference; a
reading that drops or misreads the item (letters spelled out, a range read without "to", a file name read without
"dot") still differs. References are sentences of hf-audio/gradium-hard-sentences-202610 (English split).

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import normalizer


def norm(text):
    # As score_results compares them: normalized, with hyphens folded to spaces.
    return " ".join(normalizer(text).replace("-", " ").split())


class GradiumEnglishTest(unittest.TestCase):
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

    def test_units(self):
        self.assertSame("The room is 3.5 m by 4.2 m.", "The room is 3.5 meters by 4.2 meters.",
                        "The room is three point five metres by four point two metres.")
        self.assertSame("The max. load is 500 kg.", "The max load is 500 kilograms.", "The maximum load is 500 kg.")
        self.assertSame("The laptop weighs 1.3 kg.", "The laptop weighs 1.3 kilograms.")
        self.assertSame("The battery is 5,000 mAh.", "The battery is 5000 milliamp hours.",
                        "The battery is five thousand milliampere hours.")
        self.assertSame("The garden is 120 m².", "The garden is 120 square meters.")
        self.assertSame("The sofa is 220 cm wide.", "The sofa is 220 centimeters wide.")
        self.assertSame("The dose is 500 mg twice a day.", "The dose is 500 milligrams twice a day.")
        self.assertSame("Add 250 ml of milk.", "Add 250 milliliters of milk.")
        self.assertSame("The bottle holds 1.5 L.", "The bottle holds 1.5 liters.", "The bottle holds one point five litres.")
        self.assertSame("It uses 9.5 kWh per day.", "It uses 9.5 kilowatt hours per day.")
        self.assertSame("The download is 1.2 GB.", "The download is 1.2 gigabytes.")
        self.assertSame("Use 2 tsp of salt.", "Use two teaspoons of salt.")
        self.assertSame("It is 30 min. by bus.", "It is thirty minutes by bus.")
        self.assertSame("Add 1 kg of rice.", "Add one kilogram of rice.")  # singular folds to the plural
        # the unit read as letters, or left out, is still an error
        self.assertDiffer("The baby weighed 3.4 kg at birth.", "The baby weighed 3.4 K G at birth.",
                          "The baby weighed 3.4 at birth.")
        self.assertDiffer("He is 1.82 m tall.", "He is 1.82 tall.")
        # "50m" (often minutes) is left alone; only "m" after a space is metres
        self.assertEqual(norm("the job took 50m"), "the job took 50 m")

    def test_abbreviations(self):
        self.assertSame("The office is on Main St.", "The office is on Main Street.")
        self.assertSame("The St. James branch is closed.", "The Saint James branch is closed.")
        self.assertSame("Turn left onto 5th Ave.", "Turn left onto fifth avenue.")
        self.assertSame("The parcel is at 12 Oak Rd.", "The parcel is at twelve Oak Road.")
        self.assertSame("The store is on Park Blvd.", "The store is on Park Boulevard.")
        self.assertSame("Our address is 8 Church Ln.", "Our address is eight Church Lane.")
        self.assertSame("Mt. Everest is 8,849 m high.", "Mount Everest is 8,849 meters high.")
        self.assertSame("Contact Sgt. Harris at the station.", "Contact Sergeant Harris at the station.")
        self.assertSame("Vol. 2 ships next week.", "Volume two ships next week.")
        self.assertSame("Send it to the HR dept.", "Send it to the HR department.")
        self.assertSame("The meeting is on the 3rd fl.", "The meeting is on the third floor.")
        self.assertSame("Est. arrival is 14:30.", "Estimated arrival is fourteen thirty.")
        self.assertSame("Please see fig. 3 on page 12.", "Please see figure 3 on page 12.")
        self.assertSame("Ms. Lopez is on leave until Fri.", "Ms. Lopez is on leave until Friday.")
        self.assertSame("Delivery Mon.-Fri., 8am to 6pm.", "Delivery Monday to Friday, 8 a.m. to 6 p.m.")
        self.assertSame("Bring your ID, passport, etc.", "Bring your ID, passport, et cetera.")
        # said either way
        self.assertSame("It takes approx. 20 minutes.", "It takes approximately 20 minutes.", "It takes approx 20 minutes.")
        self.assertSame("The max. load is 500 kg.", "The max load is 500 kg.")
        self.assertSame("The ref. no. is 4471.", "The reference number is 4471.", "The ref number is 4471.")
        # read as letters or literally
        self.assertDiffer("The meeting is on the 3rd fl.", "The meeting is on the third FL.")
        self.assertDiffer("Delivery Mon.-Fri., 8am to 6pm.", "Delivery Mon, Fri, 8 a.m. to 6 p.m.")
        self.assertDiffer("The ref. no. is 4471.", "The ref no is 4471.")

    def test_number_sign(self):
        # "#" and "No." before a number: read "number" or left silent, both match
        self.assertSame("Ticket #4471 is now closed.", "Ticket number 4471 is now closed.", "Ticket 4471 is now closed.")
        self.assertSame("Dock no. 5 is for pickups.", "Dock number five is for pickups.", "Dock five is for pickups.")
        self.assertSame("We are the #1 choice in town.", "We are the number one choice in town.")
        self.assertSame("Gate #B7 for the flight.", "Gate number B7 for the flight.")
        # "no" said as the word is not "number"
        self.assertDiffer("Room no. 7 is on the left.", "Room no. Seven is on the left.")
        self.assertEqual(norm("the number of guests"), "the number of guests")

    def test_ranges(self):
        self.assertSame("Yes, 3-5 days.", "Yes, 3 to 5 days.", "Yes, three to five days.")
        self.assertSame("The battery lasts 8-10 hours.", "The battery lasts eight to ten hours.")
        self.assertSame("Read chapters 3-7 before the next class.", "Read chapters three through seven before the next class.")
        self.assertSame("The budget is 5-6 million.", "The budget is five to six million.")
        self.assertSame("The speed limit is 80-100 km/h on that road.",
                        "The speed limit is 80 to 100 kilometers per hour on that road.")
        self.assertSame("We are open 9-5, Monday to Friday.", "We are open 9 to 5, Monday to Friday.")
        self.assertSame("Expect a wait of 10-15 minutes.", "Expect a wait of 10-15 minutes.")  # as written, both sides
        # the range read as two numbers, or with "dash"
        self.assertDiffer("Yes, 3-5 days.", "Yes, three five days.", "Yes, three dash five days.")
        # not ranges: a score, a code
        self.assertNotIn(" to ", norm("The team scored 3-2 after extra time."))
        self.assertSame("Case #2026-77 has been escalated.", "Case 2026-77 has been escalated.")

    def test_fractions(self):
        self.assertSame("Only 1/4 of the seats are left.", "Only one quarter of the seats are left.")
        self.assertSame("About 1/3 of the budget is spent.", "About one third of the budget is spent.")
        self.assertSame("Use ¾ of the bottle.", "Use three quarters of the bottle.", "Use three-quarters of the bottle.")
        self.assertSame("Fill the tank 3/4 full.", "Fill the tank three quarters full.", "Fill the tank three-quarter full.")
        self.assertSame("Add 1½ cups of flour.", "Add one and a half cups of flour.", "Add 1.5 cups of flour.")
        self.assertDiffer("Only 1/4 of the seats are left.", "Only one four of the seats are left.",
                          "Only one slash four of the seats are left.")
        # two-digit groups are dates, not fractions
        for date in ("The meeting moved to 23/09.", "Your card expires 08/27.", "Issued on 09/10."):
            self.assertNotRegex(norm(date), r"half|third|quarter")

    def test_oclock(self):
        self.assertSame("The alarm is set for 06:00.", "The alarm is set for six o'clock.")
        self.assertSame("Dr. Patel will see you at 10:00.", "Doctor Patel will see you at ten o'clock.")
        self.assertSame("Your table is reserved for 20:00.", "Your table is reserved for twenty hundred.")
        self.assertDiffer("The alarm is set for 06:00.", "The alarm is set for seven o'clock.")

    def test_comparison_signs(self):
        # dropped by the reference, so voicing it or not both match (as before for the silent reading)
        self.assertSame("Values > 50 trigger an alert.", "Values greater than 50 trigger an alert.",
                        "Values fifty trigger an alert.")
        self.assertSame("The result must be < 100.", "The result must be less than 100.")
        self.assertDiffer("Enter a value ≥ 18.", "Enter a value greater than 18.")

    def test_addresses(self):
        self.assertSame("Send it to support@example.com.", "Send it to support at example dot com.",
                        "Send it to support@example.com.")
        self.assertSame("Write to hello@gradium.sh for access.", "Write to hello at gradium dot sh for access.")
        self.assertSame("The config file is nginx.conf.", "The config file is nginx dot conf.", "The config file is nginx.conf.")
        self.assertSame("Visit www.example.org/help to reset it.", "Visit www dot example dot org help to reset it.")
        self.assertSame("The image is logo_dark@2x.png.", "The image is logo dark at 2x dot png.")
        self.assertDiffer("Send it to support@example.com.", "Send it to support example com.")
        self.assertSame("Open settings.json and change the port.", "Open settings JSON and change the port.")  # known extension: the "dot" is optional
        # not addresses: an abbreviation, a decimal, a sentence end
        self.assertEqual(norm("Pay by card, i.e. no cheques."), "pay by card i e no checks")
        self.assertEqual(norm("It is 3.5 times faster."), "it is 3.5 times faster")


    def test_not_rewritten(self):
        # ordinary text the rules above must leave alone (a time signature, words that look like abbreviations,
        # phone numbers, scores, subtractions, million, laughter)
        self.assertEqual(norm("Play it in 2/4 time."), "play it in 24 time")
        self.assertEqual(norm("Earth orbits the Sun."), "earth orbits the sun")
        self.assertEqual(norm("Call 555-1234 now."), "call 555 1234 now")
        self.assertEqual(norm("The team lost 3-5."), "the team lost 35")
        self.assertEqual(norm("Calculate 2 - 5."), "calculate 25")
        self.assertEqual(norm("Revenue was $3.2 m last year."), "revenue was $3.2 m last year")
        self.assertEqual(norm("I won 5 ha ha."), "i won 5 ha ha")
        self.assertEqual(norm("Add 8 fl. oz."), "add 8 fl oz")
        self.assertEqual(norm("The answer is no. 5 people came."), "the answer is no 5 people came")
        self.assertSame("8 a.m./5 p.m. shifts", "8 am 5 pm shifts")
        self.assertSame("The U.S./Mexico border.", "The US Mexico border.")

    def test_fractions_in_context(self):
        self.assertSame("The ratio was 1/2.", "The ratio was one half.")
        self.assertSame("Fill it 3/4, then stop.", "Fill it three quarters, then stop.")
        self.assertSame("Add 2¾ cups.", "Add two and three quarters cups.")
        self.assertSame("Add 2¼ cups.", "Add two and a quarter cups.")
        self.assertSame("Mix 1 ¾ cups.", "Mix one and three quarters cups.")
        self.assertSame("Wait 1 min.", "Wait one minute.")
        self.assertSame("Open Sat., 9-12.", "Open Saturday, nine to twelve.")
        self.assertSame("Cut 5 1/2 inches.", "Cut five and a half inches.")
        self.assertSame("Add 2 3/4 cups.", "Add two and three quarters cups.")
        self.assertSame("It costs 2¼ million.", "It costs two and a quarter million.")
        self.assertSame("Use 2¼ cups.", "Use two and one quarter cups.")
        self.assertSame("Fill 3/4.", "Fill three fourths.")

    def test_hour_ranges_till_and_account_numbers(self):
        # whole-hour clock ranges: "to", "till", "until" and the digits all match
        self.assertSame("Lunch is served 12:00-14:00.", "Lunch is served twelve to fourteen.",
                        "Lunch is served 12 till 14.", "Lunch is served 12:00 to 14:00.",
                        "Lunch is served twelve until fourteen.")
        self.assertDiffer("Lunch is served 12:00-14:00.", "Lunch is served twelve fourteen.")
        self.assertSame("Delivery takes 3-5 days.", "Delivery takes three until five days.")
        # a payment number is not a range
        self.assertSame("Payment 3391-8820 was declined.", "Payment 3,391-8,820 was declined.")
        self.assertDiffer("Payment 3391-8820 was declined.", "Payment 3391 to 8820 was declined.")

    def test_underscores_in_file_names(self):
        # an underscore is a separator: spoken or skipped, both match; "dot" and "at" must still be said
        self.assertSame("The file is called report_final_v3.pdf.",
                        "The file is called report underscore final underscore v3 dot pdf.",
                        "The file is called report final v3 dot pdf.")
        self.assertSame("The file is called report_final_v3.pdf.", "The file is called report final v3 pdf.")
        self.assertSame("The image is logo_dark@2x.png.", "The image is logo dark at 2x dot png.",
                        "The image is logo underscore dark at 2x dot png.")
        self.assertDiffer("The image is logo_dark@2x.png.", "The image is logo dark 2x dot png.")

    def test_dashes_and_underscores_in_emails(self):
        # in an e-mail address they are part of the name and must be said
        self.assertSame("Reply to no-reply@shop.example.com is not monitored.",
                        "Reply to no dash reply at shop dot example dot com is not monitored.",
                        "Reply to no hyphen reply at shop dot example dot com is not monitored.",
                        "Reply to no-reply@shop.example.com is not monitored.")
        self.assertDiffer("Reply to no-reply@shop.example.com is not monitored.",
                          "Reply to no reply at shop dot example dot com is not monitored.")
        self.assertSame("Write to jo_smith@example.com.", "Write to jo underscore smith at example dot com.")
        self.assertDiffer("Write to jo_smith@example.com.", "Write to jo smith at example dot com.")
        # a file name that has an "@" is not an e-mail address
        self.assertSame("The image is logo_dark@2x.png.", "The image is logo dark at 2x dot png.")

    def test_dot_optional_before_known_file_extensions_only(self):
        self.assertSame("The config file is nginx.conf.", "The config file is nginx conf.", "The config file is nginx dot conf.")
        # a domain, an e-mail address and a script name still need their "dot"
        self.assertDiffer("Go to gradium.sh/docs for the guide.", "Go to gradium sh slash docs for the guide.")
        self.assertDiffer("Send it to support@example.com.", "Send it to support at example com.")
        self.assertDiffer("The script is deploy.sh in the root folder.", "The script is deploy sh in the root folder.")

    def test_underscore_and_dot_kept_as_words_outside_file_names(self):
        # a prompt that says "underscore", or "dot" before a word that is also an extension, keeps the word
        self.assertDiffer("Press the underscore key.", "Press the key.")
        self.assertSame("Press the underscore key.", "Press the underscore key.")
        self.assertDiffer("Connect the dot log file.", "Connect the log file.")
        self.assertDiffer("Type an underscore, then the name.", "Type, then the name.")
        # a spoken "underscore" is a correct reading even when the extension is misheard: no insertion
        self.assertSame("The export is saved as sales_2026-Q3.xlsx.", "The export is saved as sales underscore 2026 Q3 dot xlsx.")
        self.assertEqual(norm("The export is saved as sales underscore 2026 Q3 dot xlxx."), "the export is saved as sales 2026 q3 dot xlxx")
        self.assertDiffer("Use underscore, not dash.", "Use, not dash.")

    def test_ranges_in_context(self):
        self.assertSame("We are open Mon-Fri, 9-5.", "We are open Monday to Friday, nine to five.")
        self.assertSame("Open daily 9-5.", "Open daily nine to five.")
        self.assertSame("Come from 3-5pm.", "Come from three to five pm.")
        self.assertSame("It takes 10-15min.", "It takes ten to fifteen minutes.")
        self.assertEqual(norm("We are open 24-7."), "we are open 24 7")
        self.assertEqual(norm("The match ended 1-3."), "the match ended one 3")

    def test_more_abbreviations(self):
        self.assertSame("No. 10 Downing Street", "Number ten Downing Street")
        self.assertSame("He is a #1 fan.", "He is a number one fan.")
        self.assertSame("Family bakery, Est. 1990.", "Family bakery, Established 1990.")
        self.assertEqual(norm("A 5 min order applies."), "a 5 min order applies")

    def test_left_alone(self):
        # names, scores and records that look like ranges; million and sizes that look like units; fillers
        for text, expected in [("The 9-11 attacks", "the 9 11 attacks"), ("Shop at 7-11", "shop at 7 11"),
                               ("The vote was 4-5", "the vote was 45"), ("They are 10-12 this season", "they are 10 12 this season"),
                               ("The deal is $3-5m", "the deal is $3 5m"), ("Sunny days 8-2", "sunny days 82"),
                               ("Population is 8 m people", "population is 8m people"), ("Size 10 L shirts", "size 10 l shirts"),
                               ("it took two mm three hours", "it took 23 hours"), ("Yes or no. 5 people came.", "yes or no 5 people came"),
                               ("Q1/2 results", "q one 2 results"), ("the 20 clock towers", "the 20 clock towers")]:
            with self.subTest(text=text):
                self.assertEqual(norm(text), expected)
        self.assertSame("Est. in 1990", "Established in 1990")
        self.assertSame("It is 6 o'clock.", "It is six o'clock.", "It is 6:00.")


if __name__ == "__main__":
    unittest.main()

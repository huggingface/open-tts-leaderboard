from normalizer.data_utils import ml_normalizer


def norm(text):
    return ml_normalizer(text, lang="he")


def test_niqqud_is_dropped():
    assert norm("אֵין חֶדֶר פָּנוּי בַּמַּחֲנֶה.") == norm("אין חדר פנוי במחנה.") == "אין חדר פנוי במחנה"


def test_cantillation_is_dropped():
    assert norm("בְּרֵאשִׁ֖ית בָּרָ֣א") == "בראשית ברא"


def test_maqaf_still_separates_words():
    assert norm("ראש־השנה") == norm("ראש השנה") == "ראש השנה"


def test_other_languages_keep_their_marks():
    assert ml_normalizer("אֵין", lang="de") != "אין"
    assert ml_normalizer("café", lang="fr") == "café"

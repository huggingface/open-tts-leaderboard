from normalizer.data_utils import ml_normalizer


def norm(text, lang="kam"):
    return ml_normalizer(text, lang=lang)


def test_tilde_vowels_are_folded():
    assert norm("ũitumia masiwa kũkũa mĩio") == norm("uitumia masiwa kukua miio") == "uitumia masiwa kukua miio"


def test_other_languages_keep_tilde_vowels():
    assert norm("ũ", "lg") != "u"

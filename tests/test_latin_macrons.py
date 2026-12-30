from normalizer.data_utils import ml_normalizer


def norm(text, lang="la"):
    return ml_normalizer(text, lang=lang)


def test_macrons_are_dropped():
    assert norm("Interfectō Indutiomarō, ut docuimus, ā Trēverīs.") == norm("interfecto indutiomaro ut docuimus a treveris") == "interfecto indutiomaro ut docuimus a treveris"


def test_breves_are_dropped():
    assert norm("ĕ ŏ ŭ") == "e o u"


def test_other_accents_are_kept():
    assert norm("é") == "é"


def test_other_languages_keep_macrons():
    assert norm("ā", "lv") != "a"

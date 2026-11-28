"""Portuguese spellings, times, ordinals and amounts normalize to one form on both sides (normalizer/portuguese.py).

Run from the repository root: python -m unittest discover tests
"""

import unittest

from normalizer.data_utils import ml_normalizer


def norm(lang, text):
    # As score_results compares them: normalized, with hyphens folded to spaces.
    return ml_normalizer(text, lang=lang).replace("-", " ")


class PortugueseTest(unittest.TestCase):
    def assertSame(self, reference, *readings, lang="pt"):
        expected = norm(lang, reference)
        for reading in readings:
            with self.subTest(reference=reference, reading=reading):
                self.assertEqual(norm(lang, reading), expected)

    def assertDiffer(self, reference, *readings, lang="pt"):
        expected = norm(lang, reference)
        for reading in readings:
            with self.subTest(reference=reference, reading=reading):
                self.assertNotEqual(norm(lang, reading), expected)

    def test_european_and_brazilian_accents(self):
        # Stressed e/o before m/n: open in Portugal (é, ó), closed in Brazil (ê, ô). Same word, same letters.
        self.assertSame("aproximadamente 86 mil milhões de neurónios", "aproximadamente 86 mil milhões de neurônios")
        self.assertSame("a cerimónia de abertura", "a cerimônia de abertura")
        self.assertSame("o António joga ténis", "o Antônio joga tênis")
        self.assertSame("um fenómeno económico e académico", "um fenômeno econômico e acadêmico")
        self.assertSame("o bebé comeu puré", "o bebê comeu purê")

    def test_silent_consonants(self):
        # Written before 1990 (and in Brazil where Brazil says them), silent in Portugal.
        self.assertSame("uma acção correcta e óptima", "uma ação correta e ótima")
        self.assertSame("o discurso directo", "o discurso direto")
        self.assertSame("o objectivo do projecto", "o objetivo do projeto")
        self.assertSame("em formas mais abstractas", "em formas mais abstratas")
        self.assertSame("a recepção do hotel", "a receção do hotel")
        self.assertSame("na perspectiva do sector eléctrico", "na perspetiva do setor elétrico")
        self.assertSame("viajou para o Egipto", "viajou para o Egito")
        self.assertSame("está inactivo e foi reactivado", "está inativo e foi reativado")
        self.assertSame("não quis decepcionar ninguém", "não quis dececionar ninguém")
        self.assertSame("ficou em estupefacção com a putrefacção", "ficou em estupefação com a putrefação")

    def test_older_brazilian_and_european_accents(self):
        self.assertSame("uma ideia europeia", "uma idéia européia")
        self.assertSame("é frequente", "é freqüente")
        self.assertSame("o comboio para em Coimbra", "o comboio pára em Coimbra")
        self.assertSame("no fim de semana", "no fim-de-semana")
        self.assertSame("queres vir connosco?", "queres vir conosco?")

    def test_pronounced_consonants_stay_apart(self):
        # In Portugal these consonants are said, and "fato" is a suit, "pato" a duck.
        self.assertDiffer("de facto não tardou", "de fato não tardou")
        self.assertDiffer("assinaram um pacto", "assinaram um pato")
        self.assertDiffer("o contacto do médico", "o contato do médico")
        self.assertDiffer("um livro de ficção", "um livro de fição")
        self.assertDiffer("uma facção do partido", "uma fação do partido")
        self.assertDiffer("um homem de carácter", "um homem de caráter")
        # A variant that moves the stress is another pronunciation.
        self.assertDiffer("apanhou o metro", "apanhou o metrô")
        # "factual" keeps its c: only "act-" at the start of a word loses it.
        self.assertDiffer("um erro factual", "um erro fatual")
        # Two words that differ in more than the spelling still differ.
        self.assertDiffer("o meu avô", "a minha avó")

    def test_brazilian_and_feminine_numerals(self):
        self.assertSame("tem 16 anos e 19 primos", "tem dezesseis anos e dezenove primos")
        self.assertSame("a 14 de março", "a quatorze de março")
        self.assertSame("vieram 22 pessoas", "vieram vinte e duas pessoas")
        self.assertSame("são 200 casas e 21 escolas", "são duzentas casas e vinte e uma escolas")

    def test_times(self):
        self.assertSame("Entre 22h e 23h (MDT), os detentos", "Entre 22 horas e 23 horas (MDT), os detentos",
                        "Entre vinte e duas horas e vinte e três horas (MDT), os detentos")
        self.assertSame("o comboio parte às 22h30", "o comboio parte às 22:30", "o comboio parte às 22 horas e 30",
                        "o comboio parte às vinte e duas e trinta",
                        "o comboio parte às vinte e duas horas e trinta minutos")
        self.assertSame("abre às 9h30", "abre às nove e meia", "abre às 9:30")
        self.assertSame("fecha às 13h00", "fecha às 13h", "fecha às treze horas")
        self.assertSame("almoça à 1h", "almoça à uma hora", "almoça à 1 hora")
        self.assertSame("sai à 1h30", "sai à uma e meia", "sai à uma hora e trinta")
        self.assertDiffer("o comboio parte às 22h30", "o comboio parte às 22h", "o comboio parte às 20h30")
        # Two times are not one: "22 horas e 23 horas" keeps its "e".
        self.assertEqual(ml_normalizer("Entre 22h e 23h", lang="pt"), "entre vinte e dois horas e vinte e três horas")
        # A number is not a time: "às vinte e dois" stays twenty-two.
        self.assertEqual(ml_normalizer("às vinte e dois", lang="pt"), "às vinte e dois")

    def test_ordinals(self):
        self.assertSame("mora no 1.º esquerdo", "mora no primeiro esquerdo", "mora no 1º esquerdo")
        self.assertSame("é a 2.ª vez", "é a segunda vez", "é a 2ª vez")
        self.assertSame("ficou em 21.º lugar", "ficou em vigésimo primeiro lugar")
        self.assertDiffer("é a 2.ª vez", "é a dois vez", "é o segundo vez")

    def test_euros(self):
        self.assertSame("um café custa 0,80 €", "um café custa oitenta cêntimos", "um café custa 80 cêntimos",
                        "um café custa zero euros e oitenta cêntimos", "um café custa 0,80 euros", "um café custa €0,80")
        self.assertSame("o bilhete custa 2,50 €", "o bilhete custa dois euros e cinquenta",
                        "o bilhete custa dois euros e cinquenta cêntimos", "o bilhete custa 2 euros e 50 cêntimos")
        self.assertSame("pagou 15 € pela entrada", "pagou quinze euros pela entrada", "pagou €15 pela entrada")
        self.assertSame("custa 1 €", "custa um euro", "custa 1,00 €")
        self.assertDiffer("o bilhete custa 2,50 €", "o bilhete custa dois vírgula cinquenta")

    def test_centuries_and_abbreviations(self):
        self.assertSame("no século XIX", "no século dezanove", "no século 19", "no século dezenove")
        self.assertSame("no século V", "no século quinto", "no século cinco")
        self.assertSame("entre os séculos XV e XVI", "entre os séculos quinze e dezasseis")
        self.assertSame("nos séculos XI, XII e XIII", "nos séculos onze, doze e treze")
        self.assertSame("o Sr. Álvaro e o Dr. Avelino", "o senhor Álvaro e o doutor Avelino")
        self.assertSame("a porta n.º 5", "a porta número cinco", "a porta nº 5")
        self.assertSame("a 120 km/h", "a cento e vinte quilómetros por hora", "a 120 quilômetros por hora")
        self.assertSame("máxima de 38 °C em Beja", "máxima de 38ºC em Beja", "máxima de trinta e oito graus Celsius em Beja")

    def test_other_languages_unchanged(self):
        # The Portuguese rules only run for `pt`: other languages keep their own spelling and time rules.
        self.assertEqual(ml_normalizer("neurônios correcto", lang="es"), "neurônios correcto")
        self.assertDiffer("neurónios", "neurônios", lang="es")
        self.assertSame("à 22h30", "à 22 h 30", "à vingt-deux heures trente", lang="fr")


if __name__ == "__main__":
    unittest.main()

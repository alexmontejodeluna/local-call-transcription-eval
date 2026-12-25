import pytest

from calltext.numbers_es import after_letter, digit_words, fold, numbers, runs, scoring_words


@pytest.mark.parametrize("text,digits", [
    ("seis uno dos, treinta y cuatro, cincuenta y seis, setenta y ocho", "612345678"),
    ("seiscientos doce, trescientos cuarenta y cinco, seiscientos setenta y ocho", "612345678"),
    ("6, 12, 34 56, 78", "612345678"),
    ("612.345.678", "612345678"),
    ("seis doce, 34, eh, cincuenta y seis setenta y ocho", "612345678"),
    ("noventa y un millones doscientos treinta mil cuatrocientos cinco", "91230405"),
    ("doble cero siete", "007"),
    ("mil novecientos ochenta y cuatro", "1984"),
    ("dos mil doscientos", "2200"),
    ("veintiocho cero cero nueve", "28009"),
    ("94 millones 419 mil 920", "94419920"),
])
def test_one_run(text, digits):
    r = runs(text)
    assert [x.digits for x in r] == [digits]
    assert text[r[0].start:r[0].end] == text.strip(",. ")


def test_runs_stop_at_other_words():
    assert [r.digits for r in runs("el pedido 48213 son treinta y dos euros")] == ["48213", "32"]
    assert [r.digits for r in runs("¿el 45? 612")] == ["45", "612"]


def test_ordinary_words_are_not_numbers():
    assert numbers("la verdad es que no funciona") == []


@pytest.mark.parametrize("tail,letter", [(" zeta", "Z"), (", Z.", "Z"), (" zeta de Zaragoza", "Z"), (", letra be", "B"),
                                         (" y el teléfono", None), (" de la calle", None), (". ¿Me dice", None)])
def test_control_letter(tail, letter):
    found = after_letter("91230405" + tail, 8)
    assert (found and found[0]) == letter


def test_fold_keeps_offsets():
    s = "Ángel Peñá İ ß"
    assert len(fold(s)) == len(s)


def test_same_words_for_written_and_spoken_numbers():
    assert scoring_words("Son 1.250 €") == scoring_words("son mil doscientos cincuenta euros")
    assert "2 5" in digit_words("tengo veinticinco años")


def test_misspelled_numbers_are_read_only_when_asked():
    assert [r.digits for r in runs("siete nove nove dos ocho", loose=True)] == ["79928"]
    assert [r.digits for r in runs("siete nove nove dos ocho")] == ["7", "28"]
    assert [r.digits for r in runs("cinco dice siete", loose=True)] == ["5127"]          # between two numbers "dice" is taken for "doce"
    assert runs("me dice que no", loose=True) == []

import pytest

from calltext.redact import CAUTIOUS, LAYERS, Redactor, Span, doubts, mask, merge, written_form, written_rules

SPOKEN = Redactor(("rules", "spoken"))


def hide(text):
    return mask(text, SPOKEN.spans(text))


def test_written_patterns_check_their_checksums():
    assert [s.label for s in written_rules("DNI 12345678Z y 12345678A")] == ["DNI"]
    assert [s.label for s in written_rules("ES91 2100 0418 4502 0005 1332")] == ["IBAN"]
    assert not written_rules("ES92 2100 0418 4502 0005 1332")
    assert not written_rules("seis uno dos treinta y cuatro cincuenta y seis setenta y ocho")


@pytest.mark.parametrize("text,gone", [
    ("Al siete seis uno, veintitrés, cuarenta y cinco, sesenta y siete.", "[PHONE]"),
    ("Es el 91, 23, 04, 05, zeta de Zaragoza.", "[DNI]"),
    ("Es el 91230405B.", "[DNI]"),                                     # wrong letter: still a person's number
    ("Correo: luna punto blanca cuarenta y dos, arroba ejemplo punto com.", "[EMAIL]"),
    ("Nací el doce de marzo de mil novecientos ochenta y cuatro.", "[BIRTH_DATE]"),
    ("Me llamo Marta Robles Pineda.", "[NAME]"),
    ("Vivo en la calle Alfareros, número treinta y dos, tercero B, código postal catorce, cero cero seis, Córdoba.", "[ADDRESS]"),
])
def test_spoken_values_are_masked(text, gone):
    out = hide(text)
    assert gone in out and not any(c.isdigit() for c in out)
    for w in ("veintitrés", "sesenta", "zeta", "blanca", "ochenta", "Robles", "Alfareros", "catorce"):
        assert w not in out


@pytest.mark.parametrize("text", ["El número de pedido es el 48213.", "Son ciento noventa y cuatro euros con cuarenta.",
                                  "Le espero el jueves a las cinco.", "La referencia es cuarenta y ocho, doscientos trece."])
def test_business_numbers_stay(text):
    assert hide(text) == text


def test_a_name_is_masked_every_time_it_is_said():
    assert hide("Me llamo Ana Goikoetxea. Gracias, señora Goicoechea.").count("[NAME]") == 2


def test_order_number_marked_by_the_model_is_given_back_but_a_phone_is_not():
    red = Redactor(LAYERS["rules+model+spoken"], model=False)
    t = "El pedido 48213 y el móvil 761234567."
    spans = red.spans(t, [Span(10, 15, "NUMBER", "model"), Span(27, 36, "PHONE", "model")])
    assert mask(t, spans) == "El pedido 48213 y el móvil [PHONE]."


def test_overlapping_spans_become_one():
    assert merge([Span(0, 5, "NAME", "a"), Span(3, 9, "DNI", "b"), Span(10, 12, "DNI", "b")], "x" * 20) == [
        Span(0, 9, "NAME", "a"), Span(10, 12, "DNI", "b")]


def test_doubt_when_the_answer_has_no_mask():
    t = "¿Me dice su DNI? Sí, es el nov tres."
    assert doubts(t, SPOKEN.spans(t))
    t = "¿Me dice su DNI? Sí, es el 91230405Z."
    assert not doubts(t, SPOKEN.spans(t))


def test_written_form_of_spoken_values():
    assert written_form("Son ciento noventa y cuatro euros con cuarenta.") == "Son 194 euros con 40."
    assert written_form("Es el nueve uno, veintitrés, cero cuatro, cero cinco, zeta.") == "Es el 91230405Z."
    assert "luna.blanca42@ejemplo.com" in written_form("Es luna punto blanca cuarenta y dos, arroba ejemplo punto com.")


CAREFUL = Redactor(tuple(x for x in CAUTIOUS if x != "model"))


@pytest.mark.parametrize("text,gone", [
    ("En el siete nove nove dos ocho tres tres siete uno.", "nove"),
    ("Jueves es milog punto blanco ochenta ejemplo punto es", "milog"),
    ("Le mando el aviso por correo electrónico. ¿Cuál es? Luna punto blanco cuarenta y cuatro. ¿Algo más?", "Luna"),
    ("Y mi DNA cincuenta y dos setenta y cinco ochenta y uno, a.", "ochenta"),
    ("Lo pongo de Manuel Sánchez López.", "Manuel"),
    ("Ahora estamos en Cayamarque, número ciento diez.", "Cayamarque"),
    ("¿Cómo se llama? A no a que si fuentes. ¿Cuándo nació?", "fuentes"),
])
def test_cautious_layer(text, gone):
    first, second = (mask(text, r.spans(text)) for r in (SPOKEN, CAREFUL))
    assert gone in first and gone not in second


@pytest.mark.parametrize("text", ["El número de pedido es el 48213.", "Son ciento noventa y cuatro euros con cuarenta.", "Le espero el jueves a las cinco.",
                                  "El punto es que no funciona.", "Le mando el recibo por correo mañana.", "¿Me avisan cuando esté hecho? Sí, le mandamos un mensaje."])
def test_cautious_layer_leaves_the_rest_alone(text):
    assert mask(text, CAREFUL.spans(text)) == text

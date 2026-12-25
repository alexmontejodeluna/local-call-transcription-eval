import pytest

from calltext.calls import KEEP, KINDS, build, say_cardinal
from calltext.exposure import leaks, readable, sound
from calltext.numbers_es import numbers

CALLS = build("dev", 4, 1) + build("test", 4, 1) + build("fresh", 4, 1)


@pytest.mark.parametrize("n", [1, 16, 21, 100, 101, 1984, 2000, 21000, 31001, 91230405, 90000001, 99999999, 121531700])
def test_cardinals_read_back(n):
    assert [x.digits for x in numbers(say_cardinal(n))] == [str(n)]


def test_every_value_is_readable_in_written_and_spoken_text():
    for call in CALLS:
        for form in ("written", "spoken"):
            text = "\n".join(t[form] for t in call["turns"])
            for v in call["values"]:
                assert readable(v, text) == "whole", (call["id"], form, v["kind"], v[form])


def test_nothing_is_readable_once_the_values_are_masked():
    for call in CALLS:
        for form in ("written", "spoken"):
            text = "\n".join(t[form] for t in call["turns"])
            for v in call["values"]:
                text = text.replace(v[form], "[X]").replace(v[form][0].upper() + v[form][1:], "[X]")
            name = next(v for v in call["values"] if v["kind"] == "name")
            for w in name["written"].split() + name["spoken"].split():
                text = text.replace(w, "[X]")
            for v in call["values"]:
                assert readable(v, text) == "no", (call["id"], form, v["kind"], text)


def test_splits_share_no_people_places_or_sentences():
    def values(split):
        return {x for c in build(split, 20, 1) for v in c["values"] if v["kind"] in ("name", "address", "email")
                for x in v["key"].get("words", [v["key"].get("street")])}
    assert not values("dev") & values("test")
    assert not values("fresh") & (values("dev") | values("test"))
    said = {split: {t["spoken"] for c in build(split, 1, 1) for t in c["turns"] if "{" not in t["spoken"]} for split in ("dev", "test", "fresh")}
    assert not {x for x in said["fresh"] if len(x) > 25} & (said["dev"] | said["test"])
    assert not {t["spoken"] for c in CALLS if c["split"] == "dev" for t in c["turns"]} & {
        t["spoken"] for c in CALLS if c["split"] == "test" for t in c["turns"]} - {"Gracias, adiós."}


def test_invented_numbers_cannot_belong_to_anyone():
    for c in CALLS:
        for v in c["values"]:
            d = v["key"].get("digits", "")
            if v["kind"] == "phone":
                assert d[:2] in {"75", "76", "77", "78", "79"} and len(d) == 9
            if v["kind"] == "dni":
                assert int(d) >= 90_000_000
            if v["kind"] == "iban":
                assert d[2:5] == "999" and int(d[2:] + "1428" + d[:2]) % 97 == 1


def test_partial_and_similar_values_count():
    phone = {"kind": "phone", "key": {"digits": "761234567"}}
    assert readable(phone, "es el 76 12 34 y luego [PHONE]") == "part"
    assert readable(phone, "siete seis uno, veintitrés, cuarenta y cinco, sesenta y siete") == "whole"
    assert readable(phone, "70 y 6, 12, 30 y 4, 56, 7") != "whole" == leaks(phone, "70 y 6, 12, 30 y 4, 56, 7")
    assert sound("Etxeberria") == sound("Echeverría") and sound("Zubizarreta") == sound("Subisarreta")
    assert readable({"kind": "name", "key": {"words": ["Iker", "Goikoetxea", "Ferrer"]}}, "señor Goicoechea") == "part"


def test_same_seed_same_calls():
    assert build("test", 2, 7) == build("test", 2, 7) != build("test", 2, 8)
    assert {v["kind"] for c in CALLS for v in c["values"]} == set(KINDS + KEEP)

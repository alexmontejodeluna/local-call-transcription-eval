"""Invented customer-service calls with every personal value labelled, in written and in spoken form.

Nobody in these calls exists. Phone numbers use the 75-79 block, which Spain keeps in reserve; DNI numbers start at 90 million;
bank codes start with 999; e-mail domains are "ejemplo". The three splits share no names, streets, e-mail words or sentences:
`dev` was used to write the first rules and `test` to score them; later `test` was used to improve them and `fresh` to score that.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

UNITS = "cero uno dos tres cuatro cinco seis siete ocho nueve".split()
TEENS = ("diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés "
         "veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve").split()
TENS = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta", 8: "ochenta", 9: "noventa"}
HUNDREDS = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos",
            "ochocientos", "novecientos"]
LETTER = dict(zip("ABCDEFGHJKLMNPQRSTVXYZ", "a be ce de e efe ge hache jota ka ele eme ene pe cu erre ese te uve equis ye zeta".split()))
LETTER["W"] = "uve doble"
LETTER_CITY = {"B": "Barcelona", "C": "Cáceres", "D": "Dinamarca", "F": "Francia", "G": "Granada", "L": "León", "M": "Madrid",
               "N": "Navarra", "P": "Palencia", "R": "Roma", "S": "Sevilla", "T": "Toledo", "V": "Valencia", "Z": "Zaragoza"}
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"

# written form, how the voice has to be told to say it, frequent in Spain or not
FIRST = {
    "dev": [("Carmen", "Carmen", 1), ("Javier", "Javier", 1), ("Lucía", "Lucía", 1), ("Unai", "Unai", 0), ("Aitana", "Aitana", 0),
            ("Hamza", "Jamsa", 0), ("Montserrat", "Monserrat", 0), ("Andrés", "Andrés", 1)],
    "test": [("María", "María", 1), ("Antonio", "Antonio", 1), ("Laura", "Laura", 1), ("Manuel", "Manuel", 1), ("Ana", "Ana", 1),
             ("David", "David", 1), ("Marta", "Marta", 1), ("Francisco", "Francisco", 1), ("Elena", "Elena", 1), ("Pablo", "Pablo", 1),
             ("Iker", "Íker", 0), ("Nerea", "Nerea", 0), ("Yolanda", "Yolanda", 0), ("Fátima", "Fátima", 0), ("Breogán", "Breogán", 0),
             ("Jordi", "Yordi", 0), ("Ainhoa", "Ainoa", 0), ("Mihai", "Mijái", 0), ("Remedios", "Remedios", 0), ("Gorka", "Gorka", 0)],
    "fresh": [("Carlos", "Carlos", 1), ("Isabel", "Isabel", 1), ("Alberto", "Alberto", 1), ("Cristina", "Cristina", 1), ("Miguel", "Miguel", 1),
              ("Rosario", "Rosario", 1), ("Sergio", "Sergio", 1), ("Beatriz", "Beatriz", 1), ("Fernando", "Fernando", 1), ("Silvia", "Silvia", 1),
              ("Eneko", "Eneko", 0), ("Itziar", "Isiar", 0), ("Youssef", "Yusef", 0), ("Oana", "Oana", 0), ("Xoan", "Shoan", 0),
              ("Meritxell", "Meritchel", 0), ("Aday", "Adai", 0), ("Casilda", "Casilda", 0), ("Lorenzo", "Lorenzo", 0), ("Hortensia", "Hortensia", 0)]}
LAST = {
    "dev": [("Ruiz", "Ruiz", 1), ("Moreno", "Moreno", 1), ("Ortega", "Ortega", 1), ("Serrano", "Serrano", 1), ("Etxeberria", "Echeberría", 0),
            ("Bouzas", "Bouzas", 0), ("Haddad", "Jadad", 0), ("Riquelme", "Riquelme", 0), ("Castro", "Castro", 1), ("Urrutia", "Urrutia", 0)],
    "test": [("García", "García", 1), ("Fernández", "Fernández", 1), ("López", "López", 1), ("Martínez", "Martínez", 1), ("Sánchez", "Sánchez", 1),
             ("Pérez", "Pérez", 1), ("Gómez", "Gómez", 1), ("Jiménez", "Jiménez", 1), ("Romero", "Romero", 1), ("Navarro", "Navarro", 1),
             ("Goikoetxea", "Goicoechea", 0), ("Zubizarreta", "Subisarreta", 0), ("Benítez", "Benítez", 0), ("Carballeira", "Carballeira", 0),
             ("Ferrer", "Ferrer", 0), ("Popescu", "Popescu", 0), ("Benali", "Benali", 0), ("Quiroga", "Quiroga", 0), ("Villalonga", "Villalonga", 0),
             ("Arrizabalaga", "Arrisabalaga", 0), ("Montilla", "Montilla", 0), ("Cifuentes", "Cifuentes", 0)],
    "fresh": [("Álvarez", "Álvarez", 1), ("Muñoz", "Muñoz", 1), ("Alonso", "Alonso", 1), ("Gutiérrez", "Gutiérrez", 1), ("Domínguez", "Domínguez", 1),
              ("Vázquez", "Vázquez", 1), ("Ramos", "Ramos", 1), ("Gil", "Gil", 1), ("Ramírez", "Ramírez", 1), ("Molina", "Molina", 1),
              ("Ibarretxe", "Ibarreche", 0), ("Mendizábal", "Mendizábal", 0), ("Ouahabi", "Uajabi", 0), ("Ionescu", "Ionescu", 0), ("Figueiras", "Figueiras", 0),
              ("Casadevall", "Casadeval", 0), ("Betancor", "Betancor", 0), ("Aizpurua", "Aispurúa", 0), ("Escribano", "Escribano", 0), ("Larrañaga", "Larrañaga", 0),
              ("Valcárcel", "Valcárcel", 0), ("Berenguer", "Berenguer", 0)]}
STREETS = {
    "dev": ["calle Molino Viejo", "avenida de Cervantes", "plaza del Trigo", "calle Fuente Nueva"],
    "test": ["calle Alfareros", "avenida de los Tilos", "paseo de la Ribera", "calle Gutenberg", "plaza de la Merced", "calle Pintor Velázquez",
             "camino de las Huertas", "calle Teruel", "ronda de Poniente", "calle Hermanos Machado", "avenida Blas Infante", "calle Marqués de Larios",
             "travesía del Horno", "calle Olivares", "plaza Santa Teresa", "calle Tejedores"],
    "fresh": ["calle Curtidores", "avenida de la Constitución", "paseo del Prado", "calle Cervera", "plaza del Mercado", "calle Doctor Fleming",
              "camino del Molino", "calle Salamanca", "ronda de Segovia", "calle Hermanas Mirabal", "avenida Gran Capitán", "calle Duque de Rivas",
              "travesía de la Fuente", "calle Naranjos", "plaza San Marcos", "calle Zapateros"]}
CITIES = {"dev": [("Burgos", "09"), ("Cádiz", "11")],
          "test": [("Córdoba", "14"), ("Valladolid", "47"), ("Zaragoza", "50"), ("Murcia", "30"), ("Alicante", "03"), ("Oviedo", "33"), ("Badajoz", "06")],
          "fresh": [("Granada", "18"), ("Salamanca", "37"), ("Pamplona", "31"), ("Almería", "04"), ("Castellón", "12"), ("Santander", "39"), ("Huelva", "21")]}
MAIL = {"dev": [("nube", "roja"), ("tigre", "azul"), ("cuatro", "vientos")],
        "test": [("luna", "blanca"), ("puerto", "norte"), ("lobo", "gris"), ("playa", "verde"), ("faro", "lejano"), ("trueno", "negro"),
                 ("barco", "velero"), ("mirlo", "blanco"), ("piedra", "clara"), ("viento", "sur")],
        "fresh": [("nieve", "dulce"), ("monte", "alto"), ("zorro", "rojo"), ("arena", "fina"), ("reloj", "antiguo"), ("nogal", "viejo"),
                  ("cometa", "libre"), ("gato", "pardo"), ("lluvia", "lenta"), ("roble", "firme")]}
DOMAINS = ["ejemplo.com", "ejemplo.es", "ejemplo.org"]


@dataclass(frozen=True)
class Value:
    kind: str       # name, dni, phone, iban, address, email, birth_date, or order / amount for what must be kept
    written: str
    spoken: str
    key: dict


def say_two(p: str) -> str:
    n = int(p)
    if p[0] == "0":
        return f"cero {UNITS[n]}"
    if n < 10:
        return UNITS[n]
    if n < 30:
        return TEENS[n - 10]
    return TENS[n // 10] + (f" y {UNITS[n % 10]}" if n % 10 else "")


def say_three(p: str) -> str:
    n = int(p)
    if p[0] == "0":
        return "cero " + say_two(p[1:])
    if n == 100:
        return "cien"
    rest = n % 100
    return (HUNDREDS[n // 100] + (" " + (say_two(f"{rest:02d}") if rest >= 10 else UNITS[rest]) if rest else "")).strip()


def say_digits(p: str) -> str:
    return " ".join(UNITS[int(c)] for c in p)


def say_cardinal(n: int) -> str:
    if n >= 1_000_000:
        head = n // 1_000_000
        return ("un millón" if head == 1 else say_cardinal(head).replace("uno", "ún") + " millones").replace("veintiún", "veintiún") + (
            " " + say_cardinal(n % 1_000_000) if n % 1_000_000 else "")
    if n >= 1000:
        head = n // 1000
        words = "" if head == 1 else say_cardinal(head)
        words = words[:-3] + "ún" if words.endswith("veintiuno") else words[:-1] if words.endswith("uno") else words
        return (words + " mil").strip() + (" " + say_cardinal(n % 1000) if n % 1000 else "")
    if n >= 100:
        return say_three(str(n))
    return say_two(f"{n:02d}") if n >= 10 else UNITS[n]


def join_groups(groups: list[str], rng: random.Random) -> str:
    """Groups with the pause a person makes between them, and now and then a hesitation."""
    out = groups[0]
    for i, g in enumerate(groups[1:], 1):
        out += (", eh, " if rng.random() < 0.08 else ", ") + g
    return out


def phone(rng: random.Random) -> Value:
    d = str(rng.choice([75, 76, 77, 78, 79])) + "".join(rng.choice("0123456789") for _ in range(7))
    style = rng.choice(["3222", "3222", "h222", "333", "1"])
    if style == "3222":
        g = [say_digits(d[:3])] + [say_two(d[i:i + 2]) for i in (3, 5, 7)]
    elif style == "h222":
        g = [say_three(d[:3])] + [say_two(d[i:i + 2]) for i in (3, 5, 7)]
    elif style == "333":
        g = [say_three(d[i:i + 3]) for i in (0, 3, 6)]
    else:
        g = [say_digits(d[i:i + 3]) for i in (0, 3, 6)]
    return Value("phone", f"{d[:3]} {d[3:5]} {d[5:7]} {d[7:]}", join_groups(g, rng), {"digits": d, "style": style})


def dni(rng: random.Random) -> Value:
    n = rng.randrange(90_000_000, 99_999_999)
    d, letter = str(n), DNI_LETTERS[n % 23]
    style = rng.choice(["pairs", "pairs", "digits", "cardinal"])
    g = {"pairs": [say_two(d[i:i + 2]) for i in (0, 2, 4, 6)], "digits": [say_digits(d[:2]), say_digits(d[2:5]), say_digits(d[5:])],
         "cardinal": [say_cardinal(n)]}[style]
    said = LETTER[letter]
    if rng.random() < 0.4 and letter in LETTER_CITY:
        said += f" de {LETTER_CITY[letter]}"
    return Value("dni", f"{d}{letter}", join_groups(g, rng) + ", " + said, {"digits": d, "letter": letter, "style": style})


def iban(rng: random.Random) -> Value:
    bban = "999" + "".join(rng.choice("0123456789") for _ in range(17))
    check = 98 - int(bban + "142800") % 97
    d = f"{check:02d}{bban}"
    style = rng.choice(["pairs", "digits"])
    four = [d[i:i + 4] for i in range(2, 22, 4)]
    g = ["e ese " + say_two(d[:2])] + ([f"{say_two(q[:2])}, {say_two(q[2:])}" for q in four] if style == "pairs" else [say_digits(q) for q in four])
    return Value("iban", f"ES{d[:2]} " + " ".join(four), join_groups(g, rng), {"digits": d, "style": style})


def birth(rng: random.Random) -> Value:
    day, month, year = rng.randint(2, 28), rng.randint(1, 12), rng.randint(1945, 2003)
    said_year = say_cardinal(year)
    return Value("birth_date", f"{day} de {MONTHS[month - 1]} de {year}", f"{say_cardinal(day)} de {MONTHS[month - 1]} de {said_year}",
                 {"day": day, "month": MONTHS[month - 1], "year": year})


class Scene:
    """Draws the values of one call. No four digits in a row appear in two different values."""

    def __init__(self, split: str, rng: random.Random, frequent: bool):
        self.split, self.rng, self.frequent, self.used = split, rng, frequent, set()
        self.values: dict[str, Value] = {}

    def fresh(self, make) -> Value:
        while True:
            v = make(self.rng)
            d = v.key.get("digits", "")
            grams = {d[i:i + 4] for i in range(len(d) - 3)}
            if not grams & self.used:
                self.used |= grams
                return v

    def get(self, kind: str) -> Value:
        if kind not in self.values:
            self.values[kind] = getattr(self, "make_" + kind)()
        return self.values[kind]

    def make_phone(self):
        return self.fresh(phone)

    def make_dni(self):
        return self.fresh(dni)

    def make_iban(self):
        return self.fresh(iban)

    def make_birth_date(self):
        return self.fresh(birth)

    def make_name(self):
        f = [x for x in FIRST[self.split] if x[2] == self.frequent]
        s = [x for x in LAST[self.split] if x[2] == self.frequent]
        a, (b, c) = self.rng.choice(f), self.rng.sample(s, 2)
        return Value("name", f"{a[0]} {b[0]} {c[0]}", f"{a[1]} {b[1]} {c[1]}", {"words": [a[0], b[0], c[0]], "frequent": bool(self.frequent)})

    def make_address(self):
        street, n = self.rng.choice(STREETS[self.split]), self.rng.randint(11, 189)
        floor, (city, prefix) = self.rng.choice(["primero", "segundo", "tercero", "cuarto"]), self.rng.choice(CITIES[self.split])
        door, code = self.rng.choice("ABCD"), prefix + f"{self.rng.randint(1, 30):03d}"
        return Value("address", f"{street} {n}, {floor} {door}, {code} {city}",
                     f"{street}, número {say_cardinal(n)}, {floor} {LETTER[door]}, código postal {say_two(code[:2])}, {say_three(code[2:])}, {city}",
                     {"street": street, "number": n, "postcode": code})

    def make_email(self):
        a, b = self.rng.choice(MAIL[self.split])
        n, dom = self.rng.randint(11, 98), self.rng.choice(DOMAINS)
        sep, said = self.rng.choice([(".", " punto "), ("_", " guion bajo "), ("", " ")])
        return Value("email", f"{a}{sep}{b}{n}@{dom}", f"{a}{said}{b} {say_cardinal(n)}, arroba {dom.replace('.', ' punto ')}",
                     {"words": [a, b], "digits": "", "number": n, "domain": dom})

    def make_order(self):
        def make(rng):
            d = str(rng.randint(10011, 98999))
            return Value("order", d, f"{say_two(d[:2])}, {say_three(d[2:])}", {"digits": d})
        return self.fresh(make)

    def make_amount(self):
        e, c = self.rng.randint(21, 389), self.rng.randint(11, 95)
        return Value("amount", f"{e},{c} euros", f"{say_cardinal(e)} euros con {say_cardinal(c)}", {"euros": e, "cents": c})


KINDS = ("name", "dni", "phone", "iban", "address", "email", "birth_date")
KEEP = ("order", "amount")

# (speaker, text). {kind} is a labelled value; {surname} is the first surname, used by the agent later in the call.
SCENARIOS = {
    "dev": [
        [("A", "Buenos días, servicio de atención al cliente, ¿en qué puedo ayudarle?"),
         ("C", "Hola, buenos días. Quiero cambiar la cuenta en la que me cobran la factura."),
         ("A", "Claro. ¿Me dice su nombre y apellidos?"), ("C", "Sí, me llamo {name}."),
         ("A", "¿Y su DNI?"), ("C", "Es el {dni}."),
         ("A", "Perfecto. Dígame el nuevo número de cuenta."), ("C", "A ver, es {iban}."),
         ("A", "Anotado, señor {surname}. ¿Un teléfono de contacto?"), ("C", "El {phone}."),
         ("A", "Muy bien. La próxima factura es de {amount}. Hasta luego."), ("C", "Gracias, adiós.")],
        [("A", "Hola, le atiende el departamento de envíos. ¿Qué necesita?"),
         ("C", "Pues mire, no me ha llegado el pedido {order}."),
         ("A", "Lo miro ahora mismo. ¿A nombre de quién está?"), ("C", "A nombre de {name}."),
         ("A", "¿Y la dirección de entrega?"), ("C", "Vivo en {address}."),
         ("A", "De acuerdo. ¿Me da un correo para enviarle el justificante?"), ("C", "Sí, apunte: {email}."),
         ("A", "¿Y un teléfono para el repartidor?"), ("C", "{phone}."),
         ("A", "Le repito el teléfono: {phone}."), ("C", "Eso es. Muchas gracias.")],
        [("A", "Buenas tardes, aseguradora, dígame."), ("C", "Buenas tardes, quería dar de alta un seguro de hogar."),
         ("A", "Muy bien, necesito unos datos. ¿Nombre completo?"), ("C", "{name}."),
         ("A", "¿Fecha de nacimiento?"), ("C", "Nací el {birth_date}."),
         ("A", "¿Documento de identidad?"), ("C", "{dni}."),
         ("A", "¿Y la dirección de la vivienda?"), ("C", "{address}."),
         ("A", "El precio sería de {amount} al mes, señora {surname}."), ("C", "Vale, me parece bien.")],
    ],
    "test": [
        [("A", "Buenos días, ha llamado a atención al cliente. ¿En qué le ayudo?"),
         ("C", "Buenos días. Mire, he cambiado de banco y quería que me pasaran los recibos a la cuenta nueva."),
         ("A", "Sin problema. ¿Quién es el titular del contrato?"), ("C", "Soy yo, {name}."),
         ("A", "Necesito comprobar su identidad. ¿Cuál es el número de su carné?"), ("C", "Sí, {dni}."),
         ("A", "Gracias. Ya puede darme la cuenta."), ("C", "Tome nota: {iban}."),
         ("A", "Queda cambiada, {title} {surname}. El último recibo fue de {amount}."), ("C", "Perfecto. ¿Me avisan cuando esté hecho?"),
         ("A", "Sí, le mandamos un mensaje. ¿A qué móvil?"), ("C", "Al {phone}."), ("A", "Hecho. Que tenga un buen día.")],
        [("A", "Tienda en línea, buenas tardes. Cuénteme."),
         ("C", "Hola. Me ha llegado roto un paquete, el número de pedido es el {order}."),
         ("A", "Vaya, lo siento. Se lo cambiamos sin coste. ¿Me confirma quién hizo la compra?"), ("C", "La hice yo, {name}."),
         ("A", "¿Seguimos enviándolo al mismo sitio?"), ("C", "No, ahora mándenlo a la {address}."),
         ("A", "Apuntado. ¿Y dónde le localiza el transportista?"), ("C", "En el {phone}."),
         ("A", "Lo compruebo, {phone}."), ("C", "Correcto."),
         ("A", "El importe de {amount} no se le vuelve a cobrar, {title} {surname}."), ("C", "Estupendo, gracias por todo.")],
        [("A", "Clínica dental, buenos días."), ("C", "Buenos días, soy paciente nuevo y quería pedir una cita para una revisión."),
         ("A", "Encantados. Le abro la ficha. ¿Cómo se llama?"), ("C", "{name}."),
         ("A", "¿Cuándo nació?"), ("C", "El {birth_date}."),
         ("A", "¿Y el número de identificación fiscal?"), ("C", "Un segundo, que lo busco. {dni}."),
         ("A", "Muy bien. Le envío el recordatorio por correo electrónico, ¿cuál es?"), ("C", "Es {email}."),
         ("A", "Pues le espero el jueves a las cinco, {title} {surname}. La revisión cuesta {amount}."), ("C", "Allí estaré. Hasta el jueves.")],
        [("A", "Soporte técnico, ¿qué le ocurre?"), ("C", "Que no puedo entrar en mi cuenta de la página web, me dice que la clave no vale."),
         ("A", "La restablecemos en un momento. ¿Con qué correo se registró?"), ("C", "Con {email}."),
         ("A", "Me sale una cuenta. Para confirmar que es usted, dígame nombre, apellidos y cuándo nació."),
         ("C", "{name}, y nací el {birth_date}."),
         ("A", "Coincide. ¿Le mando el código por mensaje?"), ("C", "Sí, al {phone}."),
         ("A", "Enviado. Veo también que tiene pendiente el pedido {order}."), ("C", "Ah, sí, ese llega mañana. Gracias, muy amable.")],
        [("A", "Hola, departamento de reclamaciones."), ("C", "Hola, quiero poner una reclamación porque me han cobrado dos veces {amount}."),
         ("A", "Lo reviso con usted. ¿Me facilita sus datos, empezando por el nombre?"), ("C", "{name}, y mi DNI es {dni}."),
         ("A", "Gracias. ¿El domicilio sigue siendo el mismo?"), ("C", "Nos mudamos. Ahora estamos en {address}."),
         ("A", "Lo actualizo. ¿Y la devolución se la hago en la cuenta de siempre?"), ("C", "No, mejor en esta otra: {iban}."),
         ("A", "La tendrá en tres días, {title} {surname}. La referencia es {order}."), ("C", "De acuerdo, buenas tardes.")],
        [("A", "Compañía eléctrica, le escucho."), ("C", "Buenas. Me voy de alquiler y quiero poner la luz a mi nombre."),
         ("A", "Perfecto. ¿Para qué vivienda es?"), ("C", "Está en {address}."),
         ("A", "¿Y el contrato, a nombre de quién lo pongo?"), ("C", "De {name}."),
         ("A", "¿Me dicta su documento?"), ("C", "{dni}."),
         ("A", "¿Teléfono y correo?"), ("C", "El teléfono es {phone}, y el correo, {email}."),
         ("A", "Listo, {title} {surname}. El alta cuesta {amount}, en un solo pago."), ("C", "Vale, muchas gracias.")],
    ],
    "fresh": [
        [("A", "Taller, buenos días."), ("C", "Hola, llevo el coche a la revisión el lunes y me piden que confirme mis datos."),
         ("A", "Eso es. ¿A quién le pongo la factura?"), ("C", "A mí, {name}."),
         ("A", "¿Y el NIF?"), ("C", "Apunto. {dni}."),
         ("A", "¿Cómo le avisamos cuando esté listo?"), ("C", "Llámenme al {phone}."),
         ("A", "Repito, {phone}. ¿Es así?"), ("C", "Sí, ese mismo."),
         ("A", "El presupuesto es de {amount}, {title} {surname}."), ("C", "Muy bien. Hasta el lunes entonces.")],
        [("A", "Recepción del hotel, ¿dígame?"), ("C", "Buenas noches, tengo una reserva con el localizador del pedido {order} y quería cambiar los datos."),
         ("A", "Un momento, por favor. ¿Me indica el huésped principal?"), ("C", "Sí, {name}."),
         ("A", "¿Dónde le mandamos la confirmación?"), ("C", "Por correo, es {email}."),
         ("A", "También me falta el día que nació, es obligatorio para el registro."), ("C", "Claro, el {birth_date}."),
         ("A", "Gracias, {title} {surname}. Queda pendiente un cargo de {amount}."), ("C", "Lo pago allí. Buenas noches.")],
        [("A", "Secretaría, buenas tardes."), ("C", "Buenas tardes. Me he matriculado y me falta domiciliar el pago."),
         ("A", "Vamos a ello. ¿Quién se ha matriculado?"), ("C", "Yo, {name}."),
         ("A", "¿En qué banco se lo cargamos? Necesito los veinticuatro caracteres."), ("C", "Le leo. {iban}."),
         ("A", "Bien. ¿Sigue viviendo donde siempre?"), ("C", "No, ahora en {address}."),
         ("A", "Cambiado. Le llegará un recibo de {amount}."), ("C", "Perfecto, gracias.")],
        [("A", "Gimnasio, hola, ¿qué tal?"), ("C", "Hola, quería darme de baja a final de mes."),
         ("A", "Vaya, qué pena. Dígame el nombre con el que se apuntó."), ("C", "{name}."),
         ("A", "Me salen dos personas. ¿Qué día es su cumpleaños, con el año?"), ("C", "El {birth_date}."),
         ("A", "Ahora sí. ¿Tenemos bien su número? Me sale {phone}."), ("C", "Sí, sigue siendo {phone}."),
         ("A", "Y el correo, ¿lo confirmamos?"), ("C", "Es {email}."),
         ("A", "Pues baja tramitada, {title} {surname}. Su incidencia es la {order}."), ("C", "Gracias, un saludo.")],
        [("A", "Seguros de coche, buenos días, ¿en qué puedo ayudarle?"), ("C", "Buenos días, he tenido un golpe y quiero dar un parte."),
         ("A", "Lo siento mucho. ¿Está usted bien? Empecemos por quién es el asegurado."), ("C", "Sí, estoy bien. Soy {name}."),
         ("A", "Perfecto, ¿me lee el documento?"), ("C", "Sí, un momento. {dni}."),
         ("A", "¿Y a dónde mandamos la grúa?"), ("C", "Estoy en {address}."),
         ("A", "¿Tiene un móvil a mano por si se pierden?"), ("C", "Este desde el que llamo, el {phone}."),
         ("A", "Va para allá. La franquicia es de {amount}. El expediente es el {order}."), ("C", "Muchísimas gracias.")],
        [("A", "Administración de fincas, buenos días."), ("C", "Buenos días, soy una vecina nueva y me han cobrado {amount} de más."),
         ("A", "Lo comprobamos. ¿Qué piso es el suyo?"), ("C", "{address}."),
         ("A", "¿Y es usted la propietaria? ¿Su nombre?"), ("C", "Sí, {name}."),
         ("A", "Le hago la devolución. ¿Me dice dónde?"), ("C", "En esta cuenta: {iban}."),
         ("A", "Apuntado, {title} {surname}. ¿Le escribo cuando esté?"), ("C", "Sí, a {email}."),
         ("A", "Así quedamos. Adiós, buenos días."), ("C", "Adiós.")],
    ]}


def build(split: str, per_scenario: int, seed: int) -> list[dict]:
    """The calls of one split, as plain dictionaries: turns with their written and spoken text, and the labelled values."""
    rng, calls = random.Random(f"{seed}-{split}"), []
    for i in range(per_scenario):
        for s, turns in enumerate(SCENARIOS[split]):
            scene = Scene(split, rng, frequent=(i + s) % 2 == 0)
            female = rng.random() < 0.5
            out = []
            for who, text in turns:
                written = spoken = text
                for kind in KINDS + KEEP:
                    if "{" + kind + "}" in text:
                        v = scene.get(kind)
                        written, spoken = written.replace("{" + kind + "}", v.written), spoken.replace("{" + kind + "}", v.spoken)
                if "{surname}" in text:
                    w, title = scene.get("name"), "señora" if female else "señor"
                    said = next(x[1] for x in LAST[split] if x[0] == w.key["words"][1])
                    written = written.replace("{title}", title).replace("{surname}", w.key["words"][1])
                    spoken = spoken.replace("{title}", title).replace("{surname}", said)
                out.append({"who": who, "written": written[0].upper() + written[1:], "spoken": spoken[0].upper() + spoken[1:]})
            calls.append({"id": f"{split}-{len(calls) + 1:02d}", "split": split, "scenario": s, "turns": out,
                          "values": [asdict(v) for v in scene.values.values()]})
    return calls

"use strict";
const D = window.DATA, M = D.metrics, $ = (id) => document.getElementById(id);
const FULL = "rules+model+spoken", PLAIN = "rules+model", REW = "written form, then rules+model";
const ORDER = ["parakeet-v3", "whisper-base", "whisper-small", "whisper-turbo", "qwen3-asr"];
const NAMES = { "parakeet-v3": "Parakeet v3", "whisper-base": "Whisper base", "whisper-small": "Whisper small", "whisper-turbo": "Whisper large-v3-turbo", "qwen3-asr": "Qwen3-ASR 0.6B" };
let lang = (navigator.language || "en").toLowerCase().startsWith("es") ? "es" : "en";
const S = { call: 0, name: "whisper-turbo", mode: "none" };
const N = (x, d = 0) => x.toLocaleString(lang === "es" ? "es-ES" : "en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });
const P = (x, d = 1) => N(100 * x, d) + (lang === "es" ? "\u00a0%" : "%");
const Q = D.second, QP = Q.text["parakeet-v3"], QA = Q.audio["whisper-turbo"], share2 = (x) => P(x.left / Q.values);
const C = M.calls, src = (n) => C.sources[n], sil = (n, l) => M.silenced.test.find((r) => r.recogniser === n && r.listener === l);

const T = {
  en: {
    code: "Code and results", other: "Español",
    h1: "What is left in the call after you take out the personal data?",
    lede: `A company that records its phone calls also records names, ID numbers and bank accounts. I transcribed ${C.calls} invented Spanish calls on a computer with two cores and no GPU, removed the personal data in several ways, and checked what could still be read or heard.`,
    h_listen: "Listen to a call and see what each method misses",
    p_listen: "The people and their details are invented and the voices are synthetic. The recordings have the bandwidth, codec and background talk of a phone line. The parcel and the clinic are here because this project misses something in them.",
    pick: "Call", who: "Speech recogniser", how: "Personal data removed with",
    calls: ["Bank account", "Broken parcel", "Dental clinic", "Lost password", "Double charge", "Electricity"],
    modes: { none: "Nothing", ordinary: "Ordinary detectors", project: "This project" },
    play: { none: "Play the original call", ordinary: "Play the original call", project: "Play the silenced call" }, stop: "Pause",
    verdict: (n, left, kinds) => left ? `${left} of ${n} personal values can still be read: ${kinds}.` : `None of the ${n} personal values can be read.`,
    kinds: { name: "name", dni: "ID number", phone: "phone", iban: "bank account", address: "address", email: "email", birth_date: "date of birth" },
    labels: { NAME: "name", DNI: "ID number", PHONE: "phone", IBAN: "bank account", ADDRESS: "address", EMAIL: "email", BIRTH_DATE: "date of birth", DATE: "date", NUMBER: "number", URL: "address", SECRET: "secret" },
    k_seen: "can be read", k_gone: "removed", strip: "Position in the call. Dark blocks are silenced.",
    h_results: "Detectors made for documents miss what people say aloud",
    p_results: `Share of the ${N(C.values)} personal values that could still be read, whole or in part, after each method. The ordinary detectors are checksum rules plus OpenAI's privacy-filter model. The second method writes spoken numbers as digits first. The third adds the rules of this project.`,
    left: ["Transcript from", "No removal", "Ordinary detectors", "Digits first, then ordinary", "This project", "Calls with something left"],
    perfect: "Perfect transcript, as spoken",
    n_results: "A recogniser that hears worse also leaves fewer values to find, so compare across a row and not down a column.",
    h_audio: "A clean transcript is not a clean recording",
    p_audio: (() => { const r = sil("parakeet-v3", "whisper-turbo"); return `I silenced the masked words in the audio and gave the result to a second recogniser, as someone trying to recover the data would. After Parakeet's transcript, ${r.left} of ${r.values} values came back, and ${r.left_not_in_transcript} of them were not even in that transcript: the recogniser had skipped ${r.left_skipped} and written ${r.left_miswritten} wrong, so they were not marked for silencing.`; })(),
    aud: ["Words to silence taken from", "Values recovered by Parakeet", "Values recovered by Whisper turbo", "Share of the audio silenced"], both: "Both recognisers",
    h_again: "The second test, on calls the rules had not seen",
    p_again: `The rules above were scored on calls that I wrote myself, so I invented ${Q.calls} more with other people and other sentences, improved the system with the first ones, and compared both versions on the new ones.`,
    two: ["On the new calls", "Ordinary detectors", "First version", "Improved version"],
    two_rows: ["Values left in Parakeet's transcripts", "Values left in Whisper turbo's transcripts", "Values recovered from the silenced audio"],
    p_again2: `The first version did worse than in its own test: it left ${share2(QP.first)} of the values in Parakeet's transcripts instead of ${P(src("parakeet-v3").redactors[FULL].left / C.values)}. The improved one transcribes again the stretches that the recogniser had skipped, masks the answer to a personal question when it does not understand it, and silences any speech that nobody wrote down. Even so, ${QP.second.released_with_something_left} of the ${QP.second.released} calls that it would release without a review had something left. A person should check text and audio before they leave the company.`,
    h_speed: "How well and how fast each recogniser works on two CPU cores",
    p_speed: "Word error rate on people reading sentences through a phone channel, disagreement with the published transcripts of real banking requests, share of personal values written without a mistake, and hours of audio one machine gets through in an 8-hour shift.",
    rec: ["Recogniser", "Errors, phone channel", "Differences, banking requests", "Values written right", "Audio per 8\u00a0h", "Peak memory"],
    n_speed: "The banking requests are MInDS-14, whose published transcripts were made by speech recognition, so that column is not an error rate.",
    h_limits: "What this does not prove",
    limits: ["The calls with personal data use synthetic voices reading a script. Real callers interrupt, correct themselves and speak over each other.",
      "I wrote all the calls, both to develop the rules and to test them. They share no names, streets or sentences, but they share an author.",
      "One call with a value left is a leak. The service holds the calls it doubts about, but the second test shows that this filter misses some."],
    foot: "By Alejandro Montejo de Luna. Voices: Piper (davefx, sharvard, ald, claude, daniela). Background talk: FLEURS, CC BY 4.0. Typeface: Hanken Grotesk, OFL.",
  },
  es: {
    code: "Código y resultados", other: "English",
    h1: "¿Qué queda en la llamada después de quitar los datos personales?",
    lede: `Una empresa que graba sus llamadas también graba nombres, DNI y cuentas bancarias. He transcrito ${C.calls} llamadas inventadas en español en un equipo de dos núcleos y sin GPU, he quitado los datos personales de varias formas y he comprobado qué se podía seguir leyendo u oyendo.`,
    h_listen: "Escucha una llamada y mira qué se le escapa a cada método",
    p_listen: "Las personas y sus datos son inventados y las voces son sintéticas. Las grabaciones tienen el ancho de banda, el códec y las voces de fondo de una línea telefónica. El paquete y la clínica están aquí porque a este proyecto se le escapa algo en ellas.",
    pick: "Llamada", who: "Reconocedor de voz", how: "Datos personales quitados con",
    calls: ["Cuenta bancaria", "Paquete roto", "Clínica dental", "Clave olvidada", "Cobro doble", "Alta de luz"],
    modes: { none: "Nada", ordinary: "Detectores habituales", project: "Este proyecto" },
    play: { none: "Oír la llamada original", ordinary: "Oír la llamada original", project: "Oír la llamada silenciada" }, stop: "Pausar",
    verdict: (n, left, kinds) => left ? `Se ${left === 1 ? "puede" : "pueden"} leer ${left} de ${n} datos personales: ${kinds}.` : `No se puede leer ninguno de los ${n} datos personales.`,
    kinds: { name: "nombre", dni: "DNI", phone: "teléfono", iban: "cuenta bancaria", address: "dirección", email: "correo", birth_date: "fecha de nacimiento" },
    labels: { NAME: "nombre", DNI: "DNI", PHONE: "teléfono", IBAN: "cuenta bancaria", ADDRESS: "dirección", EMAIL: "correo", BIRTH_DATE: "fecha de nacimiento", DATE: "fecha", NUMBER: "número", URL: "dirección web", SECRET: "clave" },
    k_seen: "se puede leer", k_gone: "quitado", strip: "Posición en la llamada. Los bloques oscuros están silenciados.",
    h_results: "Los detectores hechos para documentos no reconocen lo que se dice en voz alta",
    p_results: `Parte de los ${N(C.values)} datos personales que se podía seguir leyendo, entera o en parte, tras cada método. Los detectores habituales son reglas con dígitos de control más el modelo privacy-filter de OpenAI. El segundo método escribe antes en cifras los números hablados. El tercero añade las reglas de este proyecto.`,
    left: ["Transcripción de", "Sin quitar nada", "Detectores habituales", "Primero a cifras, luego habituales", "Este proyecto", "Llamadas con algún resto"],
    perfect: "Transcripción perfecta, tal como se dice",
    n_results: "Un reconocedor que oye peor también deja menos datos que encontrar, así que compara dentro de cada fila y no entre filas.",
    h_audio: "Una transcripción limpia no es una grabación limpia",
    p_audio: (() => { const r = sil("parakeet-v3", "whisper-turbo"); return `He silenciado en el audio las palabras quitadas y se lo he dado a un segundo reconocedor, como haría quien intentara recuperar los datos. Con la transcripción de Parakeet volvieron ${r.left} de ${r.values} datos, y ${r.left_not_in_transcript} de ellos ni siquiera estaban en esa transcripción: el reconocedor se había saltado ${r.left_skipped} y había escrito mal ${r.left_miswritten}, así que no quedaron marcados para silenciar.`; })(),
    aud: ["Palabras que silenciar según", "Datos que recupera Parakeet", "Datos que recupera Whisper turbo", "Parte del audio silenciada"], both: "Los dos reconocedores",
    h_again: "La segunda prueba, con llamadas que las reglas no habían visto",
    p_again: `Las reglas de arriba se puntuaron con llamadas escritas por mí, así que inventé otras ${Q.calls} con otras personas y otras frases, mejoré el sistema con las primeras y comparé las dos versiones con las nuevas.`,
    two: ["Con las llamadas nuevas", "Detectores habituales", "Primera versión", "Versión mejorada"],
    two_rows: ["Datos que quedan en las transcripciones de Parakeet", "Datos que quedan en las transcripciones de Whisper turbo", "Datos recuperados del audio silenciado"],
    p_again2: `La primera versión salió peor que en su propia prueba: dejó el ${share2(QP.first)} de los datos en las transcripciones de Parakeet, en lugar del ${P(src("parakeet-v3").redactors[FULL].left / C.values)}. La mejorada vuelve a transcribir los tramos que el reconocedor se había saltado, quita la respuesta a una pregunta personal cuando no la entiende y silencia la voz que nadie ha escrito. Aun así, ${QP.second.released_with_something_left} de las ${QP.second.released} llamadas que entregaría sin revisar tenían algún dato. El texto y el audio debe revisarlos una persona antes de salir de la empresa.`,
    h_speed: "Cuánto acierta y cuánto tarda cada reconocedor con dos núcleos",
    p_speed: "Errores de palabra con personas que leen frases por un canal telefónico, diferencias con las transcripciones publicadas de peticiones bancarias reales, parte de los datos personales escrita sin ningún fallo y horas de audio que procesa un equipo en una jornada de 8 horas.",
    rec: ["Reconocedor", "Errores, canal telefónico", "Diferencias, peticiones bancarias", "Datos bien escritos", "Audio en 8\u00a0h", "Memoria máxima"],
    n_speed: "Las peticiones bancarias son de MInDS-14, cuyas transcripciones publicadas se hicieron con reconocimiento de voz, así que esa columna no mide errores.",
    h_limits: "Lo que esto no demuestra",
    limits: ["Las llamadas con datos personales usan voces sintéticas que leen un guion. Quien llama de verdad interrumpe, se corrige y habla a la vez que el otro.",
      "He escrito yo todas las llamadas, las de desarrollar las reglas y las de probarlas. No comparten nombres, calles ni frases, pero sí autor.",
      "Una llamada con un solo dato sin quitar ya es una fuga. El servicio retiene las llamadas que le generan dudas, pero la segunda prueba muestra que a ese filtro se le escapa alguna."],
    foot: "Por Alejandro Montejo de Luna. Voces: Piper (davefx, sharvard, ald, claude, daniela). Voces de fondo: FLEURS, CC BY 4.0. Tipografía: Hanken Grotesk, OFL.",
  },
};

const audio = $("audio"), svg = document.querySelector("#strip svg");
let words = [];
const call = () => D.calls[S.call], heard = () => call().heard[S.name];

function choices(id, items, current, pick) {
  $(id).replaceChildren(...items.map(([value, label]) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = label; b.setAttribute("aria-pressed", String(value === current));
    b.onclick = () => { pick(value); render(); [...$(id).children].find((c) => c.textContent === label)?.focus(); };
    return b;
  }));
}

function transcript() {
  const h = heard(), mode = h.modes[S.mode], out = $("text"), t = T[lang], n = h.text.length;
  const seen = new Uint8Array(n + 1), gone = new Array(n + 1).fill(null);
  h.personal.forEach(([a, b]) => seen.fill(1, a, b));
  mode.masked.forEach((m) => { for (let i = m[0]; i < m[1]; i++) gone[i] = m; });
  const wordAt = new Int32Array(n + 1).fill(-1);
  h.times.forEach(([a, b], k) => wordAt.fill(k, a, b));
  out.replaceChildren(); words = h.times.map(() => []);
  for (let i = 0; i < n;) {
    if (gone[i]) {
      const m = gone[i], e = document.createElement("span");
      e.className = "gone"; e.textContent = t.labels[m[2]] || m[2]; out.append(e);
      while (i < n && gone[i] === m) { if (wordAt[i] >= 0) words[wordAt[i]].push(e); i++; }
      continue;
    }
    let j = i; while (j < n && !gone[j] && seen[j] === seen[i] && wordAt[j] === wordAt[i]) j++;
    const e = document.createElement(seen[i] ? "mark" : "span");
    e.textContent = h.text.slice(i, j); out.append(e);
    if (wordAt[i] >= 0) words[wordAt[i]].push(e);
    i = j;
  }
  const kinds = [...new Set(mode.left)].map((k) => t.kinds[k]), last = kinds.pop();
  $("verdict").textContent = t.verdict(h.values.length, mode.left.length, kinds.length ? kinds.join(", ") + (lang === "es" ? " y " : " and ") + last : last);
  $("key").innerHTML = "";
  for (const [css, label] of [["background:var(--seen);color:var(--seen-ink)", t.k_seen], ["background:var(--ink);color:#fff", t.k_gone]]) {
    const s = document.createElement("span"), i = document.createElement("i");
    i.style.cssText = css; i.textContent = "abc"; s.append(i, label); $("key").append(s);
  }
}

function strip() {
  const c = call(), cut = S.mode === "project" ? heard().silenced : [], NS = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  let d = "";
  c.peaks.forEach((p, i) => { const h = Math.max(1, p * 0.46); d += `M${i + 0.5} ${50 - h}V${50 + h}`; });
  const path = document.createElementNS(NS, "path");
  path.setAttribute("d", d); path.setAttribute("stroke", "#8783a3"); path.setAttribute("stroke-width", "0.62"); svg.append(path);
  for (const [a, b] of cut) {
    const r = document.createElementNS(NS, "rect");
    r.setAttribute("x", 400 * a / c.seconds); r.setAttribute("width", 400 * (b - a) / c.seconds); r.setAttribute("y", 0); r.setAttribute("height", 100); r.setAttribute("fill", "#1d1b2e"); svg.append(r);
  }
  $("strip").setAttribute("aria-label", T[lang].strip);
}

const file = () => S.mode === "project" ? `audio/${call().id}-${S.name}.mp3` : `audio/${call().id}.mp3`;
function source() {
  if (audio.dataset.file !== file()) { audio.pause(); audio.dataset.file = file(); audio.src = file(); $("head").style.left = "0"; }
  $("play").textContent = audio.paused ? T[lang].play[S.mode] : T[lang].stop;
}
let shown = -1;
function tick() {
  const at = audio.currentTime, share = at / call().seconds;
  $("head").style.left = 100 * Math.min(1, share) + "%"; $("strip").setAttribute("aria-valuenow", Math.round(100 * share));
  const k = heard().times.findIndex((w) => at >= w[2] && at < w[3]);
  if (k !== shown) { words[shown]?.forEach((e) => e.classList.remove("now")); words[k]?.forEach((e) => e.classList.add("now")); shown = k; }
  if (!audio.paused) requestAnimationFrame(tick);
}
audio.onplay = () => { source(); tick(); };
audio.onpause = audio.onended = source;
$("play").onclick = () => audio.paused ? audio.play() : audio.pause();
const seek = (s) => { audio.currentTime = Math.max(0, Math.min(call().seconds, s)); tick(); };
$("strip").onclick = (e) => { const r = $("strip").getBoundingClientRect(), s = call().seconds * (e.clientX - r.left) / r.width; audio.readyState ? seek(s) : (audio.addEventListener("loadedmetadata", () => seek(s), { once: true }), audio.load()); };
$("strip").onkeydown = (e) => { const s = { ArrowRight: 3, ArrowLeft: -3 }[e.key]; if (s) { e.preventDefault(); seek(audio.currentTime + s); } };

function table(id, head, rows) {
  const t = $(id), tr = (cells, tag) => { const r = document.createElement("tr"); cells.forEach((c, i) => { const e = document.createElement(tag === "th" || i === 0 ? "th" : "td"); if (e.tagName === "TH") e.scope = tag === "th" ? "col" : "row"; const best = typeof c === "object"; e.textContent = best ? c.best : c; if (best) e.className = "best"; r.append(e); }); return r; };
  const h = document.createElement("thead"), b = document.createElement("tbody");
  h.append(tr(head, "th")); b.append(...rows.map((r) => tr(r, "td"))); t.replaceChildren(h, b);
}

function render() {
  const t = T[lang];
  document.documentElement.lang = lang; document.title = t.h1;
  document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = t[e.dataset.t]; });
  $("lang").textContent = t.other;
  choices("calls", D.calls.map((c, i) => [i, t.calls[i]]), S.call, (v) => { S.call = v; });
  choices("names", Object.entries(D.names), S.name, (v) => { S.name = v; });
  choices("modes", Object.entries(t.modes), S.mode, (v) => { S.mode = v; });
  shown = -1; transcript(); strip(); source();
  const share = (s, r) => P(src(s).redactors[r].left / C.values);
  table("left", t.left, ["perfect, spoken", ...ORDER].map((s) => [NAMES[s] || t.perfect, P(src(s).readable_before / C.values), share(s, PLAIN), share(s, REW), { best: share(s, FULL) }, `${src(s).redactors[FULL].calls_with_something_left} / ${C.calls}`]));
  table("aud", t.aud, ["parakeet-v3", "whisper-turbo", "both"].filter((n) => sil(n, "whisper-turbo")).map((n) => [NAMES[n] || t.both, `${sil(n, "parakeet-v3").left} / ${C.values}`, `${sil(n, "whisper-turbo").left} / ${C.values}`, P(sil(n, "whisper-turbo").silenced_share, 0)]));
  const QW = Q.text["whisper-turbo"];
  table("two", t.two, [[t.two_rows[0], share2(QP.ordinary), share2(QP.first), { best: share2(QP.second) }], [t.two_rows[1], share2(QW.ordinary), share2(QW.first), { best: share2(QW.second) }], [t.two_rows[2], "–", share2(QA.first), { best: share2(QA.second) }]]);
  const low = (f) => Math.min(...ORDER.map(f)), cell = (v, best, txt) => v === best ? { best: txt } : txt;
  const read = (n) => M.speech["read, phone channel"].recognisers[n].wer[0], real = (n) => M.speech["banking requests"].recognisers[n].wer[0], right = (n) => src(n).heard_whole[0], hours = (n) => M.speed[n].audio_hours_in_8h, mb = (n) => M.speed[n].peak_mb;
  table("rec", t.rec, ORDER.map((n) => [NAMES[n], cell(read(n), low(read), P(read(n))), cell(real(n), low(real), P(real(n))), cell(right(n), -low((x) => -right(x)), P(right(n))), cell(hours(n), -low((x) => -hours(x)), N(hours(n)) + " h"), cell(mb(n), low(mb), N(mb(n) / 1000, 1) + " GB")]));
  $("limitlist").replaceChildren(...t.limits.map((x) => { const li = document.createElement("li"); li.textContent = x; return li; }));
}
$("lang").onclick = () => { lang = lang === "es" ? "en" : "es"; render(); };
render();

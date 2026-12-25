# What is left in a phone call after you take out the personal data?

[![tests](https://github.com/alexmontejodeluna/local-call-transcription-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/local-call-transcription-eval/actions/workflows/tests.yml)

**[Listen to the calls and see what each method misses](https://alexmontejodeluna.github.io/local-call-transcription-eval/)** (English and Spanish, nothing to install)

A company that records its phone calls also records names, ID numbers, phones and bank accounts. This project transcribes Spanish calls on a computer with two cores and no GPU, takes the personal data out of the text and out of the audio, and measures four things:

1. Which of five open speech recognisers is accurate and fast enough without a GPU?
2. Do personal-data detectors made for documents work on what people say aloud?
3. If the masked words are silenced in the recording, is the recording safe?
4. Which calls can be released automatically and which need a person?

![Personal values left in the transcript with each method](assets/what_is_left.png)

## Results

This is the first round. [The second round](#second-round-60-calls-the-rules-had-not-seen) repeats it on new calls, and its figures are the ones to trust.

60 invented calls (48 minutes) with 240 personal values: names, ID numbers, phones, bank accounts, addresses, emails and dates of birth. A value counts as left if any useful part of it can still be read, for example four digits in a row of a phone number or one surname.

| Transcript from | Readable before | Rules + model | Digits first, then rules + model | **This project** | Calls with something left | Sent to a person | Left in the calls released |
|---|---|---|---|---|---|---|---|
| Perfect text, as typed | 100.0% | 10.8% | 10.8% | **1.7%** (4) | 4 of 60 | 18 | 1 in 42 |
| Perfect text, as spoken | 100.0% | 78.3% | 15.4% | **1.7%** (4) | 4 of 60 | 20 | 2 in 40 |
| Parakeet TDT 0.6B v3 | 82.1% | 54.2% | 11.3% | **1.7%** (4) | 4 of 60 | 30 | 0 in 30 |
| Whisper base | 73.3% | 44.6% | 19.6% | **10.4%** (25) | 23 of 60 | 49 | 2 in 11 |
| Whisper small | 81.3% | 33.8% | 12.1% | **2.9%** (7) | 6 of 60 | 34 | 0 in 26 |
| Whisper large-v3-turbo | 92.1% | 17.1% | 7.9% | **3.3%** (8) | 8 of 60 | 30 | 2 in 30 |
| Qwen3-ASR 0.6B | 82.1% | 40.4% | 13.3% | **6.7%** (16) | 13 of 60 | 28 | 4 in 32 |

"Rules + model" is what a document pipeline uses: patterns with checksums plus OpenAI's [privacy-filter](https://huggingface.co/openai/privacy-filter) model. "Digits first" is the simple fix: write spoken numbers as digits and run the same detectors. The difference between this project and either of them, counted in calls with something left, is significant for every recogniser (exact McNemar, p < 0.04 after Holm correction).

| Recogniser | Read sentences, clean | Same, phone channel | Banking requests* | Invented calls | Personal values written right | Audio in 8 h | Peak memory |
|---|---|---|---|---|---|---|---|
| Parakeet TDT 0.6B v3 | 3.1% | 5.4% | 26.0% | 15.4% | 50% | 88 h | 1.5 GB |
| Whisper base | 10.9% | 28.7% | 36.7% | 29.9% | 30% | 108 h | 0.5 GB |
| Whisper small | 5.8% | 13.3% | 28.0% | 19.6% | 40% | 48 h | 1.1 GB |
| Whisper large-v3-turbo | 3.0% | 4.9% | 23.5% | 13.3% | 60% | 21 h | 2.7 GB |
| Qwen3-ASR 0.6B | 6.3% | 12.0% | 26.5% | 19.0% | 45% | 17 h | 3.2 GB |

Word error rates on 80 sentences read by people ([FLEURS](https://huggingface.co/datasets/google/fleurs)), clean and through a simulated phone line; on 160 spontaneous banking requests recorded at 8 kHz by speakers from Spain ([MInDS-14](https://huggingface.co/datasets/PolyAI/minds14)); and on the 60 invented calls.

\* MInDS-14 publishes [transcripts made by speech recognition](https://aclanthology.org/2021.emnlp-main.591/), so this column measures disagreement with another machine, not errors.

![Accuracy and speed](assets/accuracy_and_speed.png)

## What I found

**Detectors made for documents fail on speech.** On a perfect transcript written the way a person types, rules plus model left 10.8% of the values. On the same calls written the way people speak ("siete seis uno, veintitrés, cuarenta y cinco"), they left 78.3%, including all 130 ID numbers, phones, bank accounts and emails.

**The recogniser decides whether the detector works.** Parakeet writes spoken numbers as words, and the ordinary detectors left 54.2% of the values in its transcripts. Whisper large-v3-turbo writes digits, and the same detectors left 17.1%. Changing the recogniser without measuring the detector again would have tripled the leak.

**Checksums hardly help.** Adding the checksum rules to the model removed one more value at most in any transcript. One misheard digit breaks the checksum, and the other digits still belong to somebody. This project masks long numbers without asking them to be valid.

**A clean transcript is not a clean recording.** I silenced the masked words and gave the audio to a second recogniser, as someone trying to recover the data would. After Parakeet's transcript, Whisper turbo recovered 24 of the 240 values, although that transcript had only 4 left. 22 of the 24 were not readable in Parakeet's transcript: it had skipped 14 of them, writing nothing while they were said, and had written 8 wrong. What is not in the transcript is not marked for silencing. Silencing what either of the two recognisers marks brings the 24 down to 8, at the cost of running both.

| Words silenced from | Listener | Values left in the audio | Skipped by the first recogniser | Written wrong | Calls released | Of those, with something left | Audio silenced |
|---|---|---|---|---|---|---|---|
| Both | Parakeet TDT 0.6B v3 | 7 of 240 | 1 | 3 | 25 | 2 | 42% |
| Both | Whisper large-v3-turbo | 8 of 240 | 1 | 3 | 25 | 1 | 42% |
| Parakeet TDT 0.6B v3 | Parakeet TDT 0.6B v3 | 16 of 240 | 9 | 6 | 30 | 6 | 36% |
| Parakeet TDT 0.6B v3 | Whisper large-v3-turbo | 24 of 240 | 14 | 8 | 30 | 7 | 36% |
| Whisper large-v3-turbo | Parakeet TDT 0.6B v3 | 12 of 240 | 1 | 4 | 30 | 3 | 37% |
| Whisper large-v3-turbo | Whisper large-v3-turbo | 16 of 240 | 1 | 4 | 30 | 6 | 37% |

**Parakeet is close to the largest Whisper and four times faster.** Through the phone line its error rate is 5.4% against 4.9% for Whisper turbo (difference 0.45 points, 95% interval −0.79 to 1.82), and it gets through 88 hours of audio in an 8-hour shift against 21. Taking the personal data out adds 0.3 seconds per call.

**A filter for doubtful calls looked enough, and was not.** The service holds a call when something personal was mentioned and nothing like it was masked, or when a long number is still there. That sent 30 of the 60 Parakeet calls to a person, all 4 with something left among them. In 7 of those same 30 calls that were released, Whisper turbo still recovered something from the silenced audio.

**No recogniser is good enough to copy an account number from a call.** The best one wrote 60% of the personal values without a mistake, and 6 of 20 bank accounts.

| Value | Parakeet TDT 0.6B v3 | Whisper base | Whisper small | Whisper large-v3-turbo | Qwen3-ASR 0.6B |
|---|---|---|---|---|---|
| Full name | 30 of 60 | 17 of 60 | 24 of 60 | 37 of 60 | 24 of 60 |
| ID number (DNI) | 23 of 40 | 15 of 40 | 18 of 40 | 27 of 40 | 22 of 40 |
| Phone | 19 of 40 | 14 of 40 | 17 of 40 | 19 of 40 | 19 of 40 |
| Bank account (IBAN) | 5 of 20 | 1 of 20 | 6 of 20 | 6 of 20 | 3 of 20 |
| Address | 20 of 30 | 11 of 30 | 14 of 30 | 24 of 30 | 19 of 30 |
| Email | 7 of 30 | 2 of 30 | 2 of 30 | 11 of 30 | 3 of 30 |
| Date of birth | 17 of 20 | 12 of 20 | 15 of 20 | 19 of 20 | 17 of 20 |

**Less common names come out wrong.** Parakeet got 25 of 30 names right when the name and surnames were frequent in Spain, and 5 of 30 when they were not (Goikoetxea, Popescu, Benali). For Whisper turbo it was 26 and 11.

**Whisper splits some numbers.** It writes "trescientos ochenta y seis euros" as "380 y 6 euros". Whisper turbo wrote 48 of the 80 order numbers and prices correctly and Parakeet 69. The leak check reads "30 y 9" as 39, as a person would.

**A public benchmark whose answers are worse than the models.** In 30 of the 160 MInDS-14 clips, at least three recognisers agree on words that differ from the published transcript, and some of those transcripts stop halfway. I kept the set because it is the only spontaneous speech here, and used FLEURS, which has human text, to choose.

## Second round: 60 calls the rules had not seen

The first round left two questions open: would 1.7% hold on other calls, and can the audio be fixed? I invented 60 more calls (44 minutes, 210 personal values) with other people, streets, situations and sentences, wrote them before touching the rules, improved the system with the first round's calls, committed it (`00948c8`) and only then recorded and scored the new ones. Both systems get the same calls.

| Text | Recogniser | Values left | Calls with something left | Calls released | Of those, with something left | Order numbers and prices kept |
|---|---|---|---|---|---|---|
| Ordinary detectors | Parakeet TDT 0.6B v3 | 54.3% (114) | 56 of 60 | 1 | 0 | 63 of 65 |
| First round's layer | Parakeet TDT 0.6B v3 | 6.2% (13) | 12 of 60 | 44 | 7 | 64 of 65 |
| Second round's rules, same transcript | Parakeet TDT 0.6B v3 | 3.3% (7) | 7 of 60 | 51 | 5 | 63 of 65 |
| **Second round: new rules and second pass** | Parakeet TDT 0.6B v3 | 2.9% (6) | 6 of 60 | 54 | 5 | 64 of 66 |
| Ordinary detectors | Whisper large-v3-turbo | 22.4% (47) | 33 of 60 | 26 | 5 | 50 of 57 |
| First round's layer | Whisper large-v3-turbo | 4.8% (10) | 9 of 60 | 51 | 6 | 55 of 57 |
| Second round's rules, same transcript | Whisper large-v3-turbo | 0.5% (1) | 1 of 60 | 56 | 1 | 54 of 57 |
| **Second round: new rules and second pass** | Whisper large-v3-turbo | 0.5% (1) | 1 of 60 | 54 | 1 | 56 of 60 |

**The first result was too good.** On the new calls the first layer left 6.2% of the values in Parakeet's transcripts, not 1.7%. The ordinary detectors left the same as before (54.3% and 54.2%), which suggests that the new calls are not harder and that my rules had fitted my own sentences.

**The filter for doubtful calls did not hold either.** In the first round the 30 released transcripts had nothing left. On the new calls it released 44 and 7 had something. With the new rules it releases 54 and 5 do.

**Most of the audio problem was speech that Parakeet had skipped.** Inside a long stretch it sometimes writes nothing for a whole answer. Transcribing those stretches again on their own brought the values that can be read before any masking from 164 to 179. The second system does that, masks the answer to a personal question when nothing in it was recognised, reads misspelled numbers ("nove"), and silences any speech that nobody wrote down.

| Recording | Listener | Values recovered | Calls with something recovered | Calls released | Of those, with something recovered | Audio silenced |
|---|---|---|---|---|---|---|
| Untouched | Whisper large-v3-turbo | 84.8% (178) | 60 of 60 | – | – | 0% |
| Only the masked words silenced | Whisper large-v3-turbo | 17.6% (37) | 27 of 60 | 44 | 15 | 33% |
| **Second pass, new rules and unwritten speech silenced** | Whisper large-v3-turbo | 4.3% (9) | 9 of 60 | 54 | 5 | 43% |
| Untouched | Parakeet TDT 0.6B v3 | 78.1% (164) | 59 of 60 | – | – | 0% |
| Only the masked words silenced | Parakeet TDT 0.6B v3 | 10.5% (22) | 17 of 60 | 44 | 7 | 33% |
| **Second pass, new rules and unwritten speech silenced** | Parakeet TDT 0.6B v3 | 3.8% (8) | 8 of 60 | 54 | 5 | 43% |

On the new calls, the values that Whisper turbo recovered from the silenced audio went from 17.6% to 4.3% (calls with something recovered: 27 to 9, exact McNemar p < 0.001). The price is more silence, 43% of the audio against 33%, when 40% of it is turns with personal data, and fewer order numbers and prices left to hear: 43 of 57 against 50.

**What still gets through** is mostly names that come out as other words: "Meritxell Escribano" as "Mary Chell escriba", "Valcárcel" as "al cárcel".

## What I would deploy

- **The second system, with a person checking text and audio before anything leaves the company.** The second round does not support releasing calls automatically.
- **Parakeet v3 for volume, Whisper turbo when the text will be shared.** With the second pass, two CPU cores get through 80 hours of audio in an 8-hour shift with Parakeet and 17 with Whisper turbo. On the new calls 6 and 1 of the 60 transcripts had something left, a difference that this sample cannot confirm (p = 0.06).
- **Ask the customer to confirm any number** that has to go into a system.
- **Measure it on your own calls**, and on calls that nobody used to write the rules. Without the second round I would have reported a leak almost four times smaller.

## Try it

```bash
pip install -e ".[run]"
calltext fetch                       # Parakeet v3 and privacy-filter, 1.6 GB, checked against pinned SHA-256
calltext run call.wav --out silenced.wav
calltext serve                       # POST /v1/calls with a WAV, FLAC or OGG file
```

The rules work without downloading anything:

```console
$ echo "El móvil es el siete seis uno, veintitrés, cuarenta y cinco, sesenta y siete." | calltext redact --no-model
El móvil es el [PHONE].
```

The service answers `released`, `review` or `failed`. `released` only means that it found no reason to doubt. For `review` it gives the reasons and never the text, and an error never quotes the call. It stores nothing: a large upload passes through a temporary file that is deleted when the request ends.

## How it works

```text
recording ─► cut at silences ─► recogniser ─► text + word times ─► speech with no words? ─► recogniser again
                                                │
              patterns with checksums ──────────┤
              privacy-filter (ONNX, CPU) ───────┤
              spoken layer ─────────────────────┼─► masked text ─► any doubt? ─► released / review
              cautious layer ───────────────────┘        │
                                                         └─► those seconds, and speech nobody wrote, silenced in the audio
```

The spoken layer ([`redact.py`](src/calltext/redact.py), [`numbers_es.py`](src/calltext/numbers_es.py)) does six things:

- reads Spanish numbers written, spoken or mixed ("94 millones 419 mil 920", "seis uno dos, 34") and joins the pieces of one number;
- masks any number of seven digits or more, and shorter ones when the question asked for personal data;
- finds emails, addresses and dates of birth as people dictate them;
- masks a name every time it sounds the same, so "señora Goicoechea" goes with "Goikoetxea";
- (second round) reads misspelled numbers, finds emails without their "arroba", masks the whole name when the model marked one word of it, and masks the answer to a personal question when nothing in it was recognised;
- gives back order numbers and prices that the model took for personal data. All 80 stayed in the perfect transcripts, against 51 with rules plus model on typed text.

## How it was measured

- **Calls.** Six everyday situations, from a change of bank account to a lost password, read by six Piper voices from Spain, Mexico and Argentina, with 8 kHz bandwidth, G.711 A-law and people talking in the background at 10, 15 or 20 dB.
- **Nobody is real.** Phone numbers use the 75–79 block, which Spain keeps in reserve. ID numbers start at 90 million, bank codes at 999, and email domains are "ejemplo".
- **Development and test are separate.** In the first round I wrote the rules looking at 15 development calls and committed them (`5dd44cb`) before scoring any of the 60 test calls, which share no names, streets or sentences with the first. After seeing the test results I changed the checker (it now reads split numbers, which can only raise the leaks) and the "digits first" baseline (it was breaking prices), and not the rules. The second round used all 75 of those calls as development data and was scored on 60 others, with a leak check that also reads misspelled numbers.
- **Leak check.** Numbers count whether written or spoken, and names count if they sound the same in Spanish. A value counts even if only part of it is left.
- **Statistics.** 95% intervals resample whole clips or calls (5,000 times). Methods are compared call by call with exact McNemar tests and Holm correction. Speed is the better of two runs over 292 seconds of audio on an idle machine (Intel Xeon 2.1 GHz, 2 threads).

Every figure in this file comes from [`results/metrics.json`](results/metrics.json) or [`results/round2/metrics.json`](results/round2/metrics.json), and tests check them.

```bash
pip install -e ".[run,study,dev]" && calltext fetch --all    # 6 GB
for step in record calls people silence bench report plot second-round demo; do calltext study $step; done   # about 7 hours; it resumes if interrupted
```

## Limitations

- The calls with personal data are scripts read by synthetic voices. Real people hesitate more, correct themselves and talk over each other, and I have not measured that.
- I wrote all three sets of calls. They share no names or sentences, but they share an author, and the second round shows how much that can flatter a result.
- 60 calls are few. The interval for the 2.9% goes from 0.9% to 5.2%, and for the 4.3% in the audio from 1.9% to 7.1%.
- The person trying to recover the data is another recogniser. Someone listening carefully could understand more.
- Whisper ran with greedy decoding and INT8 weights. Beam search or a GPU would change its accuracy and speed.
- Only Spanish. The number reader and the cues have to be written again for another language.

## Data and licences

Code, invented calls and results: MIT. The recordings, voices and models keep their own licences, listed in [`LICENSE`](LICENSE) and pinned by commit and SHA-256 in [`data_spec/assets.json`](data_spec/assets.json).

— Alejandro Montejo de Luna

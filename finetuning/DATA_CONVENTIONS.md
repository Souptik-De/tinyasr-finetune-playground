# Transcript Conventions — one convention per track, never mixed

Every fine-tuned model gets **exactly one output convention**. Mixing conventions
in a single training set teaches the model to guess randomly between spellings.

**Native-script fine-tuning is dropped** (owner decision): the stock `bn`/`hi`
models are already good enough in native script, so native becomes a *source*
label form (YODAS captions) and an *app* option, not a training track.

| Track | Speech | Transcript output | Priority |
|---|---|---|---|
| `bn_latn` | Bengali | **Romanized Latin** (`ami ajke office jacchi`) | **1 (first)** |
| `hi_latn` | Hindi | **Romanized Latin** (`main aaj office ja raha hoon`) | 2 |
| `bn_mix` | Bengali + English code-mixed | Mixed script (Bengali script + Latin English words) | 3 |
| `hi_mix` | Hindi + English code-mixed | Mixed script (Devanagari + Latin English words) | 4 |

## Same sentence in all three conventions

Bengali — "I am going to office today, there's a meeting again tomorrow":

- `bn_latn`:  `ami ajke office e jacchi, kalke abar meeting ache.`
- `bn_mix`:   `আমি আজকে office এ যাচ্ছি, কালকে আবার meeting আছে।`
- `bn_native`:`আমি আজকে অফিসে যাচ্ছি, কালকে আবার মিটিং আছে।`

Hindi — "I am going to office today, there's a meeting again tomorrow":

- `hi_latn`: `main aaj office ja raha hoon, kal phir meeting hai.`
- `hi_mix`: `मैं आज office जा रहा हूँ, कल फिर meeting है।`
- `hi_native`: `मैं आज ऑफिस जा रहा हूँ, कल फिर मीटिंग है।`

Only **one** of these styles may appear in a single track's training file.

## Romanized Bengali (`bn_latn`) spelling rules

Consistency matters more than linguistic perfection. If the whole dataset
follows these rules, the model learns them.

1. **Lowercase** everything except proper names (`Kolkata`, `Dhaka`, `Rahul`).
2. **English words keep standard English spelling**: `office`, `meeting`,
   `phone`, `computer`, `school` — never `ofis`/`miting`.
3. **Punctuation** `, . ? !` is kept. No danda (`।`) in Romanized text.
4. **Numbers**: keep exactly as the source caption has them (digits stay
   digits, number-words stay words). The converter cannot hear the audio, so
   it must never invent a numeric form.
5. **Sound-to-letter map** (pick one spelling per sound, always):
   - অ → `o`/`a` by pronunciation: `ami` (আমি), `ajke` (আজকে), `kotha` (কথা)
   - আ → `a`: `achi` (আছি), `abar` (আবার)
   - ই/ঈ → `i`: `din`, `kini`
   - উ/ঊ → `u`: `tumi`, `dujon`
   - এ → `e`: `e` (এ, "this"), `kore`
   - ঐ → `oi`: `boishe` (বইসে)
   - ও → `o`: `o` (ও, "he/she"), `koro`
   - ক খ গ ঘ ঙ → `k kh g gh ng`
   - চ ছ জ ঝ ঞ → `ch ch j jh` (চ and ছ are **both** `ch` — owner decision,
     matching the glossary's `ache`/`achi`; + `n` for ঞ as in `banyo` only if
     written so consistently; prefer `ny`)
   - ট ঠ ড ঢ ণ → `t th d dh n` (retroflex written same as dental — spoken Bengali merges most of these)
   - ত থ দ ধ ন → `t th d dh n`
   - প ফ ব ভ ম → `p f b bh m`
   - য য় → `j` (colloquial: `jabo` যাব, `hobe` হবে uses `b`); য় at word end → `y` (`hoy` হয়)
   - র ল → `r l`; শ → `sh` (`shokal` সকাল); ষ → `sh` (`boshe` বসে-style merged); স → `s`
   - হ → `h`; ড়/ঢ় → `r`/`rh` written as the base sound (`baro` বারো)
   - Vowel length is **not** marked with double letters except where it changes
     the word: `din` (দিন) vs `dhin` is not a pair — keep it simple, one letter.
   - Inherent vowel (অ) is written when pronounced: `korbo` (করব), `hobe` (হবে),
     `olo` no — write what you say: most speakers say `korbo`, write `korbo`.
6. **Common-word glossary** (starter — extend, never contradict):
   `ami` আমি · `tumi` তুমি · `apni` আপনি · `ajke` আজকে · `kalke` কালকে ·
   `ekhon` এখন · `karon` কারণ · `kono` কোনো · `na` না · `ache` আছে ·
   `hobe` হবে · `jabo` যাব · `jaccho` যাচ্ছো · `korbo` করব · `kori` করি ·
   `bari` বাড়ি · `kothay` কোথায় · `ki` কি · `kivabe` কিভাবে · `keno` কেন ·
   `shokal` সকাল · `bikel` বিকেল (write `bikal` consistently — pick one) ·
   `rat` রাত · `khub` খুব · `bhalo` ভালো · `hya` হ্যাঁ · `okhane` ওখানে ·
   `ekhane` এখানে · `shob` সব · `sheshe` শেষে

## Romanized Hindi (`hi_latn`) spelling rules

Same principles as `bn_latn`, plus:

1. Lowercase; English words in English spelling (`office`, `meeting`).
2. Schwa deletion follows speech: `samajh` (समझ), `hai` (है), `raha hoon`.
3. Long vowels **are** written double where standard Roman Hindi writes them:
   `aaj` (आज), `kaam` (काम), `kuchh` (कुछ) — pick one pattern and keep it.
4. Nasalization (ँ/ं) → `n` before the consonant or `m`: `hoon` (हूँ), `main` (मैं).
5. `sh` শ/ष/श → `sh`; `ch` → `ch`; `v`/`w` → write `v` in loans (`very`), `w` in native words (`woh` वह) — pick one per word in the glossary.

## Native source labels & mixed tracks

- `bn_native` / `hi_native`: standard script spelling, keep stock model's
  conventions (capitalization n/a for these scripts; retain `।`/`.` sentence ends
  as spoken). English loanwords transliterated into native script
  (অফিস, ऑफिस, মিটিং, मीटिंग).
- `bn_mix` / `hi_mix`: native words in native script, English words in Latin
  script with English spelling. This is the "type as you speak" WhatsApp style.

## Recording checklist (applies to every track)

- Mono, 16 kHz (the prep script converts for you — phone voice memos are fine).
- 0.5–30 seconds per clip, one sentence or one breath-group per clip.
- Quiet room, phone ~20–30 cm away, no fan/TV in the background.
- Read the prompt, then speak naturally — do not over-enunciate.
- Transcribe **exactly what was said** in the track convention, including
  English words and filler only if kept consistently (default: drop `umm/uh`).

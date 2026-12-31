"""Track definitions, transcript validation, and LLM-conversion prompts.

One convention per track (see finetuning/DATA_CONVENTIONS.md). Native-script
fine-tuning tracks were dropped by the project owner: stock bn/hi models are
already good enough in native script, so we only train new output forms.
"""
import re

BN_RANGE = ("\u0980", "\u09ff")    # Bengali block
HI_RANGE = ("\u0900", "\u097f")    # Devanagari block

ASCII_OK = re.compile(r"^[\x20-\x7e]+$")


def _in_range(text: str, lo: str, hi: str) -> int:
    return sum(1 for ch in text if lo <= ch <= hi)


def validate(text: str, track: str) -> tuple[bool, str]:
    """Return (ok, reason)."""
    if track not in TRACKS:
        return False, f"unknown track {track}"
    t = text.strip()
    if not t:
        return False, "empty"
    spec = TRACKS[track]
    native = _in_range(t, *spec["range"])
    other_lo, other_hi = spec["other_range"]
    other = _in_range(t, other_lo, other_hi)
    if spec["output"] == "latin":
        if native or other:
            return False, "latin track contains native-script characters"
        if not ASCII_OK.match(t):
            return False, "latin track contains non-ASCII characters"
        if not re.search(r"[A-Za-z]", t):
            return False, "no letters"
    elif spec["output"] == "mixed":
        if native == 0:
            return False, "mixed track has no native-script words"
        if other:
            return False, "mixed track contains the wrong native script"
    return True, "ok"


_PUNCT_NORM = {
    "।": ".", "॥": ".", "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...", "‌": "", "‍": "", "﻿": "",
}


def normalize_punct(text: str, track: str) -> str:
    """Danda -> '.' for Latin tracks (kept in mixed, where it is the
    sentence-final mark); curly quotes/dashes/ellipsis -> ASCII always."""
    for src, dst in _PUNCT_NORM.items():
        if src in ("।", "॥") and TRACKS[track]["output"] != "latin":
            continue
        text = text.replace(src, dst)
    return text


def entry_ok(converted: str, track: str) -> bool:
    """A converted word/entry must be non-empty and valid for the track.
    Latin: full validation. Mixed: single word may be native-only or
    Latin-only, but never empty and never the wrong native script."""
    c = converted.strip()
    if not c:
        return False
    if TRACKS[track]["output"] == "latin":
        return validate(c, track)[0]
    lo, hi = TRACKS[track]["range"]
    olo, ohi = TRACKS[track]["other_range"]
    if any(olo <= ch <= ohi for ch in c):
        return False
    return any(lo <= ch <= hi for ch in c) or all(ord(ch) < 128 for ch in c)


TRACKS = {
    "bn_latn": {
        "base_lang": "bn",
        "output": "latin",
        "range": BN_RANGE,
        "other_range": HI_RANGE,
        "source_desc": "Bengali speech, transcripts originally in Bengali script",
        "rules": (
            "Convert each Bengali transcript to Romanized Bengali in Latin letters. "
            "Write what is pronounced, lowercase except proper names. English-origin words "
            "must use standard English spelling (office, meeting, phone, computer, hospital, "
            "patient) -- never transliterated spellings like 'ofis' or 'miting'. "
            "Keep punctuation , . ? ! . Leave numbers and digits exactly as written in the source. Never add or remove words. "
            "Examples:\n"
            "আমি আজকে অফিসে যাচ্ছি, কালকে আবার মিটিং আছে। -> ami ajke office e jacchi, kalke abar meeting ache.\n"
            "আমি হাসপাতালে যাব, রোগীকে দেখতে হবে। -> ami hospital e jabo, rogi ke dekhte hobe.\n"
            "তুমি কোথায় থাকো এখন? -> tumi kothay thako ekhon?"
        ),
    },
    "hi_latn": {
        "base_lang": "hi",
        "output": "latin",
        "range": HI_RANGE,
        "other_range": BN_RANGE,
        "source_desc": "Hindi speech, transcripts originally in Devanagari script",
        "rules": (
            "Convert each Hindi transcript to Romanized Hindi (Hinglish) in Latin letters. "
            "Write what is pronounced, lowercase except proper names. English-origin words "
            "must use standard English spelling (office, meeting, phone, computer, hospital) -- "
            "never transliterated spellings. Keep punctuation , . ? ! . Leave numbers exactly as written in the source. "
            "Never add or remove words. Follow spoken schwa deletion (samajh, hai, raha hoon). "
            "Examples:\n"
            "मैं आज ऑफिस जा रहा हूँ, कल फिर मीटिंग है। -> main aaj office ja raha hoon, kal phir meeting hai.\n"
            "मुझे हॉस्पिटल जाना है, मरीज को देखना होगा। -> mujhe hospital jana hai, mareez ko dekhna hoga.\n"
            "तुम अभी कहाँ हो? -> tum abhi kahan ho?"
        ),
    },
    "bn_mix": {
        "base_lang": "bn",
        "output": "mixed",
        "range": BN_RANGE,
        "other_range": HI_RANGE,
        "source_desc": "Bengali speech possibly code-mixed with English, transcripts originally in Bengali script",
        "rules": (
            "Convert each Bengali transcript to mixed script: Bengali words stay in Bengali script, "
            "English-origin words (office, meeting, phone, computer, hospital, patient, information) "
            "must be written in Latin letters with standard English spelling instead of their Bengali "
            "transliteration. Keep punctuation. Never add or remove words. "
            "Examples:\n"
            "আমি আজকে অফিসে যাচ্ছি, কালকে আবার মিটিং আছে। -> আমি আজকে office এ যাচ্ছি, কালকে আবার meeting আছে।\n"
            "তথ্যটি হাসপাতালে পাঠানো হয়েছে। -> তথ্যটি hospital এ পাঠানো হয়েছে।"
        ),
    },
    "hi_mix": {
        "base_lang": "hi",
        "output": "mixed",
        "range": HI_RANGE,
        "other_range": BN_RANGE,
        "source_desc": "Hindi speech possibly code-mixed with English, transcripts originally in Devanagari script",
        "rules": (
            "Convert each Hindi transcript to mixed script: Hindi words stay in Devanagari script, "
            "English-origin words (office, meeting, phone, computer, hospital, patient) must be written "
            "in Latin letters with standard English spelling instead of their Devanagari transliteration. "
            "Keep punctuation. Never add or remove words. "
            "Examples:\n"
            "मैं आज ऑफिस जा रहा हूँ, कल फिर मीटिंग है। -> मैं आज office जा रहा हूँ, कल फिर meeting है।\n"
            "मुझे हॉस्पिटल जाना है। -> मुझे hospital जाना है।"
        ),
    },
}

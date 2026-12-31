#!/usr/bin/env python3
"""Deterministic Bengali -> Romanized Latin transliteration (offline).

Fallback romanizer for when LLM quota is unavailable (gold labels today).
Pipeline per word: English-loanword map -> indic-transliteration KOLKATA
scheme (encodes spoken schwa deletion / vowel quality) -> convention
post-rules from DATA_CONVENTIONS.md (fold diacritics, য->j, ব->b, চ->ch,
drop most word-final inherent 'a'). Labelled rule-based, never "LLM-verified".

Known convention noise vs LLM romanization: word-final inherent vowel
(jabo vs jab), ekhon/ekhana-type finals -- expect a few % CER floor from
convention mismatch alone when this is the gold reference.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lexicon import _EDGE_PUNCT, is_passthrough  # noqa: E402

LOANWORDS = {
    "অফিস": "office", "হাসপাতাল": "hospital", "মিটিং": "meeting", "ফোন": "phone",
    "কম্পিউটার": "computer", "স্কুল": "school", "টিকিট": "ticket", "স্টেশন": "station",
    "বাস": "bus", "ট্রেন": "train", "রেডিও": "radio", "সিনেমা": "cinema",
    "ডাক্তার": "doctor", "পেশেন্ট": "patient", "ইনফরমেশন": "information",
    "ডিপার্টমেন্ট": "department", "ইমিউনিটি": "immunity", "আইসিইউ": "ICU",
    "মাস্টার": "master", "ড্রাইভার": "driver", "এয়ারপোর্ট": "airport",
    "হোটেল": "hotel", "রেস্টুরেন্ট": "restaurant", "ব্যাংক": "bank",
    "পোস্ট": "post", "অফিসার": "officer", "ইঞ্জিনিয়ার": "engineer",
    "কলেজ": "college", "ইউনিভার্সিটি": "university", "হসপিটাল": "hospital",
    "ম্যালেরিয়া": "malaria", "ডেঙ্গু": "dengue", "করোনা": "corona",
    "ভ্যাকসিন": "vaccine", "অপারেশন": "operation", "আইসিউ": "ICU",
}

_FOLD = {
    "ā": "a", "ē": "e", "ō": "o", "ī": "i", "ū": "u", "ṛ": "r", "ṭ": "t",
    "ḍ": "d", "ṇ": "n", "ś": "s", "ṣ": "s", "ḥ": "h", "ṃ": "ng", "ṅ": "ng", "ẏ": "Y",  # Y placeholder: য় stays y (conventions)
    "Ā": "A", "Ē": "E", "Ō": "O",
}

_BENGALI_DIGITS = str.maketrans("\u09e6\u09e7\u09e8\u09e9\u09ea\u09eb\u09ec\u09ed\u09ee\u09ef",
                                "0123456789")


def _fold(text: str) -> str:
    for src, dst in _FOLD.items():
        text = text.replace(src, dst)
    # Strip leftover combining marks (e.g. dot-below U+0324 on র from ড়/য়
    # sequences) when they follow an ASCII letter -- they are diacritic
    # residue, not letters; rejecting the row for them wastes gold data.
    import unicodedata
    out = []
    for ch in text:
        if unicodedata.category(ch) == "Mn" and out and ord(out[-1][-1]) < 128:
            continue
        out.append(ch)
    return "".join(out)


def romanize_word(word: str) -> str:
    from indic_transliteration import sanscript

    word = word.translate(_BENGALI_DIGITS)

    if word in LOANWORDS:
        return LOANWORDS[word]
    # Locative/genitive suffix on a loanword stem: হাসপাতালে -> hospital e
    for suffix, joiner in [("ে", " e"), ("তে", " te"), ("য়", " y")]:
        if word.endswith(suffix) and word[: -len(suffix)] in LOANWORDS:
            return LOANWORDS[word[: -len(suffix)]] + joiner
    out = sanscript.transliterate(word, sanscript.BENGALI, sanscript.KOLKATA)
    out = _fold(out)
    out = out.replace("v", "b")          # ব -> b (KOLKATA writes v)
    out = re.sub(r"c(?!h)", "ch", out)   # চ/ছ -> ch (conventions: both ch)
    out = out.replace("y", "j")          # য -> j (colloquial, per conventions)
    out = out.replace("Y", "y")          # য় -> y (placeholder restored)
    # Bengali schwa deletion before a vowel-signed final syllable, only when
    # an earlier syllable carries a vowel: ajake->ajke, dekhate->dekhte,
    # but habe/khabe keep their first-syllable vowel.
    out = re.sub(r"([aeiouy][bcdfghjklmnpqrstvwxz]h?)a([bcdfghjklmnpqrstvwxz]e)$", r"\1\2", out)
    # Drop most word-final inherent 'a' (amar, bhat, rahul, ekhan);
    # exceptions like jabo/hobe keep a small, documented mismatch.
    if len(out) > 3 and out.endswith("a") and not out.endswith("aa"):
        out = out[:-1]
    return out


def romanize_bn(text: str) -> str:
    text = text.translate(_BENGALI_DIGITS)
    out_tokens = []
    for tok in text.split():
        stripped = tok.strip(_EDGE_PUNCT)
        if is_passthrough(stripped):
            out_tokens.append(tok)
            continue
        pre_len = len(tok) - len(tok.lstrip(_EDGE_PUNCT))
        post_len = len(tok) - len(tok.rstrip(_EDGE_PUNCT)) if stripped else 0
        pre, post = tok[:pre_len], (tok[len(tok) - post_len:] if post_len else "")
        roman = romanize_word(stripped)
        if roman == "hospital e" and post in ("", ",", "."):
            out_tokens.append(f"{pre}hospital e{post}")
        else:
            out_tokens.append(f"{pre}{roman}{post}")
    result = " ".join(out_tokens)
    result = result.replace("।", ".")
    return result


if __name__ == "__main__":
    for line in sys.stdin.read().splitlines():
        if line.strip():
            print(romanize_bn(line.strip()))

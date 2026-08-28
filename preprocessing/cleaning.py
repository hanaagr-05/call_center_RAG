import json
import re
import sys
from pathlib import Path
from typing import Any

from langdetect import detect, LangDetectException

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


# ---------------------------------------------------------------------------
# Classification du statut de l'appel
# ---------------------------------------------------------------------------
def classify_call_status(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return config.CALL_STATUS_EMPTY

    full_text = " ".join(t["text"] for t in turns).lower()
    if len(turns) <= config.VOICEMAIL_MAX_TURNS:
        if any(kw.lower() in full_text for kw in config.VOICEMAIL_KEYWORDS):
            return config.CALL_STATUS_VOICEMAIL

    return config.CALL_STATUS_CONVERSATION


# ---------------------------------------------------------------------------
# Anonymisation PII
# ---------------------------------------------------------------------------
def anonymize_pii(text: str) -> str:
    if not config.ANONYMIZE_PII or not text:
        return text
    for label, pattern in config.PII_PATTERNS.items():
        text = re.sub(pattern, f"[{label}]", text)
    return text


# ---------------------------------------------------------------------------
# Détection de langue (français / anglais / arabe / mixte)
# ---------------------------------------------------------------------------
def _contains_arabic(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if any(lo <= cp <= hi for lo, hi in config.ARABIC_UNICODE_RANGES):
            return True
    return False


def _has_latin_letters(text: str) -> bool:
    return bool(re.search(r"[A-Za-zÀ-ÿ]", text))


def detect_language(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return config.LANG_UNKNOWN

    has_arabic = _contains_arabic(text)
    has_latin = _has_latin_letters(text)

    if has_arabic and has_latin:
        return config.LANG_MIXED
    if has_arabic:
        return config.LANG_ARABIC

    if len(text) < config.MIN_CHARS_FOR_LANGDETECT:
        return config.LANG_UNKNOWN

    try:
        code = detect(text)
    except LangDetectException:
        return config.LANG_UNKNOWN

    if code == "fr":
        return config.LANG_FRENCH
    if code == "en":
        return config.LANG_ENGLISH
    # langdetect confond parfois fr/en avec d'autres langues latines sur
    # des textes courts ou avec beaucoup de noms propres -> on ne force pas
    return config.LANG_UNKNOWN


# ---------------------------------------------------------------------------
# Nettoyage d'un tour / d'un appel
# ---------------------------------------------------------------------------
def clean_turn_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = anonymize_pii(text)
    return text


def clean_call(call: dict[str, Any]) -> dict[str, Any]:
    raw_turns = call.get("turns", [])
    status = classify_call_status(raw_turns)

    cleaned_turns = []
    for t in raw_turns:
        text = clean_turn_text(t["text"])
        if not text:
            continue
        cleaned_turns.append({
            "speaker": t["speaker"],
            "text": text,
            "time": t.get("time"),
            "language": detect_language(text),
        })

    languages_present = sorted({t["language"] for t in cleaned_turns})

    cleaned_call = dict(call)  # conserve tous les champs d'origine (ids, dates...)
    cleaned_call["turns"] = cleaned_turns
    cleaned_call["n_turns"] = len(cleaned_turns)
    cleaned_call["full_text"] = "\n".join(f"{t['speaker']}: {t['text']}" for t in cleaned_turns)
    cleaned_call["call_status"] = status
    cleaned_call["languages_present"] = languages_present
    cleaned_call["is_multilingual"] = len([l for l in languages_present if l != config.LANG_UNKNOWN]) > 1

    return cleaned_call


def clean_all_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [clean_call(c) for c in calls]


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_raw_calls() -> list[dict[str, Any]]:
    path = Path(config.DATA_DIR) / config.CALLS_CACHE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lancez d'abord: python -m database.mysql")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_cleaned_calls(calls: list[dict[str, Any]]) -> Path:
    out_dir = Path(config.DATA_DIR)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / config.CLEANED_CACHE_FILE
    with open(out_path, "w", encoding="utf-8") as f:
        for c in calls:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return out_path


if __name__ == "__main__":
    raw_calls = load_raw_calls()
    cleaned = clean_all_calls(raw_calls)
    out_path = save_cleaned_calls(cleaned)

    n_empty = sum(1 for c in cleaned if c["call_status"] == config.CALL_STATUS_EMPTY)
    n_voicemail = sum(1 for c in cleaned if c["call_status"] == config.CALL_STATUS_VOICEMAIL)
    n_conv = sum(1 for c in cleaned if c["call_status"] == config.CALL_STATUS_CONVERSATION)
    n_multilingual = sum(1 for c in cleaned if c["is_multilingual"])

    print(f"[cleaning] {len(cleaned)} appels traités")
    print(f"[cleaning]   -> {n_conv} conversations exploitables")
    print(f"[cleaning]   -> {n_voicemail} messageries vocales")
    print(f"[cleaning]   -> {n_empty} appels vides (transcript NULL ou [])")
    print(f"[cleaning]   -> {n_multilingual} appels multilingues (>1 langue détectée)")
    print(f"[cleaning] sauvegardés dans {out_path}")
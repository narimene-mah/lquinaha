"""Normalisation multilingue (français / arabe / darija translittérée),
extraction temporelle et embeddings NLP multilingues optionnels.
"""
import os
import re
import unicodedata
from datetime import date, timedelta

import numpy as np

from config import CATEGORIES, COLOR_WORDS, PLACES

_AR = "\u0600-\u06ff"
_AR_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي", "ـ": ""})


def norm(text) -> str:
    t = unicodedata.normalize("NFD", str(text or "").lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = t.translate(_AR_MAP)
    return " ".join(re.sub(rf"[^a-z0-9{_AR}\s]", " ", t).split())


def tokens(text):
    return norm(text).split()


def jaccard(a, b):
    sa, sb = set(tokens(a)), set(tokens(b))
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


COLOR_SYNONYMS = {}
for _canon, _words in COLOR_WORDS.items():
    for _w in _words:
        COLOR_SYNONYMS[norm(_w)] = _canon
COLOR_SYNONYMS.update({
    "marine": "bleu", "bordeaux": "rouge", "argent": "gris",
    "sombre": "noir", "beige": "marron", "grey": "gris",
    "dore": "jaune", "silver": "gris", "gold": "jaune",
})

# Dictionnaire de concepts inter-lingues (FR / AR / Darija -> concept canonique)
_CONCEPT_MAP = dict(COLOR_SYNONYMS)
for _cat, _info in CATEGORIES.items():
    for _alias in _info.get("aliases", []):
        _CONCEPT_MAP[norm(_alias)] = f"cat_{norm(_cat)}"
for _place, _aliases in PLACES.items():
    _canon_p = f"place_{norm(_place).replace(' ', '_')}"
    _CONCEPT_MAP[norm(_place)] = _canon_p
    for _a in _aliases:
        _CONCEPT_MAP[norm(_a)] = _canon_p


def canonical_text(text) -> str:
    """Enrichit le texte normalisé avec des jetons canoniques inter-lingues (FR/AR/Darija)."""
    n = norm(text)
    if not n:
        return ""
    extra = []
    padded = f" {n} "
    for phrase, concept in _CONCEPT_MAP.items():
        if phrase and f" {phrase} " in padded:
            extra.append(concept)
    return (n + " " + " ".join(sorted(set(extra)))).strip()


def find_color(text):
    for tok in tokens(text):
        if tok in COLOR_SYNONYMS:
            return COLOR_SYNONYMS[tok]
    return None


def norm_color(text):
    return find_color(text) or norm(text)


def parse_date(text, today=None):
    """Retourne une date (jamais dans le futur) ou None."""
    today = today or date.today()
    raw, n = str(text or ""), norm(text)
    m = re.search(r"(\d{1,2})[/\-.](\d{1,2})(?:[/\-.](\d{2,4}))?", raw)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        y = (int(y) + 2000 if y and len(y) == 2 else int(y)) if y else today.year
        try:
            res = date(y, mo, d)
            return res if res <= today else None
        except ValueError:
            return None
    if re.search(r"avant hier|قبل البارح|اول امس|قبل يومين", n):
        return today - timedelta(days=2)
    if re.search(r"\bhier\b|البارح|البارحه|امس|barah|lbareh|yesterday", n):
        return today - timedelta(days=1)
    if re.search(r"aujourd hui|\bauj\b|اليوم|ليوم|lyoum|elyoum|today|ce matin|ce soir|l youm", n):
        return today
    m = re.search(r"(\d+)\s*(?:jours?|ايام|يوم|days?)", n)
    if m:
        return today - timedelta(days=int(m.group(1)))
    if re.search(r"semaine|سيمانه|اسبوع", n):
        return today - timedelta(days=7)
    return None


# --- Embeddings NLP multilingues optionnels (SentenceTransformers) ---
_NLP = {"loaded": False, "model": None, "backend": "tfidf-crosslingual"}


def _load_nlp():
    if _NLP["loaded"]:
        return
    _NLP["loaded"] = True
    if os.getenv("LF_NLP", "auto").lower() == "light":
        return
    try:
        from sentence_transformers import SentenceTransformer
        model_name = os.getenv("LF_NLP_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
        _NLP["model"] = SentenceTransformer(model_name)
        _NLP["backend"] = "multilingual-minilm"
    except Exception:
        _NLP["model"] = None
        _NLP["backend"] = "tfidf-crosslingual"


def nlp_backend_name():
    _load_nlp()
    return _NLP["backend"]


def embed_texts(texts):
    """Retourne une matrice (N, D) normalisée si SentenceTransformer est actif, sinon None."""
    _load_nlp()
    if _NLP["model"] is None or not texts:
        return None
    vecs = _NLP["model"].encode([str(t or "") for t in texts], normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)

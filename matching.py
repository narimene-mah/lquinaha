"""Caractéristiques de paires multilingues, moteur de matching ML et explications."""
import difflib
from datetime import date

import joblib
import numpy as np

import config
import db
import vision
from text_utils import canonical_text, embed_texts, jaccard, norm, norm_color, tokens

FEATURES = [
    "cat_match",
    "brand_match",
    "color_match",
    "material_match",
    "text_sim",
    "word_sim",
    "details_sim",
    "nlp_sim",
    "place_sim",
    "date_gap",
    "found_after_lost",
    "has_img",
    "img_sim",
]
WINDOW = 30


def _d(s):
    return date.fromisoformat(str(s)[:10])


def _eq(a, b):
    """1 = identique, 0 = différent, 0.5 = information manquante d'un côté."""
    a, b = norm(a or ""), norm(b or "")
    if not a or not b:
        return 0.5
    if a == b:
        return 1.0
    if difflib.SequenceMatcher(None, a, b).ratio() >= 0.85:
        return 1.0
    return 0.0


def _details_sim(a, b):
    """Similarité interne sur les signes distinctifs privés (0.5 neutre si manquant)."""
    ta = [t for t in tokens(canonical_text(a or "")) if len(t) > 2]
    tb = [t for t in tokens(canonical_text(b or "")) if len(t) > 2]
    if not ta or not tb:
        return 0.5
    hits = sum(1 for x in ta if any(x == y or difflib.SequenceMatcher(None, x, y).ratio() >= 0.82 for y in tb))
    return round(hits / max(len(ta), len(tb)), 4)


def level(score):
    return "fort" if score >= 0.78 else "moyen" if score >= 0.55 else "faible"


class Featurizer:
    def __init__(self, tfidf, word_tfidf=None):
        self.tfidf = tfidf
        self.word_tfidf = word_tfidf

    def prep_many(self, reports):
        texts = [canonical_text(r.get("description", "")) for r in reports]
        mat = self.tfidf.transform(texts)
        wmat = self.word_tfidf.transform(texts) if self.word_tfidf is not None else None
        dense = embed_texts([f"{r.get('description', '')} {r.get('details', '')}".strip() for r in reports])
        out = []
        for i, r in enumerate(reports):
            r = dict(r)
            r["_tv"] = mat[i]
            r["_wv"] = wmat[i] if wmat is not None else None
            r["_nlp"] = dense[i] if dense is not None else None
            r["_emb"] = vision.get_embedding(r.get("image_path"))
            out.append(r)
        return out

    def pair(self, lost, found):
        gap = abs((_d(lost["date"]) - _d(found["date"])).days)
        has = lost["_emb"] is not None and found["_emb"] is not None
        pl, pf = canonical_text(lost.get("place") or ""), canonical_text(found.get("place") or "")
        text_sim = float(lost["_tv"].multiply(found["_tv"]).sum())
        word_sim = (
            float(lost["_wv"].multiply(found["_wv"]).sum())
            if lost.get("_wv") is not None and found.get("_wv") is not None
            else jaccard(canonical_text(lost.get("description", "")), canonical_text(found.get("description", "")))
        )
        nlp_sim = (
            float(np.dot(lost["_nlp"], found["_nlp"]))
            if lost.get("_nlp") is not None and found.get("_nlp") is not None
            else text_sim
        )
        return [
            1.0 if norm(lost["category"]) == norm(found["category"]) else 0.0,
            _eq(lost.get("brand"), found.get("brand")),
            _eq(norm_color(lost.get("color") or ""), norm_color(found.get("color") or "")),
            _eq(lost.get("material"), found.get("material")),
            text_sim,
            word_sim,
            _details_sim(lost.get("details"), found.get("details")),
            nlp_sim,
            1.0 if pl and pl == pf else jaccard(pl, pf),
            min(gap, WINDOW) / WINDOW,
            1.0 if _d(found["date"]) >= _d(lost["date"]) else 0.0,
            1.0 if has else 0.0,
            float(np.dot(lost["_emb"], found["_emb"])) if has else 0.0,
        ]


def explain(f):
    e = [("Même catégorie", "ok") if f["cat_match"] else ("Catégorie différente", "ko")]
    for key, lab in (("brand_match", "Marque"), ("color_match", "Couleur"), ("material_match", "Matière")):
        v = f[key]
        e.append((f"{lab} compatible", "ok") if v == 1 else (f"{lab} non précisée", "warn") if v == 0.5 else (f"{lab} différente", "ko"))
    e.append((f"Similarité textuelle indicative : {f['text_sim']:.0%}", "ok" if f["text_sim"] >= 0.5 else "warn"))
    if f.get("details_sim", 0.5) != 0.5:
        e.append((f"Signes distinctifs (interne) : {f['details_sim']:.0%}", "ok" if f["details_sim"] >= 0.4 else "warn"))
    e.append(("Lieu identique", "ok") if f["place_sim"] == 1 else ("Lieu proche", "warn") if f["place_sim"] > 0 else ("Lieu différent", "ko"))
    e.append((f"Écart de {round(f['date_gap'] * WINDOW)} jour(s)", "ok" if f["date_gap"] <= 5 / WINDOW else "warn"))
    if f["has_img"]:
        e.append((f"Proximité visuelle : {f['img_sim']:.0%}", "ok" if f["img_sim"] >= 0.8 else "warn"))
    return e


class MatchEngine:
    def __init__(self):
        b = joblib.load(config.MODEL_PATH)
        self.model, self.name, self.backend = b["model"], b["name"], b.get("backend")
        self.feat = Featurizer(b["tfidf"], b.get("word_tfidf"))

    def candidates(self, report):
        opp = "found" if report["kind"] == "lost" else "lost"
        d0 = _d(report["date"])
        return [
            r for r in db.fetch_reports(kind=opp, category=report["category"], status="open")
            if r["report_id"] != report.get("report_id") and abs((_d(r["date"]) - d0).days) <= WINDOW
        ]

    def score(self, report, cands, top_k=5, min_score=0.45):
        if not cands:
            return []
        P = self.feat.prep_many([report] + cands)
        rep, cs = P[0], P[1:]
        X = np.array([self.feat.pair(rep, c) if report["kind"] == "lost" else self.feat.pair(c, rep) for c in cs])
        proba = self.model.predict_proba(X)[:, 1]
        vision.flush()
        out = [
            {**db.public_view(c), "score": round(float(p), 3), "level": level(p),
             "explain": explain(dict(zip(FEATURES, x)))}
            for c, p, x in zip(cands, proba, X)
        ]
        out.sort(key=lambda r: -r["score"])
        return [r for r in out if r["score"] >= min_score][:top_k]

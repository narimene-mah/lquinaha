"""Pipeline multi-agents LangGraph : réception → analyse → vision → enregistrement → recherche → matching → assistant."""
import operator
import re
import time
import uuid
from datetime import date
from typing import Annotated, Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph
from PIL import Image

import config
import db
import vision
from config import CATEGORIES
from matching import MatchEngine
from text_utils import find_color, jaccard, norm, parse_date

_E = {"mtime": None, "obj": None}
ALL_BRANDS = sorted({b for c in CATEGORIES.values() for b in c.get("brands", [])})
ALL_MATERIALS = sorted({m for c in CATEGORIES.values() for m in c.get("materials", [])})


def get_engine():
    """Recharge le modèle automatiquement s'il a été ré-entraîné."""
    mt = config.MODEL_PATH.stat().st_mtime
    if _E["obj"] is None or _E["mtime"] != mt:
        _E["obj"], _E["mtime"] = MatchEngine(), mt
    return _E["obj"]


class State(TypedDict, total=False):
    declaration: Dict[str, Any]
    errors: List[str]
    missing_info: List[str]
    report: Dict[str, Any]
    candidates: List[Dict[str, Any]]
    matches: List[Dict[str, Any]]
    message: str
    trace: Annotated[List[Dict[str, Any]], operator.add]


def traced(agent):
    def deco(fn):
        def wrapper(state):
            t = time.perf_counter()
            out = fn(state)
            info = out.pop("_info", "")
            out["trace"] = [{"agent": agent, "info": info, "ms": int((time.perf_counter() - t) * 1000)}]
            return out
        return wrapper
    return deco


def _detect_lang(text):
    if re.search(r"[\u0600-\u06ff]", text or ""):
        return "ar"
    n = norm(text)
    if any(w in n.split() for w in ("l9it", "lqit", "dayaa", "barah", "lyoum", "kahla", "hamra", "zarga", "bztam", "swart")):
        return "dz"
    return "fr"


def _find_in(text, options):
    padded = f" {norm(text)} "
    for o in options:
        if f" {norm(o)} " in padded:
            return o
    return None


def _find_duplicate(d):
    """Détecte un doublon récent (même type, catégorie, alias, date proche et description très similaire)."""
    alias = (d.get("reporter_alias") or "").strip().lower()
    desc = d.get("description") or ""
    day_str = d["date"].isoformat() if hasattr(d["date"], "isoformat") else str(d["date"])[:10]
    try:
        d0 = date.fromisoformat(day_str)
    except ValueError:
        return None
    for r in db.fetch_reports(kind=d.get("kind"), category=d.get("category"), status="open"):
        if alias and alias not in ("web", "chatbot") and (r.get("reporter_alias") or "").strip().lower() != alias:
            continue
        try:
            dr = date.fromisoformat(str(r.get("date"))[:10])
        except ValueError:
            continue
        if abs((dr - d0).days) <= 2 and jaccard(desc, r.get("description", "")) >= 0.78:
            if alias not in ("web", "chatbot") or norm(r.get("place")) == norm(d.get("place")):
                return r["report_id"]
    return None


@traced("📥 Agent de réception")
def reception(state):
    d, errors, missing = state["declaration"], [], []
    if d.get("kind") not in ("lost", "found"):
        errors.append("Type de déclaration inconnu (perdu ou trouvé).")
    if d.get("category") not in CATEGORIES:
        errors.append("Catégorie d'objet inconnue.")
    for f, lab in (("color", "couleur"), ("place", "lieu"), ("date", "date")):
        if not str(d.get(f) or "").strip():
            errors.append(f"Champ obligatoire manquant : {lab}.")
    if d.get("date"):
        day_str = d["date"].isoformat() if hasattr(d["date"], "isoformat") else str(d["date"])[:10]
        try:
            if date.fromisoformat(day_str) > date.today():
                errors.append("La date ne peut pas être dans le futur.")
        except ValueError:
            parsed = parse_date(str(d["date"]))
            if not parsed:
                errors.append("Format de date invalide.")
    desc = (d.get("description") or "").strip()
    if len(desc) < 8:
        errors.append("La description est trop courte (8 caractères minimum).")
    if not errors:
        dup_id = _find_duplicate(d)
        if dup_id:
            errors.append(f"Doublon détecté : une déclaration similaire existe déjà (dossier #{dup_id}).")
    for opt_f, opt_lab in (("brand", "marque"), ("material", "matière"), ("details", "détails distinctifs")):
        if not str(d.get(opt_f) or "").strip():
            missing.append(opt_lab)
    info = "Déclaration valide" if not errors else f"{len(errors)} problème(s) détecté(s)"
    if not errors and missing:
        info += f" · champs optionnels absents : {', '.join(missing)}"
    return {"errors": errors, "missing_info": missing, "_info": info}


@traced("🧠 Agent d'analyse")
def analysis(state):
    d = state["declaration"]
    full_text = f"{d.get('description', '')} {d.get('details', '')}".strip()
    color = find_color(d.get("color")) or find_color(full_text) or norm(d.get("color"))
    brand = (d.get("brand") or "").strip() or (_find_in(full_text, ALL_BRANDS) or "")
    material = (d.get("material") or "").strip().lower() or (_find_in(full_text, ALL_MATERIALS) or "")
    day = d["date"].isoformat() if hasattr(d["date"], "isoformat") else str(d["date"])[:10]
    image_path = d.get("image_path")
    if d.get("image_bytes"):
        import io
        try:
            p = config.IMG_DIR / f"{d['kind']}_{uuid.uuid4().hex[:10]}.jpg"
            Image.open(io.BytesIO(d["image_bytes"])).convert("RGB").save(p, quality=88)
            image_path = config.rel_path(p)
        except Exception:
            image_path = None
    report = dict(
        kind=d["kind"],
        category=d["category"],
        brand=brand,
        color=color,
        material=material,
        place=str(d["place"]).strip(),
        date=day,
        description=str(d["description"]).strip(),
        details=(d.get("details") or "").strip(),
        language=d.get("language") or _detect_lang(full_text),
        image_path=image_path,
        object_uid=None,
        reporter_alias=(d.get("reporter_alias") or "web").strip(),
    )
    kw = [w for w in norm(report["description"]).split() if len(w) > 3][:6]
    return {
        "report": report,
        "_info": f"Langue {report['language']} · couleur « {color} » · mots-clés : {', '.join(kw) or '—'}",
    }


@traced("📷 Agent de vision")
def vision_agent(state):
    r = state["report"]
    if not r.get("image_path"):
        return {"_info": "Aucune photo — comparaison sur le texte uniquement"}
    try:
        img = Image.open(config.abs_path(r["image_path"]))
        _, label = vision.detect_crop(img)
        vision.get_embedding(r["image_path"])
        vision.flush()
        return {"_info": f"Backend {vision.backend_name()} · " + (f"objet détecté par YOLO : {label}" if label else "recadrage automatique sur l'objet")}
    except Exception as exc:
        return {"_info": f"Image ignorée ({type(exc).__name__}) — comparaison textuelle conservée"}


@traced("🗂️ Enregistrement")
def register(state):
    r = dict(state["report"])
    r["report_id"] = db.insert_report(**{k: v for k, v in r.items() if k in db.COLS})
    return {"report": r, "_info": f"Déclaration #{r['report_id']} enregistrée"}


@traced("🔍 Agent de recherche")
def search(state):
    c = get_engine().candidates(state["report"])
    return {"candidates": c, "_info": f"{len(c)} candidat(s) compatible(s) (même catégorie, ±30 jours)"}


@traced("🤖 Agent de matching ML")
def matching(state):
    eng, r = get_engine(), state["report"]
    matches = eng.score(r, state["candidates"])
    for m in matches:
        lost, found = (r["report_id"], m["report_id"]) if r["kind"] == "lost" else (m["report_id"], r["report_id"])
        m["match_id"] = db.insert_match(lost, found, m["score"], m["level"])
    return {"matches": matches, "_info": f"Modèle {eng.name} · {len(matches)} correspondance(s) retenue(s) en interne"}


@traced("💬 Agent assistant")
def assistant(state):
    if state.get("errors"):
        return {
            "message": "Déclaration incomplète ou doublon :\n" + "\n".join(f"- {e}" for e in state["errors"]),
            "_info": "Erreurs expliquées",
        }
    ms = state.get("matches", [])
    if not ms:
        msg = (
            "Votre déclaration a bien été enregistrée. Notre système poursuit la recherche "
            "en arrière-plan. Vous serez averti si une correspondance potentielle est détectée et validée."
        )
        info = "Aucune correspondance potentielle pour le moment"
    else:
        msg = (
            "Votre déclaration a bien été enregistrée. Une ou plusieurs pistes potentielles sont en cours d'examen "
            "par un Officer. Par confidentialité, aucun détail n'est affiché ici ; vous serez contacté uniquement "
            "après validation et double consentement."
        )
        info = f"{len(ms)} correspondance(s) conservée(s) en interne"
    return {"message": msg, "_info": info}


def build_graph():
    g = StateGraph(State)
    for name, fn in (
        ("reception", reception),
        ("analysis", analysis),
        ("vision", vision_agent),
        ("register", register),
        ("search", search),
        ("matching", matching),
        ("assistant", assistant),
    ):
        g.add_node(name, fn)
    g.set_entry_point("reception")
    g.add_conditional_edges("reception", lambda s: "assistant" if s["errors"] else "analysis")
    for a, b in (
        ("analysis", "vision"),
        ("vision", "register"),
        ("register", "search"),
        ("search", "matching"),
        ("matching", "assistant"),
    ):
        g.add_edge(a, b)
    g.add_edge("assistant", END)
    return g.compile()


_GRAPH = None


def run_declaration(declaration):
    """Point d'entrée unique utilisé par l'interface et par le chatbot."""
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    out = _GRAPH.invoke({"declaration": declaration, "trace": []})
    return {
        "report": out.get("report"),
        "matches": out.get("matches", []),
        "errors": out.get("errors", []),
        "message": out.get("message", ""),
        "trace": out.get("trace", []),
    }

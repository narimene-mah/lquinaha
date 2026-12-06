"""Agent conversationnel : collecte adaptative, compréhension FR/AR/Darija, lancement du pipeline et vérification.

L'état est un simple dict (sérialisable) ; `respond(state, texte)` renvoie (état, réponse).
Les détails privés de l'objet trouvé ne sont JAMAIS affichés : ils servent uniquement à noter les réponses.
"""
import difflib

import agents
import db
import llm
from config import CATEGORIES, PLACES
from text_utils import find_color, norm, parse_date, tokens

LOST_W = {
    "perdu", "perdue", "perdus", "perdre", "lost", "ضاع", "ضاعت", "ضيعت", "ضيعتو",
    "راح", "راحت", "تلف", "تلفت", "dayaa", "dayet", "dayaet", "rahet", "raht", "tleft",
}
FOUND_W = {
    "found", "لقيت", "لقيته", "لقيتو", "لقينا", "صبنا", "l9it", "lgit", "lqit", "l9ina",
    "ramasse", "ramassee", "trouve", "trouvee",
}
UNKNOWN = (
    "non", "no", "nsp", "jsp", "aucun", "aucune", "je ne sais pas", "je sais pas",
    "pas de marque", "passer", "skip", "لا", "ما نعرفش", "والو", "ma3labalich", "walo", "walou",
)
STOP = {"les", "des", "une", "avec", "dans", "pour", "mon", "ses", "son", "est", "sur", "que", "qui", "the", "and"}
ORDER = ["category", "color", "place", "date", "brand", "details"]
ALL_BRANDS = sorted({b for c in CATEGORIES.values() for b in c["brands"]})
ALL_MATERIALS = sorted({m for c in CATEGORIES.values() for m in c["materials"]})


def new_state():
    return {
        "stage": "start",
        "kind": None,
        "slots": {},
        "asking": None,
        "asked_slots": [],
        "image_path": None,
        "matches": [],
        "trace": [],
        "report_id": None,
        "target": 0,
        "vq": 0,
        "vscores": [],
        "message": "",
        "history": [],
    }


def greeting():
    return (
        "Bonjour 👋 Je suis l'assistant **لقيناها (Lost & Found AI)**. Dites-moi si vous avez **perdu** ou **trouvé** un objet "
        "(en français, arabe ou darija) — par exemple : « j'ai perdu mon portefeuille marron hier à la cafétéria »."
    )


def is_unknown(text):
    n = norm(text)
    return any(n == u or n.startswith(u + " ") for u in map(norm, UNKNOWN))


def has_word(n, w):
    return f" {norm(w)} " in f" {n} "


def detect_kind(text):
    t = set(tokens(text))
    lost = bool(t & LOST_W)
    found = bool(t & FOUND_W) or any(x.startswith("trouv") for x in t)
    return "lost" if lost and not found else "found" if found and not lost else None


def find_category(text):
    n = norm(text)
    for multi in (True, False):
        for cat, c in CATEGORIES.items():
            for a in c["aliases"]:
                if (" " in norm(a)) == multi and has_word(n, a):
                    return cat
    return None


def find_in(text, options):
    n = norm(text)
    return next((o for o in options if has_word(n, o)), None)


def find_place(text):
    n = norm(text)
    for name, aliases in PLACES.items():
        if has_word(n, name) or any(has_word(n, a) for a in aliases):
            return name
    return None


def absorb(s, text):
    """Extrait les informations du message ; gère les réponses directes et les corrections."""
    sl, ask, n = s["slots"], s["asking"], norm(text)
    newly_added = {}

    found = {
        "category": find_category(text),
        "color": find_color(text),
        "brand": find_in(text, ALL_BRANDS),
        "material": find_in(text, ALL_MATERIALS),
        "place": find_place(text),
    }
    d = parse_date(text)
    found["date"] = d.isoformat() if d else None

    for k, v in llm.extract_slots(text).items():
        if k in found and v and not found[k]:
            found[k] = v
        if k == "kind" and v in ("lost", "found") and not s["kind"]:
            s["kind"] = v

    # Réponse explicite à la question en cours
    if ask in ("brand", "details") and is_unknown(text):
        sl[ask] = ""
    elif ask == "place" and not found["place"] and n:
        sl["place"] = text.strip().title()
        newly_added["place"] = sl["place"]
    elif ask == "details" and n:
        sl["details"] = text.strip()
        newly_added["details"] = "noté"
    elif ask == "brand" and not found["brand"] and n and len(n.split()) <= 3:
        sl["brand"] = text.strip().title()
        newly_added["brand"] = sl["brand"]
    elif ask == "color" and not found["color"] and n and len(n.split()) <= 2:
        sl["color"] = n
        newly_added["color"] = sl["color"]

    # Gère les corrections explicites ("non c'est...", "plutôt...") ou nouveaux champs
    is_correction = any(w in n for w in ("plutot", "en fait", "correction", "pardon", "desole", "non c est"))
    for k, v in found.items():
        if v and (sl.get(k) in (None, "") or is_correction):
            if sl.get(k) != v:
                sl[k] = v
                newly_added[k] = v
    return newly_added


def question(s, slot):
    verb = "perdu" if s["kind"] == "lost" else "trouvé"
    cat = s["slots"].get("category")
    return {
        "category": "De quel type d'objet s'agit-il ? (portefeuille, téléphone, clés, sac, carte étudiant, ordinateur, lunettes, écouteurs)",
        "color": "Quelle est sa **couleur** principale ?",
        "place": f"**Où** l'avez-vous {verb} ? (lieu, quartier, transport…)",
        "date": "**Quand** ? (aujourd'hui, hier, il y a 3 jours, ou jj/mm/aaaa)",
        "brand": "Connaissez-vous la **marque** ? (sinon répondez « non »)",
        "details": CATEGORIES[cat]["ask"] if cat else "Avez-vous des signes distinctifs privés ? (sinon répondez « non »)",
    }[slot]


def compose(s):
    sl = s["slots"]
    fr = CATEGORIES[sl["category"]]["names"][0].capitalize()
    return " ".join(
        x for x in (
            fr,
            sl["color"],
            f"de marque {sl['brand']}" if sl.get("brand") else "",
            f"en {sl['material']}" if sl.get("material") else "",
        ) if x
    )


def verify_score(answer, details):
    a = [t for t in tokens(answer) if len(t) > 2 and t not in STOP]
    d = tokens(details)
    if not a or not d:
        return 0.0
    hit = sum(1 for t in a if any(t == x or difflib.SequenceMatcher(None, t, x).ratio() >= 0.85 for x in d))
    return hit / len(a)


def next_verify_question(s):
    m = s["matches"][s["target"]]
    return CATEGORIES[m["category"]]["verify"][s["vq"]]


def launch(s):
    sl = s["slots"]
    res = agents.run_declaration(dict(
        kind=s["kind"],
        category=sl["category"],
        color=sl["color"],
        brand=sl.get("brand", ""),
        material=sl.get("material", ""),
        place=sl["place"],
        date=sl["date"],
        description=compose(s),
        details=sl.get("details", ""),
        image_path=s["image_path"],
        reporter_alias=s.get("alias") or "chatbot",
    ))
    s["trace"], s["matches"], s["report_id"] = res["trace"], res["matches"], (res["report"] or {}).get("report_id")
    if res["errors"]:
        s["stage"] = "collect"
        return res["message"]
    if not res["matches"]:
        s["stage"] = "done"
        return res["message"]
    if s["kind"] == "found":
        s["stage"] = "done"
        return (
            res["message"]
            + "\n\nMerci d'avoir déclaré cet objet 🙏 Les propriétaires potentiels devront répondre à des "
            "questions de vérification avant qu'un Officer valide la mise en relation."
        )
    s["stage"], s["target"], s["vq"], s["vscores"] = "verify", 0, 0, []
    return (
        res["message"]
        + "\n\nPour aider l'Officer à vérifier votre dossier sans rien révéler de l'objet trouvé, répondez à ces questions :\n\n"
        "**Question 1** — " + next_verify_question(s)
    )


def handle_verify(s, text):
    m = s["matches"][s["target"]]
    details = (db.get_report(m["report_id"]) or {}).get("details", "")
    s["vscores"].append(verify_score(text, details))
    s["vq"] += 1
    if s["vq"] < len(CATEGORIES[m["category"]]["verify"]):
        return f"**Question {s['vq'] + 1}** — {next_verify_question(s)}"
    avg = sum(s["vscores"]) / len(s["vscores"])
    db.set_verification(m["match_id"], avg)
    if avg >= 0.5:
        s["stage"] = "done"
        return (
            "✅ Merci, vos réponses ont été enregistrées pour l'examen par l'**Officer**. "
            "Si la correspondance est validée, vous recevrez une demande de consentement."
        )
    if s["target"] + 1 < len(s["matches"]):
        s["target"], s["vq"], s["vscores"] = s["target"] + 1, 0, []
        return (
            "Merci, j'ai bien noté vos réponses. Question complémentaire pour affiner votre dossier :\n\n"
            f"**Question 1** — {next_verify_question(s)}"
        )
    s["stage"] = "done"
    return "Vos réponses ont été enregistrées. Votre déclaration reste active en base et vous serez notifié si une piste est validée."


def respond(s, text, image_path=None):
    text = (text or "").strip()
    if image_path:
        s["image_path"] = image_path
    if norm(text) in ("nouvelle", "recommencer", "reset", "nouvelle declaration"):
        s.clear()
        s.update(new_state())
        return s, greeting()

    s.setdefault("history", []).append({"role": "user", "content": text})

    if s["stage"] == "verify":
        reply = handle_verify(s, text)
        s["history"].append({"role": "assistant", "content": reply})
        return s, reply

    if s["stage"] == "done":
        reply, mode = llm.mediator_reply(text, history=s["history"][-8:])
        s["llm_mode"] = mode
        out = reply + f"\n\n_{mode}_"
        s["history"].append({"role": "assistant", "content": out})
        return s, out

    if s["stage"] == "photo":
        s["stage"] = "search"
        reply = launch(s)
        s["history"].append({"role": "assistant", "content": reply})
        return s, reply

    if s["kind"] is None:
        s["kind"] = detect_kind(text)

    newly = absorb(s, text)
    s["stage"] = "collect"

    if s["kind"] is None:
        reply = "Avez-vous **perdu** ou **trouvé** un objet ?"
        s["history"].append({"role": "assistant", "content": reply})
        return s, reply

    ack = ""
    if newly:
        summary_items = [str(v) for k, v in newly.items() if k != "details" and v]
        if summary_items:
            ack = f"Bien noté ({', '.join(summary_items)}). "

    for slot in ORDER:
        if s["slots"].get(slot) is None and slot not in s["asked_slots"]:
            s["asking"] = slot
            s["asked_slots"].append(slot)
            reply = ack + question(s, slot)
            s["history"].append({"role": "assistant", "content": reply})
            return s, reply

    # Si un champ obligatoire reste None malgré tout (ex: réponse incomprise), on le redemande proprement
    for slot in ("category", "color", "place", "date"):
        if s["slots"].get(slot) is None:
            s["asking"] = slot
            reply = "Je n'ai pas bien saisi cette information. " + question(s, slot)
            s["history"].append({"role": "assistant", "content": reply})
            return s, reply

    s["asking"] = None
    if s["image_path"]:
        reply = "📷 Photo reçue, je lance l'analyse multi-agent…\n\n" + launch(s)
        s["history"].append({"role": "assistant", "content": reply})
        return s, reply

    s["stage"] = "photo"
    reply = (
        ack
        + "Parfait ! Vous pouvez **joindre une photo** (bouton « 📎 Joindre une photo » ci-dessus) pour améliorer l'analyse, "
        "puis écrire « ok » — ou écrire « non » pour enregistrer sans photo."
    )
    s["history"].append({"role": "assistant", "content": reply})
    return s, reply

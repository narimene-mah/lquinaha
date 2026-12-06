"""Lost & Found AI — interface Streamlit (palette pastel). Lancer : streamlit run app.py"""
import json
import os
import uuid
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

import chatbot
import config
import db
from config import CATEGORIES, COLORS, PALETTE, PLACES

st.set_page_config(page_title="Lost & Found AI", page_icon="🔎", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Poppins', sans-serif !important; }
.stApp { background: linear-gradient(135deg, #39205f 0%, #6f45a6 48%, #b18bd0 100%); background-attachment: fixed; color: #302044; }
[data-testid="stMain"] .block-container { background: rgba(255,255,255,.94); border-radius: 26px; margin-top: 1.1rem; padding: 2rem 2.2rem; box-shadow: 0 18px 55px rgba(25,10,45,.18); }
[data-testid="stSidebar"] { background: rgba(35,18,58,.94) !important; color: white !important; }
[data-testid="stSidebar"] * { color: white !important; }
.stButton > button { border-radius: 14px; border: 0; background: linear-gradient(90deg,#7852b5,#a36cc8); color: white; font-weight: 600; }
.stChatMessage { border-radius: 18px; border: 1px solid #eee5f7; background: #fff !important; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: rgba(255,255,255,.55); backdrop-filter: blur(14px); border-right: 1px solid rgba(255,255,255,.7); }
h1, h2, h3 { color: #3b2a50; letter-spacing: -.01em; }
.hero { background: rgba(255,255,255,.62); backdrop-filter: blur(10px); border-radius: 28px; padding: 2.2rem 2.4rem; margin-bottom: 1.4rem;
        box-shadow: 0 12px 40px rgba(205,180,219,.55); border: 1px solid rgba(255,255,255,.8); }
.hero h1 { font-size: 2.5rem; margin: 0 0 .4rem 0; background: linear-gradient(90deg,#ff7fb0,#8f6fb6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { font-size: 1.05rem; margin: 0; opacity: .85; }
.agent { background: rgba(255,255,255,.7); border-radius: 20px; padding: 1rem; text-align: center; height: 100%;
         box-shadow: 0 6px 20px rgba(162,210,255,.5); border: 1px solid rgba(255,255,255,.8); transition: transform .2s; }
.agent:hover { transform: translateY(-4px); }
.agent .ic { font-size: 1.9rem; } .agent b { display: block; margin: .2rem 0; } .agent span { font-size: .8rem; opacity: .8; }
div[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(255,255,255,.68); border-radius: 22px; border: 1px solid rgba(255,255,255,.85) !important;
        box-shadow: 0 8px 28px rgba(205,180,219,.45); }
div[data-testid="stMetric"] { background: rgba(255,255,255,.7); border-radius: 18px; padding: .8rem 1rem; box-shadow: 0 6px 18px rgba(162,210,255,.45); }
.stButton > button, .stFormSubmitButton > button { background: linear-gradient(90deg,#ffafcc,#cdb4db); color: #3b2a50; border: 0; border-radius: 14px;
        font-weight: 600; padding: .6rem 1.5rem; box-shadow: 0 5px 16px rgba(255,175,204,.65); transition: all .2s; }
.stButton > button:hover, .stFormSubmitButton > button:hover { transform: translateY(-2px); box-shadow: 0 9px 22px rgba(255,175,204,.8); color: #3b2a50; }
[data-testid="stChatMessage"] { background: rgba(255,255,255,.72); border-radius: 20px; padding: .8rem 1rem; margin-bottom: .6rem; box-shadow: 0 4px 14px rgba(189,224,254,.6); }
.chip { display: inline-block; padding: .18rem .7rem; border-radius: 999px; font-size: .78rem; margin: .12rem .2rem .12rem 0; font-weight: 500; }
.chip.ok { background: #a2d2ff; } .chip.warn { background: #ffc8dd; } .chip.ko { background: #e9dff0; text-decoration: line-through; opacity: .8; }
.badge { display: inline-block; padding: .3rem .9rem; border-radius: 999px; font-weight: 600; font-size: .85rem; }
.badge.fort { background: #a2d2ff; } .badge.moyen { background: #ffc8dd; } .badge.faible { background: #cdb4db; }
.step { background: rgba(255,255,255,.65); border-left: 5px solid #ffafcc; border-radius: 12px; padding: .5rem .9rem; margin: .3rem 0; font-size: .9rem; }
.step .ms { float: right; opacity: .55; font-size: .75rem; }
.ph { background: linear-gradient(135deg,#bde0fe,#ffc8dd); border-radius: 18px; height: 120px; display: flex; align-items: center; justify-content: center; font-size: 3rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
ALT_COLORS = ["#cdb4db", "#ff8fb8", "#6fb1f2", "#9b7fc0", "#f29cc0", "#4f9bd9"]


@st.cache_resource(show_spinner=False)
def ensure_ready():
    """Première exécution : génère le dataset puis entraîne et évalue les modèles."""
    if config.DB_PATH.exists() and config.MODEL_PATH.exists():
        db.init_db()
        return True
    import data_gen
    import train
    data_gen.generate()
    train.run(verbose=False)
    return True


def load_report():
    return json.loads(config.REPORT_PATH.read_text()) if config.REPORT_PATH.exists() else None


def load_image(rel):
    if rel and config.abs_path(rel).exists():
        return Image.open(config.abs_path(rel))
    return None


def save_upload(file):
    p = config.IMG_DIR / f"upload_{uuid.uuid4().hex[:10]}.jpg"
    Image.open(file).convert("RGB").save(p, quality=88)
    return config.rel_path(p)


def chips(explain):
    return "".join(f"<span class='chip {s}'>{t}</span>" for t, s in explain)


def match_card(m):
    cat = CATEGORIES.get(m["category"], {})
    with st.container(border=True):
        c1, c2 = st.columns([1, 3])
        img = load_image(m.get("image_path"))
        if img:
            c1.image(img, width="stretch")
        else:
            c1.markdown(f"<div class='ph'>{cat.get('emoji', '📦')}</div>", unsafe_allow_html=True)
        with c2:
            st.markdown(f"**{cat.get('emoji', '')} {m['description']}** &nbsp; "
                        f"<span class='badge {m['level']}'>Confiance {m['level']} · {m['score']:.0%}</span>", unsafe_allow_html=True)
            st.caption(f"Déclaration #{m['report_id']} · {m['place']} · {m['date']}")
            st.progress(min(max(m["score"], 0.0), 1.0))
            st.markdown(chips(m.get("explain", [])), unsafe_allow_html=True)


def show_trace(trace):
    for t in trace:
        st.markdown(f"<div class='step'><b>{t['agent']}</b> — {t['info']}<span class='ms'>{t['ms']} ms</span></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- pages
def page_home():
    st.markdown("<div class='hero'><h1>🔎 Lost & Found AI</h1><p>Un système multi-agents qui aide à retrouver les objets perdus : "
                "analyse du texte, reconnaissance de photos et Machine Learning — avec validation humaine finale.</p></div>", unsafe_allow_html=True)
    s, rep = db.stats(), load_report()
    c = st.columns(4)
    c[0].metric("Objets perdus", s["lost"]); c[1].metric("Objets trouvés", s["found"])
    c[2].metric("Correspondances", s["matches"]); c[3].metric("Modèle retenu", rep["best"]["name"] if rep else "—")
    st.markdown("### Comment ça marche")
    agents_ui = [("📥", "Réception", "Valide la déclaration"), ("🧠", "Analyse", "Normalise couleur, marque, mots-clés"),
                 ("📷", "Vision", "YOLO + embeddings sur la photo"), ("🔍", "Recherche", "Filtre les candidats compatibles"),
                 ("🤖", "Matching ML", "Prédit la probabilité de match"), ("💬", "Assistant", "Dialogue et vérification")]
    for col, (ic, t, d) in zip(st.columns(6), agents_ui):
        col.markdown(f"<div class='agent'><div class='ic'>{ic}</div><b>{t}</b><span>{d}</span></div>", unsafe_allow_html=True)
    st.write("")
    st.info("Le système propose des **correspondances potentielles** : une vérification humaine reste nécessaire avant toute restitution d'objet.")


def render_result(res):
    if res["errors"]:
        st.error(res["message"])
    else:
        st.success(f"Déclaration #{res['report']['report_id']} enregistrée.")
        st.markdown(res["message"])
    with st.expander("🧩 Voir le travail des agents", expanded=False):
        show_trace(res["trace"])
    for m in res["matches"]:
        match_card(m)


def page_declare():
    import agents
    st.header("📝 Déclarer un objet")
    kind_label = st.radio("Je souhaite…", ["Déclarer un objet perdu", "Déclarer un objet trouvé"], horizontal=True)
    left, right = st.columns([3, 2])
    with right:
        st.markdown("##### 📷 Photo (optionnelle)")
        photo = st.file_uploader("Importer une photo", type=["jpg", "jpeg", "png"], key="decl_photo")
        with st.expander("Prendre une photo avec la caméra"):
            cam = st.camera_input("Caméra", key="decl_cam")
        pic = photo or cam
        if pic:
            st.image(pic, width="stretch")
    with left:
        with st.form("declaration"):
            cat = st.selectbox("Type d'objet", list(CATEGORIES), format_func=lambda c: f"{CATEGORIES[c]['emoji']} {c.capitalize()}")
            a, b = st.columns(2)
            color = a.selectbox("Couleur principale", COLORS)
            brand = b.text_input("Marque (si connue)")
            material = a.text_input("Matière (si connue)")
            day = b.date_input("Date", value=date.today(), max_value=date.today())
            place = st.selectbox("Lieu", list(PLACES) + ["Autre"])
            other = st.text_input("Si « Autre », précisez le lieu")
            description = st.text_area("Description visible (aspect, état…)", placeholder="Ex. Portefeuille marron en cuir, légèrement usé")
            details = st.text_area("🔒 Détails privés (contenu, signes distinctifs)",
                                   help="Jamais affichés publiquement : servent uniquement à vérifier le propriétaire.")
            go = st.form_submit_button("Lancer la recherche ✨")
    if go:
        decl = dict(kind="lost" if kind_label.startswith("Déclarer un objet perdu") else "found", category=cat, color=color,
                    brand=brand, material=material, place=other.strip() if place == "Autre" and other.strip() else place,
                    date=day, description=description, details=details, reporter_alias="web",
                    image_bytes=pic.getvalue() if pic else None)
        with st.spinner("Les agents travaillent…"):
            st.session_state["last_result"] = agents.run_declaration(decl)
    if st.session_state.get("last_result"):
        st.divider()
        render_result(st.session_state["last_result"])


def page_assistant():
    st.header("💬 Assistant")
    st.session_state.setdefault("chat", chatbot.new_state())
    st.session_state.setdefault("msgs", [{"role": "assistant", "content": chatbot.greeting()}])
    state = st.session_state["chat"]
    with st.expander("📎 Photo (optionnelle) — pour comparer visuellement l'objet", expanded=False):
        up = st.file_uploader("Importer", type=["jpg", "jpeg", "png"], key="chat_photo")
        if up and st.session_state.get("chat_photo_id") != up.file_id:
            st.session_state["chat_photo_id"] = up.file_id
            state["image_path"] = save_upload(up)
        if state["image_path"]:
            st.image(load_image(state["image_path"]), width=160)
    prompt = st.chat_input("Écrivez ici (français, arabe ou darija)…")
    if prompt:
        st.session_state["msgs"].append({"role": "user", "content": prompt})
        with st.spinner("…"):
            _, reply = chatbot.respond(state, prompt)
        st.session_state["msgs"].append({"role": "assistant", "content": reply})
    for m in st.session_state["msgs"]:
        with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🔎"):
            st.markdown(m["content"])
    if state.get("report_id"):
        st.info("🔒 Les correspondances sont traitées en arrière-plan et ne sont jamais affichées dans l'espace utilisateur.")
        with st.expander("🧩 Statut du traitement"):
            show_trace(state.get("trace", []))
    if st.button("Nouvelle conversation"):
        for k in ("chat", "msgs", "chat_photo_id"):
            st.session_state.pop(k, None)
        st.rerun()


def report_box(title, r):
    with st.container(border=True):
        st.markdown(f"**{title}** · #{r['report_id']}")
        img = load_image(r.get("image_path"))
        if img:
            st.image(img, width=140)
        st.caption(f"{CATEGORIES[r['category']]['emoji']} {r['description']} — {r['place']}, {r['date']}")
        st.markdown(f"🔒 *Détails privés :* {r.get('details') or '—'}")


def page_admin():
    import train
    st.header("🛡️ Administration — validation humaine")
    if not st.session_state.get("admin"):
        pw = st.text_input("Mot de passe administrateur", type="password")
        if st.button("Se connecter"):
            if pw == os.getenv("LF_ADMIN_PASSWORD", "admin"):
                st.session_state["admin"] = True
                st.rerun()
            else:
                st.error("Mot de passe incorrect.")
        st.caption("Par défaut : « admin » (modifiable avec la variable d'environnement LF_ADMIN_PASSWORD).")
        return
    s = db.stats()
    c = st.columns(3)
    c[0].metric("À valider", s["pending"]); c[1].metric("Confirmées", s["confirmed"]); c[2].metric("Correspondances", s["matches"])
    rows = db.pending_matches()
    if not rows:
        st.info("Aucune correspondance en attente. Faites une déclaration pour en générer.")
    for r in rows[:30]:
        with st.container(border=True):
            v = r["verification"]
            st.markdown(f"**Correspondance #{r['match_id']}** — score ML {r['score']:.0%} · niveau {r['level']} · "
                        + (f"vérification chatbot {v:.0%}" if v is not None else "pas de vérification chatbot"))
            a, b = st.columns(2)
            with a: report_box("Perdu", r["lost"])
            with b: report_box("Trouvé", r["found"])
            x, y, _ = st.columns([1, 1, 4])
            if x.button("✅ Confirmer", key=f"ok{r['match_id']}"):
                db.set_match_status(r["match_id"], "confirmed"); st.rerun()
            if y.button("❌ Rejeter", key=f"ko{r['match_id']}"):
                db.set_match_status(r["match_id"], "rejected"); st.rerun()
    st.divider()
    st.markdown("##### 🔁 Boucle de feedback")
    st.caption("Les confirmations et rejets deviennent de nouveaux exemples d'entraînement.")
    if st.button("Ré-entraîner avec le feedback"):
        with st.spinner("Entraînement en cours (≈ 1 minute)…"):
            train.run(verbose=False)
        st.success("Modèle ré-entraîné et rechargé automatiquement.")


def page_eval():
    st.header("📊 Évaluation du modèle")
    rep = load_report()
    if not rep:
        st.warning("Aucun rapport d'évaluation : lancez `python train.py`.")
        return
    d = rep["dataset"]
    c = st.columns(4)
    c[0].metric("Déclarations", d["reports"]); c[1].metric("Paires d'entraînement", d["pairs"])
    c[2].metric("Paires positives", d["positives"]); c[3].metric("Backend vision", rep["backend"])
    st.caption(f"Validation croisée à 5 plis **par groupe** (un même objet n'est jamais à la fois en entraînement et en test) · "
               f"hyperparamètres réglés par GridSearch · rapport généré le {rep['generated_at']}. "
               "⚠️ Données **synthétiques** : les scores sont optimistes par rapport à des déclarations réelles.")
    df = pd.DataFrame(rep["models"]).drop(columns=["params"]).set_index("name")
    st.dataframe(df.style.highlight_max(axis=0, color="#ffc8dd").format("{:.3f}"), width="stretch")
    st.success(f"Modèle retenu : **{rep['best']['name']}** (meilleur MRR) — hyperparamètres : {rep['best']['params'] or 'par défaut'}")
    long = df[["f1", "pr_auc", "top1", "mrr"]].reset_index().melt("name", var_name="métrique", value_name="valeur")
    st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("name:N", title=None, axis=alt.Axis(labelAngle=-20)), y=alt.Y("valeur:Q", scale=alt.Scale(domain=[0, 1])),
        xOffset="métrique:N", color=alt.Color("métrique:N", scale=alt.Scale(range=ALT_COLORS[1:5]))).properties(height=320),
        width="stretch")
    a, b = st.columns(2)
    roc = pd.DataFrame([{"modèle": n, "fpr": f, "tpr": t} for n, v in rep["roc"].items() for f, t in zip(v["fpr"], v["tpr"])])
    a.markdown("##### Courbes ROC")
    a.altair_chart(alt.Chart(roc).mark_line(strokeWidth=3).encode(x="fpr:Q", y="tpr:Q", color=alt.Color("modèle:N", scale=alt.Scale(range=ALT_COLORS))).properties(height=300), width="stretch")
    imp = pd.DataFrame({"variable": list(rep["best"]["importance"]), "importance": list(rep["best"]["importance"].values())})
    b.markdown("##### Importance des variables (permutation)")
    b.altair_chart(alt.Chart(imp).mark_bar(color=PALETTE["blush"], cornerRadiusEnd=6).encode(x="importance:Q", y=alt.Y("variable:N", sort="-x")).properties(height=300), width="stretch")
    (tn, fp), (fn, tp) = rep["best"]["confusion"]
    cm = pd.DataFrame([{"réel": r, "prédit": p, "n": n} for r, p, n in (("Non-match", "Non-match", tn), ("Non-match", "Match", fp), ("Match", "Non-match", fn), ("Match", "Match", tp))])
    st.markdown("##### Matrice de confusion (meilleur modèle, seuil 0,5)")
    base = alt.Chart(cm).encode(x="prédit:N", y="réel:N")
    st.altair_chart(base.mark_rect(cornerRadius=8).encode(color=alt.Color("n:Q", scale=alt.Scale(range=["#e8f2fe", "#ff8fb8"]), legend=None))
                    + base.mark_text(fontSize=22, fontWeight="bold", color="#3b2a50").encode(text="n:Q"), width="stretch")


PAGES = {"🏠 Accueil": page_home, "📝 Déclarer un objet": page_declare, "💬 Assistant": page_assistant,
         "🛡️ Administration": page_admin, "📊 Évaluation du modèle": page_eval}

with st.sidebar:
    st.markdown("## 🔎 Lost & Found AI")
    choice = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.caption("Multi-agents · LangGraph · Scikit-learn · Vision")

with st.spinner("Première exécution : génération du dataset et entraînement des modèles (≈ 1 minute)…"):
    ensure_ready()
PAGES[choice]()

# 🔎 لقيناها (Liqinaha) — Lost & Found Multi-Agent AI

Plateforme intelligente et confidentielle de déclarations d'objets perdus/trouvés combinant un **workflow multi-agents (LangGraph)**, du **Machine Learning (Scikit-learn)**, de la **vision par ordinateur**, un **assistant conversationnel multilingue (FR / AR / Darija)** et un système de **mise en relation par email avec double consentement**.

---

## Architecture & Technologies utilisées

### Backend & Serveur Web
- **Python 3.12** & **HTTP Server (`http.server.ThreadingHTTPServer`)** (`server.py`) : serveur web et API REST JSON sans dépendance externe.
- **SQLite (`sqlite3`)** (`db.py`) : persistance locale (`data/lostfound.db`) des déclarations (`reports`), correspondances (`matches`), consentements sécurisés (`match_consents`), conversations (`conversations`, `messages`), notifications (`notifications`) et journaux d'emails (`email_logs`).

### Frontend (Nouvelle Interface)
- **HTML5 / Vanilla JavaScript** (`web/index.html`, `web/app.js`)
- **Tailwind CSS** (CDN) avec thème clair/sombre (`darkMode: 'class'`), effet *Glassmorphism* et typographie calligraphique arabe (**Google Fonts** : `Aref Ruqaa`, `Amiri`, `Inter`, `JetBrains Mono`).
- **HTML5 Canvas** : animation d'arrière-plan (`ai-energy-canvas`).
- *(L'ancienne interface **Streamlit** + **Altair** reste conservée dans `app.py` à titre de secours.)*

### Intelligence Artificielle, Multi-Agents & NLP
- **LangGraph (`langgraph`)** (`agents.py`) : graphe d'orchestration à 7 agents (`réception → analyse → vision → enregistrement → recherche → matching → assistant`).
- **Scikit-learn (`scikit-learn`)**, **NumPy**, **Pandas**, **Joblib** (`train.py`, `matching.py`) :
  - 6 algorithmes comparés par validation croisée groupée (`GroupKFold`, `GridSearchCV`) : **Logistic Regression**, **KNN**, **SVM (RBF calibré)**, **MLP**, **Random Forest**, **Gradient Boosting (`HistGradientBoostingClassifier`)**.
  - Métriques : Precision, Recall, F1-score, ROC-AUC, PR-AUC, Top-1, Top-3, MRR et importance par permutation.
- **NLP Multilingue (FR / AR / Darija)** (`text_utils.py`, `config.py`) :
  - Double vectorisation **TF-IDF** (n-grammes de caractères + mots) avec projection de concepts inter-lingues (`canonical_text`).
  - Support optionnel d'embeddings denses multilingues via **SentenceTransformers** (`paraphrase-multilingual-MiniLM-L12-v2`).

### Vision par ordinateur
- **Pillow (`PIL`)** (`vision.py`) : traitement d'images et descripteur visuel léger par défaut (histogramme de couleurs + grille spatiale).
- Optionnel : **YOLOv8 (`ultralytics`)** pour la détection/recadrage d'objets et **CLIP (`torch`, `transformers`)** pour les embeddings visuels.

### Assistant Conversationnel & APIs LLM (Optionnelles)
- Moteur adaptatif local FR/AR/Darija (`chatbot.py`) avec fallback Python (`llm.py`).
- Connecteurs API LLM optionnels (activables via `.env`) :
  - **Ollama** (`OLLAMA_URL`, modèle par défaut `qwen2.5:3b`)
  - **Google Gemini** (`google-genai`, `GEMINI_API_KEY`)
  - **OpenAI** (`openai`, `OPENAI_API_KEY`)
  - **Anthropic Claude** (`anthropic`, `ANTHROPIC_API_KEY`)

### Notifications & Sécurité Email
- **SMTP (`smtplib`, `email.message`)** (`mailer.py`) : envoi d'emails transactionnels sécurisés avec jetons uniques (`secrets.token_urlsafe`), prévention des doublons et journalisation (`data/email_outbox.log` si SMTP non configuré).

---

## Améliorations apportées

1. **Refonte complète de l'interface** : intégration du design *لقيناها* (onglets Perdu / Trouvé / Admin Officer, Assistant IA, Notifications & Consentement, Modèles & Stats) avec protection stricte **Zero-Leak**.
2. **Machine Learning & NLP améliorés** :
   - Passage à **13 features** de comparaison (ajout de `word_sim`, `details_sim` interne sur les signes distinctifs, et `nlp_sim`).
   - Normalisation arabe/darija enrichie, négatifs difficiles pour réduire les faux positifs et hyperparamètres optimisés sur les 6 modèles.
   - Les scores IA sont présentés comme des **indices indicatifs non certifiés**.
3. **Agents & Chatbot plus intelligents** :
   - Détection automatique des **doublons** à la réception et reconnaissance des champs manquants.
   - Extraction contextuelle (couleur, marque, matière, langue) depuis le texte libre.
   - Chatbot FR/AR/Darija sans questions répétitives, avec accusés de réception contextuels et gestion des corrections.
4. **Workflow complet de mise en relation par email** :
   - Validation humaine par l'**Officer** → envoi d'emails individuels avec liens sécurisés Accepter/Refuser → partage des coordonnées **uniquement après double consentement explicite** → suivi post-échange (*« L'objet a-t-il été récupéré ? »*).

---

## Endpoints API internes (`server.py`)
- `GET /api/meta` : catégories, couleurs, lieux, statistiques et meilleur modèle.
- `POST /api/declarations` : exécution du pipeline LangGraph (réponse Zero-Leak).
- `POST /api/chat` : conversation multi-tours avec l'assistant.
- `GET /api/notifications` & `POST /api/consents` : alertes et consentement utilisateur.
- `GET|POST /api/consent-link` & `POST /api/recovery-link` : validation sécurisée par jeton email.
- `POST /api/admin/login`, `POST /api/admin/logout`, `GET /api/admin/matches`, `POST /api/admin/matches/<id>/decision`, `POST /api/admin/retrain` : supervision Officer.
- `GET /api/evaluation` : rapport d'évaluation des 6 modèles (`models/report.json`).

---

## Installation & Lancement

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Copier `.env.example` vers `.env` et configurer :
- `LF_ADMIN_PASSWORD` (mot de passe Officer, `admin` par défaut)
- `APP_BASE_URL` (ex: `http://127.0.0.1:8501`)
- `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`, `SMTP_USE_TLS` (pour l'envoi réel d'emails)
- Optionnel : `LF_LLM_PROVIDER` et clé API LLM correspondante.

Lancer l'application :
```bash
python server.py
```
Ouvrir ensuite `http://127.0.0.1:8501` dans le navigateur *(l'ancienne interface Streamlit reste accessible via `streamlit run app.py`)*.

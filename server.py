"""Serveur web HTTP + API JSON pour Lost & Found AI (لقيناها).

Sert l'interface HTML/Tailwind/JS (`web/`) et connecte toutes les routes aux
modules existants (`agents`, `chatbot`, `db`, `train`, `config`, `vision`, `matching`)
sans aucune dépendance externe supplémentaire.

Lancement : python server.py
"""
import base64
import io
import json
import mimetypes
import os
import re
import secrets
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

import agents
import chatbot
import config
import db
import mailer
import train

WEB_DIR = config.BASE / "web"
ADMIN_TOKENS = set()
CHAT_SESSIONS = {}


def ensure_ready():
    """Initialise la base SQLite et génère/entraîne les modèles si absents."""
    if config.DB_PATH.exists() and config.MODEL_PATH.exists():
        db.init_db()
        return
    import data_gen
    data_gen.generate()
    train.run(verbose=False)


def _decode_image_bytes(b64_str):
    if not b64_str:
        return None
    if "," in b64_str and b64_str.startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    return base64.b64decode(b64_str)


def _save_upload_bytes(raw_bytes):
    p = config.IMG_DIR / f"upload_{uuid.uuid4().hex[:10]}.jpg"
    Image.open(io.BytesIO(raw_bytes)).convert("RGB").save(p, quality=88)
    return config.rel_path(p)


def _load_report_json():
    if config.REPORT_PATH.exists():
        raw = config.REPORT_PATH.read_bytes()
        for enc in ("utf-8", "cp1252", "latin-1"):
            try:
                return json.loads(raw.decode(enc))
            except UnicodeDecodeError:
                continue
    return None


def _user_consents_for_alias(alias):
    """Retourne les correspondances validées par l'Officer impliquant cet alias (vue publique uniquement)."""
    if not alias:
        return []
    with db.conn() as c:
        rows = c.execute(
            """
            SELECT m.match_id, m.score, m.level, m.status,
                   rl.report_id AS lost_id, rl.category AS lost_cat, rl.description AS lost_desc,
                   rl.place AS lost_place, rl.date AS lost_date, rl.reporter_alias AS lost_alias,
                   rf.report_id AS found_id, rf.category AS found_cat, rf.description AS found_desc,
                   rf.place AS found_place, rf.date AS found_date, rf.reporter_alias AS found_alias
            FROM matches m
            JOIN reports rl ON rl.report_id = m.lost_id
            JOIN reports rf ON rf.report_id = m.found_id
            JOIN match_consents mc ON mc.match_id = m.match_id
            WHERE (rl.reporter_alias = ? OR rf.reporter_alias = ?)
            GROUP BY m.match_id
            ORDER BY m.created_at DESC
            """,
            (alias, alias),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            cons = c.execute(
                "SELECT side, decision, recovery_status, recovery_token FROM match_consents WHERE match_id=?",
                (d["match_id"],),
            ).fetchall()
            decisions = {x["side"]: x["decision"] for x in cons}
            rec_info = {x["side"]: dict(x) for x in cons}
            side = "lost" if d["lost_alias"] == alias else "found"
            other_side = "found" if side == "lost" else "lost"
            other_desc = d["found_desc"] if side == "lost" else d["lost_desc"]
            other_place = d["found_place"] if side == "lost" else d["lost_place"]
            other_date = d["found_date"] if side == "lost" else d["lost_date"]
            both_ok = decisions.get("lost") == "accepted" and decisions.get("found") == "accepted"
            other_contact = (d["found_alias"] if side == "lost" else d["lost_alias"]) if both_ok else None
            out.append({
                "match_id": d["match_id"],
                "side": side,
                "score": d["score"],
                "level": d["level"],
                "status": d["status"],
                "my_decision": decisions.get(side, "pending"),
                "other_decision": decisions.get(other_side, "pending"),
                "other_summary": f"{other_desc} — {other_place} ({other_date})",
                "other_contact": other_contact,
                "recovery_status": rec_info.get(side, {}).get("recovery_status", "pending"),
                "recovery_token": rec_info.get(side, {}).get("recovery_token") if both_ok else None,
            })
        return out


class LostFoundHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Logs concis
        print(f"[HTTP] {self.address_string()} - {fmt % args}")

    def _send_json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path):
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not Found")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8" if str(path).endswith((".html", ".js", ".css")) else (ctype or "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _is_admin(self, qs=None):
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and auth[7:].strip() in ADMIN_TOKENS:
            return True
        if qs and (qs.get("token") or [""])[0].strip() in ADMIN_TOKENS:
            return True
        return False

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            return self._send_file(WEB_DIR / "index.html")
        if path == "/app.js":
            return self._send_file(WEB_DIR / "app.js")
        if path.startswith("/data/images/") or path.startswith("/images/"):
            qs = parse_qs(parsed.query)
            if not self._is_admin(qs):
                return self._send_json(403, {"error": "Accès réservé à l'Officer."})
            rel = path.split("/images/", 1)[1]
            target = (config.IMG_DIR / rel).resolve()
            if not str(target).startswith(str(config.IMG_DIR.resolve())):
                return self._send_json(403, {"error": "Chemin invalide."})
            return self._send_file(target)

        if path == "/api/meta":
            rep = _load_report_json()
            cats = {
                k: {
                    "emoji": v["emoji"],
                    "label": k.capitalize(),
                    "brands": v["brands"],
                    "materials": v["materials"],
                }
                for k, v in config.CATEGORIES.items()
            }
            return self._send_json(200, {
                "categories": cats,
                "colors": config.COLORS,
                "places": list(config.PLACES.keys()),
                "stats": db.stats(),
                "best_model": rep["best"]["name"] if rep else "—",
            })

        if path == "/api/evaluation":
            rep = _load_report_json()
            if not rep:
                return self._send_json(404, {"error": "Aucun rapport d'évaluation disponible."})
            return self._send_json(200, {"report": rep, "stats": db.stats()})

        if path == "/api/notifications":
            qs = parse_qs(parsed.query)
            alias = (qs.get("alias") or [""])[0].strip()
            if not alias:
                return self._send_json(400, {"error": "Alias requis."})
            return self._send_json(200, {
                "alias": alias,
                "notifications": db.get_notifications(alias),
                "consents": _user_consents_for_alias(alias),
            })

        if path == "/api/consent-link":
            qs = parse_qs(parsed.query)
            token = (qs.get("token") or [""])[0].strip()
            info = db.get_consent_by_token(token)
            if not info:
                return self._send_json(404, {"error": "Lien de consentement invalide ou expiré."})
            return self._send_json(200, {
                "match_id": info["match_id"],
                "side": info["side"],
                "decision": info["decision"],
                "match_status": info["match_status"],
            })

        if path == "/api/admin/matches":
            if not self._is_admin():
                return self._send_json(401, {"error": "Authentification Officer requise."})
            rows = db.pending_matches()
            return self._send_json(200, {"stats": db.stats(), "matches": rows[:50]})

        return self._send_json(404, {"error": "Route introuvable."})

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json()
        except Exception:
            return self._send_json(400, {"error": "Corps JSON invalide."})

        if path == "/api/declarations":
            try:
                img_bytes = _decode_image_bytes(body.get("image_base64"))
            except Exception:
                return self._send_json(400, {"error": "Image encodée invalide."})

            decl = {
                "kind": body.get("kind"),
                "category": body.get("category"),
                "color": body.get("color"),
                "brand": body.get("brand", ""),
                "material": body.get("material", ""),
                "place": body.get("place"),
                "date": body.get("date"),
                "description": body.get("description", ""),
                "details": body.get("details", ""),
                "reporter_alias": (body.get("reporter_alias") or "web").strip(),
                "image_bytes": img_bytes,
            }
            res = agents.run_declaration(decl)
            if res["errors"]:
                return self._send_json(422, {
                    "ok": False,
                    "errors": res["errors"],
                    "message": res["message"],
                    "trace": res["trace"],
                })
            rid = res["report"]["report_id"]
            # Zero-Leak : ne jamais exposer les correspondances dans la réponse utilisateur
            return self._send_json(200, {
                "ok": True,
                "report_id": rid,
                "tracking_id": f"LQN-{rid:04d}-AI",
                "message": res["message"],
                "trace": res["trace"],
                "matches_queued": len(res.get("matches", [])),
            })

        if path == "/api/chat":
            sid = body.get("session_id") or uuid.uuid4().hex
            if body.get("reset") or sid not in CHAT_SESSIONS:
                CHAT_SESSIONS[sid] = chatbot.new_state()
                if body.get("reset") or not body.get("message"):
                    return self._send_json(200, {
                        "session_id": sid,
                        "reply": chatbot.greeting(),
                        "stage": CHAT_SESSIONS[sid]["stage"],
                        "report_id": None,
                        "trace": [],
                    })

            state = CHAT_SESSIONS[sid]
            image_path = None
            if body.get("image_base64"):
                try:
                    raw = _decode_image_bytes(body.get("image_base64"))
                    image_path = _save_upload_bytes(raw)
                except Exception:
                    return self._send_json(400, {"error": "Image encodée invalide."})

            _, reply = chatbot.respond(state, body.get("message", ""), image_path=image_path)
            return self._send_json(200, {
                "session_id": sid,
                "reply": reply,
                "stage": state.get("stage"),
                "report_id": state.get("report_id"),
                "trace": state.get("trace", []),
            })

        if path == "/api/consents":
            match_id = body.get("match_id")
            side = body.get("side")
            decision = body.get("decision")
            alias = (body.get("alias") or "").strip()
            if not match_id or not alias:
                return self._send_json(400, {"error": "match_id et alias requis."})
            with db.conn() as c:
                row = c.execute("SELECT lost_id, found_id FROM matches WHERE match_id=?", (match_id,)).fetchone()
            if not row:
                return self._send_json(404, {"error": "Correspondance introuvable."})
            rep = db.get_report(row["lost_id"] if side == "lost" else row["found_id"])
            if not rep or rep.get("reporter_alias") != alias:
                return self._send_json(403, {"error": "Alias non autorisé pour ce dossier."})
            try:
                status = db.record_consent(int(match_id), side, decision)
            except ValueError as exc:
                return self._send_json(400, {"error": str(exc)})
            if status == "both_accepted":
                mailer.send_mutual_contact_and_recovery(int(match_id))
                lost_rep = db.get_report(row["lost_id"])
                found_rep = db.get_report(row["found_id"])
                if lost_rep and lost_rep.get("reporter_alias"):
                    db.add_notification(
                        lost_rep["reporter_alias"],
                        int(match_id),
                        f"Double consentement validé pour le match #{match_id}. Contact : {found_rep.get('reporter_alias') if found_rep else '—'}",
                    )
                if found_rep and found_rep.get("reporter_alias"):
                    db.add_notification(
                        found_rep["reporter_alias"],
                        int(match_id),
                        f"Double consentement validé pour le match #{match_id}. Contact : {lost_rep.get('reporter_alias') if lost_rep else '—'}",
                    )
            return self._send_json(200, {"ok": True, "status": status})

        if path == "/api/consent-link":
            token = (body.get("token") or "").strip()
            decision = body.get("decision")
            if not token or decision not in ("accepted", "rejected"):
                return self._send_json(400, {"error": "Jeton ou décision invalide."})
            status, match_id, side = db.record_consent_by_token(token, decision)
            if not status:
                return self._send_json(404, {"error": "Lien de consentement invalide."})
            other_contact = None
            if status == "both_accepted":
                mailer.send_mutual_contact_and_recovery(match_id)
                with db.conn() as c:
                    row = c.execute("SELECT lost_id, found_id FROM matches WHERE match_id=?", (match_id,)).fetchone()
                if row:
                    other_rep = db.get_report(row["found_id"] if side == "lost" else row["lost_id"])
                    other_contact = other_rep.get("reporter_alias") if other_rep else None
                    for r_id, other_id in ((row["lost_id"], row["found_id"]), (row["found_id"], row["lost_id"])):
                        r_mine = db.get_report(r_id)
                        r_other = db.get_report(other_id)
                        if r_mine and r_mine.get("reporter_alias"):
                            db.add_notification(
                                r_mine["reporter_alias"],
                                match_id,
                                f"Double consentement validé pour le match #{match_id}. Contact : {r_other.get('reporter_alias') if r_other else '—'}",
                            )
            return self._send_json(200, {"ok": True, "status": status, "match_id": match_id, "other_contact": other_contact})

        if path == "/api/recovery-link":
            token = (body.get("token") or "").strip()
            recovered = bool(body.get("recovered"))
            res = db.record_recovery_by_token(token, recovered)
            if not res:
                return self._send_json(404, {"error": "Lien de suivi invalide."})
            return self._send_json(200, {"ok": True, **res})

        if path == "/api/admin/login":
            expected = os.getenv("LF_ADMIN_PASSWORD", "admin")
            pwd = body.get("password", "")
            if pwd == expected:
                token = secrets.token_urlsafe(24)
                ADMIN_TOKENS.add(token)
                return self._send_json(200, {"ok": True, "token": token})
            return self._send_json(401, {"ok": False, "error": "Mot de passe Officer incorrect."})

        if path == "/api/admin/logout":
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                ADMIN_TOKENS.discard(auth[7:].strip())
            return self._send_json(200, {"ok": True})

        m = re.match(r"^/api/admin/matches/(\d+)/decision$", path)
        if m:
            if not self._is_admin():
                return self._send_json(401, {"error": "Authentification Officer requise."})
            match_id = int(m.group(1))
            decision = body.get("decision")
            if decision not in ("confirmed", "rejected"):
                return self._send_json(400, {"error": "Décision invalide."})
            db.set_match_status(match_id, decision)
            email_results = []
            if decision == "confirmed":
                db.initialize_match_consents(match_id)
                email_results = mailer.send_consent_requests(match_id)
                with db.conn() as c:
                    row = c.execute("SELECT lost_id, found_id FROM matches WHERE match_id=?", (match_id,)).fetchone()
                if row:
                    lost_rep = db.get_report(row["lost_id"])
                    found_rep = db.get_report(row["found_id"])
                    if lost_rep and lost_rep.get("reporter_alias"):
                        db.add_notification(
                            lost_rep["reporter_alias"],
                            match_id,
                            f"Un Officer a validé une correspondance potentielle (#{match_id}) pour votre objet perdu. Votre consentement est requis.",
                        )
                    if found_rep and found_rep.get("reporter_alias"):
                        db.add_notification(
                            found_rep["reporter_alias"],
                            match_id,
                            f"Un Officer a validé une correspondance potentielle (#{match_id}) pour l'objet trouvé. Votre consentement est requis.",
                        )
            return self._send_json(200, {"ok": True, "match_id": match_id, "decision": decision, "emails": email_results})

        if path == "/api/admin/retrain":
            if not self._is_admin():
                return self._send_json(401, {"error": "Authentification Officer requise."})
            train.run(verbose=False)
            rep = _load_report_json()
            return self._send_json(200, {"ok": True, "best": rep["best"] if rep else None})

        return self._send_json(404, {"error": "Route introuvable."})


def main():
    ensure_ready()
    host = os.getenv("LF_HOST", "127.0.0.1")
    port = int(os.getenv("LF_PORT", "8501"))
    srv = ThreadingHTTPServer((host, port), LostFoundHandler)
    print(f"Lost & Found AI (لقيناها) prêt sur http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.")
        srv.server_close()


if __name__ == "__main__":
    main()

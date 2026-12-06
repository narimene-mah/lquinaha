"""Service d'envoi d'emails sécurisé (SMTP) pour le workflow de consentement mutuel et suivi de récupération."""
import os
import re
import smtplib
import time
from email.message import EmailMessage

import config
import db

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
OUTBOX_LOG = config.DATA_DIR / "email_outbox.log"


def is_email(val: str) -> bool:
    return bool(val and EMAIL_RE.match(val.strip()))


def base_url() -> str:
    return os.getenv("APP_BASE_URL", "http://127.0.0.1:8501").rstrip("/")


def smtp_configured() -> bool:
    return bool(os.getenv("SMTP_HOST", "").strip())


def send_email(to_addr: str, subject: str, text_body: str, html_body: str = None, match_id: int = None, email_type: str = "general"):
    """Envoie un email avec prévention des doublons, gestion d'erreurs et journalisation."""
    to_addr = (to_addr or "").strip()
    if not to_addr:
        return {"ok": False, "error": "Destinataire manquant."}
    if match_id is not None and db.was_email_sent(to_addr, match_id, email_type):
        return {"ok": True, "skipped": True, "reason": "already_sent"}

    if not is_email(to_addr):
        db.log_email(to_addr, match_id, email_type, "skipped_not_email", "Identifiant non-email")
        return {"ok": False, "skipped": True, "reason": "not_an_email"}

    if not smtp_configured():
        entry = (
            f"=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] TO: {to_addr} | TYPE: {email_type} | SUBJECT: {subject} ===\n"
            f"{text_body}\n\n"
        )
        with open(OUTBOX_LOG, "a", encoding="utf-8") as f:
            f.write(entry)
        db.log_email(to_addr, match_id, email_type, "queued_no_smtp", "SMTP_HOST non configuré")
        return {"ok": True, "queued": True, "reason": "smtp_not_configured"}

    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    sender = os.getenv("SMTP_FROM", user or "noreply@liqinaha.local").strip()
    use_tls = os.getenv("SMTP_USE_TLS", "true").strip().lower() in ("1", "true", "yes")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to_addr
    msg.set_content(text_body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=15) as srv:
                if user and password:
                    srv.login(user, password)
                srv.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=15) as srv:
                if use_tls:
                    srv.starttls()
                if user and password:
                    srv.login(user, password)
                srv.send_message(msg)
        db.log_email(to_addr, match_id, email_type, "sent")
        return {"ok": True, "sent": True}
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        db.log_email(to_addr, match_id, email_type, "error", err[:300])
        return {"ok": False, "error": err}


def send_consent_requests(match_id: int):
    """Envoie un email individuel à chaque partie après validation par l'Officer (sans divulguer de coordonnées)."""
    with db.conn() as c:
        row = c.execute("SELECT lost_id, found_id, score FROM matches WHERE match_id=?", (match_id,)).fetchone()
    if not row:
        return []
    lost = db.get_report(row["lost_id"])
    found = db.get_report(row["found_id"])
    consents = db.get_match_consents(match_id)
    results = []
    url = base_url()

    for side, mine, other in (("lost", lost, found), ("found", found, lost)):
        if not mine or not other:
            continue
        c_info = consents.get(side)
        if not c_info or not c_info.get("token"):
            continue
        tok = c_info["token"]
        accept_url = f"{url}/?consent_token={tok}&decision=accepted"
        reject_url = f"{url}/?consent_token={tok}&decision=rejected"
        subject = f"[لقيناها / Lost & Found AI] Correspondance validée (#{match_id}) — Votre accord est requis"
        text = (
            f"Bonjour,\n\n"
            f"Un Officer a examiné et validé une correspondance potentielle (#{match_id}) pour votre déclaration "
            f"({mine.get('category')}, {mine.get('place')}, {mine.get('date')}).\n\n"
            f"Par protection de votre vie privée, aucune coordonnée n'est partagée sans votre accord explicite.\n"
            f"Les coordonnées ne seront échangées QUE si les deux personnes acceptent.\n\n"
            f"• Accepter la mise en relation : {accept_url}\n"
            f"• Refuser : {reject_url}\n\n"
            f"— L'équipe لقيناها (Lost & Found AI)"
        )
        html = (
            f"<p>Bonjour,</p>"
            f"<p>Un Officer a validé une correspondance potentielle (<strong>#{match_id}</strong>) pour votre déclaration "
            f"(<em>{mine.get('category')} — {mine.get('place')}</em>).</p>"
            f"<p><strong>Confidentialité :</strong> aucune coordonnée n'est partagée sans le consentement explicite des deux parties.</p>"
            f"<p><a href='{accept_url}' style='background:#059669;color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:bold;'>✓ Accepter la mise en relation</a> "
            f"&nbsp; <a href='{reject_url}' style='background:#e11d48;color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:bold;'>✕ Refuser</a></p>"
            f"<p style='color:#64748b;font-size:12px;'>لقيناها — Lost & Found Multi-Agent AI</p>"
        )
        res = send_email(mine.get("reporter_alias"), subject, text, html, match_id=match_id, email_type=f"consent_{side}")
        if res.get("ok"):
            with db.conn() as c:
                c.execute(
                    "UPDATE match_consents SET email_sent_at=CURRENT_TIMESTAMP WHERE match_id=? AND side=?",
                    (match_id, side),
                )
        results.append({"side": side, **res})
    return results


def send_mutual_contact_and_recovery(match_id: int):
    """Partage les coordonnées uniquement si les DEUX parties ont accepté, puis demande confirmation de récupération."""
    consents = db.get_match_consents(match_id)
    if not (consents.get("lost", {}).get("decision") == "accepted" and consents.get("found", {}).get("decision") == "accepted"):
        return []
    with db.conn() as c:
        row = c.execute("SELECT lost_id, found_id FROM matches WHERE match_id=?", (match_id,)).fetchone()
    if not row:
        return []
    lost = db.get_report(row["lost_id"])
    found = db.get_report(row["found_id"])
    url = base_url()
    results = []

    for side, mine, other in (("lost", lost, found), ("found", found, lost)):
        if not mine or not other:
            continue
        rtok = consents[side].get("recovery_token")
        yes_url = f"{url}/?recovery_token={rtok}&recovered=yes"
        no_url = f"{url}/?recovery_token={rtok}&recovered=no"
        other_contact = other.get("reporter_alias") or "Non renseigné"
        subject = f"[لقيناها / Lost & Found AI] Double accord confirmé (#{match_id}) — Mise en relation"
        text = (
            f"Bonjour,\n\n"
            f"Les deux parties ont accepté la mise en relation pour le dossier #{match_id}.\n"
            f"Coordonnées de votre interlocuteur : {other_contact}\n\n"
            f"Une fois l'échange effectué, merci de nous indiquer si l'objet a été récupéré :\n"
            f"• Oui, objet récupéré : {yes_url}\n"
            f"• Non, pas encore : {no_url}\n\n"
            f"— L'équipe لقيناها (Lost & Found AI)"
        )
        html = (
            f"<p>Bonjour,</p>"
            f"<p>Les deux parties ont explicitement accepté la mise en relation pour le dossier <strong>#{match_id}</strong>.</p>"
            f"<p><strong>Contact de votre interlocuteur :</strong> <code>{other_contact}</code></p>"
            f"<p>Après votre échange, l'objet a-t-il été récupéré ?</p>"
            f"<p><a href='{yes_url}' style='background:#0284c7;color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:bold;'>✓ Oui, objet récupéré</a> "
            f"&nbsp; <a href='{no_url}' style='background:#64748b;color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;'>Non, pas encore</a></p>"
        )
        res = send_email(mine.get("reporter_alias"), subject, text, html, match_id=match_id, email_type=f"contact_{side}")
        results.append({"side": side, **res})
    return results

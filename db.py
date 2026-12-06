"""Couche SQLite : déclarations, correspondances, consentements sécurisés, notifications et logs email."""
import secrets
import sqlite3
from contextlib import contextmanager

from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports(
  report_id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL CHECK(kind IN ('lost','found')),
  category TEXT, brand TEXT, color TEXT, material TEXT, place TEXT,
  date TEXT, description TEXT, details TEXT, language TEXT,
  image_path TEXT, object_uid TEXT, reporter_alias TEXT,
  status TEXT DEFAULT 'open', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS matches(
  match_id INTEGER PRIMARY KEY AUTOINCREMENT,
  lost_id INTEGER, found_id INTEGER, score REAL, level TEXT, verification REAL,
  status TEXT DEFAULT 'pending', created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(lost_id, found_id));
CREATE TABLE IF NOT EXISTS match_consents(
  match_id INTEGER NOT NULL,
  side TEXT NOT NULL CHECK(side IN ('lost','found')),
  decision TEXT NOT NULL CHECK(decision IN ('pending','accepted','rejected')),
  decided_at TEXT,
  PRIMARY KEY(match_id, side),
  FOREIGN KEY(match_id) REFERENCES matches(match_id));
CREATE TABLE IF NOT EXISTS conversations(
  conversation_id INTEGER PRIMARY KEY AUTOINCREMENT,
  match_id INTEGER NOT NULL UNIQUE,
  status TEXT NOT NULL DEFAULT 'private_verification',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY(match_id) REFERENCES matches(match_id));
CREATE TABLE IF NOT EXISTS messages(
  message_id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id INTEGER NOT NULL,
  sender_role TEXT NOT NULL,
  sender_id TEXT,
  content TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id));
CREATE TABLE IF NOT EXISTS notifications(
  notification_id INTEGER PRIMARY KEY AUTOINCREMENT,
  recipient_alias TEXT NOT NULL,
  match_id INTEGER,
  message TEXT NOT NULL,
  read_at TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS email_logs(
  email_id INTEGER PRIMARY KEY AUTOINCREMENT,
  recipient TEXT NOT NULL,
  match_id INTEGER,
  email_type TEXT NOT NULL,
  status TEXT NOT NULL,
  error TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""
COLS = ["kind", "category", "brand", "color", "material", "place", "date", "description",
        "details", "language", "image_path", "object_uid", "reporter_alias", "status"]
PRIVATE = ("details", "object_uid", "reporter_alias")


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript(SCHEMA)
        cols = {r["name"] for r in c.execute("PRAGMA table_info(match_consents)").fetchall()}
        for col_def in (
            ("token", "TEXT"),
            ("email_sent_at", "TEXT"),
            ("recovery_status", "TEXT DEFAULT 'pending'"),
            ("recovery_token", "TEXT"),
        ):
            if col_def[0] not in cols:
                c.execute(f"ALTER TABLE match_consents ADD COLUMN {col_def[0]} {col_def[1]}")


def insert_report(**f):
    f.setdefault("status", "open")
    with conn() as c:
        cur = c.execute(f"INSERT INTO reports({','.join(COLS)}) VALUES({','.join('?' * len(COLS))})",
                        [f.get(k) for k in COLS])
        return cur.lastrowid


def fetch_reports(kind=None, category=None, status=None):
    where, args = [], []
    for k, v in (("kind", kind), ("category", category), ("status", status)):
        if v:
            where.append(f"{k}=?")
            args.append(v)
    q = "SELECT * FROM reports" + (" WHERE " + " AND ".join(where) if where else "")
    with conn() as c:
        return [dict(r) for r in c.execute(q, args).fetchall()]


def get_report(rid):
    with conn() as c:
        r = c.execute("SELECT * FROM reports WHERE report_id=?", (rid,)).fetchone()
    return dict(r) if r else None


def public_view(r):
    """Vue publique d'une déclaration : sans détails privés ni identifiants internes."""
    return {k: v for k, v in r.items() if k not in PRIVATE}


def insert_match(lost_id, found_id, score, level):
    with conn() as c:
        c.execute("INSERT INTO matches(lost_id,found_id,score,level) VALUES(?,?,?,?) "
                  "ON CONFLICT(lost_id,found_id) DO UPDATE SET score=excluded.score, level=excluded.level",
                  (lost_id, found_id, score, level))
        return c.execute("SELECT match_id FROM matches WHERE lost_id=? AND found_id=?", (lost_id, found_id)).fetchone()[0]


def set_verification(match_id, value):
    with conn() as c:
        c.execute("UPDATE matches SET verification=? WHERE match_id=?", (float(value), match_id))


def set_match_status(match_id, status):
    with conn() as c:
        row = c.execute("SELECT lost_id, found_id FROM matches WHERE match_id=?", (match_id,)).fetchone()
        c.execute("UPDATE matches SET status=? WHERE match_id=?", (status, match_id))
        if status == "confirmed" and row:
            c.execute("UPDATE reports SET status='matched' WHERE report_id IN (?,?)", (row["lost_id"], row["found_id"]))


def pending_matches():
    with conn() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT * FROM matches WHERE status='pending' ORDER BY COALESCE(verification,0) DESC, score DESC").fetchall()]
    for r in rows:
        r["lost"], r["found"] = get_report(r["lost_id"]), get_report(r["found_id"])
    return rows


def feedback_rows():
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT match_id, lost_id, found_id, status FROM matches WHERE status IN ('confirmed','rejected')").fetchall()]


def stats():
    with conn() as c:
        one = lambda q: c.execute(q).fetchone()[0]
        return {"lost": one("SELECT COUNT(*) FROM reports WHERE kind='lost'"),
                "found": one("SELECT COUNT(*) FROM reports WHERE kind='found'"),
                "matches": one("SELECT COUNT(*) FROM matches"),
                "pending": one("SELECT COUNT(*) FROM matches WHERE status='pending'"),
                "confirmed": one("SELECT COUNT(*) FROM matches WHERE status='confirmed'")}


def initialize_match_consents(match_id):
    """Crée deux décisions indépendantes avec jetons sécurisés ; aucun partage sans double accord."""
    with conn() as c:
        for side in ("lost", "found"):
            tok = secrets.token_urlsafe(24)
            rtok = secrets.token_urlsafe(24)
            c.execute(
                "INSERT OR IGNORE INTO match_consents(match_id,side,decision,token,recovery_token) VALUES(?,?,'pending',?,?)",
                (match_id, side, tok, rtok),
            )
            c.execute(
                "UPDATE match_consents SET token=COALESCE(token,?), recovery_token=COALESCE(recovery_token,?) WHERE match_id=? AND side=?",
                (tok, rtok, match_id, side),
            )


def get_match_consents(match_id):
    with conn() as c:
        rows = c.execute("SELECT * FROM match_consents WHERE match_id=?", (match_id,)).fetchall()
        return {r["side"]: dict(r) for r in rows}


def get_consent_by_token(token):
    if not token:
        return None
    with conn() as c:
        r = c.execute(
            """
            SELECT mc.*, m.score, m.level, m.status AS match_status, m.lost_id, m.found_id
            FROM match_consents mc
            JOIN matches m ON m.match_id = mc.match_id
            WHERE mc.token = ?
            """,
            (token,),
        ).fetchone()
        return dict(r) if r else None


def record_consent_by_token(token, decision):
    info = get_consent_by_token(token)
    if not info:
        return None, None, None
    status = record_consent(info["match_id"], info["side"], decision)
    return status, info["match_id"], info["side"]


def get_recovery_by_token(token):
    if not token:
        return None
    with conn() as c:
        r = c.execute(
            """
            SELECT mc.*, m.status AS match_status, m.lost_id, m.found_id
            FROM match_consents mc
            JOIN matches m ON m.match_id = mc.match_id
            WHERE mc.recovery_token = ?
            """,
            (token,),
        ).fetchone()
        return dict(r) if r else None


def record_recovery_by_token(token, recovered: bool):
    info = get_recovery_by_token(token)
    if not info:
        return None
    new_val = "recovered" if recovered else "not_recovered"
    with conn() as c:
        c.execute(
            "UPDATE match_consents SET recovery_status=? WHERE recovery_token=?",
            (new_val, token),
        )
        if recovered:
            c.execute("UPDATE matches SET status='recovered' WHERE match_id=?", (info["match_id"],))
            c.execute("UPDATE reports SET status='recovered' WHERE report_id IN (?,?)", (info["lost_id"], info["found_id"]))
    return {"match_id": info["match_id"], "side": info["side"], "recovery_status": new_val}


def was_email_sent(recipient, match_id, email_type):
    with conn() as c:
        r = c.execute(
            "SELECT 1 FROM email_logs WHERE recipient=? AND match_id=? AND email_type=? AND status IN ('sent','queued_no_smtp')",
            (recipient, match_id, email_type),
        ).fetchone()
        return r is not None


def log_email(recipient, match_id, email_type, status, error=None):
    with conn() as c:
        c.execute(
            "INSERT INTO email_logs(recipient,match_id,email_type,status,error) VALUES(?,?,?,?,?)",
            (recipient, match_id, email_type, status, error),
        )


def record_consent(match_id, side, decision):
    if side not in ("lost", "found") or decision not in ("accepted", "rejected"):
        raise ValueError("Décision ou partie invalide")
    with conn() as c:
        c.execute("INSERT INTO match_consents(match_id,side,decision,decided_at) VALUES(?,?,?,CURRENT_TIMESTAMP) "
                  "ON CONFLICT(match_id,side) DO UPDATE SET decision=excluded.decision, decided_at=CURRENT_TIMESTAMP",
                  (match_id, side, decision))
        rows = c.execute("SELECT side,decision FROM match_consents WHERE match_id=?", (match_id,)).fetchall()
        decisions = {r["side"]: r["decision"] for r in rows}
        if "rejected" in decisions.values():
            c.execute("UPDATE matches SET status='rejected' WHERE match_id=?", (match_id,))
            return "rejected"
        if decisions.get("lost") == "accepted" and decisions.get("found") == "accepted":
            c.execute("INSERT OR IGNORE INTO conversations(match_id,status) VALUES(?,'private_verification')", (match_id,))
            c.execute("UPDATE matches SET status='awaiting_verification' WHERE match_id=?", (match_id,))
            return "both_accepted"
        return "awaiting_consent"


def add_notification(recipient_alias, match_id, message):
    with conn() as c:
        c.execute("INSERT INTO notifications(recipient_alias,match_id,message) VALUES(?,?,?)",
                  (recipient_alias, match_id, message))


def get_notifications(recipient_alias):
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM notifications WHERE recipient_alias=? ORDER BY created_at DESC",
            (recipient_alias,)).fetchall()]

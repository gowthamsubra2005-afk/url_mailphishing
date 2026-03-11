"""
email_monitor.py
================
Automated Email Inbox Monitor & Alert Notification System
----------------------------------------------------------
Features:
  • Connects to IMAP inbox and scans incoming emails automatically
  • Runs the phishing detection ML model on each email body + URLs
  • Sends alert notification by EMAIL (SMTP) when phishing is found
  • Runs in a background thread — integrates cleanly with Streamlit
  • Configurable polling interval
  • Stores monitoring results in SQLite (email_scans table)

Usage:
  from email_monitor import EmailMonitorConfig, start_monitor, stop_monitor
"""

import imaplib
import email
import smtplib
import sqlite3
import threading
import time
import datetime
import re
import logging
from email.mime.multipart import MIMEMultipart
from email.mime.text      import MIMEText
from dataclasses          import dataclass, field
from typing               import Optional, Callable, List

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [EmailMonitor] %(levelname)s %(message)s")
logger = logging.getLogger("EmailMonitor")

# ── Database path (shared with app.py) ────────────────────────────────────────
DB_PATH = "scan_history.db"


# =============================================================================
# CONFIGURATION DATACLASS
# =============================================================================

@dataclass
class EmailMonitorConfig:
    """All settings needed to run the inbox monitor + alert sender."""

    # ── IMAP (inbox to monitor) ───────────────────────────────────────────────
    imap_host:     str = "imap.gmail.com"
    imap_port:     int = 993
    imap_user:     str = ""          # your Gmail (or IMAP) address
    imap_password: str = ""          # Gmail App Password (not your real password)
    imap_folder:   str = "INBOX"
    poll_interval: int = 60          # seconds between checks

    # ── SMTP (alert sender) ───────────────────────────────────────────────────
    smtp_host:     str = "smtp.gmail.com"
    smtp_port:     int = 587
    smtp_user:     str = ""          # sender address (can be same as imap_user)
    smtp_password: str = ""          # Gmail App Password

    # ── Alert recipient ────────────────────────────────────────────────────────
    alert_email:   str = ""          # where to send phishing alerts
    alert_threshold: float = 0.50   # risk score >= this triggers an alert

    # ── Risk threshold for notification ───────────────────────────────────────
    only_alert_on_phishing: bool = True  # if False, alert on every scan


# =============================================================================
# DATABASE HELPERS
# =============================================================================

def init_email_scan_table() -> None:
    """Create email_scans table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS email_scans (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            scanned_at   TEXT    NOT NULL,
            message_id   TEXT,
            sender       TEXT,
            subject      TEXT,
            body_preview TEXT,
            result       TEXT    NOT NULL,
            risk_score   REAL    NOT NULL,
            alert_sent   INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()


def log_email_scan(message_id: str, sender: str, subject: str,
                   body_preview: str, result: str, risk_score: float,
                   alert_sent: bool) -> None:
    """Persist a single email scan result."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """INSERT INTO email_scans
           (scanned_at, message_id, sender, subject, body_preview,
            result, risk_score, alert_sent)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
         message_id, sender, subject, body_preview,
         result, round(risk_score, 4), int(alert_sent))
    )
    conn.commit()
    conn.close()


def get_scanned_ids() -> set:
    """Return set of already-processed message-IDs to avoid duplicates."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    rows = conn.execute("SELECT message_id FROM email_scans").fetchall()
    conn.close()
    return {r[0] for r in rows if r[0]}


def fetch_email_scans() -> list:
    """Return all email scan records (newest first)."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT id, scanned_at, sender, subject, body_preview,
                  result, risk_score, alert_sent
           FROM email_scans ORDER BY id DESC"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# =============================================================================
# EMAIL PARSING HELPERS
# =============================================================================

URL_REGEX = re.compile(
    r"https?://[^\s\"'<>)\]}{,]+",
    re.IGNORECASE
)


def extract_urls(text: str) -> List[str]:
    """Pull all URLs from a text body."""
    return URL_REGEX.findall(text)


def decode_email_part(part) -> str:
    """Safely decode an email body part to utf-8 string."""
    try:
        charset = part.get_content_charset() or "utf-8"
        return part.get_payload(decode=True).decode(charset, errors="replace")
    except Exception:
        return ""


def get_email_body(msg) -> str:
    """
    Walk the MIME tree to extract the plaintext (or html-stripped) body.
    Returns concatenated text from all text parts.
    """
    parts = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain":
                parts.append(decode_email_part(part))
            elif ctype == "text/html" and not parts:
                # fallback: strip HTML tags
                html  = decode_email_part(part)
                plain = re.sub(r"<[^>]+>", " ", html)
                parts.append(plain)
    else:
        parts.append(decode_email_part(msg))

    return "\n".join(parts)


# =============================================================================
# ALERT EMAIL SENDER
# =============================================================================

def send_alert_email(cfg: EmailMonitorConfig, subject_in: str, sender_in: str,
                     body_preview: str, risk_score: float,
                     suspicious_urls: List[str]) -> bool:
    """
    Send a phishing-alert email via SMTP.

    Returns True if successfully sent, False otherwise.
    """
    if not cfg.alert_email or not cfg.smtp_user or not cfg.smtp_password:
        logger.warning("Alert email not configured — skipping send.")
        return False

    pct  = round(risk_score * 100, 1)
    urls_html = "".join(
        f"<li style='color:#ff5252;font-family:monospace'>{u}</li>"
        for u in suspicious_urls[:10]
    ) or "<li>No explicit URLs detected (phishing keywords in body)</li>"

    html_body = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ font-family: 'Inter', Arial, sans-serif; background:#0d1117; color:#c9d1d9; margin:0; padding:0; }}
  .container {{ max-width:600px; margin:30px auto; background:#161b22;
                border:1px solid rgba(0,212,255,0.25); border-radius:12px; overflow:hidden; }}
  .header {{ background:linear-gradient(135deg,#ff1744,#7b2ff7);
             padding:24px; text-align:center; }}
  .header h1 {{ color:#fff; margin:0; font-size:24px; letter-spacing:1px; }}
  .header p  {{ color:rgba(255,255,255,0.8); margin:6px 0 0; font-size:14px; }}
  .body      {{ padding:28px; }}
  .badge     {{ display:inline-block; background:rgba(255,23,68,0.15);
                border:1px solid #ff1744; color:#ff5252;
                border-radius:6px; padding:4px 14px; font-size:13px;
                font-weight:700; letter-spacing:1px; margin-bottom:16px; }}
  .info-row  {{ display:flex; margin-bottom:8px; font-size:14px; }}
  .info-label{{ color:#8899aa; min-width:120px; font-weight:600; }}
  .info-val  {{ color:#e6edf3; word-break:break-all; }}
  .risk-bar  {{ background:#222d3a; border-radius:8px; height:12px;
                margin:12px 0 4px; overflow:hidden; }}
  .risk-fill {{ height:100%; border-radius:8px;
                background:linear-gradient(90deg,#ff6d00,#ff1744);
                width:{pct}%; }}
  .urls-box  {{ background:#0d1117; border:1px solid rgba(255,23,68,0.3);
                border-radius:8px; padding:12px 16px; margin-top:14px; }}
  .urls-box h4 {{ color:#ff8a80; margin:0 0 8px; font-size:13px;
                  text-transform:uppercase; letter-spacing:1px; }}
  ul {{ padding-left:18px; margin:0; }}
  li {{ margin-bottom:4px; font-size:12px; word-break:break-all; }}
  .footer {{ background:#0d1117; padding:14px; text-align:center;
             font-size:11px; color:#556677; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>🚨 PhishGuard AI Alert</h1>
    <p>Phishing email detected in your monitored inbox</p>
  </div>
  <div class="body">
    <span class="badge">⚠️ PHISHING DETECTED</span>

    <div class="info-row">
      <span class="info-label">From:</span>
      <span class="info-val">{sender_in}</span>
    </div>
    <div class="info-row">
      <span class="info-label">Subject:</span>
      <span class="info-val">{subject_in}</span>
    </div>
    <div class="info-row">
      <span class="info-label">Detected at:</span>
      <span class="info-val">{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</span>
    </div>

    <div class="info-row" style="margin-top:16px">
      <span class="info-label">Risk Score:</span>
      <span class="info-val" style="color:#ff5252;font-weight:700">{pct}%</span>
    </div>
    <div class="risk-bar"><div class="risk-fill"></div></div>

    <div style="font-size:12px;color:#8899aa;margin-bottom:16px">
      Confidence: {round(abs(risk_score - 0.5)*200, 1)}% — Model verdict: PHISHING
    </div>

    <div style="font-size:13px;color:#c9d1d9;background:#0d1117;
                border-left:3px solid #ff1744;padding:10px 14px;border-radius:4px;margin-bottom:16px">
      <b style="color:#8899aa">Email Preview:</b><br>
      {body_preview[:400]}...
    </div>

    <div class="urls-box">
      <h4>🔗 Suspicious URLs Detected</h4>
      <ul>{urls_html}</ul>
    </div>
  </div>
  <div class="footer">
    PhishGuard AI · Automated Inbox Monitor ·
    <span style="color:#00d4ff">For security purposes only</span>
  </div>
</div>
</body>
</html>
"""

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"🚨 PhishGuard Alert: Phishing Email Detected — {subject_in[:60]}"
    msg["From"]    = cfg.smtp_user
    msg["To"]      = cfg.alert_email

    plain = (f"PHISHGUARD AI — PHISHING ALERT\n"
             f"{'='*40}\n"
             f"From   : {sender_in}\n"
             f"Subject: {subject_in}\n"
             f"Risk   : {pct}%\n"
             f"Time   : {datetime.datetime.now()}\n\n"
             f"Preview:\n{body_preview[:400]}\n\n"
             f"Suspicious URLs:\n" +
             "\n".join(suspicious_urls[:10]))

    msg.attach(MIMEText(plain, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    try:
        with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=30) as server:
            server.ehlo()
            server.starttls()
            server.login(cfg.smtp_user, cfg.smtp_password)
            server.sendmail(cfg.smtp_user, cfg.alert_email, msg.as_string())
        logger.info(f"Alert sent to {cfg.alert_email} for: {subject_in}")
        return True
    except Exception as exc:
        logger.error(f"Failed to send alert email: {exc}")
        return False


# =============================================================================
# IMAP INBOX POLLER
# =============================================================================

def _fetch_unseen_emails(cfg: EmailMonitorConfig) -> list:
    """
    Connect to IMAP, fetch UNSEEN messages, parse them.
    Returns list of dicts: {message_id, sender, subject, body, urls}
    """
    results = []
    try:
        mail = imaplib.IMAP4_SSL(cfg.imap_host, cfg.imap_port)
        mail.login(cfg.imap_user, cfg.imap_password)
        mail.select(cfg.imap_folder, readonly=True)   # readonly so we don't mark as read

        # Search for UNSEEN messages
        _, data = mail.search(None, "UNSEEN")
        uid_list = data[0].split() if data[0] else []

        for uid in uid_list[-50:]:   # process last 50 unseen max per cycle
            _, msg_data = mail.fetch(uid, "(RFC822)")
            if not msg_data or not msg_data[0]:
                continue
            raw = msg_data[0][1]
            msg = email.message_from_bytes(raw)

            mid     = msg.get("Message-ID", f"uid-{uid.decode()}")
            sender  = msg.get("From", "Unknown")
            subject = msg.get("Subject", "(No Subject)")
            body    = get_email_body(msg)
            urls    = extract_urls(body)

            results.append({
                "message_id": mid.strip(),
                "sender":     sender,
                "subject":    subject,
                "body":       body,
                "urls":       urls,
            })

        mail.logout()
    except imaplib.IMAP4.error as e:
        logger.error(f"IMAP auth/connection error: {e}")
    except Exception as e:
        logger.error(f"Error fetching emails: {e}")

    return results


# =============================================================================
# MONITOR THREAD
# =============================================================================

class EmailMonitor:
    """
    Background thread that polls the inbox and runs phishing detection.

    Usage:
        monitor = EmailMonitor(cfg, predict_fn)
        monitor.start()
        ...
        monitor.stop()
    """

    def __init__(self, cfg: EmailMonitorConfig, predict_fn: Callable,
                 on_result: Optional[Callable] = None):
        """
        cfg         : EmailMonitorConfig
        predict_fn  : function(text) -> (result_str, risk_float)
        on_result   : optional callback(scan_record_dict) for real-time UI update
        """
        self.cfg        = cfg
        self.predict_fn = predict_fn
        self.on_result  = on_result
        self._stop_evt  = threading.Event()
        self._thread    = None
        self.stats      = {"total": 0, "phishing": 0, "alerts_sent": 0, "errors": 0}

    def start(self) -> None:
        """Start the background polling thread."""
        if self._thread and self._thread.is_alive():
            logger.warning("Monitor already running.")
            return
        init_email_scan_table()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="EmailMonitor")
        self._thread.start()
        logger.info("Email monitor started.")

    def stop(self) -> None:
        """Signal the monitor to stop gracefully."""
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=10)
        logger.info("Email monitor stopped.")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        """Main poll loop."""
        scanned_ids = get_scanned_ids()
        logger.info(f"Monitor loop started. Known scanned IDs: {len(scanned_ids)}")

        while not self._stop_evt.is_set():
            try:
                emails = _fetch_unseen_emails(self.cfg)
                logger.info(f"Fetched {len(emails)} unseen emails from inbox.")

                for em in emails:
                    mid = em["message_id"]
                    if mid in scanned_ids:
                        continue   # already processed

                    # Build analysis text: subject + body (first 2000 chars) + all URLs
                    text_to_analyse = (
                        em["subject"] + "\n" +
                        em["body"][:2000] + "\n" +
                        " ".join(em["urls"])
                    ).strip()

                    if not text_to_analyse:
                        continue

                    try:
                        result, risk_score = self.predict_fn(text_to_analyse)
                    except Exception as exc:
                        logger.error(f"Predict error on message {mid}: {exc}")
                        self.stats["errors"] += 1
                        continue

                    body_preview = em["body"][:300].replace("\n", " ")
                    alert_sent   = False

                    # Send alert if phishing and above threshold
                    is_phishing = (result == "Phishing" and
                                   risk_score >= self.cfg.alert_threshold)

                    if is_phishing or not self.cfg.only_alert_on_phishing:
                        if self.cfg.alert_email:
                            alert_sent = send_alert_email(
                                self.cfg,
                                em["subject"],
                                em["sender"],
                                em["body"][:500],
                                risk_score,
                                em["urls"],
                            )

                    log_email_scan(mid, em["sender"], em["subject"],
                                   body_preview, result, risk_score, alert_sent)
                    scanned_ids.add(mid)

                    self.stats["total"] += 1
                    if result == "Phishing":
                        self.stats["phishing"] += 1
                    if alert_sent:
                        self.stats["alerts_sent"] += 1

                    if self.on_result:
                        try:
                            self.on_result({
                                "message_id":   mid,
                                "sender":       em["sender"],
                                "subject":      em["subject"],
                                "body_preview": body_preview,
                                "result":       result,
                                "risk_score":   risk_score,
                                "alert_sent":   alert_sent,
                            })
                        except Exception:
                            pass

            except Exception as exc:
                logger.error(f"Unexpected error in monitor loop: {exc}")
                self.stats["errors"] += 1

            # Wait for next poll (interruptible)
            self._stop_evt.wait(timeout=self.cfg.poll_interval)

        logger.info("Monitor loop exited.")


# =============================================================================
# MODULE-LEVEL SINGLETON (used by app.py)
# =============================================================================

_monitor_instance: Optional[EmailMonitor] = None


def start_monitor(cfg: EmailMonitorConfig, predict_fn: Callable,
                  on_result: Optional[Callable] = None) -> EmailMonitor:
    """Start (or restart) the global monitor instance."""
    global _monitor_instance
    if _monitor_instance and _monitor_instance.is_running():
        _monitor_instance.stop()
    _monitor_instance = EmailMonitor(cfg, predict_fn, on_result)
    _monitor_instance.start()
    return _monitor_instance


def stop_monitor() -> None:
    """Stop the global monitor instance."""
    global _monitor_instance
    if _monitor_instance:
        _monitor_instance.stop()
        _monitor_instance = None


def get_monitor() -> Optional[EmailMonitor]:
    """Return the current monitor instance (or None)."""
    return _monitor_instance

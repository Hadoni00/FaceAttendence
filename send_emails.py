"""
send_emails.py - Standalone CLI script (run manually via Command Prompt)

Reads today's attendance from attendance_log.csv, matches each student to their
saved email in students_emails.json, and sends an arrival confirmation email
via Gmail SMTP (SMTP_SSL on port 465).

Credentials are read from environment variables:
    SENDER_EMAIL        - your Gmail address
    GMAIL_APP_PASSWORD  - your 16-character Google App Password

Placeholder constants are provided at the top of this file for quick
configuration; environment variables take precedence.

Usage (Command Prompt):
    set SENDER_EMAIL=your-email@gmail.com
    set GMAIL_APP_PASSWORD=your16charapppassword
    python send_emails.py

Dependencies: Python standard library only (csv, json, os, smtplib, datetime,
              email.message.EmailMessage).
"""

import csv
import json
import os
import smtplib
from datetime import datetime
from email.message import EmailMessage

# ============================================================================
# CONFIGURATION - edit these placeholders or set the corresponding env vars.
# ============================================================================
SENDER_EMAIL = "hiepdinh0604@gmail.com"          # <-- your Gmail address
GMAIL_APP_PASSWORD = "aveq bijw nwqi gcym"   # <-- 16-char Google App Password

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "attendance_log.csv")
EMAIL_DB_PATH = os.path.join(BASE_DIR, "students_emails.json")

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465


def load_email_db() -> dict:
    """Load students_emails.json. Returns {} if the file is missing or invalid."""
    if not os.path.exists(EMAIL_DB_PATH):
        return {}
    try:
        with open(EMAIL_DB_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"[WARNING] Could not read {EMAIL_DB_PATH}: {exc}")
        return {}


def make_key(name: str, klass: str) -> str:
    """Match the make_key() convention used in main.py: '{name}_{class}'."""
    return f"{name.strip()}_{klass.strip()}"


def parse_timestamp(ts: str) -> datetime:
    """Parse a 'YYYY-MM-DD HH:MM:SS' timestamp string."""
    return datetime.strptime(ts.strip(), "%Y-%m-%d %H:%M:%S")


def collect_today_attendance(log_path: str, today: str) -> dict:
    """
    Read attendance_log.csv and return today's attended students, deduplicated
    to keep only the earliest arrival timestamp per student.

    Returns: dict keyed by '{name}_{class}' -> (datetime, name, klass, timestamp_str)
    """
    attended = {}
    if not os.path.exists(log_path):
        return attended

    with open(log_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = (row.get("Timestamp") or "").strip()
            name = (row.get("Name") or "").strip()
            klass = (row.get("Class") or "").strip()

            # Keep only rows whose timestamp starts with today's date.
            if not ts.startswith(today):
                continue
            if not name or not klass:
                continue

            try:
                dt = parse_timestamp(ts)
            except ValueError:
                continue

            key = make_key(name, klass)
            existing = attended.get(key)
            if existing is None or dt < existing[0]:
                attended[key] = (dt, name, klass, ts)

    return attended


def send_email(smtp, sender_email: str, recipient: str, subject: str, body: str) -> None:
    """Send a single email through an already-authenticated SMTP_SSL connection."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = recipient
    msg.set_content(body)
    smtp.send_message(msg)


def main() -> None:
    sender_email = os.environ.get("SENDER_EMAIL", SENDER_EMAIL)
    app_password = os.environ.get("GMAIL_APP_PASSWORD", GMAIL_APP_PASSWORD)

    today = datetime.now().strftime("%Y-%m-%d")
    subject = f"Attendance Confirmation - {today}"

    print(f"Processing attendance for {today}...")
    print(f"Log file:       {LOG_PATH}")
    print(f"Email database: {EMAIL_DB_PATH}")

    attended = collect_today_attendance(LOG_PATH, today)
    total = len(attended)

    if total == 0:
        print(f"No attendance records found for today ({today}).")
        print("Sent 0/0 emails.")
        return

    email_db = load_email_db()

    # Sort by arrival time so emails go out in arrival order.
    ordered = sorted(attended.values(), key=lambda item: item[0])

    sent = 0
    skipped = 0

    # Open a single authenticated SMTP_SSL session for all outgoing mail.
    try:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as smtp:
            smtp.login(sender_email, app_password)

            for dt, name, klass, ts in ordered:
                key = make_key(name, klass)
                arrival_time = ts.split(" ")[1] if " " in ts else dt.strftime("%H:%M:%S")
                date_str = dt.strftime("%Y-%m-%d")

                student = email_db.get(key)
                if not student or not student.get("email"):
                    print(
                        f"[WARNING] {name} ({klass}) attended but has no email on file; skipping."
                    )
                    skipped += 1
                    continue

                recipient = student["email"]
                body = (
                    f"Xin chao {name},\n\n"
                    f"Thoi gian diem danh cua hoc sinh ngay hom nay.\n\n"
                    f"Ten:   {klass}\n"
                    f"Ngay:    {date_str}\n"
                    f"Thoi gian den truong: {arrival_time}\n\n"
                    f"Cam on.\n"
                )

                try:
                    send_email(smtp, sender_email, recipient, subject, body)
                    print(f"[SENT]   Email sent to {name} ({klass}) -> {recipient}")
                    sent += 1
                except Exception as exc:
                    print(f"[ERROR]  Failed to send email to {name} ({klass}) -> {recipient}: {exc}")
    except Exception as exc:
        print(f"[ERROR] SMTP connection/login failed: {exc}")
        print(f"Sent {sent}/{total} emails.")
        return

    print(f"Done. Skipped {skipped} student(s) with no email on file.")
    print(f"Sent {sent}/{total} emails.")


if __name__ == "__main__":
    main()

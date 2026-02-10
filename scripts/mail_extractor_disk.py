#!/usr/bin/env python3
# Extract emails from Apple Mail's on-disk storage.
# Reads .emlx files directly instead of ScriptingBridge IPC.
# Requires Full Disk Access for the terminal app.
#
# Options:
#
#    python mail_extractor_disk.py --labelled    # Extract from category mailboxes
#    python mail_extractor_disk.py --unlabelled  # Uncategorised mailbox to extract
#    python mail_extractor_disk.py --all         # Extract both
#    python mail_extractor_disk.py --stats       # Show database statistics

import sqlite3
import argparse
import re
import email
import email.policy
from email.utils import parsedate_to_datetime
from pathlib import Path
from html.parser import HTMLParser
from io import StringIO

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.console import Console

from db import get_connection, DB_PATH, CATEGORIES, LABELLED_ACCOUNT, UNLABELLED_ACCOUNT

console = Console()

BODY_MAX_CHARS = 6000
UNLABELLED_MAILBOX = "Unsorted"
MAIL_DIR = Path.home() / "Library" / "Mail" / "V10"
ENVELOPE_DB = MAIL_DIR / "MailData" / "Envelope Index"


# ---------------------------------------------------------------------------
# HTML stripping
# ---------------------------------------------------------------------------

class _HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self._out = StringIO()
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = False
        if tag in ("br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4"):
            self._out.write("\n")

    def handle_data(self, data):
        if not self._skip:
            self._out.write(data)

    def get_text(self):
        return self._out.getvalue()


def strip_html(html_text):
    s = _HTMLStripper()
    try:
        s.feed(html_text)
        return s.get_text()
    except Exception:
        return re.sub(r"<[^>]+>", "", html_text)


# ---------------------------------------------------------------------------
# .emlx parsing
# ---------------------------------------------------------------------------

# Parse an .emlx file
def parse_emlx(path):
    try:
        with open(path, "rb") as f:
            first_line = f.readline()
            byte_count = int(first_line.strip())
            raw = f.read(byte_count)
        return email.message_from_bytes(raw, policy=email.policy.default)
    except Exception:
        return None


# Turn email body into plain text or fall back to stripped html
def extract_body(msg):
    body = None

    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if "attachment" in str(part.get("Content-Disposition", "")):
                continue
            if ctype == "text/plain":
                try:
                    body = part.get_content()
                    break
                except Exception:
                    continue
            elif ctype == "text/html" and body is None:
                try:
                    body = strip_html(part.get_content())
                except Exception:
                    continue
    else:
        try:
            content = msg.get_content()
            if msg.get_content_type() == "text/html":
                body = strip_html(content)
            else:
                body = content
        except Exception:
            pass

    if isinstance(body, str) and len(body) > BODY_MAX_CHARS:
        body = body[:BODY_MAX_CHARS]
    return body if isinstance(body, str) else None


def extract_attachment_names(msg):
    names = []
    for part in msg.walk():
        if "attachment" in str(part.get("Content-Disposition", "")):
            fn = part.get_filename()
            if fn:
                names.append(fn)
    return "; ".join(names) if names else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_domain(address):
    if not address:
        return None
    match = re.search(r"<?([^<>\s]+@([^<>\s]+))>?", address)
    return match.group(2).lower() if match else None

# Extract database fields from parsed email
def email_data_from_msg(msg, mailbox_name, account_name):
    mail_id = msg.get("Message-ID", "").strip().strip("<>")
    if not mail_id:
        return None

    subject = msg.get("Subject", "") or ""
    sender = msg.get("From", "") or ""

    date_received = None
    date_str = msg.get("Date")
    if date_str:
        try:
            date_received = int(parsedate_to_datetime(date_str).timestamp())
        except Exception:
            pass

    to_header = msg.get("To", "") or ""
    recipients = [a.strip() for a in to_header.split(",") if a.strip()]

    return {
        "mail_id": mail_id,
        "subject": subject,
        "sender": sender,
        "sender_domain": extract_domain(sender),
        "recipient": recipients[0] if recipients else None,
        "recipient_count": len(recipients),
        "body": extract_body(msg),
        "attachment_names": extract_attachment_names(msg),
        "date_received": date_received,
        "account": account_name,
        "current_mailbox": mailbox_name,
    }


def insert_email(cursor, data, is_labelled, human_label=None):
    try:
        cursor.execute("""
            INSERT OR IGNORE INTO emails (
                mail_id, subject, sender, sender_domain, recipient, recipient_count,
                body, attachment_names, date_received, account, current_mailbox,
                is_labelled, human_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data["mail_id"], data["subject"], data["sender"],
            data["sender_domain"], data["recipient"], data["recipient_count"],
            data["body"], data["attachment_names"], data["date_received"],
            data["account"], data["current_mailbox"],
            is_labelled, human_label,
        ))
        return cursor.rowcount > 0
    except sqlite3.Error as e:
        console.print(f"[red]DB error: {e}[/red]")
        return False


def load_existing_mail_ids(conn):
    cur = conn.cursor()
    cur.execute("SELECT mail_id FROM emails WHERE mail_id IS NOT NULL")
    return set(row[0] for row in cur.fetchall())


def make_progress():
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    )


# ---------------------------------------------------------------------------
# Account discovery
# ---------------------------------------------------------------------------

# Find the account directory containing all category mailboxes
def find_labelled_account_dir():
    for acct_dir in MAIL_DIR.iterdir():
        if not acct_dir.is_dir() or acct_dir.name == "MailData":
            continue
        mailbox_names = {p.name.removesuffix(".mbox") for p in acct_dir.iterdir()
                         if p.is_dir() and p.name.endswith(".mbox")}
        if all(cat in mailbox_names for cat in CATEGORIES):
            return acct_dir
    return None


# Find the account directory containing unlabelled emails.
# Returns (account_dir, inbox_dir, rowid_filter) where rowid_filter is
# None for standard IMAP or a set of ROWIDs for Gmail.
# When multiple candidates exist, picks the one with the most messages.
def find_unlabelled_account_dir(labelled_dir):
    best = None  # (count, acct_dir, inbox_dir, rowid_filter)

    for acct_dir in MAIL_DIR.iterdir():
        if not acct_dir.is_dir() or acct_dir.name == "MailData":
            continue
        if acct_dir == labelled_dir:
            continue

        inbox_dir = acct_dir / f"{UNLABELLED_MAILBOX}.mbox"
        # Standard IMAP: mailbox dir has .emlx files directly
        if inbox_dir.is_dir():
            files = list(inbox_dir.rglob("*.emlx"))
            if files:
                count = len(files)
                if best is None or count > best[0]:
                    best = (count, acct_dir, inbox_dir, None)
                continue

        # Gmail: INBOX is virtual, messages are in [Gmail]/All Mail
        # Use Mail's Envelope Index to identify which are INBOX messages
        all_mail_dir = acct_dir / "[Gmail].mbox" / "All Mail.mbox"
        if all_mail_dir.is_dir():
            rowid_filter = _gmail_label_rowids(acct_dir.name, UNLABELLED_MAILBOX)
            if rowid_filter:
                count = len(rowid_filter)
                if best is None or count > best[0]:
                    best = (count, acct_dir, all_mail_dir, rowid_filter)

    if best is None:
        return None, None, None

    _, acct_dir, inbox_dir, rowid_filter = best
    mode = "standard INBOX" if rowid_filter is None else f"Gmail, {len(rowid_filter)} INBOX messages"
    console.print(f"[dim]Unlabelled account: {acct_dir.name} ({mode})[/dim]")
    return acct_dir, inbox_dir, rowid_filter


# Query Mail's Envelope Index for message ROWIDs with a given Gmail label
# for a given Gmail account UUID
def _gmail_label_rowids(account_uuid, label):
    env_conn = sqlite3.connect(str(ENVELOPE_DB))
    cur = env_conn.cursor()

    cur.execute("""
        SELECT ROWID, total_count FROM mailboxes
        WHERE url = ?
    """, (f"imap://{account_uuid}/{label}",))
    row = cur.fetchone()

    if row is None:
        env_conn.close()
        return None

    inbox_id = row[0]
    cur.execute("SELECT message_id FROM labels WHERE mailbox_id = ?",
                (inbox_id,))
    rowids = set(r[0] for r in cur.fetchall())
    env_conn.close()
    return rowids


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

# Parse .emlx files and insert into database.
# If rowid_filter is set, only process files whose numeric name is in it.
def process_emlx_files(emlx_paths, mailbox_name, account_name,
                       cursor, conn, existing_ids, is_labelled, human_label,
                       progress, task_id, rowid_filter=None):
    inserted = 0
    skipped = 0

    for i, path in enumerate(emlx_paths):
        if rowid_filter is not None:
            try:
                rowid = int(path.name.split(".")[0])
                if rowid not in rowid_filter:
                    progress.update(task_id, advance=1)
                    continue
            except ValueError:
                progress.update(task_id, advance=1)
                continue

        msg = parse_emlx(path)
        if msg is None:
            progress.update(task_id, advance=1)
            continue

        data = email_data_from_msg(msg, mailbox_name, account_name)
        if data is None or data["mail_id"] in existing_ids:
            skipped += 1
            progress.update(task_id, advance=1)
            continue

        if insert_email(cursor, data, is_labelled, human_label):
            inserted += 1
            existing_ids.add(data["mail_id"])
        else:
            skipped += 1

        progress.update(task_id, advance=1)

        if (i + 1) % 500 == 0:
            conn.commit()

    conn.commit()
    return inserted, skipped


def extract_labelled_emails(conn, existing_ids):
    acct_dir = find_labelled_account_dir()
    if not acct_dir:
        console.print("[red]Error: Could not find labelled account directory "
                      f"(need mailboxes matching: {CATEGORIES})[/red]")
        return 0, None

    console.print(f"[dim]Labelled account: {acct_dir.name}[/dim]")
    cursor = conn.cursor()
    total_inserted = 0
    total_skipped = 0

    with make_progress() as progress:
        for category in CATEGORIES:
            mbox_dir = acct_dir / f"{category}.mbox"
            if not mbox_dir.is_dir():
                console.print(f"[yellow]Mailbox not found: {category}[/yellow]")
                continue

            emlx_files = sorted(mbox_dir.rglob("*.emlx"))
            if not emlx_files:
                continue

            task = progress.add_task(
                f"[cyan]{LABELLED_ACCOUNT}/{category}[/cyan] ({len(emlx_files)})",
                total=len(emlx_files),
            )

            ins, skip = process_emlx_files(
                emlx_files, category, LABELLED_ACCOUNT,
                cursor, conn, existing_ids,
                is_labelled=True, human_label=category,
                progress=progress, task_id=task,
            )
            total_inserted += ins
            total_skipped += skip

    console.print(f"\n[green]Labelled: {total_inserted} inserted, "
                  f"{total_skipped} skipped[/green]")
    return total_inserted, acct_dir


def extract_unlabelled_emails(conn, existing_ids, labelled_dir):
    acct_dir, inbox_dir, rowid_filter = find_unlabelled_account_dir(labelled_dir)
    if acct_dir is None:
        console.print("[red]Error: Could not find unlabelled account INBOX[/red]")
        return 0

    cursor = conn.cursor()
    emlx_files = sorted(inbox_dir.rglob("*.emlx"))

    with make_progress() as progress:
        task = progress.add_task(
            f"[cyan]{UNLABELLED_ACCOUNT}/{UNLABELLED_MAILBOX}[/cyan] "
            f"({len(emlx_files)} files)",
            total=len(emlx_files),
        )

        inserted, skipped = process_emlx_files(
            emlx_files, UNLABELLED_MAILBOX, UNLABELLED_ACCOUNT,
            cursor, conn, existing_ids,
            is_labelled=False, human_label=None,
            progress=progress, task_id=task,
            rowid_filter=rowid_filter,
        )

    console.print(f"\n[green]Unlabelled: {inserted} inserted, "
                  f"{skipped} skipped[/green]")
    return inserted


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def print_stats(conn):
    cursor = conn.cursor()

    console.print("\n[bold]Database Statistics:[/bold]")

    cursor.execute("SELECT COUNT(*) FROM emails")
    console.print(f"  Total emails: {cursor.fetchone()[0]}")

    cursor.execute("SELECT COUNT(*) FROM emails WHERE is_labelled = 1")
    console.print(f"  Labelled: {cursor.fetchone()[0]}")

    cursor.execute("SELECT COUNT(*) FROM emails WHERE is_labelled = 0")
    console.print(f"  Unlabelled: {cursor.fetchone()[0]}")

    console.print("\n[bold]Labelled by category:[/bold]")
    cursor.execute("""
        SELECT human_label, COUNT(*)
        FROM emails WHERE is_labelled = 1
        GROUP BY human_label ORDER BY COUNT(*) DESC
    """)
    for row in cursor.fetchall():
        console.print(f"  {row[0]}: {row[1]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract emails from Apple Mail on-disk storage")
    parser.add_argument("--labelled", action="store_true",
                        help="Extract labelled emails from category mailboxes")
    parser.add_argument("--unlabelled", action="store_true",
                        help="Extract unlabelled emails from inbox")
    parser.add_argument("--all", action="store_true",
                        help="Extract both labelled and unlabelled")
    parser.add_argument("--stats", action="store_true",
                        help="Show database statistics only")

    args = parser.parse_args()
    if not any([args.labelled, args.unlabelled, args.all, args.stats]):
        args.all = True

    conn = get_connection()

    if args.stats:
        print_stats(conn)
        conn.close()
        return

    if not MAIL_DIR.is_dir():
        console.print("[red]Error: Cannot access Apple Mail directory. "
                      "Grant Full Disk Access to your terminal app.[/red]")
        return

    existing_ids = load_existing_mail_ids(conn)
    console.print(f"[dim]{len(existing_ids)} emails already in database.[/dim]")

    labelled_dir = None
    try:
        if args.labelled or args.all:
            console.print("\n[bold]Extracting labelled emails...[/bold]")
            _, labelled_dir = extract_labelled_emails(conn, existing_ids)

        if args.unlabelled or args.all:
            # Need labelled dir to exclude it from unlabelled search
            if labelled_dir is None:
                labelled_dir = find_labelled_account_dir()
            console.print("\n[bold]Extracting unlabelled emails...[/bold]")
            extract_unlabelled_emails(conn, existing_ids, labelled_dir)
    except Exception as e:
        conn.commit()
        console.print(f"\n[red]Error during extraction: {e}[/red]")
        console.print("[yellow]Progress has been saved.[/yellow]")
        raise
    finally:
        print_stats(conn)
        conn.close()

    console.print(f"\n[green]Database saved to: {DB_PATH}[/green]")


if __name__ == "__main__":
    main()

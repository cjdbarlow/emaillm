#!/usr/bin/env python3
# Extract emails from Apple Mail and store in SQLite database.

# Options:
#
#    python mail_extractor.py --labelled    # Extract from category mailboxes
#    python mail_extractor.py --unlabelled  # Extract from UNLABELLED_MAILBOX
#    python mail_extractor.py --all         # Extract both

import sqlite3
import argparse
import re

from ScriptingBridge import SBApplication
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.console import Console

from db import get_connection, DB_PATH, CATEGORIES, LABELLED_ACCOUNT, UNLABELLED_ACCOUNT

console = Console()

# Setup
BODY_MAX_CHARS = 6000
UNLABELLED_MAILBOX = "Unsorted"

# Extract domain from an email
def extract_domain(address: str) -> str:
    # Null check
    if not address:
        return None

    # Match email in angle brackets or standalone
    match = re.search(r'<?([^<>\s]+@([^<>\s]+))>?', address)
    if match:
        return match.group(2).lower()
    return None


# Convert AppleScript val to string
def safe_str(value) -> str:
    if value is None:
        return None
    try:
        return str(value)
    except Exception:
        return None

# Extract email
def extract_email_data(message, mailbox_name: str, account_name: str) -> dict:
    try:
        mail_id = safe_str(message.messageId())
        subject = safe_str(message.subject())
        sender = safe_str(message.sender())

        # Get date as Unix timestamp
        date_obj = message.dateReceived()
        date_received = None
        if date_obj:
            try:
                date_received = int(date_obj.timeIntervalSince1970())
            except Exception:
                pass

        # Don't import this email if it doesn't have a mail ID
        # Small number don't; worth it for headache prevention imo
        if not mail_id:
            return None

        # Get recipient count and first recipient
        recipients = message.toRecipients()
        recipient = None
        recipient_count = 0
        if recipients:
            try:
                recipient_count = len(recipients)
                recipient = safe_str(recipients[0].address())
            except Exception:
                pass

        # Get body — content() returns a lazy SBObject; .get() forces evaluation
        body = None
        body_obj = message.content()
        if body_obj is not None:
            try:
                body = str(body_obj.get())
            except Exception:
                pass
        if body and len(body) > BODY_MAX_CHARS:
            body = body[:BODY_MAX_CHARS]

        # Get attachment names
        attachments = message.mailAttachments()
        attachment_names = None
        if attachments and len(attachments) > 0:
            try:
                names = [safe_str(a.name()) for a in attachments if a.name()]
                if names:
                    attachment_names = "; ".join(names)
            except Exception:
                pass

        return {
            "mail_id": mail_id,
            "subject": subject,
            "sender": sender,
            "sender_domain": extract_domain(sender),
            "recipient": recipient,
            "recipient_count": recipient_count,
            "body": body,
            "attachment_names": attachment_names,
            "date_received": date_received,
            "account": account_name,
            "current_mailbox": mailbox_name,
        }
    except Exception as e:
        console.print(f"[yellow]Warning: Failed to extract email: {e}[/yellow]")
        return None

# Insert email into database, skipping if already exists
def insert_email(cursor, email_data: dict, is_labelled: bool, human_label: str = None):
    try:
        cursor.execute("""
            INSERT OR IGNORE INTO emails (
                mail_id, subject, sender, sender_domain, recipient, recipient_count,
                body, attachment_names, date_received, account, current_mailbox,
                is_labelled, human_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            email_data["mail_id"],
            email_data["subject"],
            email_data["sender"],
            email_data["sender_domain"],
            email_data["recipient"],
            email_data["recipient_count"],
            email_data["body"],
            email_data["attachment_names"],
            email_data["date_received"],
            email_data["account"],
            email_data["current_mailbox"],
            is_labelled,
            human_label,
        ))
        return cursor.rowcount > 0  # True if inserted, False if duplicate
    except sqlite3.Error as e:
        console.print(f"[red]Database error: {e}[/red]")
        return False

# Find an account by name
def find_account(mail_app, account_name: str):
    for account in mail_app.accounts():
        if safe_str(account.name()) == account_name:
            return account
    return None

# Find a mailbox by name in an account
def find_mailbox(account, mailbox_name: str):
    for mailbox in account.mailboxes():
        if safe_str(mailbox.name()) == mailbox_name:
            return mailbox
    return None

def make_progress():
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    )

# Load all known mail_ids into a set for fast duplicate checking
def load_existing_mail_ids(conn):
    cursor = conn.cursor()
    cursor.execute("SELECT mail_id FROM emails WHERE mail_id IS NOT NULL")
    return set(row[0] for row in cursor.fetchall())


# Extract emails from category mailboxes (labelled data)
def extract_labelled_emails(mail_app, conn, existing_ids):
    cursor = conn.cursor()

    total_inserted = 0
    total_skipped = 0

    labelled_account = find_account(mail_app, LABELLED_ACCOUNT)
    if not labelled_account:
        console.print(f"[red]Error: Account '{LABELLED_ACCOUNT}' not found[/red]")
        return 0

    with make_progress() as progress:

        for category in CATEGORIES:
            mailbox = find_mailbox(labelled_account, category)
            if not mailbox:
                continue

            messages = mailbox.messages()
            message_count = len(messages)

            if message_count == 0:
                continue

            task = progress.add_task(
                f"[cyan]{LABELLED_ACCOUNT}/{category}[/cyan]",
                total=message_count
            )

            for i in range(message_count):
                try:
                    progress.update(task, description=f"[cyan]{LABELLED_ACCOUNT}/{category}[/cyan] ({i+1}/{message_count})")
                    message = messages[i]

                    # Skip early if we already have this email
                    mail_id = safe_str(message.messageId())
                    if mail_id and mail_id in existing_ids:
                        total_skipped += 1
                        progress.update(task, advance=1)
                        continue

                    email_data = extract_email_data(message, category, LABELLED_ACCOUNT)
                except Exception:
                    progress.update(task, advance=1)
                    continue
                if email_data:
                    if insert_email(cursor, email_data, is_labelled=True, human_label=category):
                        total_inserted += 1
                        existing_ids.add(email_data["mail_id"])
                    else:
                        total_skipped += 1

                progress.update(task, advance=1)

                if (i + 1) % 50 == 0:
                    conn.commit()

            conn.commit()

    console.print(f"\n[green]Labelled emails: {total_inserted} inserted, {total_skipped} skipped (duplicates)[/green]")
    return total_inserted


# Extract emails from inbox (unlabelled data)
def extract_unlabelled_emails(mail_app, conn, existing_ids):
    cursor = conn.cursor()

    total_inserted = 0
    total_skipped = 0

    account = find_account(mail_app, UNLABELLED_ACCOUNT)
    if not account:
        console.print(f"[red]Error: Account '{UNLABELLED_ACCOUNT}' not found[/red]")
        return 0

    # Get source mailbox
    mailbox = find_mailbox(account, UNLABELLED_MAILBOX)
    if not mailbox:
        console.print(f"[yellow]Mailbox '{UNLABELLED_MAILBOX}' not found in {UNLABELLED_ACCOUNT}[/yellow]")
        return 0

    messages = mailbox.messages()
    message_count = len(messages)

    if message_count == 0:
        return 0

    with make_progress() as progress:
        task = progress.add_task(
            f"[cyan]{UNLABELLED_ACCOUNT}/{UNLABELLED_MAILBOX}[/cyan]",
            total=message_count
        )

        for i in range(message_count):
            try:
                progress.update(task, description=f"[cyan]{UNLABELLED_ACCOUNT}/{UNLABELLED_MAILBOX}[/cyan] ({i+1}/{message_count})")
                message = messages[i]

                # Skip early if we already have this email
                mail_id = safe_str(message.messageId())
                if mail_id and mail_id in existing_ids:
                    total_skipped += 1
                    progress.update(task, advance=1)
                    continue

                email_data = extract_email_data(message, UNLABELLED_MAILBOX, UNLABELLED_ACCOUNT)
            except Exception:
                progress.update(task, advance=1)
                continue
            if email_data:
                if insert_email(cursor, email_data, is_labelled=False, human_label=None):
                    total_inserted += 1
                    existing_ids.add(email_data["mail_id"])
                else:
                    total_skipped += 1

            progress.update(task, advance=1)

            if (i + 1) % 50 == 0:
                conn.commit()

        conn.commit()

    console.print(f"\n[green]Unlabelled emails: {total_inserted} inserted, {total_skipped} skipped (duplicates)[/green]")
    return total_inserted

# Print database statistics
def print_stats(conn):
    cursor = conn.cursor()

    console.print("\n[bold]Database Statistics:[/bold]")

    cursor.execute("SELECT COUNT(*) FROM emails")
    total = cursor.fetchone()[0]
    console.print(f"  Total emails: {total}")

    cursor.execute("SELECT COUNT(*) FROM emails WHERE is_labelled = 1")
    labelled = cursor.fetchone()[0]
    console.print(f"  Labelled: {labelled}")

    cursor.execute("SELECT COUNT(*) FROM emails WHERE is_labelled = 0")
    unlabelled = cursor.fetchone()[0]
    console.print(f"  Unlabelled: {unlabelled}")

    console.print("\n[bold]Labelled by category:[/bold]")
    cursor.execute("""
        SELECT human_label, COUNT(*)
        FROM emails
        WHERE is_labelled = 1
        GROUP BY human_label
        ORDER BY COUNT(*) DESC
    """)
    for row in cursor.fetchall():
        console.print(f"  {row[0]}: {row[1]}")


def main():
    parser = argparse.ArgumentParser(description="Extract emails from Apple Mail")
    parser.add_argument("--labelled", action="store_true", help="Extract labelled emails from category mailboxes")
    parser.add_argument("--unlabelled", action="store_true", help="Extract unlabelled emails from inbox")
    parser.add_argument("--all", action="store_true", help="Extract both labelled and unlabelled")
    parser.add_argument("--stats", action="store_true", help="Show database statistics only")

    args = parser.parse_args()

    # Default to --all if no option specified
    if not any([args.labelled, args.unlabelled, args.all, args.stats]):
        args.all = True

    conn = get_connection()

    if args.stats:
        print_stats(conn)
        conn.close()
        return

    console.print("[bold]Connecting to Apple Mail...[/bold]")
    mail_app = SBApplication.applicationWithBundleIdentifier_("com.apple.mail")

    if not mail_app:
        console.print("[red]Error: Could not connect to Apple Mail. Is it running?[/red]")
        return

    existing_ids = load_existing_mail_ids(conn)
    console.print(f"[dim]{len(existing_ids)} emails already in database, will skip.[/dim]")

    try:
        if args.labelled or args.all:
            console.print("\n[bold]Extracting labelled emails...[/bold]")
            extract_labelled_emails(mail_app, conn, existing_ids)

        if args.unlabelled or args.all:
            console.print("\n[bold]Extracting unlabelled emails...[/bold]")
            extract_unlabelled_emails(mail_app, conn, existing_ids)
    except Exception as e:
        conn.commit()
        console.print(f"\n[red]Error during extraction: {e}[/red]")
        console.print("[yellow]Progress has been saved. You can re-run to continue.[/yellow]")
    finally:
        print_stats(conn)
        conn.close()

    console.print(f"\n[green]Database saved to: {DB_PATH}[/green]")


if __name__ == "__main__":
    main()

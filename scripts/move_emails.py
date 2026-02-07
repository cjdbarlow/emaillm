#!/usr/bin/env python3
# Move reviewed emails in Apple Mail to their assigned category mailboxes.
#
# Usage:
#   python scripts/move_emails.py --limit 1 --verbose  # Test with 1 email, print ID
#   python scripts/move_emails.py --dry-run            # Show what would be moved
#   python scripts/move_emails.py --limit 100          # Move first 100 only
#   python scripts/move_emails.py --category Archive   # Only move Archive emails
#
# Based on https://discussions.apple.com/thread/2040898:
# - Gmail's delete command only archives, doesn't delete
# - Must move to [Gmail]/Trash to actually remove from Gmail
# - 'duplicate' command works for cross-account copies
#
# Cross-account move strategy (Gmail -> Mailbox.org):
#   1. duplicate message to destination mailbox (AppleScript 'duplicate' command)
#   2. move original to Gmail Trash (AppleScript 'move' - required for Gmail IMAP)

import argparse
import time
from datetime import datetime

from ScriptingBridge import SBApplication
from rich.console import Console

from db import get_connection, UNLABELLED_ACCOUNT, LABELLED_ACCOUNT

console = Console()

CHECKPOINT_INTERVAL = 50
BATCH_SIZE = 3  # messages to process before waiting
ACTIVITY_THRESHOLD = 5  # wait until background activities drop below this
ACTIVITY_POLL_INTERVAL = 2  # seconds between polls
ACTIVITY_TIMEOUT = 300  # give up waiting after this many seconds


def wait_for_sync(mail_app, status=None):
    # Wait until Mail.app's background activity count drops below threshold.
    elapsed = 0
    while elapsed < ACTIVITY_TIMEOUT:
        count = mail_app.backgroundActivityCount()
        if count < ACTIVITY_THRESHOLD:
            return
        msg = f"[yellow]Waiting for sync ({count} activities)...[/yellow]"
        if status:
            status.update(msg)
        time.sleep(ACTIVITY_POLL_INTERVAL)
        elapsed += ACTIVITY_POLL_INTERVAL
    console.print("[yellow]Sync wait timed out, continuing anyway[/yellow]")


def safe_str(value) -> str:
    # Convert AppleScript value to string safely.
    if value is None:
        return None
    try:
        return str(value)
    except Exception:
        return None


def find_account(mail_app, account_name: str):
    # Find an account by name.
    for account in mail_app.accounts():
        if safe_str(account.name()) == account_name:
            return account
    return None


def build_mailbox_cache(account):
    # Build a dict of mailbox_name -> mailbox object for the account.
    cache = {}
    for mailbox in account.mailboxes():
        name = safe_str(mailbox.name())
        if name:
            cache[name] = mailbox
    return cache


GMAIL_TRASH_MAILBOX = "Trash"  # Verified mailbox name in Jake Gmail account


def create_mailbox(account, mailbox_name: str, mailbox_cache: dict):
    # Create a mailbox in the account if it doesn't exist.
    if mailbox_name in mailbox_cache:
        return mailbox_cache[mailbox_name]

    console.print(f"[yellow]Creating mailbox: {mailbox_name}[/yellow]")

    # Use AppleScript via osascript for mailbox creation
    # ScriptingBridge's make() is notoriously finicky
    import subprocess
    script = f'''
        tell application "Mail"
            tell account "{account.name()}"
                make new mailbox with properties {{name:"{mailbox_name}"}}
            end tell
        end tell
    '''
    result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to create mailbox '{mailbox_name}': {result.stderr}")

    # Refresh cache - find the newly created mailbox
    for mailbox in account.mailboxes():
        name = safe_str(mailbox.name())
        if name == mailbox_name:
            mailbox_cache[mailbox_name] = mailbox
            return mailbox

    raise RuntimeError(f"Mailbox '{mailbox_name}' created but not found in account")


def get_pending_summary(conn, category_filter: str = None):
    # Get summary of pending moves for display.
    query = """
        SELECT final_label, COUNT(*)
        FROM emails
        WHERE reviewed = 1 AND final_label IS NOT NULL AND moved = 0
    """
    params = []

    if category_filter:
        query += " AND final_label = ?"
        params.append(category_filter)

    query += " GROUP BY final_label ORDER BY COUNT(*) DESC"

    cursor = conn.cursor()
    cursor.execute(query, params)
    return cursor.fetchall()


def get_pending_lookup(conn, category_filter: str = None):
    # Get dict of mail_id -> (email_id, final_label, predicted_label, subject) for pending moves.
    query = """
        SELECT id, mail_id, final_label, predicted_label, subject
        FROM emails
        WHERE reviewed = 1 AND final_label IS NOT NULL AND moved = 0
    """
    params = []

    if category_filter:
        query += " AND final_label = ?"
        params.append(category_filter)

    cursor = conn.cursor()
    cursor.execute(query, params)
    return {row[1]: (row[0], row[2], row[3], row[4]) for row in cursor.fetchall()}


def mark_moved(conn, email_id: int):
    # Mark an email as moved in the database.
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE emails SET moved = 1, moved_at = ? WHERE id = ?",
        (datetime.now().isoformat(), email_id)
    )


def move_emails_from_mailbox(conn, mail_app, mailbox, mailbox_name: str,
                             dest_mailbox_cache: dict, gmail_trash,
                             pending_lookup: dict,
                             dry_run: bool = False, limit: int = None,
                             verbose: bool = False):
    # Iterate through a mailbox and move emails.
    #
    # Strategy for Gmail -> other account:
    # 1. duplicateTo_() - copy message to destination (AppleScript 'duplicate to')
    # 2. moveTo_(gmail_trash) - move original to Gmail Trash (required for Gmail IMAP)
    stats = {
        "checked": 0,
        "moved_recommended": 0,
        "moved_reassigned": 0,
        "not_reviewed": 0,
        "failed": 0,
    }

    try:
        messages = mailbox.messages()
        total = len(messages)
    except Exception as e:
        console.print(f"[yellow]Warning: Could not access {mailbox_name}: {e}[/yellow]")
        return stats

    if total == 0:
        return stats

    total_moved = lambda: stats["moved_recommended"] + stats["moved_reassigned"]
    batch_count = 0

    def status_line():
        return (f"Checked: {stats['checked']} | "
                f"[green]Recommended: {stats['moved_recommended']}[/green] | "
                f"[cyan]Reassigned: {stats['moved_reassigned']}[/cyan] | "
                f"Not reviewed: {stats['not_reviewed']}")

    console.print(f"[bold]Scanning {mailbox_name} ({total} messages)...[/bold]")

    with console.status(status_line()) as status:
        for i in range(total - 1, -1, -1):
            # Check limit
            if limit and total_moved() >= limit:
                break

            stats["checked"] += 1

            try:
                msg = messages[i]
                mail_id = safe_str(msg.messageId())
            except Exception:
                status.update(status_line())
                continue

            # Check if this message needs moving
            if mail_id not in pending_lookup:
                stats["not_reviewed"] += 1
                status.update(status_line())
                continue

            email_id, final_label, predicted_label, subject = pending_lookup[mail_id]
            is_recommended = (final_label == predicted_label)

            # Get destination mailbox
            dest_mailbox = dest_mailbox_cache.get(final_label)
            if not dest_mailbox:
                console.print(f"[red]Destination mailbox '{final_label}' not found[/red]")
                stats["failed"] += 1
                status.update(status_line())
                continue

            # Skip if already in destination (shouldn't happen for cross-account)
            if mailbox_name == final_label:
                mark_moved(conn, email_id)
                del pending_lookup[mail_id]
                if is_recommended:
                    stats["moved_recommended"] += 1
                else:
                    stats["moved_reassigned"] += 1
                status.update(status_line())
                continue

            if dry_run:
                if verbose:
                    console.print(f"[dim]Would move: {mail_id} -> {final_label}[/dim]")
                del pending_lookup[mail_id]
                if is_recommended:
                    stats["moved_recommended"] += 1
                else:
                    stats["moved_reassigned"] += 1
                status.update(status_line())
                continue

            # Perform the move: duplicate to destination, then move original to trash
            try:
                if verbose:
                    subj_short = (subject[:50] + "...") if subject and len(subject) > 50 else (subject or "(no subject)")
                    console.print(f"[dim]Moving: {mail_id}[/dim]")
                    console.print(f"[dim]  Subject: {subj_short}[/dim]")
                    console.print(f"[dim]  Destination: {final_label}[/dim]")

                # Step 1: Duplicate to destination account
                # AppleScript: duplicate theMessage to theMailbox
                msg.duplicateTo_withProperties_(dest_mailbox, None)

                # Step 2: Move original to Gmail Trash (not delete - Gmail requires this)
                # AppleScript: move theMessage to trashMailbox
                msg.moveTo_(gmail_trash)

                mark_moved(conn, email_id)
                del pending_lookup[mail_id]

                if is_recommended:
                    stats["moved_recommended"] += 1
                else:
                    stats["moved_reassigned"] += 1

                batch_count += 1

                if verbose:
                    console.print(f"[green]  Success[/green]")

            except Exception as e:
                console.print(f"[red]Error moving email {email_id}: {e}[/red]")
                if verbose:
                    console.print(f"[red]  mail_id: {mail_id}[/red]")
                stats["failed"] += 1

            status.update(status_line())

            # Batch wait: pause after every BATCH_SIZE moves
            if batch_count >= BATCH_SIZE:
                wait_for_sync(mail_app, status)
                batch_count = 0
                status.update(status_line())

            # Checkpoint DB
            if total_moved() > 0 and total_moved() % CHECKPOINT_INTERVAL == 0:
                conn.commit()

    # Final wait if we moved anything
    if batch_count > 0 and not dry_run:
        console.print(f"[dim]Waiting for final sync...[/dim]")
        wait_for_sync(mail_app)

    conn.commit()
    return stats


def main():
    parser = argparse.ArgumentParser(description="Move reviewed emails to category mailboxes")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be moved without moving")
    parser.add_argument("--limit", type=int, help="Maximum number of emails to move")
    parser.add_argument("--category", type=str, help="Only move emails with this final_label")
    parser.add_argument("--verbose", action="store_true", help="Print mail_id for each moved message")

    args = parser.parse_args()

    # Connect to database
    conn = get_connection()

    # Get pending summary for display
    summary = get_pending_summary(conn, args.category)
    total_pending = sum(count for _, count in summary)

    if total_pending == 0:
        console.print("[green]No emails pending move.[/green]")
        conn.close()
        return

    console.print(f"[bold]{total_pending} emails to move[/bold]")
    for cat, count in summary:
        console.print(f"  {cat}: {count}")

    # Get lookup dict for efficient checking during mailbox iteration
    pending_lookup = get_pending_lookup(conn, args.category)

    # Connect to Mail
    console.print("\n[bold]Connecting to Apple Mail...[/bold]")
    mail_app = SBApplication.applicationWithBundleIdentifier_("com.apple.mail")

    if not mail_app:
        console.print("[red]Error: Could not connect to Apple Mail. Is it running?[/red]")
        conn.close()
        return

    # Find source account (Gmail - where emails currently are)
    source_account = find_account(mail_app, UNLABELLED_ACCOUNT)
    if not source_account:
        console.print(f"[red]Error: Source account '{UNLABELLED_ACCOUNT}' not found[/red]")
        conn.close()
        return

    # Find destination account (Mailbox.org - where category folders are)
    dest_account = find_account(mail_app, LABELLED_ACCOUNT)
    if not dest_account:
        console.print(f"[red]Error: Destination account '{LABELLED_ACCOUNT}' not found[/red]")
        conn.close()
        return

    # Build mailbox caches for both accounts
    source_mailbox_cache = build_mailbox_cache(source_account)
    dest_mailbox_cache = build_mailbox_cache(dest_account)
    console.print(f"[dim]Source: {len(source_mailbox_cache)} mailboxes in {UNLABELLED_ACCOUNT}[/dim]")
    console.print(f"[dim]Destination: {len(dest_mailbox_cache)} mailboxes in {LABELLED_ACCOUNT}[/dim]")

    # Get Gmail Trash mailbox for proper deletion
    gmail_trash = source_mailbox_cache.get(GMAIL_TRASH_MAILBOX)
    if gmail_trash:
        console.print(f"[dim]Gmail Trash: {GMAIL_TRASH_MAILBOX}[/dim]")
    else:
        console.print(f"[red]Error: Gmail Trash mailbox '{GMAIL_TRASH_MAILBOX}' not found[/red]")
        console.print("[yellow]Available mailboxes in source account:[/yellow]")
        for name in sorted(source_mailbox_cache.keys()):
            console.print(f"[yellow]  {name}[/yellow]")
        conn.close()
        return

    # Ensure all destination mailboxes exist in the destination account
    destinations = {label for _, label, _, _ in pending_lookup.values()}
    for dest in destinations:
        if dest not in dest_mailbox_cache:
            if args.dry_run:
                console.print(f"[yellow]Would create mailbox: {dest}[/yellow]")
            else:
                create_mailbox(dest_account, dest, dest_mailbox_cache)

    # Process source mailboxes - INBOX first since most emails are there
    mailbox_order = []
    if "INBOX" in source_mailbox_cache:
        mailbox_order.append("INBOX")
    mailbox_order.extend(name for name in source_mailbox_cache if name != "INBOX")

    total_stats = {
        "checked": 0,
        "moved_recommended": 0,
        "moved_reassigned": 0,
        "not_reviewed": 0,
        "failed": 0,
    }

    try:
        for mailbox_name in mailbox_order:
            # Stop if we've moved everything or hit limit
            if not pending_lookup:
                break
            total_moved = total_stats["moved_recommended"] + total_stats["moved_reassigned"]
            if args.limit and total_moved >= args.limit:
                break

            remaining_limit = None
            if args.limit:
                remaining_limit = args.limit - total_moved

            mailbox = source_mailbox_cache[mailbox_name]
            stats = move_emails_from_mailbox(
                conn, mail_app, mailbox, mailbox_name, dest_mailbox_cache,
                gmail_trash, pending_lookup, args.dry_run, remaining_limit,
                args.verbose
            )

            for key in total_stats:
                total_stats[key] += stats[key]

    except KeyboardInterrupt:
        conn.commit()
        console.print("\n[yellow]Interrupted. Progress saved.[/yellow]")
        conn.close()
        return

    # Summary
    total_moved = total_stats["moved_recommended"] + total_stats["moved_reassigned"]
    console.print("\n[bold]Summary:[/bold]")
    console.print(f"  Checked: {total_stats['checked']}")
    console.print(f"  [green]Moved (recommended): {total_stats['moved_recommended']}[/green]")
    console.print(f"  [cyan]Moved (reassigned): {total_stats['moved_reassigned']}[/cyan]")
    console.print(f"  Not reviewed: {total_stats['not_reviewed']}")
    if total_stats["failed"]:
        console.print(f"  [red]Failed: {total_stats['failed']}[/red]")
    if pending_lookup and not args.dry_run:
        console.print(f"  [yellow]Not found in mailbox: {len(pending_lookup)}[/yellow]")

    conn.close()


if __name__ == "__main__":
    main()

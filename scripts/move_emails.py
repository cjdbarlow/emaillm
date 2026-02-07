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
#   2. check message has arrived (also provides some backpressure to avoid adding too many to the to do list)
#   3. move original to Gmail Trash (AppleScript 'move' - required for Gmail IMAP)

import argparse
import time
from datetime import datetime

from Foundation import NSPredicate
from ScriptingBridge import SBApplication
from rich.console import Console

from db import get_connection, UNLABELLED_ACCOUNT, LABELLED_ACCOUNT, CATEGORIES

console = Console()

SYNC_POLL_INTERVAL = 2  # seconds between checks for message arrival
SYNC_TIMEOUT = 600  # give up waiting after 10 minutes
UNLABELLED_MAILBOX = "Unsorted" # Only scan the unsorted mailbox to find messages to move
GMAIL_TRASH_MAILBOX = "Trash"

def wait_for_arrival(dest_mailbox, mail_id, status=None):
    # Wait until a message with the given mail_id appears in dest_mailbox.
    # Returns True if found, False if timed out.
    predicate = NSPredicate.predicateWithFormat_("messageId == %@", mail_id)
    start = time.monotonic()
    while True:
        elapsed = time.monotonic() - start
        if elapsed >= SYNC_TIMEOUT:
            break
        matches = dest_mailbox.messages().filteredArrayUsingPredicate_(predicate)
        if len(matches) > 0:
            return True
        msg = f"[yellow]Waiting for IMAP sync for {mail_id} ({int(elapsed)}s)...[/yellow]"
        if status:
            status.update(msg)
        time.sleep(SYNC_POLL_INTERVAL)
    console.print(f"[yellow]Sync timed out for {mail_id}[/yellow]")
    return False


def safe_str(value) -> str | None:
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


def update_final_label_and_mark_moved(conn, email_id: int, new_label: str):
    # Update final_label and mark as moved for manually reclassified emails.
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE emails SET final_label = ?, moved = 1, moved_at = ? WHERE id = ?",
        (new_label, datetime.now().isoformat(), email_id)
    )


def move_emails_from_mailbox(conn, mailbox, mailbox_name: str,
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

    def status_line():
        return (f"Checked: {stats['checked']} | "
                f"[green]Recommended: {stats['moved_recommended']}[/green] | "
                f"[cyan]Reassigned: {stats['moved_reassigned']}[/cyan] | "
                f"Not reviewed: {stats['not_reviewed']}")

    console.print(f"[bold]Scanning {mailbox_name} ({total} messages)...[/bold]")

    with console.status(status_line()) as status:
        for i in range(total - 1, -1, -1):
            # Check limit
            if limit is not None and total_moved() >= limit:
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

                # Check if already in destination (previous timed-out attempt)
                predicate = NSPredicate.predicateWithFormat_("messageId == %@", mail_id)
                existing = dest_mailbox.messages().filteredArrayUsingPredicate_(predicate)
                already_there = len(existing) > 0

                if already_there:
                    if verbose:
                        console.print(f"[dim]  Already in destination, skipping duplicate[/dim]")
                else:
                    # Step 2: Duplicate to destination account
                    msg.duplicateTo_withProperties_(dest_mailbox, None)

                    # Step 3: Wait for message to arrive in destination (IMAP sync)
                    if not wait_for_arrival(dest_mailbox, mail_id, status):
                        console.print(f"[red]Timed out waiting for {mail_id} in {final_label}[/red]")
                        stats["failed"] += 1
                        continue

                # Step 4: Move original to Gmail Trash (required for Gmail IMAP)
                msg.moveTo_(gmail_trash)

                mark_moved(conn, email_id)
                conn.commit()
                del pending_lookup[mail_id]

                if is_recommended:
                    stats["moved_recommended"] += 1
                else:
                    stats["moved_reassigned"] += 1

                if verbose:
                    console.print(f"[green]  Success[/green]")

            except Exception as e:
                console.print(f"[red]Error moving email {email_id}: {e}[/red]")
                if verbose:
                    console.print(f"[red]  mail_id: {mail_id}[/red]")
                stats["failed"] += 1

            status.update(status_line())

    conn.commit()
    return stats


def reconcile_moved_emails(conn, dest_mailbox_cache: dict,
                           pending_lookup: dict,
                           dry_run: bool = False, limit: int = None,
                           verbose: bool = False):
    # Search destination mailboxes for emails that were manually moved outside the app.
    # Updates database to reflect their actual location.
    stats = {
        "reconciled_accepted": 0,
        "reconciled_reclassified": 0,
        "still_missing": 0,
    }

    # Only search category mailboxes (skip INBOX, Trash, etc.)
    category_mailboxes = {name: mb for name, mb in dest_mailbox_cache.items()
                          if name in CATEGORIES}

    if not category_mailboxes:
        return stats

    items = list(pending_lookup.items())
    processed = 0

    def status_line():
        return (f"Checked: {processed} | "
                f"[green]Accepted: {stats['reconciled_accepted']}[/green] | "
                f"[cyan]Reclassified: {stats['reconciled_reclassified']}[/cyan] | "
                f"Missing: {stats['still_missing']}")

    console.print(f"\n[bold]Reconciling {len(items)} emails not found in source...[/bold]")

    with console.status(status_line()) as status:
        for mail_id, (email_id, final_label, _predicted_label, subject) in items:
            if limit is not None and (stats["reconciled_accepted"] + stats["reconciled_reclassified"]) >= limit:
                break

            processed += 1
            predicate = NSPredicate.predicateWithFormat_("messageId == %@", mail_id)

            found_in = None
            for dest_name, dest_mailbox in category_mailboxes.items():
                try:
                    matches = dest_mailbox.messages().filteredArrayUsingPredicate_(predicate)
                    if len(matches) > 0:
                        found_in = dest_name
                        break
                except Exception:
                    continue

            if found_in is None:
                stats["still_missing"] += 1
                if verbose:
                    subj_short = (subject[:50] + "...") if subject and len(subject) > 50 else (subject or "(no subject)")
                    console.print(f"[dim]Not found: {subj_short}[/dim]")
            elif found_in == final_label:
                stats["reconciled_accepted"] += 1
                if not dry_run:
                    mark_moved(conn, email_id)
                    conn.commit()
                if verbose:
                    console.print(f"[green]Reconciled (accepted): {subject or mail_id} -> {found_in}[/green]")
            else:
                stats["reconciled_reclassified"] += 1
                if not dry_run:
                    update_final_label_and_mark_moved(conn, email_id, found_in)
                    conn.commit()
                if verbose:
                    console.print(f"[cyan]Reconciled (reclassified): {subject or mail_id}: {final_label} -> {found_in}[/cyan]")

            status.update(status_line())

    if not dry_run:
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

    # Verify all destination mailboxes exist
    destinations = {label for _, label, _, _ in pending_lookup.values()}
    missing = destinations - set(dest_mailbox_cache.keys())
    if missing:
        console.print(f"[red]Error: Missing destination mailboxes: {', '.join(sorted(missing))}[/red]")
        console.print("[red]Create them manually in the mail client first.[/red]")
        conn.close()
        return

    # Only scan the Unsorted mailbox (where unlabelled emails live)
    if UNLABELLED_MAILBOX not in source_mailbox_cache:
        console.print(f"[red]Error: Source mailbox '{UNLABELLED_MAILBOX}' not found[/red]")
        console.print("[yellow]Available mailboxes in source account:[/yellow]")
        for name in sorted(source_mailbox_cache.keys()):
            console.print(f"[yellow]  {name}[/yellow]")
        conn.close()
        return
    mailbox_order = [UNLABELLED_MAILBOX]

    total_stats = {
        "checked": 0,
        "moved_recommended": 0,
        "moved_reassigned": 0,
        "not_reviewed": 0,
        "failed": 0,
        "reconciled_accepted": 0,
        "reconciled_reclassified": 0,
        "still_missing": 0,
    }

    try:
        for mailbox_name in mailbox_order:
            # Stop if we've moved everything or hit limit
            if not pending_lookup:
                break
            total_moved = total_stats["moved_recommended"] + total_stats["moved_reassigned"]
            if args.limit is not None and total_moved >= args.limit:
                break

            remaining_limit = None
            if args.limit is not None:
                remaining_limit = args.limit - total_moved

            mailbox = source_mailbox_cache[mailbox_name]
            stats = move_emails_from_mailbox(
                conn, mailbox, mailbox_name, dest_mailbox_cache, gmail_trash,
                pending_lookup, args.dry_run, remaining_limit, args.verbose
            )

            for key in stats:
                total_stats[key] += stats[key]

    except KeyboardInterrupt:
        conn.commit()
        console.print("\n[yellow]Interrupted. Progress saved.[/yellow]")
        conn.close()
        return

    # Reconcile emails that were manually moved outside the app
    total_moved = total_stats["moved_recommended"] + total_stats["moved_reassigned"]
    if pending_lookup and (args.limit is None or total_moved < args.limit):
        remaining_limit = None if args.limit is None else args.limit - total_moved
        reconcile_stats = reconcile_moved_emails(
            conn, dest_mailbox_cache, pending_lookup,
            args.dry_run, remaining_limit, args.verbose
        )
        for key in reconcile_stats:
            total_stats[key] += reconcile_stats[key]

    # Summary
    total_moved = total_stats["moved_recommended"] + total_stats["moved_reassigned"]
    total_reconciled = total_stats["reconciled_accepted"] + total_stats["reconciled_reclassified"]
    console.print("\n[bold]Summary:[/bold]")
    console.print(f"  Checked: {total_stats['checked']}")
    console.print(f"  [green]Moved (recommended): {total_stats['moved_recommended']}[/green]")
    console.print(f"  [cyan]Moved (reassigned): {total_stats['moved_reassigned']}[/cyan]")
    console.print(f"  Not reviewed: {total_stats['not_reviewed']}")
    if total_stats["failed"]:
        console.print(f"  [red]Failed: {total_stats['failed']}[/red]")
    if total_reconciled:
        console.print(f"  [green]Reconciled (accepted): {total_stats['reconciled_accepted']}[/green]")
        console.print(f"  [cyan]Reconciled (reclassified): {total_stats['reconciled_reclassified']}[/cyan]")
    if total_stats["still_missing"]:
        console.print(f"  [yellow]Still missing: {total_stats['still_missing']}[/yellow]")

    conn.close()


if __name__ == "__main__":
    main()

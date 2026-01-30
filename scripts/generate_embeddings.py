#!/usr/bin/env python3
# Generate embeddings for emails using nomic-embed-text via Ollama.
# Stores embeddings as numpy arrays serialized to BLOBs in the database.
#
# Usage:
#    python generate_embeddings.py               # Generate for all emails missing embeddings
#    python generate_embeddings.py --labelled    # Only labelled emails
#    python generate_embeddings.py --unlabelled  # Only unlabelled emails
#    python generate_embeddings.py --force       # Regenerate all embeddings

import argparse
import numpy as np
import ollama

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.console import Console

from db import get_connection

MODEL = "nomic-embed"
BATCH_SIZE = 100  # Commit every N embeddings

console = Console()


def preprocess_text(subject, sender_domain, body):
    """Prepare text for embedding - overweight subject and sender_domain."""
    subject = subject or "[No Subject]"
    sender_domain = sender_domain or "[Unknown]"
    body = body or ""
    return f"{subject} {subject} {subject} From: {sender_domain} {sender_domain} {sender_domain} {body}"


def generate_embedding(text):
    """Generate embedding for a single text string."""
    response = ollama.embed(model=MODEL, input=text)
    return np.array(response["embeddings"][0], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Generate embeddings for emails")
    parser.add_argument("--labelled", action="store_true", help="Only labelled emails")
    parser.add_argument("--unlabelled", action="store_true", help="Only unlabelled emails")
    parser.add_argument("--force", action="store_true", help="Regenerate all embeddings")
    args = parser.parse_args()

    conn = get_connection()
    cursor = conn.cursor()

    # Build query for emails needing embeddings
    conditions = []
    if not args.force:
        conditions.append("embeddings IS NULL")
    if args.labelled:
        conditions.append("is_labelled = 1")
    elif args.unlabelled:
        conditions.append("is_labelled = 0")

    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    cursor.execute(f"SELECT COUNT(*) FROM emails {where}")
    total = cursor.fetchone()[0]

    if total == 0:
        console.print("[yellow]No emails to process.[/yellow]")
        conn.close()
        return

    console.print(f"[bold]Generating embeddings for {total} emails using {MODEL}...[/bold]")

    cursor.execute(f"SELECT id, subject, sender_domain, body FROM emails {where}")

    processed = 0
    errors = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Embedding[/cyan]", total=total)

        for row in cursor.fetchall():
            email_id, subject, sender_domain, body = row

            try:
                text = preprocess_text(subject, sender_domain, body)
                embedding = generate_embedding(text)
                blob = embedding.tobytes()

                conn.execute(
                    "UPDATE emails SET embeddings = ? WHERE id = ?",
                    (blob, email_id)
                )
                processed += 1

                if processed % BATCH_SIZE == 0:
                    conn.commit()

            except Exception as e:
                errors += 1
                console.print(f"[yellow]Error on email {email_id}: {e}[/yellow]")

            progress.update(task, advance=1)

    conn.commit()
    conn.close()

    console.print(f"\n[green]Done: {processed} embeddings generated, {errors} errors[/green]")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Hybrid classification pipeline: SVC + LLM fallback.
# Classifies all unlabelled emails and writes predictions to the database.
#
# Usage:
#    python classify_emails.py              # Full run (SVC + LLM)
#    python classify_emails.py --svc-only   # SVC step only, skip LLM
#    python classify_emails.py --limit 10   # Only LLM-classify first N deferred emails
#    python classify_emails.py --reset      # Clear all predictions, start fresh

import json
import pickle
import argparse
import time
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TaskProgressColumn, TimeRemainingColumn,
)

from db import get_connection, PROJECT_ROOT, CATEGORIES, CLASSIFIER_EXCLUDED
from generate_embeddings import preprocess_text, generate_embedding
from llm_utils import build_system_prompt, classify_one

console = Console()

THRESHOLDS_PATH = PROJECT_ROOT / "config" / "thresholds.json"
SVC_MODEL_PATH = PROJECT_ROOT / "models" / "classifier.pkl"
EMBED_BATCH_SIZE = 100
LLM_COMMIT_INTERVAL = 10


# ---------------------------------------------------------------------------
# 1. Load Config
# ---------------------------------------------------------------------------

def load_config():
    with open(THRESHOLDS_PATH) as f:
        thresholds_data = json.load(f)

    with open(SVC_MODEL_PATH, "rb") as f:
        svc_model = pickle.load(f)

    console.print(f"Loaded SVC model from {SVC_MODEL_PATH}")
    console.print(f"Loaded thresholds from {THRESHOLDS_PATH}")
    console.print(f"Manual review threshold: {thresholds_data['manual_review']}")

    return svc_model, thresholds_data


# ---------------------------------------------------------------------------
# 2. Generate Missing Embeddings
# ---------------------------------------------------------------------------

def generate_missing_embeddings(conn):
    cur = conn.cursor()
    cur.execute("""
        SELECT COUNT(*) FROM emails
        WHERE is_labelled = 0 AND embeddings IS NULL
    """)
    total = cur.fetchone()[0]

    if total == 0:
        console.print("[green]All unlabelled emails have embeddings.[/green]")
        return

    console.print(f"Generating embeddings for {total} emails...")

    cur.execute("""
        SELECT id, subject, sender_domain, body FROM emails
        WHERE is_labelled = 0 AND embeddings IS NULL
    """)
    rows = cur.fetchall()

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

        for email_id, subject, sender_domain, body in rows:
            try:
                text = preprocess_text(subject, sender_domain, body)
                embedding = generate_embedding(text)
                conn.execute(
                    "UPDATE emails SET embeddings = ? WHERE id = ?",
                    (embedding.tobytes(), email_id),
                )
                processed += 1

                if processed % EMBED_BATCH_SIZE == 0:
                    conn.commit()
            except Exception as e:
                errors += 1
                if errors <= 5:
                    console.print(f"[yellow]Embedding error on {email_id}: {e}[/yellow]")

            progress.update(task, advance=1)

    conn.commit()
    console.print(f"[green]{processed} embeddings generated, {errors} errors[/green]")


# ---------------------------------------------------------------------------
# 3. SVC Classify
# ---------------------------------------------------------------------------

def svc_classify(conn, svc_model, thresholds_data):
    thresholds = thresholds_data["per_category"]

    cur = conn.cursor()
    cur.execute("""
        SELECT id, embeddings FROM emails
        WHERE is_labelled = 0 AND embeddings IS NOT NULL
          AND predicted_label IS NULL
    """)
    rows = cur.fetchall()

    if not rows:
        console.print("[yellow]No unlabelled emails with embeddings.[/yellow]")
        return 0, 0

    ids = np.array([r[0] for r in rows])
    X = np.array([np.frombuffer(r[1], dtype=np.float32) for r in rows])

    console.print(f"Running SVC on {len(ids)} emails...")

    preds = svc_model.predict(X)
    proba = svc_model.predict_proba(X)
    confidences = proba.max(axis=1)

    # Apply thresholds -- only write confident predictions
    confident_count = 0
    deferred_count = 0

    for i in range(len(ids)):
        pred = preds[i]
        conf = float(confidences[i])
        threshold = thresholds.get(pred, 0.99)

        if conf >= threshold:
            conn.execute("""
                UPDATE emails
                SET predicted_label = ?, confidence = ?, prediction_source = 'svc',
                    llm_reasoning = NULL,
                    svc_raw_prediction = ?, svc_raw_confidence = ?
                WHERE id = ?
            """, (pred, conf, pred, conf, int(ids[i])))
            confident_count += 1
        else:
            # Clear any stale SVC prediction so LLM can pick it up
            # But don't clear existing LLM predictions (checkpointing)
            conn.execute("""
                UPDATE emails
                SET predicted_label = NULL, confidence = NULL,
                    prediction_source = NULL, llm_reasoning = NULL,
                    svc_raw_prediction = ?, svc_raw_confidence = ?
                WHERE id = ? AND (prediction_source IS NULL OR prediction_source = 'svc')
            """, (pred, conf, int(ids[i])))
            deferred_count += 1

    conn.commit()

    console.print(
        f"[green]SVC confident: {confident_count}[/green]  "
        f"[yellow]Deferred to LLM: {deferred_count}[/yellow]"
    )

    return confident_count, deferred_count


# ---------------------------------------------------------------------------
# 4. LLM Classify
# ---------------------------------------------------------------------------

def llm_classify(conn, limit=None):
    # Find emails still needing classification
    cur = conn.cursor()
    cur.execute("""
        SELECT id, subject, sender, body, attachment_names, date_received
        FROM emails
        WHERE is_labelled = 0 AND predicted_label IS NULL
    """)
    rows = cur.fetchall()

    if not rows:
        console.print("[green]No emails need LLM classification.[/green]")
        return 0, 0

    emails = []
    for r in rows:
        emails.append({
            "id": r[0], "subject": r[1], "sender": r[2],
            "body": r[3], "attachment_names": r[4], "date_received": r[5],
        })

    if limit is not None and limit < len(emails):
        emails = emails[:limit]
        console.print(f"[yellow]Limiting to first {limit} emails[/yellow]")

    total = len(emails)
    est_minutes = total * 5 / 60
    est_hours = est_minutes / 60

    if est_hours >= 1:
        console.print(
            f"Classifying [bold]{total}[/bold] emails via LLM "
            f"(estimated ~{est_hours:.1f} hours at ~5 sec/email)"
        )
    else:
        console.print(
            f"Classifying [bold]{total}[/bold] emails via LLM "
            f"(estimated ~{est_minutes:.0f} min at ~5 sec/email)"
        )

    system_prompt = build_system_prompt()
    classified = 0
    failed = 0
    start = time.time()

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]LLM classifying[/cyan]", total=total)

            for email in emails:
                result = classify_one(system_prompt, email)

                predicted = result["category"]
                confidence = float(result.get("confidence", 0.0))
                reasoning = result.get("reasoning", "")

                if predicted == "UNKNOWN":
                    failed += 1

                conn.execute("""
                    UPDATE emails
                    SET predicted_label = ?, confidence = ?,
                        prediction_source = 'llm', llm_reasoning = ?
                    WHERE id = ?
                """, (predicted, confidence, reasoning, email["id"]))

                classified += 1
                if classified % LLM_COMMIT_INTERVAL == 0:
                    conn.commit()

                progress.update(task, advance=1)

    except KeyboardInterrupt:
        conn.commit()
        elapsed = time.time() - start
        console.print(
            f"\n[yellow]Interrupted after {classified}/{total} emails "
            f"in {elapsed:.0f}s. Progress saved.[/yellow]"
        )
        return classified, failed

    conn.commit()
    elapsed = time.time() - start
    rate = classified / elapsed if elapsed > 0 else 0

    console.print(
        f"[green]Done: {classified} emails in {elapsed:.0f}s "
        f"({rate:.2f} emails/sec), {failed} failures[/green]"
    )

    return classified, failed


# ---------------------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------------------

def print_summary(conn, thresholds_data):
    manual_review = thresholds_data["manual_review"]
    cur = conn.cursor()

    # Source breakdown
    cur.execute("""
        SELECT prediction_source, COUNT(*)
        FROM emails
        WHERE is_labelled = 0 AND predicted_label IS NOT NULL
        GROUP BY prediction_source
    """)
    source_counts = dict(cur.fetchall())

    table = Table(title="Classification Summary")
    table.add_column("Source")
    table.add_column("Count", justify="right")
    total_classified = 0
    for source in ["svc", "llm"]:
        count = source_counts.get(source, 0)
        total_classified += count
        table.add_row(source.upper(), str(count))
    table.add_row("[bold]Total classified[/bold]", f"[bold]{total_classified}[/bold]")

    # Unclassified
    cur.execute("""
        SELECT COUNT(*) FROM emails
        WHERE is_labelled = 0 AND predicted_label IS NULL
    """)
    unclassified = cur.fetchone()[0]
    table.add_row("[yellow]Unclassified[/yellow]", str(unclassified))

    # Failed (UNKNOWN)
    cur.execute("""
        SELECT COUNT(*) FROM emails
        WHERE is_labelled = 0 AND predicted_label = 'UNKNOWN'
    """)
    unknown = cur.fetchone()[0]
    table.add_row("[red]Failed (UNKNOWN)[/red]", str(unknown))
    console.print(table)

    # Per-category predictions
    cur.execute("""
        SELECT predicted_label, prediction_source, COUNT(*)
        FROM emails
        WHERE is_labelled = 0 AND predicted_label IS NOT NULL
          AND predicted_label != 'UNKNOWN'
        GROUP BY predicted_label, prediction_source
        ORDER BY predicted_label
    """)
    rows = cur.fetchall()

    cat_table = Table(title="Predictions by Category")
    cat_table.add_column("Category")
    cat_table.add_column("SVC", justify="right")
    cat_table.add_column("LLM", justify="right")
    cat_table.add_column("Total", justify="right")

    # Build lookup
    cat_source = {}
    for label, source, count in rows:
        if label not in cat_source:
            cat_source[label] = {"svc": 0, "llm": 0}
        cat_source[label][source] = count

    for cat in CATEGORIES:
        if cat in cat_source:
            svc_n = cat_source[cat].get("svc", 0)
            llm_n = cat_source[cat].get("llm", 0)
            cat_table.add_row(cat, str(svc_n), str(llm_n), str(svc_n + llm_n))
    console.print(cat_table)

    # Flagged for review
    cur.execute("""
        SELECT COUNT(*) FROM emails
        WHERE is_labelled = 0 AND predicted_label IS NOT NULL
          AND predicted_label != 'UNKNOWN'
          AND confidence < ?
    """, (manual_review,))
    review_count = cur.fetchone()[0]
    console.print(
        f"\nFlagged for manual review (confidence < {manual_review}): "
        f"[bold]{review_count}[/bold]"
    )


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

def reset_predictions(conn):
    conn.execute("""
        UPDATE emails
        SET predicted_label = NULL, confidence = NULL,
            prediction_source = NULL, llm_reasoning = NULL
        WHERE is_labelled = 0
    """)
    conn.commit()
    console.print("[yellow]All predictions cleared.[/yellow]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Hybrid SVC + LLM email classification pipeline"
    )
    parser.add_argument("--reset", action="store_true",
                        help="Clear all predictions before running")
    parser.add_argument("--svc-only", action="store_true",
                        help="Run SVC step only, skip LLM")
    parser.add_argument("--llm-only", action="store_true",
                        help="Skip SVC, only run LLM on unclassified emails")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only LLM-classify first N deferred emails")
    args = parser.parse_args()

    conn = get_connection()

    console.rule("[bold]1. Loading Config[/bold]")
    svc_model, thresholds_data = load_config()

    if args.reset:
        console.rule("[bold]Resetting Predictions[/bold]")
        reset_predictions(conn)

    if not args.llm_only:
        console.rule("[bold]2. Generating Missing Embeddings[/bold]")
        generate_missing_embeddings(conn)

        console.rule("[bold]3. SVC Classification[/bold]")
        svc_count, deferred_count = svc_classify(conn, svc_model, thresholds_data)
    else:
        console.print("[yellow]Skipping SVC (--llm-only)[/yellow]")

    if not args.svc_only:
        console.rule("[bold]4. LLM Classification[/bold]")
        llm_count, llm_failed = llm_classify(conn, limit=args.limit)

    console.rule("[bold]5. Summary[/bold]")
    print_summary(conn, thresholds_data)

    conn.close()
    console.print("\n[bold green]Done.[/bold green]")


if __name__ == "__main__":
    main()

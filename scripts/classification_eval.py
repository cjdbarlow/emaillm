#!/usr/bin/env python3
# Evaluate LLM classifier (gemma-3-12b) on the validation set.
# Compares standalone LLM accuracy to the SVC, and measures accuracy
# on the SVC-deferred subset (the emails the LLM handles in production)
# 
# DOES NOT modify the DB - just prints a report
# If you want to add LLM classifications to the DB, use classify_emails.py
#
# Usage:
#    python llm_classifier.py              # Full validation set
#    python llm_classifier.py --sample 50  # Quick test on 50 emails

import json
import pickle
import argparse
import time
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from rich.console import Console
from rich.table import Table
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TaskProgressColumn, TimeRemainingColumn,
)

from db import (
    get_connection, PROJECT_ROOT, CATEGORIES,
    CLASSIFIER_EXCLUDED, TRAIN_VAL_TEST_SPLIT,
)
from llm_utils import (
    MODEL, BODY_MAX_CHARS, FEW_SHOT_BODY_MAX,
    format_email, build_system_prompt, classify_one,
)

console = Console()

CLASSIFIER_CATEGORIES = [c for c in CATEGORIES if c not in CLASSIFIER_EXCLUDED]
THRESHOLDS_PATH = PROJECT_ROOT / "config" / "thresholds.json"
SVC_MODEL_PATH = PROJECT_ROOT / "models" / "classifier.pkl"


# ---------------------------------------------------------------------------
# 1. Load Validation Data
# ---------------------------------------------------------------------------

# Reproduce the exact train/val/test split from train_classifier.py for the
# 7 SVC categories, then add a separate 15% val split for Archive/Academic.
def load_val_data(conn):
    cur = conn.cursor()

    # --- 7 SVC categories (same split as train_classifier.py) ---
    placeholders = ",".join("?" for _ in CLASSIFIER_EXCLUDED)
    cur.execute(f"""
        SELECT id, human_label, embeddings
        FROM emails
        WHERE is_labelled = 1 AND embeddings IS NOT NULL
          AND human_label NOT IN ({placeholders})
    """, CLASSIFIER_EXCLUDED)
    rows = cur.fetchall()

    svc_ids = np.array([r[0] for r in rows])
    svc_y = np.array([r[1] for r in rows])
    svc_X = np.array([np.frombuffer(r[2], dtype=np.float32) for r in rows])

    train_frac, val_frac, test_frac = TRAIN_VAL_TEST_SPLIT

    # First split: separate test set
    X_rem, _, y_rem, _, ids_rem, _ = train_test_split(
        svc_X, svc_y, svc_ids,
        test_size=test_frac, stratify=svc_y, random_state=42,
    )
    # Second split: train vs val from remainder
    val_relative = val_frac / (train_frac + val_frac)
    _, X_val, _, y_val, _, ids_val = train_test_split(
        X_rem, y_rem, ids_rem,
        test_size=val_relative, stratify=y_rem, random_state=42,
    )

    # --- Archive + Academic (separate 15% val) ---
    cur.execute(f"""
        SELECT id, human_label
        FROM emails
        WHERE is_labelled = 1 AND embeddings IS NOT NULL
          AND human_label IN ({placeholders})
    """, CLASSIFIER_EXCLUDED)
    excl_rows = cur.fetchall()

    excl_ids = np.array([r[0] for r in excl_rows])
    excl_y = np.array([r[1] for r in excl_rows])

    _, excl_ids_val, _, excl_y_val = train_test_split(
        excl_ids, excl_y,
        test_size=test_frac, stratify=excl_y, random_state=42,
    )

    # --- Fetch full email content for all val IDs ---
    all_val_ids = np.concatenate([ids_val, excl_ids_val])

    ph = ",".join("?" for _ in all_val_ids)
    cur.execute(f"""
        SELECT id, subject, sender, body, attachment_names, date_received,
               human_label
        FROM emails WHERE id IN ({ph})
    """, all_val_ids.tolist())

    email_map = {}
    for row in cur.fetchall():
        email_map[row[0]] = {
            "id": row[0], "subject": row[1], "sender": row[2],
            "body": row[3], "attachment_names": row[4],
            "date_received": row[5], "human_label": row[6],
        }

    val_emails = [email_map[eid] for eid in all_val_ids if eid in email_map]

    return val_emails, X_val, y_val, ids_val


# ---------------------------------------------------------------------------
# 2. Build Prompt
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 3. Classify
# ---------------------------------------------------------------------------

# Run the LLM on all (or a sample of) val emails
def classify_emails(val_emails, system_prompt, sample_n=None):
    emails = val_emails
    if sample_n is not None and sample_n < len(val_emails):
        rng = np.random.RandomState(42)
        idx = rng.choice(len(val_emails), sample_n, replace=False)
        emails = [val_emails[i] for i in sorted(idx)]

    est_minutes = len(emails) * 8 / 60
    console.print(
        f"Classifying [bold]{len(emails)}[/bold] emails "
        f"(estimated ~{est_minutes:.0f} min at ~8 sec/email)"
    )

    results = []
    start = time.time()
    interrupted = False

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Classifying[/cyan]", total=len(emails))

            for email in emails:
                result = classify_one(system_prompt, email)
                results.append({
                    "id": email["id"],
                    "human_label": email["human_label"],
                    "predicted": result["category"],
                    "reasoning": result.get("reasoning", ""),
                    "confidence": result.get("confidence", 0.0),
                })
                progress.update(task, advance=1)
    except KeyboardInterrupt:
        interrupted = True

    elapsed = time.time() - start
    rate = len(results) / elapsed if elapsed > 0 else 0

    if interrupted:
        console.print(
            f"\n[yellow]Interrupted after {len(results)}/{len(emails)} emails "
            f"in {elapsed:.0f}s ({rate:.2f} emails/sec)[/yellow]"
        )
    else:
        console.print(
            f"\n[green]Done: {len(results)} emails in {elapsed:.0f}s "
            f"({rate:.2f} emails/sec)[/green]"
        )

    return results


# ---------------------------------------------------------------------------
# 4. Evaluate
# ---------------------------------------------------------------------------

def evaluate(results):
    y_true = [r["human_label"] for r in results]
    y_pred = [r["predicted"] for r in results]

    # Filter out failed predictions
    valid = [(t, p) for t, p in zip(y_true, y_pred) if p != "UNKNOWN"]
    n_failed = len(results) - len(valid)

    if not valid:
        console.print("[red]No valid predictions to evaluate.[/red]")
        return

    y_true_v, y_pred_v = zip(*valid)
    accuracy = sum(t == p for t, p in valid) / len(valid)

    console.print(
        f"\n[bold]Overall Accuracy: {accuracy:.4f}[/bold] "
        f"({len(valid)} classified, {n_failed} failed)"
    )

    # Which categories appear in our results
    labels = [c for c in CATEGORIES
              if c in set(y_true_v) or c in set(y_pred_v)]

    report = classification_report(
        y_true_v, y_pred_v, labels=labels,
        output_dict=True, zero_division=0,
    )

    # Per-category table
    table = Table(title="Per-Category Metrics (LLM)")
    table.add_column("Category")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Support", justify="right")

    for cat in labels:
        m = report.get(cat, {})
        table.add_row(
            cat,
            f"{m.get('precision', 0):.3f}",
            f"{m.get('recall', 0):.3f}",
            f"{m.get('f1-score', 0):.3f}",
            str(int(m.get("support", 0))),
        )
    console.print(table)

    # Confusion matrix
    cm = confusion_matrix(y_true_v, y_pred_v, labels=labels)
    ctable = Table(title="Confusion Matrix (rows=true, cols=predicted)")
    ctable.add_column("")
    for cat in labels:
        ctable.add_column(cat[:8], justify="right")
    for i, cat in enumerate(labels):
        row = [cat]
        for j in range(len(labels)):
            val = str(cm[i][j])
            if i != j and cm[i][j] > 0:
                val = f"[yellow]{val}[/yellow]"
            row.append(val)
        ctable.add_row(*row)
    console.print(ctable)


# ---------------------------------------------------------------------------
# 5. Compare with SVC
# ---------------------------------------------------------------------------

# Side-by-side comparison of SVC vs LLM on the 7 shared categories,
# plus LLM accuracy on the emails the SVC would defer to it.
def compare_with_svc(results, X_val_svc, y_val_svc, ids_val_svc):
    with open(SVC_MODEL_PATH, "rb") as f:
        svc_model = pickle.load(f)
    with open(THRESHOLDS_PATH) as f:
        thresholds_data = json.load(f)
    thresholds = thresholds_data["per_category"]

    # SVC predictions
    svc_preds = svc_model.predict(X_val_svc)
    svc_proba = svc_model.predict_proba(X_val_svc)
    svc_conf = svc_proba.max(axis=1)

    svc_report = classification_report(
        y_val_svc, svc_preds, labels=CLASSIFIER_CATEGORIES,
        output_dict=True, zero_division=0,
    )

    # Match LLM predictions to the SVC val set by ID
    llm_map = {r["id"]: r["predicted"] for r in results}

    llm_true, llm_pred = [], []
    for i, eid in enumerate(ids_val_svc):
        if eid in llm_map and llm_map[eid] != "UNKNOWN":
            llm_true.append(y_val_svc[i])
            llm_pred.append(llm_map[eid])

    n_matched = len(llm_true)
    n_total = len(ids_val_svc)

    llm_report = {}
    if llm_true:
        llm_report = classification_report(
            llm_true, llm_pred, labels=CLASSIFIER_CATEGORIES,
            output_dict=True, zero_division=0,
        )

    # Side-by-side table
    title = f"SVC vs LLM (7 categories, LLM evaluated on {n_matched}/{n_total})"
    table = Table(title=title)
    table.add_column("Category")
    table.add_column("SVC P", justify="right")
    table.add_column("SVC R", justify="right")
    table.add_column("LLM P", justify="right")
    table.add_column("LLM R", justify="right")

    for cat in CLASSIFIER_CATEGORIES:
        sm = svc_report.get(cat, {})
        lm = llm_report.get(cat, {})
        table.add_row(
            cat,
            f"{sm.get('precision', 0):.3f}",
            f"{sm.get('recall', 0):.3f}",
            f"{lm.get('precision', 0):.3f}" if lm else "-",
            f"{lm.get('recall', 0):.3f}" if lm else "-",
        )
    console.print(table)

    # --- SVC-deferred subset ---
    # Emails where SVC confidence < per-category threshold
    deferred_mask = np.array([
        svc_conf[i] < thresholds.get(svc_preds[i], 0.99)
        for i in range(len(svc_preds))
    ])
    n_deferred = int(deferred_mask.sum())

    console.print(f"\n[bold]SVC-deferred emails: {n_deferred}/{n_total}[/bold]")

    if n_deferred > 0:
        deferred_ids = ids_val_svc[deferred_mask]
        deferred_true = y_val_svc[deferred_mask]

        def_llm_true, def_llm_pred = [], []
        for i, eid in enumerate(deferred_ids):
            if eid in llm_map and llm_map[eid] != "UNKNOWN":
                def_llm_true.append(deferred_true[i])
                def_llm_pred.append(llm_map[eid])

        if def_llm_true:
            acc = sum(
                t == p for t, p in zip(def_llm_true, def_llm_pred)
            ) / len(def_llm_true)
            console.print(
                f"LLM accuracy on deferred: [bold]{acc:.3f}[/bold] "
                f"({len(def_llm_true)}/{n_deferred} evaluated)"
            )

            # Per-category breakdown of deferred
            cats_in_deferred = sorted(set(def_llm_true))
            if len(cats_in_deferred) > 1:
                def_report = classification_report(
                    def_llm_true, def_llm_pred, labels=cats_in_deferred,
                    output_dict=True, zero_division=0,
                )
                dtable = Table(title="LLM on SVC-Deferred (per category)")
                dtable.add_column("Category")
                dtable.add_column("Precision", justify="right")
                dtable.add_column("Recall", justify="right")
                dtable.add_column("Support", justify="right")

                for cat in cats_in_deferred:
                    dm = def_report.get(cat, {})
                    dtable.add_row(
                        cat,
                        f"{dm.get('precision', 0):.3f}",
                        f"{dm.get('recall', 0):.3f}",
                        str(int(dm.get("support", 0))),
                    )
                console.print(dtable)
        else:
            console.print("[yellow]No deferred emails in sample[/yellow]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LLM classifier on validation set"
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Classify a random sample of N emails instead of the full val set",
    )
    args = parser.parse_args()

    conn = get_connection()

    console.rule("[bold]1. Loading Validation Data[/bold]")
    val_emails, X_val_svc, y_val_svc, ids_val_svc = load_val_data(conn)
    conn.close()

    # Validation set summary
    counts = Counter(e["human_label"] for e in val_emails)
    table = Table(title="Validation Set")
    table.add_column("Category")
    table.add_column("Count", justify="right")
    for cat in CATEGORIES:
        if cat in counts:
            table.add_row(cat, str(counts[cat]))
    table.add_row("[bold]Total[/bold]", f"[bold]{len(val_emails)}[/bold]")
    console.print(table)

    console.rule("[bold]2. Building Prompt[/bold]")
    system_prompt = build_system_prompt()
    console.print(f"System prompt: {len(system_prompt)} chars")

    console.rule("[bold]3. Classifying Emails[/bold]")
    results = classify_emails(val_emails, system_prompt, sample_n=args.sample)

    if not results:
        console.print("[red]No results to evaluate.[/red]")
        return

    console.rule("[bold]4. LLM Evaluation[/bold]")
    evaluate(results)

    console.rule("[bold]5. SVC Comparison[/bold]")
    compare_with_svc(results, X_val_svc, y_val_svc, ids_val_svc)

    console.print("\n[bold green]Done.[/bold green]")


if __name__ == "__main__":
    main()

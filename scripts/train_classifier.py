#!/usr/bin/env python3
# Train an SVC classifier on labelled email embeddings.
# Excludes categories listed in config classifier_excluded; these will be LLM only
# Outputs models/classifier.pkl and config/thresholds.json.

import json
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from rich.console import Console
from rich.table import Table

from db import (
    get_connection, PROJECT_ROOT, CATEGORIES,
    CLASSIFIER_EXCLUDED, PRECISION_TARGETS, TRAIN_VAL_TEST_SPLIT,
)

console = Console()

CLASSIFIER_CATEGORIES = [c for c in CATEGORIES if c not in CLASSIFIER_EXCLUDED]
MODEL_PATH = PROJECT_ROOT / "models" / "classifier.pkl"
THRESHOLDS_PATH = PROJECT_ROOT / "config" / "thresholds.json"


# ---------------------------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------------------------

# Load up the labelled/categorised emails
def load_labelled_emails(conn):
    cur = conn.cursor()
    placeholders = ",".join("?" for _ in CLASSIFIER_EXCLUDED)
    cur.execute(f"""
        SELECT id, human_label, embeddings
        FROM emails
        WHERE is_labelled = 1 AND embeddings IS NOT NULL
          AND human_label NOT IN ({placeholders})
    """, CLASSIFIER_EXCLUDED)
    rows = cur.fetchall()

    ids = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    X = np.array([np.frombuffer(r[2], dtype=np.float32) for r in rows])

    # Print distribution
    table = Table(title="Training Data (classifier categories only)")
    table.add_column("Category")
    table.add_column("Count", justify="right")
    for cat in CLASSIFIER_CATEGORIES:
        table.add_row(cat, str(np.sum(y == cat)))
    table.add_row("[bold]Total[/bold]", f"[bold]{len(y)}[/bold]")
    console.print(table)

    return X, y, ids


# ---------------------------------------------------------------------------
# 2. Split Data
# ---------------------------------------------------------------------------

# Split into train/test/validation sets
def train_test_val_split(X, y):
    train_frac, val_frac, test_frac = TRAIN_VAL_TEST_SPLIT
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_frac, stratify=y, random_state=42
    )
    # val_frac as proportion of the remaining (1 - test_frac)
    val_relative = val_frac / (train_frac + val_frac)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_relative, stratify=y_temp, random_state=42
    )

    console.print(f"Train: {len(y_train)}  Val: {len(y_val)}  Test: {len(y_test)}")

    # Per-category split sizes
    table = Table(title="Split Sizes per Category")
    table.add_column("Category")
    table.add_column("Train", justify="right")
    table.add_column("Val", justify="right")
    table.add_column("Test", justify="right")
    for cat in CLASSIFIER_CATEGORIES:
        table.add_row(
            cat,
            str(np.sum(y_train == cat)),
            str(np.sum(y_val == cat)),
            str(np.sum(y_test == cat)),
        )
    console.print(table)

    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# 3. Train Model
# ---------------------------------------------------------------------------

# Train SVC with sklearn
def train_svc(X_train, y_train):
    console.print("Training SVC with CalibratedClassifierCV (5-fold)...")
    base_svc = SVC(kernel="rbf", random_state=42)
    model = CalibratedClassifierCV(base_svc, cv=5)
    model.fit(X_train, y_train)
    console.print("[green]Training complete.[/green]")
    return model


# ---------------------------------------------------------------------------
# 4. Evaluate
# ---------------------------------------------------------------------------

def evaluate_svc(model, X_val, y_val):
    # Validation metrics: accuracy, per-category P/R/F1, confusion matrix
    preds = model.predict(X_val)
    accuracy = np.mean(preds == y_val)

    console.print(f"\n[bold]Validation Accuracy: {accuracy:.4f}[/bold]")

    # Per-category metrics with targets
    report = classification_report(y_val, preds, labels=CLASSIFIER_CATEGORIES,
                                   output_dict=True, zero_division=0)

    table = Table(title="Per-Category Metrics (Validation)")
    table.add_column("Category")
    table.add_column("Precision", justify="right")
    table.add_column("Target P", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Support", justify="right")
    for cat in CLASSIFIER_CATEGORIES:
        m = report[cat]
        target = PRECISION_TARGETS.get(cat, "—")
        target_str = f"{target:.0%}" if isinstance(target, float) else target
        table.add_row(
            cat,
            f"{m['precision']:.3f}", target_str,
            f"{m['recall']:.3f}", f"{m['f1-score']:.3f}",
            str(int(m['support'])),
        )
    console.print(table)

    # Confusion matrix
    cm = confusion_matrix(y_val, preds, labels=CLASSIFIER_CATEGORIES)
    table = Table(title="Confusion Matrix (rows=true, cols=predicted)")
    table.add_column("")
    for cat in CLASSIFIER_CATEGORIES:
        table.add_column(cat[:8], justify="right")
    for i, cat in enumerate(CLASSIFIER_CATEGORIES):
        row = [cat]
        for j in range(len(CLASSIFIER_CATEGORIES)):
            val = str(cm[i][j])
            # Highlight off-diagonal > 0
            if i != j and cm[i][j] > 0:
                val = f"[yellow]{val}[/yellow]"
            row.append(val)
        table.add_row(*row)
    console.print(table)

    return accuracy


# ---------------------------------------------------------------------------
# 5. Calibrate Thresholds
# ---------------------------------------------------------------------------

def calibrate_thresholds(model, X_val, y_val):
    # Find the per-category confidence thresholds that meets the precision target
    proba = model.predict_proba(X_val)
    preds = model.predict(X_val)
    confidences = proba.max(axis=1)

    thresholds = {}
    table = Table(title="Threshold Calibration")
    table.add_column("Category")
    table.add_column("Target P", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("P@thresh", justify="right")
    table.add_column("Coverage", justify="right")
    table.add_column("Deferred %", justify="right")

    total_above = 0
    total_predictions = 0

    for cat in CLASSIFIER_CATEGORIES:
        target = PRECISION_TARGETS.get(cat, 0.85)
        mask = preds == cat
        total_predictions += mask.sum()

        if mask.sum() == 0:
            thresholds[cat] = 0.99
            table.add_row(cat, f"{target:.0%}", "0.99", "—", "—", "100%")
            continue

        cat_conf = confidences[mask]
        cat_correct = (y_val[mask] == cat)

        # Sort by confidence descending
        order = np.argsort(-cat_conf)
        sorted_conf = cat_conf[order]
        sorted_correct = cat_correct[order]

        # Cumulative precision at each cutoff
        cum_correct = np.cumsum(sorted_correct)
        cum_total = np.arange(1, len(sorted_correct) + 1)
        precisions = cum_correct / cum_total

        # Find lowest confidence where precision meets target
        threshold = 0.99
        best_idx = 0
        for i in range(len(precisions)):
            if precisions[i] >= target:
                threshold = float(sorted_conf[i])
                best_idx = i
            else:
                break

        thresholds[cat] = round(threshold, 4)

        # Stats at threshold
        n_above = best_idx + 1
        total_above += n_above
        p_at_thresh = float(precisions[best_idx]) if best_idx < len(precisions) else 0
        coverage = n_above / mask.sum()
        deferred_pct = 1 - coverage

        table.add_row(
            cat, f"{target:.0%}", f"{threshold:.4f}",
            f"{p_at_thresh:.3f}", f"{coverage:.1%}", f"{deferred_pct:.1%}",
        )

    console.print(table)

    # Overall LLM fallback rate
    all_above = sum(
        np.sum((preds == cat) & (confidences >= thresholds[cat]))
        for cat in CLASSIFIER_CATEGORIES
    )
    fallback_rate = 1 - (all_above / len(y_val)) if len(y_val) > 0 else 1
    console.print(f"\nOverall LLM fallback rate (val set): [bold]{fallback_rate:.1%}[/bold]")

    # Manual review threshold: 10th percentile of correct predictions, floor 0.50
    correct_mask = preds == y_val
    if correct_mask.sum() > 0:
        manual_review = max(0.50, float(np.percentile(confidences[correct_mask], 10)))
    else:
        manual_review = 0.50
    manual_review = round(manual_review, 4)
    console.print(f"Manual review threshold: [bold]{manual_review}[/bold]")

    return thresholds, manual_review


# ---------------------------------------------------------------------------
# 6. Save Outputs
# ---------------------------------------------------------------------------

def save_outputs(model, thresholds, manual_review):
    # Save model pickle and thresholds JSON
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    console.print(f"[green]Model saved to {MODEL_PATH}[/green]")

    output = {
        "per_category": thresholds,
        "manual_review": manual_review,
        "model": "svc_calibrated",
        "trained_categories": CLASSIFIER_CATEGORIES,
        "excluded_categories": CLASSIFIER_EXCLUDED,
        "note": "Archive and Academic are LLM-only. Below per_category threshold -> LLM. Below manual_review -> flag for review.",
    }
    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLDS_PATH.write_text(json.dumps(output, indent=2))
    console.print(f"[green]Thresholds saved to {THRESHOLDS_PATH}[/green]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    conn = get_connection()

    console.rule("[bold]1. Loading Data[/bold]")
    X, y, ids = load_labelled_emails(conn)
    conn.close()

    console.rule("[bold]2. Train/Val/Test Split[/bold]")
    X_train, X_val, X_test, y_train, y_val, y_test = train_test_val_split(X, y)

    console.rule("[bold]3. Training SVC Classifier[/bold]")
    model = train_svc(X_train, y_train)

    console.rule("[bold]4. Validation Metrics[/bold]")
    accuracy = evaluate_svc(model, X_val, y_val)

    console.rule("[bold]5. Threshold Calibration[/bold]")
    thresholds, manual_review = calibrate_thresholds(model, X_val, y_val)

    console.rule("[bold]6. Saving Outputs[/bold]")
    save_outputs(model, thresholds, manual_review)

    console.print("[bold green]Done.[/bold green]")


if __name__ == "__main__":
    main()

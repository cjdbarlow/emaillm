#!/usr/bin/env python3
# Post-move analysis: summarise what happened when emails were sorted.
# Produces console tables and figures in data/post_move_*.png.

import numpy as np
import matplotlib.pyplot as plt
from rich.console import Console
from rich.table import Table

from db import get_connection, CATEGORIES, PROJECT_ROOT

console = Console()
PLOT_DIR = PROJECT_ROOT / "data"


# ---------------------------------------------------------------------------
# 1. Helpers
# ---------------------------------------------------------------------------

def pct(n, total):
    return round(100 * n / total, 1) if total else 0.0


def query_rows(conn, sql, params=()):
    cur = conn.cursor()
    cur.execute(sql, params)
    return cur.fetchall()


# ---------------------------------------------------------------------------
# 2. Summary by category: moved counts, recommended vs adjusted, by source
# ---------------------------------------------------------------------------

def category_summary(conn):
    rows = query_rows(conn, """
        SELECT
            final_label,
            prediction_source,
            SUM(CASE WHEN final_label = predicted_label THEN 1 ELSE 0 END) as recommended,
            SUM(CASE WHEN final_label != predicted_label THEN 1 ELSE 0 END) as adjusted,
            COUNT(*) as total,
            ROUND(AVG(confidence), 3) as avg_conf
        FROM emails
        WHERE moved = 1
        GROUP BY final_label, prediction_source
        ORDER BY final_label, prediction_source
    """)

    # Build nested dict: category -> source -> stats
    data = {}
    for final, source, rec, adj, total, avg_conf in rows:
        if final not in data:
            data[final] = {}
        data[final][source] = {
            "recommended": rec, "adjusted": adj,
            "total": total, "avg_conf": avg_conf,
        }

    # Console table
    table = Table(title="Moved emails by category and prediction source")
    table.add_column("Category", style="bold")
    table.add_column("Source", style="dim")
    table.add_column("Total", justify="right")
    table.add_column("Recommended", justify="right", style="green")
    table.add_column("Adjusted", justify="right", style="cyan")
    table.add_column("Adjust %", justify="right")
    table.add_column("Avg conf", justify="right")

    for cat in sorted(data):
        first = True
        cat_total = sum(d["total"] for d in data[cat].values())
        for source in sorted(data[cat]):
            d = data[cat][source]
            table.add_row(
                cat if first else "",
                source,
                str(d["total"]),
                str(d["recommended"]),
                str(d["adjusted"]),
                f"{pct(d['adjusted'], d['total'])}%",
                f"{d['avg_conf']:.3f}" if d["avg_conf"] else "-",
            )
            first = False
        if len(data[cat]) > 1:
            cat_rec = sum(d["recommended"] for d in data[cat].values())
            cat_adj = sum(d["adjusted"] for d in data[cat].values())
            table.add_row(
                "", "[bold]both[/bold]", f"[bold]{cat_total}[/bold]",
                f"[bold]{cat_rec}[/bold]", f"[bold]{cat_adj}[/bold]",
                f"[bold]{pct(cat_adj, cat_total)}%[/bold]", "",
            )
        table.add_section()

    # Grand totals
    grand = query_rows(conn, """
        SELECT COUNT(*),
               SUM(CASE WHEN final_label = predicted_label THEN 1 ELSE 0 END),
               SUM(CASE WHEN final_label != predicted_label THEN 1 ELSE 0 END)
        FROM emails WHERE moved = 1
    """)[0]
    table.add_row(
        "[bold]TOTAL[/bold]", "", f"[bold]{grand[0]}[/bold]",
        f"[bold]{grand[1]}[/bold]", f"[bold]{grand[2]}[/bold]",
        f"[bold]{pct(grand[2], grand[0])}%[/bold]", "",
    )
    console.print(table)
    return data


# ---------------------------------------------------------------------------
# 3. Source comparison: SVC vs LLM agreement and adjustment rates
# ---------------------------------------------------------------------------

def source_comparison(conn):
    rows = query_rows(conn, """
        SELECT
            prediction_source,
            COUNT(*) as total,
            SUM(CASE WHEN final_label = predicted_label THEN 1 ELSE 0 END) as recommended,
            SUM(CASE WHEN final_label != predicted_label THEN 1 ELSE 0 END) as adjusted,
            ROUND(AVG(confidence), 3) as avg_conf
        FROM emails
        WHERE moved = 1
        GROUP BY prediction_source
    """)

    table = Table(title="Prediction source comparison")
    table.add_column("Source", style="bold")
    table.add_column("Total", justify="right")
    table.add_column("Recommended", justify="right", style="green")
    table.add_column("Adjusted", justify="right", style="cyan")
    table.add_column("Adjust %", justify="right")
    table.add_column("Avg conf", justify="right")

    for source, total, rec, adj, avg_conf in rows:
        table.add_row(
            source, str(total), str(rec), str(adj),
            f"{pct(adj, total)}%", f"{avg_conf:.3f}",
        )
    console.print(table)
    return rows


# ---------------------------------------------------------------------------
# 4. Confusion-style: where did adjusted emails go?
# ---------------------------------------------------------------------------

def adjustment_flows(conn):
    rows = query_rows(conn, """
        SELECT predicted_label, final_label, prediction_source, COUNT(*) as n
        FROM emails
        WHERE moved = 1 AND final_label != predicted_label
        GROUP BY predicted_label, final_label, prediction_source
        ORDER BY n DESC
    """)

    table = Table(title="Adjustment flows (predicted -> final)")
    table.add_column("Predicted", style="bold")
    table.add_column("->")
    table.add_column("Final", style="bold")
    table.add_column("Source", style="dim")
    table.add_column("Count", justify="right")

    for pred, final, source, n in rows:
        table.add_row(pred, "->", final, source, str(n))
    console.print(table)
    return rows


# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------

def plot_category_bar(conn):
    """Stacked bar: recommended vs adjusted per category."""
    rows = query_rows(conn, """
        SELECT final_label,
               SUM(CASE WHEN final_label = predicted_label THEN 1 ELSE 0 END) as rec,
               SUM(CASE WHEN final_label != predicted_label THEN 1 ELSE 0 END) as adj
        FROM emails WHERE moved = 1
        GROUP BY final_label ORDER BY rec + adj DESC
    """)
    cats = [r[0] for r in rows]
    rec = np.array([r[1] for r in rows])
    adj = np.array([r[2] for r in rows])

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(cats))
    ax.bar(x, rec, label="Recommended", color="#4CAF50", alpha=0.85)
    ax.bar(x, adj, bottom=rec, label="Adjusted", color="#2196F3", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=35, ha="right")
    ax.set_ylabel("Emails moved")
    ax.set_title("Moved emails by category: recommended vs adjusted")
    ax.legend()
    fig.tight_layout()
    path = PLOT_DIR / "post_move_categories.png"
    fig.savefig(path, dpi=150)
    console.print(f"[dim]Saved {path}[/dim]")
    plt.close(fig)


def plot_source_comparison(conn):
    """Side-by-side bars: SVC vs LLM adjust rates per category."""
    rows = query_rows(conn, """
        SELECT final_label, prediction_source,
               COUNT(*) as total,
               SUM(CASE WHEN final_label != predicted_label THEN 1 ELSE 0 END) as adj
        FROM emails WHERE moved = 1
        GROUP BY final_label, prediction_source
        ORDER BY final_label
    """)

    data = {}
    for cat, source, total, adj in rows:
        if cat not in data:
            data[cat] = {}
        data[cat][source] = pct(adj, total)

    cats = sorted(data.keys(), key=lambda c: sum(
        query_rows(conn, "SELECT COUNT(*) FROM emails WHERE moved = 1 AND final_label = ?", (c,))[0]
    ), reverse=True)

    # Simpler approach: re-query ordered
    cats = [r[0] for r in query_rows(conn, """
        SELECT final_label FROM emails WHERE moved = 1
        GROUP BY final_label ORDER BY COUNT(*) DESC
    """)]

    svc_rates = [data.get(c, {}).get("svc", 0) for c in cats]
    llm_rates = [data.get(c, {}).get("llm", 0) for c in cats]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, svc_rates, w, label="SVC", color="#FF9800", alpha=0.85)
    ax.bar(x + w / 2, llm_rates, w, label="LLM", color="#9C27B0", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=35, ha="right")
    ax.set_ylabel("Adjustment rate (%)")
    ax.set_title("Adjustment rate by category and prediction source")
    ax.legend()
    fig.tight_layout()
    path = PLOT_DIR / "post_move_source_comparison.png"
    fig.savefig(path, dpi=150)
    console.print(f"[dim]Saved {path}[/dim]")
    plt.close(fig)


def plot_adjustment_flows(conn):
    """Where did adjusted emails actually end up? Grouped bar of top flows."""
    rows = query_rows(conn, """
        SELECT predicted_label || ' -> ' || final_label as flow,
               prediction_source, COUNT(*) as n
        FROM emails
        WHERE moved = 1 AND final_label != predicted_label
        GROUP BY flow, prediction_source
        ORDER BY n DESC
        LIMIT 30
    """)

    # Collect unique flows and sources
    flow_totals = {}
    flow_source = {}
    for flow, source, n in rows:
        flow_totals[flow] = flow_totals.get(flow, 0) + n
        if flow not in flow_source:
            flow_source[flow] = {}
        flow_source[flow][source] = n

    # Top 15 flows by total
    top_flows = sorted(flow_totals, key=flow_totals.get, reverse=True)[:15]

    svc_vals = [flow_source.get(f, {}).get("svc", 0) for f in top_flows]
    llm_vals = [flow_source.get(f, {}).get("llm", 0) for f in top_flows]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(top_flows))
    w = 0.35
    ax.barh(x - w / 2, svc_vals, w, label="SVC", color="#FF9800", alpha=0.85)
    ax.barh(x + w / 2, llm_vals, w, label="LLM", color="#9C27B0", alpha=0.85)
    ax.set_yticks(x)
    ax.set_yticklabels(top_flows, fontsize=9)
    ax.set_xlabel("Count")
    ax.set_title("Top adjustment flows (predicted -> final)")
    ax.legend()
    ax.invert_yaxis()
    fig.tight_layout()
    path = PLOT_DIR / "post_move_adjustment_flows.png"
    fig.savefig(path, dpi=150)
    console.print(f"[dim]Saved {path}[/dim]")
    plt.close(fig)


def plot_confidence_vs_adjustment(conn):
    """Confidence distribution for recommended vs adjusted, by source."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    for ax, source in zip(axes, ["svc", "llm"]):
        rec = query_rows(conn, """
            SELECT confidence FROM emails
            WHERE moved = 1 AND prediction_source = ?
              AND final_label = predicted_label AND confidence IS NOT NULL
        """, (source,))
        adj = query_rows(conn, """
            SELECT confidence FROM emails
            WHERE moved = 1 AND prediction_source = ?
              AND final_label != predicted_label AND confidence IS NOT NULL
        """, (source,))

        rec_conf = [r[0] for r in rec]
        adj_conf = [r[0] for r in adj]

        bins = np.linspace(0, 1, 30)
        if rec_conf:
            ax.hist(rec_conf, bins=bins, alpha=0.7, label="Recommended",
                    color="#4CAF50", density=True)
        if adj_conf:
            ax.hist(adj_conf, bins=bins, alpha=0.7, label="Adjusted",
                    color="#2196F3", density=True)
        ax.set_title(f"{source.upper()}")
        ax.set_xlabel("Confidence")
        ax.legend()

    axes[0].set_ylabel("Density")
    fig.suptitle("Confidence distribution: recommended vs adjusted", y=1.02)
    fig.tight_layout()
    path = PLOT_DIR / "post_move_confidence.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    console.print(f"[dim]Saved {path}[/dim]")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    conn = get_connection()

    total = query_rows(conn, "SELECT COUNT(*) FROM emails WHERE moved = 1")[0][0]
    if total == 0:
        console.print("[yellow]No moved emails found.[/yellow]")
        conn.close()
        return

    console.print(f"\n[bold]{total:,} emails moved[/bold]\n")

    console.rule("Category summary")
    category_summary(conn)

    console.print()
    console.rule("Source comparison")
    source_comparison(conn)

    console.print()
    console.rule("Adjustment flows")
    adjustment_flows(conn)

    console.print()
    console.rule("Figures")
    plot_category_bar(conn)
    plot_source_comparison(conn)
    plot_adjustment_flows(conn)
    plot_confidence_vs_adjustment(conn)

    conn.close()
    console.print("\n[bold]Done.[/bold]")


if __name__ == "__main__":
    main()

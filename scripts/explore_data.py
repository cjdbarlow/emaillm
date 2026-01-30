#!/usr/bin/env python3
# Explore labelled email data: compute stats, domain analysis, centroid analysis.
# Outputs exploration_report.md and config/few_shot_examples.json.

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from rich.console import Console
from rich.table import Table

from db import get_connection, CATEGORIES, PROJECT_ROOT

console = Console()

REPORT_PATH = PROJECT_ROOT / "exploration_report.md"
FEW_SHOT_PATH = PROJECT_ROOT / "config" / "few_shot_examples.json"
PLOT_PATH = PROJECT_ROOT / "data" / "embedding_clusters.png"
PLOT_GRID_PATH = PROJECT_ROOT / "data" / "embedding_clusters_grid.png"
SANKEY_PATH = PROJECT_ROOT / "data" / "sankey.png"
SANKEY_3COL_PATH = PROJECT_ROOT / "data" / "sankey_3col.png"
HEATMAP_PATH = PROJECT_ROOT / "data" / "svc_vs_llm_heatmap.png"

SANKEY_ACCEPTED_COLOR = "#27ae60"
SANKEY_REASSIGNED_COLOR = "#e67e22"
SANKEY_UNREVIEWED_COLOR = "#aaaaaa"

# t-SNE parameter grid ranges (per distill.pub/2016/misread-tsne)
TSNE_PERPLEXITIES = [5, 30, 100]
TSNE_N_ITERS = [250, 1000, 5000]


# ---------------------------------------------------------------------------
# 1. Basic Statistics
# ---------------------------------------------------------------------------

def basic_stats(conn):
    """Category counts, distribution, avg body length, attachment frequency."""
    cur = conn.cursor()

    # Count and % per category
    cur.execute("""
        SELECT human_label, COUNT(*) as n,
               ROUND(AVG(LENGTH(body)), 0) as avg_body_len,
               ROUND(100.0 * SUM(CASE WHEN attachment_names IS NOT NULL
                     AND attachment_names != '' THEN 1 ELSE 0 END) / COUNT(*), 1) as attach_pct
        FROM emails
        WHERE is_labelled = 1
        GROUP BY human_label
        ORDER BY n DESC
    """)
    rows = cur.fetchall()

    total = sum(r[1] for r in rows)
    stats = []
    for label, n, avg_len, attach_pct in rows:
        stats.append({
            "category": label,
            "count": n,
            "pct": round(100 * n / total, 1),
            "avg_body_len": int(avg_len) if avg_len else 0,
            "attach_pct": attach_pct or 0.0,
        })

    # Print rich table
    table = Table(title="Category Distribution")
    table.add_column("Category")
    table.add_column("Count", justify="right")
    table.add_column("%", justify="right")
    table.add_column("Avg Body Len", justify="right")
    table.add_column("Attach %", justify="right")
    for s in stats:
        table.add_row(
            s["category"], str(s["count"]), f"{s['pct']}%",
            str(s["avg_body_len"]), f"{s['attach_pct']}%",
        )
    table.add_row("[bold]Total[/bold]", f"[bold]{total}[/bold]", "", "", "")
    console.print(table)

    return stats, total


# ---------------------------------------------------------------------------
# 2. Sender Domain Analysis
# ---------------------------------------------------------------------------

def sender_domain_analysis(conn):
    """Top domains per category + strong predictor domains."""
    cur = conn.cursor()

    # Top 10 domains per category
    top_domains = {}
    for cat in CATEGORIES:
        cur.execute("""
            SELECT sender_domain, COUNT(*) as n
            FROM emails
            WHERE is_labelled = 1 AND human_label = ? AND sender_domain IS NOT NULL
            GROUP BY sender_domain
            ORDER BY n DESC
            LIMIT 10
        """, (cat,))
        top_domains[cat] = cur.fetchall()

    # Strong predictors: domains with >=80% in one category, min 5 emails
    cur.execute("""
        SELECT sender_domain, human_label, COUNT(*) as n
        FROM emails
        WHERE is_labelled = 1 AND sender_domain IS NOT NULL
        GROUP BY sender_domain, human_label
    """)
    domain_cat_counts = {}
    for domain, label, n in cur.fetchall():
        domain_cat_counts.setdefault(domain, {})[label] = n

    strong_predictors = []
    for domain, cats in domain_cat_counts.items():
        total = sum(cats.values())
        if total < 5:
            continue
        for label, n in cats.items():
            if n / total >= 0.8:
                strong_predictors.append({
                    "domain": domain,
                    "category": label,
                    "count": n,
                    "total": total,
                    "pct": round(100 * n / total, 1),
                })
    strong_predictors.sort(key=lambda x: x["total"], reverse=True)

    # Print
    table = Table(title="Strong Predictor Domains (>=80%, min 5 emails)")
    table.add_column("Domain")
    table.add_column("Predicted Category")
    table.add_column("Count", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("%", justify="right")
    for sp in strong_predictors:
        table.add_row(
            sp["domain"], sp["category"],
            str(sp["count"]), str(sp["total"]), f"{sp['pct']}%",
        )
    console.print(table)

    return top_domains, strong_predictors


# ---------------------------------------------------------------------------
# 3. Centroid Analysis
# ---------------------------------------------------------------------------

def centroid_analysis(conn):
    """Compute centroids per category, find nearest emails, inter-centroid similarity."""
    cur = conn.cursor()

    # Load all labelled embeddings
    cur.execute("""
        SELECT id, subject, sender, body, human_label, embeddings
        FROM emails
        WHERE is_labelled = 1 AND embeddings IS NOT NULL
    """)
    rows = cur.fetchall()

    # Group by category
    by_cat = {cat: [] for cat in CATEGORIES}
    for email_id, subject, sender, body, label, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        by_cat[label].append({
            "id": email_id,
            "subject": subject,
            "sender": sender,
            "body": body,
            "vec": vec,
        })

    # Compute centroids
    centroids = {}
    for cat in CATEGORIES:
        if not by_cat[cat]:
            continue
        vecs = np.array([e["vec"] for e in by_cat[cat]])
        centroids[cat] = vecs.mean(axis=0)

    # Nearest emails to centroid per category
    nearest = {}
    for cat, centroid in centroids.items():
        emails = by_cat[cat]
        vecs = np.array([e["vec"] for e in emails])
        sims = cosine_similarity(centroid.reshape(1, -1), vecs)[0]
        ranked = sorted(zip(sims, emails), key=lambda x: x[0], reverse=True)
        nearest[cat] = [(sim, e) for sim, e in ranked[:10]]

    # Print top 10 per category
    for cat in CATEGORIES:
        if cat not in nearest:
            continue
        n_emails = len(by_cat[cat])
        title = f"Top 10 Nearest to Centroid: {cat} (n={n_emails})"
        if n_emails < 20:
            title += " [LOW SAMPLE]"
        table = Table(title=title)
        table.add_column("Rank", justify="right")
        table.add_column("Similarity", justify="right")
        table.add_column("Subject")
        table.add_column("Sender")
        for i, (sim, e) in enumerate(nearest[cat], 1):
            table.add_row(str(i), f"{sim:.4f}", (e["subject"] or "")[:60], (e["sender"] or "")[:40])
        console.print(table)

    # Inter-centroid similarity matrix
    cats_with_centroids = [c for c in CATEGORIES if c in centroids]
    if len(cats_with_centroids) > 1:
        matrix = np.array([centroids[c] for c in cats_with_centroids])
        sim_matrix = cosine_similarity(matrix)

        table = Table(title="Inter-Centroid Cosine Similarity")
        table.add_column("")
        for c in cats_with_centroids:
            table.add_column(c[:8], justify="right")
        for i, c in enumerate(cats_with_centroids):
            row = [c]
            for j in range(len(cats_with_centroids)):
                row.append(f"{sim_matrix[i][j]:.3f}")
            table.add_row(*row)
        console.print(table)
    else:
        sim_matrix = None

    # Build few-shot examples (top 3 per category)
    few_shot = {}
    for cat in CATEGORIES:
        if cat not in nearest:
            continue
        examples = []
        for sim, e in nearest[cat][:3]:
            body_preview = (e["body"] or "")[:1000]
            examples.append({
                "id": e["id"],
                "subject": e["subject"],
                "sender": e["sender"],
                "body_preview": body_preview,
                "similarity": round(float(sim), 4),
            })
        few_shot[cat] = examples

    return nearest, few_shot, centroids, cats_with_centroids, sim_matrix, by_cat


# ---------------------------------------------------------------------------
# 4. Embedding Scatter Plot
# ---------------------------------------------------------------------------

CATEGORY_COLOURS = {
    "Personal": "#e6194b",
    "Receipts": "#3cb44b",
    "Archive": "#a9a9a9",
    "Work": "#4363d8",
    "Education": "#f58231",
    "Academic": "#911eb4",
    "Finances and Affairs": "#42d4f4",
    "Newsletters": "#f032e6",
    "Projects": "#ffe119",
    "Technology": "#bfef45",
}

def plot_embeddings(by_cat):
    """t-SNE projection of all labelled embeddings, coloured by category.

    Produces two figures:
    - PLOT_PATH: canonical single plot (perplexity=50, full dataset)
    - PLOT_GRID_PATH: 3x3 grid across TSNE_PERPLEXITIES x TSNE_N_ITERS
    """
    labels = []
    vecs = []
    for cat in CATEGORIES:
        for e in by_cat[cat]:
            vecs.append(e["vec"])
            labels.append(cat)

    if not vecs:
        console.print("[yellow]No embeddings to plot.[/yellow]")
        return

    X = np.array(vecs)
    # Plot Archive first (background) then smaller categories on top
    plot_order = sorted(CATEGORIES, key=lambda c: len(by_cat[c]), reverse=True)

    # --- Canonical single plot ---
    console.print(f"Running t-SNE (perplexity=50) on {len(vecs)} embeddings...")
    coords = TSNE(n_components=2, perplexity=50, random_state=42, init="pca",
                  learning_rate="auto").fit_transform(X)

    fig, ax = plt.subplots(figsize=(14, 10))
    for cat in plot_order:
        mask = [i for i, l in enumerate(labels) if l == cat]
        if not mask:
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=CATEGORY_COLOURS[cat],
            label=f"{DISPLAY_NAMES.get(cat, cat)} ({len(mask)})",
            s=8, alpha=0.5,
        )
    ax.legend(markerscale=3, fontsize=9, loc="best")
    ax.set_title("t-SNE of Email Embeddings by Category")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    console.print(f"[green]Scatter plot saved to {PLOT_PATH}[/green]")

    # --- Parameter grid ---
    nrows, ncols = len(TSNE_N_ITERS), len(TSNE_PERPLEXITIES)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))

    for row, n_iter in enumerate(TSNE_N_ITERS):
        for col, perp in enumerate(TSNE_PERPLEXITIES):
            ax = axes[row][col]
            console.print(f"  t-SNE perplexity={perp}, steps={n_iter}...")
            coords = TSNE(n_components=2, perplexity=perp, max_iter=n_iter,
                          random_state=42, init="pca",
                          learning_rate="auto").fit_transform(X)
            for cat in plot_order:
                mask = [i for i, l in enumerate(labels) if l == cat]
                if not mask:
                    continue
                ax.scatter(
                    coords[mask, 0], coords[mask, 1],
                    c=CATEGORY_COLOURS[cat],
                    s=6, alpha=0.4,
                )
            ax.set_title(f"perplexity={perp}, steps={n_iter}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

    legend_elements = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=CATEGORY_COLOURS[cat],
               markersize=7, label=DISPLAY_NAMES.get(cat, cat))
        for cat in CATEGORIES
        if any(l == cat for l in labels)
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=5,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("t-SNE Parameter Grid: Email Embeddings", fontsize=13)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(PLOT_GRID_PATH, dpi=120)
    plt.close(fig)
    console.print(f"[green]Parameter grid saved to {PLOT_GRID_PATH}[/green]")


# ---------------------------------------------------------------------------
# 5. Sankey Diagram: predicted → final
# ---------------------------------------------------------------------------

def _hex_to_rgba(hex_color, alpha=0.45):
    """Convert #rrggbb hex to an rgba() string for plotly."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def plot_sankey(_conn=None):
    """Sankey: predicted_label → final_label (or 'Unreviewed').

    Always reads from data/emails.db. Rendered via plotly + kaleido.
    """
    import sqlite3
    from collections import defaultdict
    import plotly.graph_objects as go

    conn = sqlite3.connect(PROJECT_ROOT / "data" / "emails.db")
    cur = conn.cursor()
    cur.execute("""
        SELECT predicted_label,
               CASE WHEN final_label IS NULL OR final_label = '' THEN 'Unreviewed'
                    ELSE final_label END AS dest,
               COUNT(*) AS n
        FROM emails WHERE predicted_label IS NOT NULL
        GROUP BY predicted_label, dest
    """)
    rows = cur.fetchall()
    conn.close()

    src_cats = sorted(set(r[0] for r in rows))
    dst_cats = sorted(set(r[1] for r in rows))
    src_totals = defaultdict(int)
    dst_totals = defaultdict(int)
    for src, dst, n in rows:
        src_totals[src] += n
        dst_totals[dst] += n

    src_idx = {cat: i for i, cat in enumerate(src_cats)}
    dst_idx = {cat: i + len(src_cats) for i, cat in enumerate(dst_cats)}

    node_labels = [f"{DISPLAY_NAMES.get(c, c)}<br>{src_totals[c]:,}" for c in src_cats]
    node_colors = [CATEGORY_COLOURS.get(c, "#888888") for c in src_cats]
    for cat in dst_cats:
        node_labels.append(f"{DISPLAY_NAMES.get(cat, cat)}<br>{dst_totals[cat]:,}")
        node_colors.append("#cccccc" if cat == "Unreviewed" else CATEGORY_COLOURS.get(cat, "#888888"))

    link_source, link_target, link_value, link_color, link_custom = [], [], [], [], []
    for src, dst, n in rows:
        link_source.append(src_idx[src])
        link_target.append(dst_idx[dst])
        link_value.append(np.log1p(n))
        if dst == "Unreviewed":
            link_color.append(_hex_to_rgba(SANKEY_UNREVIEWED_COLOR))
        elif src == dst:
            link_color.append(_hex_to_rgba(SANKEY_ACCEPTED_COLOR))
        else:
            link_color.append(_hex_to_rgba(SANKEY_REASSIGNED_COLOR))
        link_custom.append(n)

    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=node_labels, color=node_colors, pad=20, thickness=20),
        link=dict(
            source=link_source, target=link_target,
            value=link_value, color=link_color,
            customdata=link_custom,
            hovertemplate="%{source.label} → %{target.label}: %{customdata:,}<extra></extra>",
        ),
    ))
    fig.update_layout(
        title_text="Predicted Category → Final Category",
        font=dict(size=14), width=1400, height=900,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    fig.write_image(str(SANKEY_PATH), scale=2)
    console.print(f"[green]Sankey saved to {SANKEY_PATH}[/green]")


def _sankey_trace(flows, domain_x):
    """Build a go.Sankey trace from (src, dst, n) flow tuples for a given x domain.

    Link widths are log1p-scaled; actual counts shown in labels and hover.
    """
    from collections import defaultdict
    import plotly.graph_objects as go

    src_totals = defaultdict(int)
    dst_totals = defaultdict(int)
    for src, dst, n in flows:
        src_totals[src] += n
        dst_totals[dst] += n

    src_cats = sorted(src_totals)
    dst_cats = sorted(dst_totals)
    src_idx = {cat: i for i, cat in enumerate(src_cats)}
    dst_idx = {cat: i + len(src_cats) for i, cat in enumerate(dst_cats)}

    node_labels = [f"{DISPLAY_NAMES.get(c, c)}<br>{src_totals[c]:,}" for c in src_cats]
    node_colors = [CATEGORY_COLOURS.get(c, "#888888") for c in src_cats]
    for cat in dst_cats:
        node_labels.append(f"{DISPLAY_NAMES.get(cat, cat)}<br>{dst_totals[cat]:,}")
        node_colors.append("#cccccc" if cat == "Unreviewed"
                           else CATEGORY_COLOURS.get(cat, "#888888"))

    link_source, link_target, link_value, link_color, link_custom = [], [], [], [], []
    for src, dst, n in flows:
        link_source.append(src_idx[src])
        link_target.append(dst_idx[dst])
        link_value.append(np.log1p(n))
        if dst == "Unreviewed":
            link_color.append(_hex_to_rgba(SANKEY_UNREVIEWED_COLOR))
        elif src == dst:
            link_color.append(_hex_to_rgba(SANKEY_ACCEPTED_COLOR))
        else:
            link_color.append(_hex_to_rgba(SANKEY_REASSIGNED_COLOR))
        link_custom.append(n)

    return go.Sankey(
        domain=dict(x=domain_x, y=[0, 1]),
        arrangement="snap",
        node=dict(label=node_labels, color=node_colors, pad=15, thickness=20),
        link=dict(
            source=link_source, target=link_target,
            value=link_value, color=link_color,
            customdata=link_custom,
            hovertemplate="%{source.label} → %{target.label}: %{customdata:,}<extra></extra>",
        ),
    )


def plot_sankey_3col():
    """Faceted Sankey: SVC predictions (left panel) and LLM predictions (right panel),
    each showing predicted category → final category with log1p-scaled band widths."""
    import sqlite3
    import plotly.graph_objects as go

    conn = sqlite3.connect(PROJECT_ROOT / "data" / "emails.db")
    cur = conn.cursor()
    cur.execute("""
        SELECT predicted_label,
               CASE WHEN final_label IS NULL OR final_label = '' THEN 'Unreviewed'
                    ELSE final_label END AS dest,
               COUNT(*) AS n
        FROM emails WHERE prediction_source = 'svc'
        GROUP BY predicted_label, dest
    """)
    svc_flows = cur.fetchall()
    cur.execute("""
        SELECT predicted_label,
               CASE WHEN final_label IS NULL OR final_label = '' THEN 'Unreviewed'
                    ELSE final_label END AS dest,
               COUNT(*) AS n
        FROM emails WHERE prediction_source = 'llm'
        GROUP BY predicted_label, dest
    """)
    llm_flows = cur.fetchall()
    conn.close()

    fig = go.Figure()
    fig.add_trace(_sankey_trace(svc_flows, [0.0, 0.46]))
    fig.add_trace(_sankey_trace(llm_flows, [0.54, 1.0]))

    fig.update_layout(
        annotations=[
            dict(x=0.23, y=1.05, text="SVC Predictions → Final",
                 showarrow=False, xref="paper", yref="paper",
                 font=dict(size=16, color="#333333")),
            dict(x=0.77, y=1.05, text="LLM Predictions → Final",
                 showarrow=False, xref="paper", yref="paper",
                 font=dict(size=16, color="#333333")),
        ],
        font=dict(size=13),
        width=2000, height=1000,
        margin=dict(l=20, r=20, t=80, b=20),
        paper_bgcolor="white",
    )
    fig.write_image(str(SANKEY_3COL_PATH), scale=2)
    console.print(f"[green]Faceted Sankey saved to {SANKEY_3COL_PATH}[/green]")


# ---------------------------------------------------------------------------
# 6. SVC vs LLM Quality Heatmap
# ---------------------------------------------------------------------------

def plot_svc_vs_llm_heatmap(svc_conf_max=None):
    """Divergent heatmap comparing SVC and LLM predictions for LLM-classified emails.

    For each (predicted_category, final_category) cell:
      - SVC count: emails where svc_raw_prediction == predicted AND final_label == final
      - LLM count: emails where predicted_label == predicted AND final_label == final
      - Color: (SVC - LLM) / (SVC + LLM), bounded [-1, 1]
        Blue  → SVC more often produces this (prediction, actual) pair
        Red   → LLM more often produces this pair
    Diagonal = accuracy comparison; off-diagonal = characteristic error patterns.
    Only includes reviewed emails (final_label IS NOT NULL).

    svc_conf_max: if set, restricts to emails where svc_raw_confidence < svc_conf_max.
    """
    import sqlite3
    import plotly.graph_objects as go

    if svc_conf_max is not None:
        out_path = PROJECT_ROOT / "data" / f"svc_vs_llm_heatmap_conf{svc_conf_max}.png"
        conf_clause = "AND svc_raw_confidence < ?"
        params = (svc_conf_max,)
        title_text = f"SVC vs LLM — emails where SVC confidence < {svc_conf_max}"
    else:
        out_path = HEATMAP_PATH
        conf_clause = ""
        params = ()
        title_text = ""

    conn = sqlite3.connect(PROJECT_ROOT / "data" / "emails.db")
    cur = conn.cursor()
    cur.execute(f"""
        SELECT svc_raw_prediction, predicted_label, final_label, COUNT(*) AS n
        FROM emails
        WHERE prediction_source = 'llm'
          AND svc_raw_prediction IS NOT NULL
          AND final_label IS NOT NULL AND final_label != ''
          {conf_clause}
        GROUP BY svc_raw_prediction, predicted_label, final_label
    """, params)
    rows = cur.fetchall()
    conn.close()

    cat_idx = {c: i for i, c in enumerate(CATEGORIES)}
    n = len(CATEGORIES)
    svc_mat = np.zeros((n, n))
    llm_mat = np.zeros((n, n))

    for svc_pred, llm_pred, final, count in rows:
        if svc_pred in cat_idx and final in cat_idx:
            svc_mat[cat_idx[svc_pred], cat_idx[final]] += count
        if llm_pred in cat_idx and final in cat_idx:
            llm_mat[cat_idx[llm_pred], cat_idx[final]] += count

    diff = svc_mat - llm_mat
    total = svc_mat + llm_mat
    norm_diff = np.where(total > 0, diff / total, np.nan)

    labels = [DISPLAY_NAMES.get(c, c) for c in CATEGORIES]

    text = []
    for i in range(n):
        row_text = []
        for j in range(n):
            t = int(total[i, j])
            if t == 0:
                row_text.append("")
            else:
                d = int(diff[i, j])
                row_text.append(f"+{d}" if d > 0 else str(d))
        text.append(row_text)

    fig = go.Figure(go.Heatmap(
        z=norm_diff,
        x=labels,
        y=labels,
        colorscale="RdBu",
        zmid=0,
        zmin=-1,
        zmax=1,
        colorbar=dict(
            title=dict(text="← LLM better    SVC better →", side="right"),
            tickvals=[-1, -0.5, 0, 0.5, 1],
        ),
        hovertemplate="Predicted: %{y}<br>Final: %{x}<br>Score: %{z:.2f}<extra></extra>",
    ))

    for i in range(n):
        for j in range(n):
            t = int(total[i, j])
            if t == 0:
                continue
            d = int(diff[i, j])
            label_text = f"+{d}" if d > 0 else str(d)
            val = norm_diff[i, j] if not np.isnan(norm_diff[i, j]) else 0
            text_color = "white" if abs(val) > 0.5 else "#333333"
            fig.add_annotation(
                x=labels[j],
                y=labels[i],
                text=label_text,
                showarrow=False,
                font=dict(size=10, color=text_color),
            )

    fig.update_layout(
        title_text=title_text,
        xaxis=dict(title="Final Category", tickangle=-45,
                   showgrid=False, zeroline=False),
        yaxis=dict(title="Predicted Category", autorange="reversed",
                   showgrid=False, zeroline=False),
        width=1000,
        height=900,
        margin=dict(l=150, r=120, t=120, b=150),
        font=dict(size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    fig.write_image(str(out_path), scale=2)
    console.print(f"[green]Heatmap saved to {out_path}[/green]")


# ---------------------------------------------------------------------------
# 7. Report & JSON Output
# ---------------------------------------------------------------------------

def write_report(stats, total, top_domains, strong_predictors,
                 nearest, few_shot, cats_with_centroids, sim_matrix, by_cat):
    """Write exploration_report.md."""
    lines = ["# Email Data Exploration Report\n"]

    # Basic stats
    lines.append("## Category Distribution\n")
    lines.append("| Category | Count | % | Avg Body Len | Attach % |")
    lines.append("|----------|------:|--:|-----------:|--------:|")
    for s in stats:
        lines.append(f"| {s['category']} | {s['count']} | {s['pct']}% | {s['avg_body_len']} | {s['attach_pct']}% |")
    lines.append(f"| **Total** | **{total}** | | | |")
    lines.append("")

    # Class imbalance notes
    counts = {s["category"]: s["count"] for s in stats}
    low = [s["category"] for s in stats if s["count"] < 30]
    if low:
        lines.append("### Class Imbalance Notes\n")
        for cat in low:
            n = counts.get(cat, 0)
            lines.append(f"- **{cat}** (n={n}): low sample count — centroid/few-shot may be unreliable. "
                         "Consider LLM fallback for classification.")
        lines.append("")

    # Sender domain analysis
    lines.append("## Sender Domain Analysis\n")
    lines.append("### Top Domains per Category\n")
    for cat in CATEGORIES:
        if cat not in top_domains or not top_domains[cat]:
            continue
        lines.append(f"**{cat}**\n")
        lines.append("| Domain | Count |")
        lines.append("|--------|------:|")
        for domain, n in top_domains[cat]:
            lines.append(f"| {domain} | {n} |")
        lines.append("")

    lines.append("### Strong Predictor Domains\n")
    lines.append("Domains where >=80% of emails (min 5) map to one category.\n")
    if strong_predictors:
        lines.append("| Domain | Category | Count | Total | % |")
        lines.append("|--------|----------|------:|------:|--:|")
        for sp in strong_predictors:
            lines.append(f"| {sp['domain']} | {sp['category']} | {sp['count']} | {sp['total']} | {sp['pct']}% |")
    else:
        lines.append("No strong predictor domains found.")
    lines.append("")

    # Centroid analysis
    lines.append("## Centroid Analysis\n")
    lines.append("### Top 10 Nearest to Centroid per Category\n")
    for cat in CATEGORIES:
        if cat not in nearest:
            continue
        n_emails = len(by_cat[cat])
        heading = f"**{cat}** (n={n_emails})"
        if n_emails < 20:
            heading += " — LOW SAMPLE: centroid may be unreliable"
        lines.append(f"{heading}\n")
        lines.append("| Rank | Similarity | Subject | Sender |")
        lines.append("|-----:|-----------:|---------|--------|")
        for i, (sim, e) in enumerate(nearest[cat], 1):
            subj = (e["subject"] or "").replace("|", "\\|")[:60]
            sndr = (e["sender"] or "").replace("|", "\\|")[:40]
            lines.append(f"| {i} | {sim:.4f} | {subj} | {sndr} |")
        lines.append("")

    # Inter-centroid matrix
    if sim_matrix is not None and cats_with_centroids:
        lines.append("### Inter-Centroid Similarity Matrix\n")
        header = "| |" + "|".join(c[:12] for c in cats_with_centroids) + "|"
        sep = "|---|" + "|".join("---:" for _ in cats_with_centroids) + "|"
        lines.append(header)
        lines.append(sep)
        for i, c in enumerate(cats_with_centroids):
            row = f"| {c[:12]} |" + "|".join(f" {sim_matrix[i][j]:.3f}" for j in range(len(cats_with_centroids))) + "|"
            lines.append(row)
        lines.append("")

    REPORT_PATH.write_text("\n".join(lines))
    console.print(f"\n[green]Report written to {REPORT_PATH}[/green]")


def write_few_shot(few_shot):
    """Write config/few_shot_examples.json."""
    FEW_SHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEW_SHOT_PATH.write_text(json.dumps(few_shot, indent=2, ensure_ascii=False))
    console.print(f"[green]Few-shot examples written to {FEW_SHOT_PATH}[/green]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    conn = get_connection()

    console.rule("[bold]1. Basic Statistics[/bold]")
    stats, total = basic_stats(conn)

    console.rule("[bold]2. Sender Domain Analysis[/bold]")
    top_domains, strong_predictors = sender_domain_analysis(conn)

    console.rule("[bold]3. Centroid Analysis[/bold]")
    nearest, few_shot, centroids, cats_with_centroids, sim_matrix, by_cat = centroid_analysis(conn)

    console.rule("[bold]4. Embedding Scatter Plot[/bold]")
    plot_embeddings(by_cat)

    console.rule("[bold]5. Sankey Diagrams[/bold]")
    plot_sankey(conn)
    plot_sankey_3col()

    console.rule("[bold]6. SVC vs LLM Heatmap[/bold]")
    plot_svc_vs_llm_heatmap()
    plot_svc_vs_llm_heatmap(svc_conf_max=0.7)

    console.rule("[bold]7. Writing Outputs[/bold]")
    write_report(stats, total, top_domains, strong_predictors,
                 nearest, few_shot, cats_with_centroids, sim_matrix, by_cat)
    write_few_shot(few_shot)

    conn.close()
    console.print("[bold green]Done.[/bold green]")


if __name__ == "__main__":
    main()

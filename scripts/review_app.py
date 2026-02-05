#!/usr/bin/env python3
# Streamlit app for reviewing and approving email predictions.
# Run: streamlit run scripts/review_app.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from db import DB_PATH, CATEGORIES, get_connection

MANUAL_REVIEW_THRESHOLD = 0.8004


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def get_conn():
    return get_connection()


@st.cache_data
def load_predictions():
    conn = get_conn()
    df = pd.read_sql_query("""
        SELECT id, mail_id, subject, sender, sender_domain, body,
               attachment_names, date_received, predicted_label,
               confidence, prediction_source, llm_reasoning,
               reviewed, final_label
        FROM emails
        WHERE is_labelled = 0 AND predicted_label IS NOT NULL
          AND predicted_label != 'UNKNOWN'
    """, conn)
    conn.close()
    return df


@st.cache_data
def load_labelled_counts():
    conn = get_conn()
    df = pd.read_sql_query("""
        SELECT human_label, COUNT(*) as n
        FROM emails WHERE is_labelled = 1
        GROUP BY human_label
    """, conn)
    conn.close()
    return df.set_index("human_label")["n"]


def approve_ids(ids):
    conn = get_conn()
    ph = ",".join("?" for _ in ids)
    conn.execute(f"""
        UPDATE emails SET reviewed = 1, final_label = predicted_label
        WHERE id IN ({ph})
    """, list(ids))
    conn.commit()
    conn.close()


def reassign_ids(ids, label):
    conn = get_conn()
    ph = ",".join("?" for _ in ids)
    conn.execute(f"""
        UPDATE emails SET reviewed = 1, final_label = ?
        WHERE id IN ({ph})
    """, [label] + list(ids))
    conn.commit()
    conn.close()


def reject_ids(ids):
    conn = get_conn()
    ph = ",".join("?" for _ in ids)
    conn.execute(f"""
        UPDATE emails SET reviewed = 1, final_label = NULL
        WHERE id IN ({ph})
    """, list(ids))
    conn.commit()
    conn.close()


def unapprove_ids(ids):
    conn = get_conn()
    ph = ",".join("?" for _ in ids)
    conn.execute(f"""
        UPDATE emails SET reviewed = 0, final_label = NULL
        WHERE id IN ({ph})
    """, list(ids))
    conn.commit()
    conn.close()


def refresh_fragment():
    st.cache_data.clear()
    st.rerun(scope="fragment")


def apply_filters(df):
    categories = st.session_state.get("filter_categories", CATEGORIES)
    source = st.session_state.get("filter_source", "All")
    conf_range = st.session_state.get("filter_confidence", (0.0, 1.0))
    unreviewed_only = st.session_state.get("filter_unreviewed", True)

    mask = df["predicted_label"].isin(categories)
    if source != "All":
        mask &= df["prediction_source"] == source.lower()
    mask &= df["confidence"].between(conf_range[0], conf_range[1])
    if unreviewed_only:
        mask &= df["reviewed"] == 0
    return df[mask]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(df):
    st.sidebar.header("Filters")

    categories = st.sidebar.multiselect(
        "Categories",
        options=CATEGORIES,
        default=CATEGORIES,
        key="filter_categories",
    )

    source = st.sidebar.radio("Source", ["All", "SVC", "LLM"], key="filter_source")

    conf_min, conf_max = st.sidebar.slider(
        "Confidence range",
        min_value=0.0, max_value=1.0,
        value=(0.0, 1.0), step=0.01,
        key="filter_confidence",
    )

    unreviewed_only = st.sidebar.checkbox("Show only unreviewed", value=True, key="filter_unreviewed")

    filtered = apply_filters(df)

    # Progress
    st.sidebar.divider()
    n_reviewed = int(df["reviewed"].sum())
    total = len(df)
    st.sidebar.metric("Reviewed", f"{n_reviewed:,} / {total:,}")
    st.sidebar.progress(n_reviewed / total if total > 0 else 0)

    reviewed = df[df["reviewed"] == 1]
    n_approved = int((reviewed["final_label"] == reviewed["predicted_label"]).sum())
    n_reassigned = int(
        (reviewed["final_label"].notna() & (reviewed["final_label"] != reviewed["predicted_label"])).sum()
    )
    n_rejected = int(reviewed["final_label"].isna().sum())
    st.sidebar.caption(
        f"Approved: {n_approved:,} / Reassigned: {n_reassigned:,} / Rejected: {n_rejected:,}"
    )

    st.sidebar.caption(f"Showing {len(filtered):,} of {total:,} emails")

    return filtered


# ---------------------------------------------------------------------------
# Overview tab
# ---------------------------------------------------------------------------

def render_overview(df):
    # Crosstab
    st.subheader("Category x Source")
    ct = pd.crosstab(df["predicted_label"], df["prediction_source"], margins=True)
    cat_order = [c for c in CATEGORIES if c in ct.index] + ["All"]
    ct = ct.reindex(index=[c for c in cat_order if c in ct.index])
    st.dataframe(ct, use_container_width=True)

    # Distribution comparison chart
    st.subheader("Predicted vs Labelled Distribution")

    cat_order_chart = [c for c in CATEGORIES if c in df["predicted_label"].values]
    pred_counts = df["predicted_label"].value_counts().reindex(cat_order_chart, fill_value=0)
    labelled = load_labelled_counts().reindex(cat_order_chart, fill_value=0)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    y = np.arange(len(cat_order_chart))
    h = 0.35

    ax1.barh(y + h/2, pred_counts.values, h, color="steelblue", label="Predicted (unlabelled)")
    ax1.set_xlabel("Predicted count", color="steelblue")
    ax1.tick_params(axis="x", labelcolor="steelblue")

    ax2 = ax1.twiny()
    ax2.barh(y - h/2, labelled.values, h, color="indianred", label="Labelled (human)")
    ax2.set_xlabel("Labelled count", color="indianred")
    ax2.tick_params(axis="x", labelcolor="indianred")

    ax1.set_yticks(y)
    ax1.set_yticklabels(cat_order_chart)
    ax1.invert_yaxis()

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Confidence histograms
    st.subheader("Confidence Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, source in zip(axes, ["svc", "llm"]):
        subset = df[df["prediction_source"] == source]["confidence"]
        subset.hist(bins=30, ax=ax)
        ax.set_title(f"{source.upper()} (n={len(subset):,})")
        ax.set_xlabel("Confidence")
        ax.axvline(MANUAL_REVIEW_THRESHOLD, color="red", linestyle="--",
                   label=f"Review ({MANUAL_REVIEW_THRESHOLD})")
        ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Progress table
    st.subheader("Review Progress")
    summary = df.groupby("predicted_label").agg(
        total=("id", "count"),
        reviewed=("reviewed", "sum"),
    ).astype(int)
    summary["remaining"] = summary["total"] - summary["reviewed"]
    summary = summary.reindex([c for c in CATEGORIES if c in summary.index])
    st.dataframe(summary, use_container_width=True)


# ---------------------------------------------------------------------------
# Review tab
# ---------------------------------------------------------------------------

@st.fragment
def render_review():
    df = load_predictions()
    filtered = apply_filters(df)

    if len(filtered) == 0:
        st.info("No emails match the current filters.")
        return

    # Prepare display table
    display = filtered[["predicted_label", "subject", "sender", "body",
                        "confidence", "prediction_source", "id"]].copy()
    display["body_preview"] = display["body"].fillna("").str[:100].str.replace("\n", " ", regex=False)
    display = display.drop(columns=["body"])
    display = display.sort_values("sender", ascending=True)

    # Add selection column
    display.insert(0, "select", False)

    # Paginate
    page_size = 20
    total_pages = max(1, (len(display) - 1) // page_size + 1)

    col1, col2 = st.columns([1, 4])
    with col1:
        page = st.number_input("Page", min_value=1, max_value=total_pages, value=1)
    with col2:
        st.caption(f"of {total_pages} ({len(display):,} emails)")

    start = (page - 1) * page_size
    end = start + page_size
    page_data = display.iloc[start:end].reset_index(drop=True)

    # Editable table
    edited = st.data_editor(
        page_data,
        column_config={
            "select": st.column_config.CheckboxColumn("Select", default=False),
            "id": st.column_config.NumberColumn("ID", width="small"),
            "subject": st.column_config.TextColumn("Subject", width="large"),
            "sender": st.column_config.TextColumn("Sender", width="medium"),
            "body_preview": st.column_config.TextColumn("Body", width="large"),
            "predicted_label": st.column_config.TextColumn("Predicted", width="medium"),
            "confidence": st.column_config.NumberColumn("Conf", format="%.3f", width="small"),
            "prediction_source": st.column_config.TextColumn("Source", width="small"),
        },
        hide_index=True,
        use_container_width=True,
        key=f"review_table_{page}",
    )

    selected_ids = edited[edited["select"]]["id"].tolist()

    # Action bar
    st.divider()
    col_a, col_b, col_c, col_d = st.columns(4)

    with col_a:
        if st.button("Approve selected", disabled=len(selected_ids) == 0):
            approve_ids(selected_ids)
            st.toast(f"Approved {len(selected_ids)} emails")
            refresh_fragment()

    with col_b:
        reassign_to = st.selectbox("Reassign to:", CATEGORIES, key="reassign_select")

    with col_c:
        if st.button("Reassign selected", disabled=len(selected_ids) == 0):
            reassign_ids(selected_ids, reassign_to)
            st.toast(f"Reassigned {len(selected_ids)} emails to {reassign_to}")
            refresh_fragment()

    with col_d:
        if st.button("Reject selected", disabled=len(selected_ids) == 0):
            reject_ids(selected_ids)
            st.toast(f"Rejected {len(selected_ids)} emails")
            refresh_fragment()

    st.divider()

    # Bulk actions (current page only)
    page_ids = page_data["id"].tolist()
    col_e, col_f, col_g = st.columns(3)
    with col_e:
        if st.button(f"Approve all {len(page_ids):,} on page"):
            approve_ids(page_ids)
            st.toast(f"Approved {len(page_ids):,} emails")
            refresh_fragment()

    with col_f:
        if st.button(f"Reassign all on page to {reassign_to}"):
            reassign_ids(page_ids, reassign_to)
            st.toast(f"Reassigned {len(page_ids):,} emails to {reassign_to}")
            refresh_fragment()

    with col_g:
        if st.button("Unapprove all on page"):
            unapprove_ids(page_ids)
            st.toast(f"Un-approved {len(page_ids):,} emails")
            refresh_fragment()

    # Email detail expander
    if selected_ids:
        st.subheader("Selected Email Detail")
        for eid in selected_ids[:5]:
            row = filtered[filtered["id"] == eid].iloc[0]
            with st.expander(f"ID {eid}: {row['subject'] or '[No Subject]'}"):
                st.text(f"From: {row['sender']}")
                st.text(f"Predicted: {row['predicted_label']} ({row['prediction_source'].upper()}, conf={row['confidence']:.3f})")
                if row.get("llm_reasoning"):
                    st.text(f"Reasoning: {row['llm_reasoning']}")
                st.divider()
                st.text(row.get("body") or "[No body]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Email Review", layout="wide")
    st.title("Email Prediction Review")

    df = load_predictions()
    filtered = render_sidebar(df)

    tab_overview, tab_review = st.tabs(["Overview", "Review"])

    with tab_overview:
        render_overview(df)

    with tab_review:
        render_review()


if __name__ == "__main__":
    main()

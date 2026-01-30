#!/usr/bin/env python3

# Calculate token/character counts in emails
# Use tiktoken to calculate token use across emails

import json
from pathlib import Path
import statistics
import matplotlib.pyplot as plt
import tiktoken

# Token truncation threshold
TOKEN_LIMIT = 8000


# Merge emails into one big chunk
def get_email_text(email: dict) -> str:
    parts = []
    if email.get("sender_email"):
        parts.append(f"From: {email['sender_email']}")
    if email.get("recipient_email"):
        parts.append(f"To: {email['recipient_email']}")
    if email.get("subject"):
        parts.append(f"Subject: {email['subject']}")
    if email.get("body"):
        parts.append(f"Body: {email['body']}")
    return "\n".join(parts)


def main():
    # Load emails
    emails_path = Path(__file__).parent / "resources" / "emails.json"
    with open(emails_path, 'r', encoding='utf-8') as f:
        emails = json.load(f)

    print(f"Loaded {len(emails)} emails\n")

    enc = tiktoken.get_encoding("cl100k_base")

    # Calculate stats
    char_counts = []
    token_counts = []

    for email in emails:
        text = get_email_text(email)
        char_counts.append(len(text))
        token_counts.append(len(enc.encode(text)))

    # Summary statistics
    print("\n" + "=" * 50)
    print("CHARACTER COUNTS")
    print("=" * 50)
    print(f"  Min:    {min(char_counts):,}")
    print(f"  Max:    {max(char_counts):,}")
    print(f"  Mean:   {statistics.mean(char_counts):,.0f}")
    print(f"  Median: {statistics.median(char_counts):,.0f}")
    print(f"  Stdev:  {statistics.stdev(char_counts):,.0f}")

    print("\n" + "=" * 50)
    print("TOKEN COUNTS (tiktoken cl100k_base)")
    print("=" * 50)
    print(f"  Min:    {min(token_counts):,}")
    print(f"  Max:    {max(token_counts):,}")
    print(f"  Mean:   {statistics.mean(token_counts):,.0f}")
    print(f"  Median: {statistics.median(token_counts):,.0f}")
    print(f"  Stdev:  {statistics.stdev(token_counts):,.0f}")

    # Percentiles
    print("\n" + "=" * 50)
    print("PERCENTILES")
    print("=" * 50)
    for p in [50, 75, 90, 95, 99]:
        char_p = statistics.quantiles(char_counts, n=100)[p-1]
        token_p = statistics.quantiles(token_counts, n=100)[p-1]
        print(f"  {p}th:  {char_p:,.0f} chars / {token_p:,.0f} tokens")

    # Truncation impact
    print("\n" + "=" * 50)
    print("TRUNCATION IMPACT")
    print("=" * 50)
    truncated = sum(1 for t in token_counts if t > TOKEN_LIMIT)
    pct = 100 * truncated / len(token_counts)
    print(f"  {TOKEN_LIMIT:,} tokens: {truncated:,} emails affected ({pct:.1f}%)")

    # Plot with marginal distributions
    XLIM, YLIM = 40000, 15000

    # Count excluded emails
    excluded = sum(1 for c, t in zip(char_counts, token_counts) if c > XLIM or t > YLIM)

    # Create figure with gridspec for marginals
    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                          hspace=0.05, wspace=0.05)

    ax_main = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    # Main scatter plot
    ax_main.scatter(char_counts, token_counts, alpha=0.3, s=5)
    ax_main.set_xlabel('Character Count')
    ax_main.set_ylabel('Token Count (tiktoken)')
    ax_main.set_xlim(0, XLIM)
    ax_main.set_ylim(0, YLIM)

    # Add token truncation line
    ax_main.axhline(y=TOKEN_LIMIT, color='red', linestyle='--', alpha=0.7)

    # Top marginal (character count distribution)
    ax_top.hist(char_counts, bins=100, range=(0, XLIM), alpha=0.7, color='steelblue')
    ax_top.set_ylabel('Count')
    ax_top.tick_params(labelbottom=False)

    # Right marginal (token count distribution)
    ax_right.hist(token_counts, bins=100, range=(0, YLIM), alpha=0.7,
                  color='steelblue', orientation='horizontal')
    ax_right.set_xlabel('Count')
    ax_right.tick_params(labelleft=False)
    ax_right.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, prune='lower'))  # Skip 0 tick, so it doesn't overlie the trailing 0 on the x-axis label of the main part of the figure

    # Title and caption
    fig.suptitle('Email Length: Characters vs Tokens', fontsize=12, y=0.98)
    fig.text(0.5, 0.01, f'Note: {excluded:,} emails excluded (beyond axis limits)',
             ha='center', fontsize=9, style='italic', color='gray')

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])

    output_path = Path(__file__).parent / "resources" / "email_length_plot.png"
    plt.savefig(output_path, dpi=150)
    print(f"\nPlot saved to: {output_path}")
    print(f"({excluded:,} emails excluded from plot - beyond axis limits)")

    # Token count histogram (log scale)
    import numpy as np
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    log_bins = np.logspace(np.log10(max(1, min(token_counts))), np.log10(max(token_counts)), 50)
    ax2.hist(token_counts, bins=log_bins, alpha=0.7, color='steelblue', edgecolor='white')
    ax2.set_xscale('log')
    ax2.set_xlabel('Token Count')
    ax2.set_ylabel('Number of Emails')
    ax2.set_title('Distribution of Email Token Counts')
    ax2.axvline(x=TOKEN_LIMIT, color='red', linestyle='--', alpha=0.7, label=f'Truncation limit ({TOKEN_LIMIT:,})')
    ax2.legend()
    plt.tight_layout()

    output_path2 = Path(__file__).parent / "resources" / "token_distribution.png"
    plt.savefig(output_path2, dpi=150)
    print(f"Token histogram saved to: {output_path2}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate markdown table of cluster labels from JSON."""

import json
import re
from pathlib import Path


def clean_label(label: str) -> str:
    """Clean up label."""
    if not label:
        return ""
    # Just truncate if too long for table readability
    if len(label) > 40:
        return label[:37] + "..."
    return label


def main():
    resources_dir = Path(__file__).parent / "resources"

    with open(resources_dir / "cluster_labels.json", "r") as f:
        data = json.load(f)

    models = sorted(data.keys())

    # Get all k values
    k_values = set()
    for model_data in data.values():
        k_values.update(int(k) for k in model_data.keys())
    k_values = sorted(k_values)

    lines = ["# Cluster Labels\n"]

    for k in k_values:
        lines.append(f"## k = {k}\n")

        # Header
        header = "| Cluster | " + " | ".join(models) + " |"
        separator = "|---------|" + "|".join(["----------" for _ in models]) + "|"
        lines.append(header)
        lines.append(separator)

        # Rows
        for cluster_id in range(k):
            row = [f"| {cluster_id} "]
            for model in models:
                model_data = data.get(model, {})
                k_data = model_data.get(str(k), {})
                cluster_data = k_data.get(str(cluster_id), {})
                label = clean_label(cluster_data.get("label", ""))
                row.append(f"| {label} ")
            row.append("|")
            lines.append("".join(row))

        lines.append("")

    output = "\n".join(lines)

    # Write to file
    output_path = resources_dir / "cluster_labels.md"
    with open(output_path, "w") as f:
        f.write(output)

    print(f"Written to {output_path}")
    print(output)


if __name__ == "__main__":
    main()

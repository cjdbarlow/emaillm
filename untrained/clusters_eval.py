#!/usr/bin/env python3
# Evaluate clustering methods on email embeddings

import json
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Configuration
KMEANS_RANGE = range(2, 51)  # k = 2..50
RANDOM_STATE = 42

# Model colors
MODEL_COLORS = {
    "snowflake-embed": "#3366cc",
    "nomic-embed": "#ff9900",
    "qwen-embed": "#109618",
}


def load_embeddings(resources_dir: Path) -> dict[str, np.ndarray]:
    """Load embeddings, return dict mapping model names to numpy arrays."""
    models = {}
    for path in resources_dir.glob("embeddings_*.json"):
        model_name = path.stem.replace("embeddings_", "")
        with open(path, "r") as f:
            data = json.load(f)
        valid = [d for d in data if d.get("embedding") is not None]
        models[model_name] = np.array([d["embedding"] for d in valid])
    return models


def evaluate_kmeans(embeddings: np.ndarray) -> tuple[dict[int, float], dict[int, float]]:
    """Run k-means for all k values, return (silhouette_scores, inertias)."""
    silhouette_scores = {}
    inertias = {}
    for k in KMEANS_RANGE:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        silhouette_scores[k] = silhouette_score(embeddings, labels)
        inertias[k] = kmeans.inertia_
    return silhouette_scores, inertias


def evaluate_hdbscan(embeddings: np.ndarray, min_cluster_sizes: list[int]) -> dict:
    """Run HDBSCAN with different min_cluster_size values."""
    results = {}
    for min_size in min_cluster_sizes:
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_size, metric="euclidean")
        labels = clusterer.fit_predict(embeddings)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = (labels == -1).sum()
        # Silhouette only if we have 2+ clusters and not all noise
        if n_clusters >= 2 and n_noise < len(labels):
            mask = labels != -1
            sil = silhouette_score(embeddings[mask], labels[mask])
        else:
            sil = None
        results[min_size] = {
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "noise_pct": round(100 * n_noise / len(labels), 1),
            "silhouette": round(sil, 3) if sil else None,
        }
    return results


def generate_kmeans_figure(
    all_silhouette: dict[str, dict[int, float]],
    all_inertia: dict[str, dict[int, float]],
    output_path: Path,
):
    """Generate figure showing silhouette scores and inertia for k-means."""
    _, axes = plt.subplots(1, 2, figsize=(12, 5))
    ks = list(KMEANS_RANGE)

    # Silhouette scores
    ax1 = axes[0]
    for model_name, scores in all_silhouette.items():
        color = MODEL_COLORS.get(model_name, "#666666")
        ax1.plot(ks, [scores[k] for k in ks], marker="o", markersize=3, label=model_name, color=color)
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Silhouette score")
    ax1.set_title("K-Means: Silhouette Score")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Inertia (normalised)
    ax2 = axes[1]
    for model_name, inertia in all_inertia.items():
        color = MODEL_COLORS.get(model_name, "#666666")
        values = [inertia[k] for k in ks]
        max_val = max(values)
        normalised = [v / max_val for v in values]
        ax2.plot(ks, normalised, marker="o", markersize=3, label=model_name, color=color)
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Normalised inertia")
    ax2.set_title("K-Means: Elbow Method (normalised)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved k-means figure to {output_path}")


def generate_condensed_tree(
    embeddings: np.ndarray,
    model_name: str,
    output_path: Path,
    min_cluster_size: int = 10,
):
    """Generate HDBSCAN condensed tree plot for a single model."""
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean", gen_min_span_tree=True)
    clusterer.fit(embeddings)

    fig, ax = plt.subplots(figsize=(12, 8))
    clusterer.condensed_tree_.plot(
        select_clusters=True,
        selection_palette=["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
                          "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe"],
        axis=ax,
    )
    ax.set_title(f"{model_name}: HDBSCAN Condensed Tree (min_cluster_size={min_cluster_size})")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    n_clusters = len(set(clusterer.labels_)) - (1 if -1 in clusterer.labels_ else 0)
    n_noise = (clusterer.labels_ == -1).sum()
    print(f"Saved condensed tree for {model_name} to {output_path}")
    print(f"  → {n_clusters} clusters, {n_noise} noise points ({100*n_noise/len(embeddings):.1f}%)")


def generate_hdbscan_figure(
    all_results: dict[str, dict],
    output_path: Path,
):
    """Generate figure showing HDBSCAN results across min_cluster_size."""
    _, axes = plt.subplots(1, 3, figsize=(15, 5))

    for model_name, results in all_results.items():
        color = MODEL_COLORS.get(model_name, "#666666")
        min_sizes = sorted(results.keys())
        n_clusters = [results[s]["n_clusters"] for s in min_sizes]
        noise_pct = [results[s]["noise_pct"] for s in min_sizes]
        silhouettes = [results[s]["silhouette"] for s in min_sizes]

        axes[0].plot(min_sizes, n_clusters, marker="o", markersize=4, label=model_name, color=color)
        axes[1].plot(min_sizes, noise_pct, marker="o", markersize=4, label=model_name, color=color)
        # Plot silhouette only where defined
        valid_sizes = [s for s, sil in zip(min_sizes, silhouettes) if sil is not None]
        valid_sil = [sil for sil in silhouettes if sil is not None]
        axes[2].plot(valid_sizes, valid_sil, marker="o", markersize=4, label=model_name, color=color)

    axes[0].set_xlabel("min_cluster_size")
    axes[0].set_ylabel("Number of clusters")
    axes[0].set_title("HDBSCAN: Cluster Count")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("min_cluster_size")
    axes[1].set_ylabel("Noise points (%)")
    axes[1].set_title("HDBSCAN: Noise Percentage")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("min_cluster_size")
    axes[2].set_ylabel("Silhouette score")
    axes[2].set_title("HDBSCAN: Silhouette (excl. noise)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved HDBSCAN figure to {output_path}")


def generate_dendrogram(
    embeddings: np.ndarray,
    model_name: str,
    output_path: Path,
    max_samples: int = 2000,
):
    """Generate hierarchical clustering dendrogram for a model."""
    # Sample if too many points (hierarchical clustering is O(n²) memory)
    if len(embeddings) > max_samples:
        np.random.seed(RANDOM_STATE)
        indices = np.random.choice(len(embeddings), max_samples, replace=False)
        sample = embeddings[indices]
        sampled = True
    else:
        sample = embeddings
        sampled = False

    # Compute linkage using Ward's method
    Z = linkage(sample, method="ward")

    # Plot dendrogram
    fig, ax = plt.subplots(figsize=(14, 8))
    dendrogram(
        Z,
        ax=ax,
        truncate_mode="lastp",
        p=50,  # Show last 50 merges
        leaf_rotation=90,
        leaf_font_size=8,
        show_contracted=True,
        color_threshold=0.7 * max(Z[:, 2]),  # Color clusters below 70% of max distance
    )

    title = f"{model_name}: Hierarchical Clustering Dendrogram (Ward's method)"
    if sampled:
        title += f" [sampled {max_samples}/{len(embeddings)}]"
    ax.set_title(title)
    ax.set_xlabel("Cluster size")
    ax.set_ylabel("Distance")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved dendrogram for {model_name} to {output_path}")


def main():
    resources_dir = Path(__file__).parent / "resources"

    print("Loading embeddings...")
    models = load_embeddings(resources_dir)
    print(f"Found models: {list(models.keys())}")

    # K-means evaluation
    print("\n=== K-Means Evaluation ===")
    all_silhouette = {}
    all_inertia = {}
    for model_name, embeddings in models.items():
        print(f"  {model_name} ({embeddings.shape})...")
        silhouette, inertia = evaluate_kmeans(embeddings)
        all_silhouette[model_name] = silhouette
        all_inertia[model_name] = inertia
        # Report best k by silhouette
        best_k = max(silhouette, key=silhouette.get)
        print(f"    Best silhouette: k={best_k} ({silhouette[best_k]:.3f})")

    generate_kmeans_figure(all_silhouette, all_inertia, resources_dir / "cluster_metrics_kmeans.png")

    # HDBSCAN evaluation
    print("\n=== HDBSCAN Evaluation ===")
    min_cluster_sizes = [3, 5, 8, 10, 15, 20, 25, 30, 40, 50]
    all_hdbscan = {}
    for model_name, embeddings in models.items():
        print(f"  {model_name}...")
        results = evaluate_hdbscan(embeddings, min_cluster_sizes)
        all_hdbscan[model_name] = results
        # Print summary
        for min_size, r in results.items():
            sil_str = f"{r['silhouette']:.3f}" if r["silhouette"] else "N/A"
            print(f"    min_size={min_size}: {r['n_clusters']} clusters, {r['noise_pct']}% noise, sil={sil_str}")

    generate_hdbscan_figure(all_hdbscan, resources_dir / "cluster_metrics_hdbscan.png")

    # Generate condensed tree for each model
    print("\n=== HDBSCAN Condensed Trees ===")
    for model_name, embeddings in models.items():
        generate_condensed_tree(
            embeddings,
            model_name,
            resources_dir / f"hdbscan_tree_{model_name}.png",
            min_cluster_size=10,
        )

    # Generate dendrograms
    print("\n=== Hierarchical Clustering Dendrograms ===")
    for model_name, embeddings in models.items():
        generate_dendrogram(
            embeddings,
            model_name,
            resources_dir / f"dendrogram_{model_name}.png",
        )

    print("\nDone!")


if __name__ == "__main__":
    main()

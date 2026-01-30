#!/usr/bin/env python3
# Compute visualisation data for email embeddings

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from umap import UMAP

# Configuration
CLUSTER_RANGE = range(2, 31)  # k = 2..30
MAX_NEIGHBORS = 20
RANDOM_STATE = 42

# Model colors
MODEL_COLORS = {
    "snowflake-embed": "#3366cc",
    "nomic-embed": "#ff9900",
    "qwen-embed": "#109618",
}

# Load emails from JSON
def load_emails(resources_dir: Path) -> list[dict]:
    with open(resources_dir / "emails.json", "r", encoding="utf-8") as f:
        return json.load(f)

# Load embeddings, return dict mapping model names to the data
def load_embeddings(resources_dir: Path) -> dict:
    models = {}
    for path in resources_dir.glob("embeddings_*.json"):
        model_name = path.stem.replace("embeddings_", "")
        with open(path, "r") as f:
            data = json.load(f)
        # Filter out any with errors
        valid = [d for d in data if d.get("embedding") is not None]
        models[model_name] = valid
    return models


# Get first 3 lines of an email body
def get_body_preview(body: str, n_lines: int = 3) -> str:
    lines = body.strip().split("\n")[:n_lines]
    return "\n".join(lines)

# Email metadata for visualisation
def build_email_metadata(emails: list[dict], indices: list[int]) -> list[dict]:
    metadata = []
    for i, idx in enumerate(indices):
        email = emails[idx]
        recipients = email.get("recipient_email", "")
        if recipients:
            recip_list = [r.strip() for r in recipients.split(",") if r.strip()]
        else:
            recip_list = []

        metadata.append({
            "idx": i,
            "original_idx": idx,
            "subject": email.get("subject", "(no subject)"),
            "sender": email.get("sender_email", ""),
            "recipients": recip_list,
            "date": email.get("date", ""),
            "body_preview": get_body_preview(email.get("body", "")),
            "body_full": email.get("body", ""),
        })
    return metadata


# Compare UMAP vs PCA
def compute_projections(embeddings: np.ndarray) -> dict:
    # UMAP
    umap = UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=15, min_dist=0.1)
    umap_coords = umap.fit_transform(embeddings)

    # PCA
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_coords = pca.fit_transform(embeddings)

    return {
        "umap_coords": umap_coords.tolist(),
        "pca_coords": pca_coords.tolist(),
    }


# Compute k-means clusters for all k values
def compute_clusters(embeddings: np.ndarray) -> tuple[dict[int, list[int]], dict[int, float]]:
    """Returns (clusters dict, silhouette_scores dict)"""
    clusters = {}
    silhouette_scores = {}
    for k in CLUSTER_RANGE:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        clusters[k] = labels.tolist()
        silhouette_scores[k] = round(silhouette_score(embeddings, labels), 3)
    return clusters, silhouette_scores

# Compute k-nearest-neighbours, returning original_indices (not positions)
def compute_neighbors(embeddings: np.ndarray, original_indices: list[int]) -> list[list[int]]:
    sim_matrix = cosine_similarity(embeddings)
    neighbors = []
    for i in range(len(embeddings)):
        # Get similarities for this embedding, excluding self
        sims = sim_matrix[i].copy()
        sims[i] = -1  # Exclude self
        # Get top MAX_NEIGHBORS positions
        top_positions = np.argsort(sims)[-MAX_NEIGHBORS:][::-1]
        # Convert positions to original_indices
        neighbor_indices = [original_indices[p] for p in top_positions]
        neighbors.append(neighbor_indices)
    return neighbors


def main():
    resources_dir = Path(__file__).parent / "resources"

    # Load emails
    print("Loading emails...")
    all_emails = load_emails(resources_dir)
    print(f"Loaded {len(all_emails)} emails")

    # Load embeddings
    print("Loading embeddings...")
    models_data = load_embeddings(resources_dir)
    print(f"Found models: {list(models_data.keys())}")

    if not models_data:
        print("No embedding files found!")
        return

    # Determine sample size from first model
    first_model = list(models_data.values())[0]
    n_sample = len(first_model)
    print(f"Sample size: {n_sample}")

    # Get original indices from embeddings
    sample_indices = [d["original_index"] for d in first_model]

    # Build email metadata
    print("Building email metadata...")
    email_metadata = build_email_metadata(all_emails, sample_indices)

    # Process each model
    models_output = {}
    for model_name, emb_data in models_data.items():
        print(f"\nProcessing {model_name}...")

        # Extract embeddings as numpy array
        embeddings = np.array([d["embedding"] for d in emb_data])
        print(f"  Embedding shape: {embeddings.shape}")

        # Get original indices for this model
        original_indices = [d["original_index"] for d in emb_data]

        # Compute projections
        print("  Computing projections...")
        projections = compute_projections(embeddings)

        # Compute clusters for all k values
        print(f"  Computing clusters for k={CLUSTER_RANGE.start}..{CLUSTER_RANGE.stop-1}...")
        clusters, silhouette_scores = compute_clusters(embeddings)

        # Compute neighbors (returns original_indices, not positions)
        print("  Computing neighbors...")
        neighbors = compute_neighbors(embeddings, original_indices)

        models_output[model_name] = {
            "color": MODEL_COLORS.get(model_name, "#666666"),
            "original_indices": original_indices,
            "umap_coords": projections["umap_coords"],
            "pca_coords": projections["pca_coords"],
            "clusters": clusters,
            "silhouette_scores": silhouette_scores,
            "neighbors": neighbors,
        }

    # Build output
    output = {
        "emails": email_metadata,
        "models": models_output,
    }

    # Save
    output_path = resources_dir / "visualisation_data.json"
    print(f"\nSaving to {output_path}...")
    with open(output_path, "w") as f:
        json.dump(output, f)

    print("Done!")


if __name__ == "__main__":
    main()

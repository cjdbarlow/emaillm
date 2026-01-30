#!/usr/bin/env python3
# Label the clusters using a local LLM

import json
import random
from pathlib import Path

import numpy as np
import requests
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

# Configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "granite-3.2:latest"
EMBEDDING_MODEL = "snowflake-embed"  # For label similarity checking
BATCH_SIZE = 25
MAX_ITERATIONS = 5
SIMILARITY_THRESHOLD = 0.85
RANDOM_STATE = 42

# Which clusters and models to process
CLUSTER_RANGE = range(2, 31)  # k values to process
MODELS_TO_PROCESS = None  # Set to None to process all models

# Load emails
def load_emails(resources_dir: Path) -> list[dict]:
    with open(resources_dir / "emails.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_embeddings(resources_dir: Path) -> dict:
    """Load embeddings, return dict mapping model names to data."""
    models = {}
    for path in resources_dir.glob("embeddings_*.json"):
        model_name = path.stem.replace("embeddings_", "")
        with open(path, "r") as f:
            data = json.load(f)
        valid = [d for d in data if d.get("embedding") is not None]
        models[model_name] = {
            "embeddings": np.array([d["embedding"] for d in valid]),
            "original_indices": [d["original_index"] for d in valid],
        }
    return models


def compute_clusters(embeddings: np.ndarray, k: int) -> np.ndarray:
    """Run k-means clustering and return labels."""
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    return kmeans.fit_predict(embeddings)


def get_body_preview(body: str, max_chars: int = 500) -> str:
    """Get a preview of the email body."""
    if not body:
        return ""
    clean = body.strip()
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars] + "..."


def sample_emails_from_cluster(
    emails: list[dict],
    original_indices: list[int],
    cluster_labels: np.ndarray,
    cluster_id: int,
    n: int,
    exclude_indices: set[int] = None,
) -> tuple[list[dict], set[int]]:
    """Sample n emails from a specific cluster, excluding previously sampled ones."""
    if exclude_indices is None:
        exclude_indices = set()

    # Get positions in embedding array that belong to this cluster
    cluster_positions = np.where(cluster_labels == cluster_id)[0]

    # Filter out already-sampled positions
    available_positions = [p for p in cluster_positions if p not in exclude_indices]

    if len(available_positions) == 0:
        return [], exclude_indices

    # Sample
    sample_size = min(n, len(available_positions))
    sampled_positions = random.sample(available_positions, sample_size)

    # Get the actual emails
    sampled_emails = []
    for pos in sampled_positions:
        orig_idx = original_indices[pos]
        email = emails[orig_idx]
        sampled_emails.append({
            "subject": email.get("subject", "(no subject)"),
            "sender": email.get("sender_email", ""),
            "body_preview": get_body_preview(email.get("body", "")),
        })

    # Update exclude set
    new_exclude = exclude_indices | set(sampled_positions)

    return sampled_emails, new_exclude


def format_emails_for_prompt(email_samples: list[dict]) -> str:
    """Format email samples for the LLM prompt."""
    parts = []
    for i, email in enumerate(email_samples, 1):
        parts.append(f"Email {i}:")
        parts.append(f"Subject: {email['subject']}")
        parts.append(f"From: {email['sender']}")
        parts.append(f"Body: {email['body_preview']}")
        parts.append("")
    return "\n".join(parts)


def generate_label(email_samples: list[dict], previous_label: str = None) -> str:
    """Generate a cluster label using the LLM."""
    emails_text = format_emails_for_prompt(email_samples)

    if previous_label is None:
        prompt = f"""Below are {len(email_samples)} emails from a cluster.

{emails_text}
What 1-3 word label should be used to group these emails? Reply with ONLY the label, no explanation. It is VERY IMPORTANT that the label is ONLY 1-3 words in length."""
    else:
        prompt = f"""Previous label: "{previous_label}"

More emails from this cluster:

{emails_text}
What 1-3 word label should be used to group these emails? Keep or revise the previous label. It is VERY IMPORTANT that the label is ONLY 1-3 words in length."""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 10,
                },
            },
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()
        label = result.get("response", "").strip()
        # Clean up the label - remove quotes if present
        label = label.strip('"\'')
        return label
    except Exception as e:
        print(f"    Error calling LLM: {e}")
        return None


def embed_label(label: str) -> np.ndarray:
    """Get embedding for a label using Ollama."""
    try:
        response = requests.post(
            "http://localhost:11434/api/embed",
            json={
                "model": EMBEDDING_MODEL,
                "input": label,
            },
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()
        return np.array(result["embeddings"][0])
    except Exception as e:
        print(f"    Error embedding label: {e}")
        return None


def labels_are_similar(emb1: np.ndarray, emb2: np.ndarray, threshold: float) -> bool:
    """Check if two label embeddings are similar enough."""
    if emb1 is None or emb2 is None:
        return False
    similarity = cosine_similarity([emb1], [emb2])[0][0]
    return similarity >= threshold


def label_cluster(
    cluster_id: int,
    emails: list[dict],
    original_indices: list[int],
    cluster_labels: np.ndarray,
) -> dict:
    """Label a single cluster using iterative sampling with semantic convergence."""
    exclude_indices = set()
    previous_label = None
    previous_embedding = None
    candidate_labels = []

    for iteration in range(MAX_ITERATIONS):
        # Sample emails
        email_samples, exclude_indices = sample_emails_from_cluster(
            emails, original_indices, cluster_labels, cluster_id, BATCH_SIZE, exclude_indices
        )

        if len(email_samples) == 0:
            # No more emails to sample
            break

        # Generate label
        label = generate_label(email_samples, previous_label)
        if label is None:
            continue

        candidate_labels.append(label)

        # Check for convergence
        if previous_label is not None:
            label_embedding = embed_label(label)
            if labels_are_similar(previous_embedding, label_embedding, SIMILARITY_THRESHOLD):
                return {
                    "label": label,
                    "converged": True,
                    "iterations": iteration + 1,
                }
            previous_embedding = label_embedding
        else:
            previous_embedding = embed_label(label)

        previous_label = label

    # No convergence - return the last label with all candidates
    return {
        "label": previous_label or "Unknown",
        "converged": False,
        "iterations": MAX_ITERATIONS,
        "candidate_labels": candidate_labels,
    }


def label_all_clusters(
    emails: list[dict],
    models_data: dict,
) -> dict:
    """Label all clusters for all models and k values."""
    results = {}

    # Filter models if specified
    models_to_run = models_data
    if MODELS_TO_PROCESS is not None:
        models_to_run = {k: v for k, v in models_data.items() if k in MODELS_TO_PROCESS}

    for model_name, model_info in models_to_run.items():
        print(f"\n=== Processing {model_name} ===")
        embeddings = model_info["embeddings"]
        original_indices = model_info["original_indices"]
        results[model_name] = {}

        for k in CLUSTER_RANGE:
            print(f"\n  k={k}:")
            cluster_labels = compute_clusters(embeddings, k)
            results[model_name][str(k)] = {}

            for cluster_id in range(k):
                cluster_size = np.sum(cluster_labels == cluster_id)
                print(f"    Cluster {cluster_id} (n={cluster_size})...", end=" ", flush=True)

                result = label_cluster(
                    cluster_id, emails, original_indices, cluster_labels
                )
                results[model_name][str(k)][str(cluster_id)] = result

                status = "converged" if result.get("converged") else f"no convergence ({result.get('iterations')} iters)"
                print(f"'{result.get('label')}' [{status}]")

    return results


def main():
    random.seed(RANDOM_STATE)
    resources_dir = Path(__file__).parent / "resources"

    # Load data
    print("Loading emails...")
    emails = load_emails(resources_dir)
    print(f"Loaded {len(emails)} emails")

    print("Loading embeddings...")
    models_data = load_embeddings(resources_dir)
    print(f"Found models: {list(models_data.keys())}")

    if not models_data:
        print("No embedding files found!")
        return

    # Label all clusters
    results = label_all_clusters(emails, models_data)

    # Save results
    output_path = resources_dir / "cluster_labels.json"
    print(f"\nSaving results to {output_path}...")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary stats
    total_clusters = 0
    converged_clusters = 0
    for model_results in results.values():
        for k_results in model_results.values():
            for cluster_result in k_results.values():
                total_clusters += 1
                if cluster_result.get("converged"):
                    converged_clusters += 1

    print(f"\n=== Summary ===")
    print(f"Total clusters labelled: {total_clusters}")
    print(f"Converged: {converged_clusters} ({100*converged_clusters/total_clusters:.1f}%)")
    print("Done!")


if __name__ == "__main__":
    main()

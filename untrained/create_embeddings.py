#!/usr/bin/env python3
# Create embeddings for emails

import json
import random
import requests
from pathlib import Path
from tqdm import tqdm
import tiktoken

# Configuration
OLLAMA_URL = "http://localhost:11434/api/embeddings"
MODELS = ["snowflake-embed", "nomic-embed", "qwen-embed"]
MAX_TOKENS = 8000
MAX_EMAILS = 30000  # Cap for testing

# Tokenizer
enc = tiktoken.get_encoding("cl100k_base")


def build_text(sender: str, recipient: str, subject: str, body: str) -> str:
    parts = []
    if sender:
        parts.append(f"From: {sender}")
    if recipient:
        parts.append(f"To: {recipient}")
    if subject:
        parts.append(f"Subject: {subject}")
    if body:
        parts.append(f"Body: {body}")
    return "\n".join(parts)


# Produce an email string for token embedding, trimmed to requirements
def get_email_text(email: dict) -> str:
    sender = email.get("sender_email", "")
    recipients = email.get("recipient_emails", [])
    recipient = ", ".join(recipients) if isinstance(recipients, list) else recipients
    subject = email.get("subject", "")
    body = email.get("body", "")

    text = build_text(sender, recipient, subject, body)
    tokens = enc.encode(text)

    # If too long, trim recipients to first 5 email addresses
    if len(tokens) > MAX_TOKENS:
        if len(recipients) > 5:
            recipient = ", ".join(recipients[:5]) + "..."
        text = build_text(sender, recipient, subject, body)
        tokens = enc.encode(text)

    # If still too long, truncate to MAX_TOKENS
    if len(tokens) > MAX_TOKENS:
        text = enc.decode(tokens[:MAX_TOKENS])

    return text

# Get email embeddings
def get_embedding(text: str, model: str) -> list[float]:
    response = requests.post(
        OLLAMA_URL,
        json={"model": model, "prompt": text},
        timeout=60
    )
    response.raise_for_status()
    return response.json()["embedding"]

# Process emails for a single model
def process_model(model: str, emails: list, original_indices: list, resources_dir: Path):
    print(f"\n{'='*50}")
    print(f"Processing with {model}")
    print(f"{'='*50}")

    output_path = resources_dir / f"embeddings_{model}.json"
    results = []

    # Process emails
    for i in tqdm(range(len(emails))):
        email = emails[i]
        text = get_email_text(email)

        try:
            embedding = get_embedding(text, model)
            results.append({
                "original_index": original_indices[i],
                "embedding": embedding
            })
        except Exception as e:
            print(f"\nError at index {i}: {e}")
            results.append({
                "original_index": original_indices[i],
                "embedding": None,
                "error": str(e)
            })

        # Save progress every 100 emails
        if (i + 1) % 100 == 0:
            save_results(results, output_path)

    # Final save
    save_results(results, output_path)

    # Print stats
    successful = sum(1 for r in results if r.get("embedding") is not None)
    print(f"Done! {successful}/{len(results)} embeddings created")

    if successful > 0:
        sample = next(r for r in results if r.get("embedding"))
        print(f"Embedding dimension: {len(sample['embedding'])}")


def main():
    # Load emails
    emails_path = Path(__file__).parent / "resources/emails.json"
    with open(emails_path, 'r', encoding='utf-8') as f:
        all_emails = json.load(f)

    # Sample for testing if MAX_EMAILS < total
    if MAX_EMAILS < len(all_emails):
        random.seed(42)  # Reproducible sampling
        original_indices = random.sample(range(len(all_emails)), MAX_EMAILS)
        emails = [all_emails[i] for i in original_indices]
        print(f"Loaded {len(all_emails)} emails, randomly sampled {len(emails)} for testing")
    else:
        emails = all_emails
        original_indices = list(range(len(all_emails)))
        print(f"Loaded {len(all_emails)} emails, using all")

    resources_dir = Path(__file__).parent / "resources"

    # Process each model
    for model in MODELS:
        process_model(model, emails, original_indices, resources_dir)


def save_results(results: list, path: Path):
    """Save results to JSON."""
    with open(path, 'w') as f:
        json.dump(results, f)

if __name__ == "__main__":
    main()

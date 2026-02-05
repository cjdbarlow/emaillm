#!/usr/bin/env python3
# Shared LLM utilities for classification pipeline and evaluation.
# Both classify_emails.py and classification_eval.py import from here.

import json
import ollama
from datetime import datetime

from db import CATEGORIES, CATEGORY_DESCRIPTIONS

MODEL = "gemma-3-12b"
BODY_MAX_CHARS = 1500
FEW_SHOT_BODY_MAX = 400


def build_system_prompt():
    """Build the LLM system prompt from category definitions."""
    lines = [
        "You are an expert email classifier. Classify the email into exactly one of the following categories. Your response for CategoryName must match EXACTLY one of the categories in the below list:",
    ]
    for i, cat in enumerate(CATEGORIES, 1):
        desc = CATEGORY_DESCRIPTIONS.get(cat, "")
        lines.append(f"{i}. {cat}: {desc}")

    lines.append(
        'Respond with JSON only: '
        '{"category": "CategoryName", "reasoning": "one sentence", "confidence": 0.85}'
    )

    return "\n".join(lines)


def format_email(email):
    """Format an email dict into a user prompt string."""
    date_str = ""
    if email.get("date_received"):
        try:
            date_str = datetime.fromtimestamp(email["date_received"]).strftime(
                "%Y-%m-%d"
            )
        except Exception:
            pass

    body = (email.get("body") or "")[:BODY_MAX_CHARS]
    attachments = email.get("attachment_names") or "None"
    subject = email.get("subject") or "[No Subject]"
    sender = email.get("sender") or "Unknown"

    return (
        f"Classify this email:\n\n"
        f"From: {sender}\n"
        f"Subject: {subject}\n"
        f"Date: {date_str}\n"
        f"Attachments: {attachments}\n\n"
        f"Body:\n{body}"
    )


def classify_one(system_prompt, email):
    """Classify a single email via Ollama, retrying up to 3 times on failure."""
    user_prompt = format_email(email)

    for attempt in range(3):
        try:
            response = ollama.chat(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format="json",
            )
            text = response["message"]["content"]
            result = json.loads(text)
            category = result.get("category", "")

            # Normalise case variations
            for cat in CATEGORIES:
                if category.strip().lower() == cat.lower():
                    result["category"] = cat
                    return result
        except (json.JSONDecodeError, KeyError, Exception):
            continue

    return {"category": "UNKNOWN", "reasoning": "failed after 3 attempts",
            "confidence": 0.0}

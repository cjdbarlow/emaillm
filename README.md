# EmaiLLM

Hybrid machine learning and local language model email classifier for Apple mail, written in python. In brief:

- Extracts emails from Apple Mail using Applescript (slow ++) via ScriptingBridge
- Generates embeddings with a local model (Ollama)
- Produces some semantic summary statistics
- Organises unsorted emails so they fit into existing groups


## Setup and Configuration

Create `config/accounts.json` with your Apple Mail account names and desired categories:

```json
{
  "labelled_account": "My Sorted Mail",
  "unlabelled_account": "My Gmail",
  "categories": [
    "Personal",
    "Work",
    "Finance",
    "Shopping",
    "Newsletters"
  ]
}
```

- **labelled_account**: Account containing mailboxes with category names. These are used as labelled training data.
- **unlabelled_account**: Account whose inbox contains unsorted emails to classify.
- **categories**: List of categories. Each must correspond to a mailbox name in the labelled account.

## Usage

Run scripts from the `scripts/` directory:

```bash
# Extract emails from Apple Mail into the database
python scripts/mail_extractor.py --labelled     # labelled emails from category mailboxes
python scripts/mail_extractor.py --unlabelled   # unlabelled emails from inbox
python scripts/mail_extractor.py --all          # both
python scripts/mail_extractor.py --stats        # show database stats

# Generate embeddings (requires Ollama with nomic-embed-text)
python scripts/generate_embeddings.py
python scripts/generate_embeddings.py --force   # regenerate all

# Explore data and generate reports
python scripts/explore_data.py
```
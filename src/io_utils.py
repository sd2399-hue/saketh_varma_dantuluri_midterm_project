import pandas as pd
from pathlib import Path

def load_transactions(csv_path: str):
    """Load transactions from CSV with header 'TID,Items'"""
    tx = []
    with open(csv_path, "r", encoding="utf-8") as f:
        _ = f.readline()  # Skip header
        for line in f:
            parts = [x.strip() for x in line.strip().split(",")]
            if len(parts) > 1:
                tx.append(parts[1:])  # Drop TID
    return tx

def one_hot_encode(transactions):
    """Convert transaction list to one-hot encoded DataFrame"""
    items = sorted({i for t in transactions for i in t})
    return pd.DataFrame([{i: (1 if i in t else 0) for i in items} for t in transactions])

def ensure_dir(path: str):
    """Create directory if it doesn't exist"""
    Path(path).mkdir(parents=True, exist_ok=True)

def dataset_name(csv_path: str):
    """Extract dataset name from CSV path"""
    return Path(csv_path).stem
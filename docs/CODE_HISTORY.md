# Code History

Each version of a source file is kept here, with the reason it changed and its verified result.

## src/preprocessing.py - Version 1 (load + remove duplicates)

**Status:** replaced by Version 2 (adds the stratified split).

**Verified result (terminal output matched):**
- Rows before: 284,807, duplicates removed: 1,081, rows after: 283,726
- Legitimate: 283,253, fraud: 473

```python
# src/preprocessing.py - Step 1: load raw data and remove exact duplicate rows
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "creditcard.csv"


def load_raw(path=RAW_PATH):
    """Read the original CSV. The raw file is never modified."""
    return pd.read_csv(path)


def remove_duplicates(df):
    """Drop rows that are exact copies of an earlier row (keep the first one).
    Must run BEFORE the train/test split so the same row cannot land in both sets."""
    cleaned = df.drop_duplicates(keep="first").reset_index(drop=True)
    return cleaned, len(df) - len(cleaned)


if __name__ == "__main__":
    raw = load_raw()
    clean, removed = remove_duplicates(raw)
    print("Rows before:", len(raw))
    print("Duplicates removed:", removed)
    print("Rows after:", len(clean))
    print(clean["Class"].value_counts())
```
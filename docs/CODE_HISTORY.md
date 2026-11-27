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
```## src/preprocessing.py - Version 2 (load + remove duplicates + stratified split)

**Status:** replaced by Version 3 (adds RobustScaler for Amount and Time).

**Verified result:** terminal output matched the expected values. After removing duplicates there
were 283,726 rows. Train and test have almost the same fraud percentage (about 0.167%), which
shows that `stratify=y` worked.

```python
# src/preprocessing.py - Steps 1-2: load, remove duplicates, stratified split
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "creditcard.csv"
RANDOM_STATE = 42


def load_raw(path=RAW_PATH):
    """Read the original CSV. The raw file is never modified."""
    return pd.read_csv(path)


def remove_duplicates(df):
    """Drop rows that are exact copies of an earlier row (keep the first one).
    Must run BEFORE the train/test split so the same row cannot land in both sets."""
    cleaned = df.drop_duplicates(keep="first").reset_index(drop=True)
    return cleaned, len(df) - len(cleaned)


def split_data(df, test_size=0.2, random_state=RANDOM_STATE):
    """Stratified train/test split: fraud and legitimate keep the same proportion
    in both sets. Scaling and resampling happen AFTER this, on train only."""
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


if __name__ == "__main__":
    raw = load_raw()
    clean, removed = remove_duplicates(raw)
    print("Rows after removing duplicates:", len(clean), "(removed", removed, ")")

    X_train, X_test, y_train, y_test = split_data(clean)
    for name, y in [("Train", y_train), ("Test", y_test)]:
        print(
            f"{name}: {len(y)} rows, fraud = {int(y.sum())} "
            f"({y.mean() * 100:.3f}%)"
        )
```
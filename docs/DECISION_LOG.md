# Decision Log

## Decision 1: Remove exact duplicate rows before the train/test split

**What we did:** Removed rows that are exact copies of an earlier row (first copy kept),
using `remove_duplicates()` in `src/preprocessing.py`. The raw file in `data/raw/` is untouched.

**Why:** If the same row appears in both the training set and the test set, the model has
already seen that row, so the test score looks better than it really is (data leakage).
Duplicates must therefore be removed before the split.

**How it works:** `drop_duplicates(keep="first")` compares every column of a row with the
rows before it and drops the repeats.

**Alternatives:**
- Keep duplicates (Option B): keeps all 492 fraud rows, but the same row can land in both
  train and test and inflate the score.
- Remove duplicates only from the training set: not chosen, because duplicates left in the
  test set would make test results less reliable.

**Results:**

| | Before | Removed | After |
|---|---|---|---|
| All rows | 284,807 | 1,081 | 283,726 |
| Legitimate (0) | 284,315 | 1,062 | 283,253 |
| Fraud (1) | 492 | 19 | 473 |

**Trade-off:** We lose 19 fraud rows (3.9% of all fraud), and fraud is now 0.167% of the data.
Documented as a limitation. Decided by: Owais 
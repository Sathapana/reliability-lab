# 5-Minute Quickstart

## Install

```bash
pip install reliability-lab
# Optional extras:
pip install "reliability-lab[plot,parquet,sklearn]"
```

## 1. Human Annotation Panel (Wide Matrix)

Most human annotation spreadsheets are wide (`items × raters`). Use `RatingFrame.from_wide()`:

```python
import pandas as pd
import reliability_lab as rl

wide = pd.DataFrame(
    {
        "rater_a": [1, 2, 3, 2, 1],
        "rater_b": [1, 2, 2, 2, 1],
        "rater_c": [1, 3, 3, 2, 1],
    },
    index=["item_1", "item_2", "item_3", "item_4", "item_5"],
)
rf = rl.RatingFrame.from_wide(wide)

study = rl.ReliabilityStudy(
    rf,
    measurement="ordinal",
    values=[1, 2, 3],
    coders="rater_id",
    design="human_panel",
)
res = study.alpha()
boot = res.bootstrap(scheme="units", method="bca", n_resamples=2000, random_state=7)
print(boot.to_markdown())
```

## 2. Long-Form Table (Canonical Auto-Detection)

When your DataFrame already uses `unit_id`/`unit`, `rater_id`/`rater`, and `value`, `RatingFrame.from_long(df)` detects them automatically:

```python
long_df = pd.DataFrame(
    {
        "unit_id": ["u1", "u1", "u2", "u2"],
        "rater_id": ["r1", "r2", "r1", "r2"],
        "value": ["yes", "yes", "no", "yes"],
    }
)
rf = rl.RatingFrame.from_long(long_df)
```

## 3. Export & Visualize

Every result supports `.summary()`, `.to_frame()`, `.tables()`, `.to_dict()`, `.to_json()`, `.to_parquet()`, `.to_markdown()`, and lazy plot helpers (`.plot_forest()`, `.plot_coincidence()`, `.plot_influence()`).

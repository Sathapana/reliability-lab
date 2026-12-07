# LLM-as-a-Judge Cookbook

## 1. Ingesting JSONL Judge Logs

Map raw provider logs (e.g., OpenAI/Anthropic batch outputs) into a long-form DataFrame with explicit `status` and optional retry/telemetry columns:

```python
import pandas as pd
import reliability_lab as rl

records = [
    {
        "item": "u1",
        "model": "gpt-a",
        "cond": "v1",
        "score": 4,
        "status": "observed",
        "attempt": 1,
        "tokens": 120,
    },
    {
        "item": "u1",
        "model": "gpt-b",
        "cond": "v1",
        "score": None,
        "status": "parse_error",
        "attempt": 1,
        "tokens": 90,
    },
    {
        "item": "u1",
        "model": "gpt-b",
        "cond": "v1",
        "score": 4,
        "status": "observed",
        "attempt": 2,
        "tokens": 95,
    },
]
df = pd.DataFrame(records)
rf = rl.RatingFrame.from_long(
    df,
    unit="item",
    rater="model",
    value="score",
    status="status",
    model_id="model",
    condition_id="cond",
    attempt="attempt",
    prompt_tokens="tokens",
)
```

## 2. Attaching `TraceSidecar` and `UnitSidecar`

Use `TraceSidecar` to catch confounds (e.g. prompt and temperature changing together) and `UnitSidecar` to measure length bias and self-enhancement:

```python
trace_df = pd.DataFrame(
    [{"condition_id": "v1", "provider": "openai", "prompt_hash": "p1", "temperature": 0.0}]
)
traces = rl.TraceSidecar.from_frame(
    trace_df,
    condition="condition_id",
    provider="provider",
    prompt_hash="prompt_hash",
    temperature="temperature",
)
```

## 3. Comparing Two Judge Configurations

Use `study.compare()` with `test="non_inferiority"` (or `"equivalence"`) and optional multiplicity adjustment (`adjust="holm"` or `"fdr_bh"`):

```python
# diff = study.compare(
#     {"condition_id": "v1"},
#     {"condition_id": "v2"},
#     margin=0.03,
#     test="non_inferiority",
#     confidence=0.96,
#     adjust="holm",
# )
```

See `examples/compare_and_bias.py` for a complete runnable script.

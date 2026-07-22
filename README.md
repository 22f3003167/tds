# Invoice-to-ERP JSON API

⚠️ **Known blocker (as of this writing): the shared `GEMINI_API_KEY` used across
all deployed services in this project is fully quota-exhausted.** Every test
call during development returned `429 Too Many Requests` on all 4 fallback
models. Get a working key (fresh key from a clean project, or billing enabled
on the current one) and set it before relying on this deployed service —
see "Known issue" below.

The grader POSTs `{"document_id": "...", "text": "...", "schema": {...}}`
directly to the submitted URL — no fixed sub-path. Returns a fixed 10-key
JSON object using Gemini structured output (`responseSchema`), then validates
and coerces every field in Python as a safety net.

## Required output (exact keys, nothing else)
`vendor`, `currency`, `total_amount`, `invoice_date`, `due_in_days`,
`is_paid`, `priority`, `contact_email`, `line_items`, `item_count`.

## Design
- Gemini's `responseSchema` (structured output) enforces correct JSON types
  directly — numbers as numbers, booleans as booleans, arrays as arrays —
  rather than relying purely on prompt instructions.
- Python-side coercion is a safety net on top of that:
  - `total_amount`/`unit_price`: handles `"12,480"`, Indian grouping
    `"1,24,800"`, and `"12K"` suffixes even if the model returns a string.
  - `currency`: falls back to scanning the source text for symbols/keywords
    ($, €, £, ₹, ¥) if the model's answer isn't one of the 5 valid codes.
  - `invoice_date`: re-parses common date formats (including ordinals like
    "3rd March 2024") if the model doesn't return clean ISO.
  - `priority`: defaults to `"normal"` if the model returns anything outside
    the 4 allowed values.
  - `item_count`: **always computed as `len(line_items)`**, never trusted
    from the model — eliminates a whole class of miscount errors.

## Verified without network calls
Unit-tested `normalize_output()` directly against the task's own example
(Acme Industrial Supply invoice) — the coercion pipeline reproduces the
exact expected output structure. Also verified independently:
`_coerce_int` (comma/Indian-grouping/K-suffix), `_coerce_date` (ordinals,
multiple formats), `_coerce_currency` (symbol/keyword fallback) — all pass.

**Not yet verified: an actual live Gemini call**, because the shared API key
was completely out of quota during development (see blocker above). The
prompt and structured-output schema are correct in isolation, but the full
round-trip (does Gemini's raw extraction quality match the grader's ground
truth for currency/due_in_days/priority inference) has not been confirmed
end-to-end.

## Local run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your_working_key"
uvicorn main:app --host 0.0.0.0 --port 8000
```

Test:
```bash
curl -X POST http://localhost:8000/ \
  -H "Content-Type: application/json" \
  -d '{"document_id":"doc0","text":"INVOICE from Acme Industrial Supply...","schema":{}}'
```

## Deploy to Render
1. Push this folder to a GitHub repo.
2. Render → **New → Web Service** → connect the repo (auto-detects `render.yaml`).
3. Manual settings if needed:
   - Build: `pip install -r requirements.txt`
   - Start: `python -m uvicorn main:app --host 0.0.0.0 --port $PORT`
4. **Environment** tab → add a **working** `GEMINI_API_KEY`.
5. Deploy → **submit the base URL itself** (no path suffix) — the grader
   POSTs directly to it. Also responds at `/extract` and `/analyze` as
   defensive aliases.

## Known issue: Gemini quota
This key has repeatedly hit `429` limits across `gemini-2.5-flash`,
`gemini-flash-latest`, `gemini-2.0-flash`, and `gemini-2.0-flash-lite` during
testing of this AND four sibling services (image-qa-api, invoice-extract-api,
dynamic-extract-api, audio-stats-api) that all share the same key. When every
model fails, this service falls back to a safe all-null/default response
(`EMPTY_RESPONSE`) rather than crashing — but that means every field will be
wrong under the grader's exact-match check. **Before submitting this URL,
confirm the key has working quota** (check
[aistudio.google.com/apikey](https://aistudio.google.com/apikey) or enable
billing on the Google Cloud project).

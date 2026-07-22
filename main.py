"""Free-text invoice -> strongly-typed ERP JSON.

The grader POSTs {"document_id": "...", "text": "...", "schema": {...}}
directly to the submitted URL (no fixed sub-path). This service extracts a
fixed 10-key JSON object using Gemini structured output, then validates and
coerces every field in Python as a safety net.
"""
import base64  # noqa: F401  (kept for parity/future use, harmless)
import json
import os
import re
from datetime import datetime
from typing import Any, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-2.5-flash,gemini-flash-latest,gemini-2.0-flash,gemini-2.0-flash-lite",
)
GEMINI_MODELS = [m.strip() for m in GEMINI_MODEL.split(",") if m.strip()]

REQUIRED_KEYS = [
    "vendor", "currency", "total_amount", "invoice_date", "due_in_days",
    "is_paid", "priority", "contact_email", "line_items", "item_count",
]

VALID_CURRENCIES = ["USD", "EUR", "GBP", "INR", "JPY"]
VALID_PRIORITIES = ["low", "normal", "high", "urgent"]

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "vendor": {"type": "STRING", "description": "The biller's proper name, exactly as written."},
        "currency": {"type": "STRING", "enum": VALID_CURRENCIES},
        "total_amount": {"type": "INTEGER", "description": "Integer in the main unit, no separators or symbols."},
        "invoice_date": {"type": "STRING", "description": "ISO format YYYY-MM-DD."},
        "due_in_days": {"type": "INTEGER"},
        "is_paid": {"type": "BOOLEAN"},
        "priority": {"type": "STRING", "enum": VALID_PRIORITIES},
        "contact_email": {"type": "STRING", "description": "Lowercased email address."},
        "line_items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "sku": {"type": "STRING"},
                    "quantity": {"type": "INTEGER"},
                    "unit_price": {"type": "INTEGER"},
                },
                "required": ["sku", "quantity", "unit_price"],
                "propertyOrdering": ["sku", "quantity", "unit_price"],
            },
        },
        "item_count": {"type": "INTEGER", "description": "Number of line items."},
    },
    "required": REQUIRED_KEYS,
    "propertyOrdering": REQUIRED_KEYS,
}

SYSTEM_PROMPT = """You are a precise invoice-data extraction engine for an ERP finance team. \
You are given the raw free text of an invoice (formats vary widely and can be messy). Extract \
exactly these 10 fields and return ONLY a single JSON object matching the required schema — \
no markdown, no explanation, no extra keys, no missing keys.

Field-by-field rules:

- "vendor": the biller's proper name, EXACTLY as written in the text (preserve capitalization, \
punctuation, legal suffixes like "Pvt Ltd" / "Inc" / "LLC").

- "currency": the ISO 4217 code, one of USD, EUR, GBP, INR, JPY. Infer from symbols or words: \
"$"/"dollars"/"USD" -> USD; "€"/"euros"/"EUR" -> EUR; "£"/"pounds"/"pounds sterling"/"GBP" -> GBP; \
"₹"/"Rs."/"rupees"/"INR" -> INR; "¥"/"yen"/"JPY" -> JPY.

- "total_amount": the GRAND TOTAL as a plain integer in the main unit (no decimals, no currency \
symbols, no thousands separators). Handle every representation you see:
  * plain digits with separators: "12,480" -> 12480, Indian-style grouping "1,24,800" -> 124800
  * a "K" suffix: "12K" -> 12000, "45.5K" -> 45500
  * spelled-out words: "twelve thousand four hundred eighty" -> 12480
  If there are decimals/paise/cents, round to the nearest whole main-unit integer.

- "invoice_date": the invoice's issue date, normalized to ISO format YYYY-MM-DD, regardless of \
how it's written in the source text (e.g. "3rd March 2024" -> "2024-03-03", "03/15/2024" \
(US-style) -> "2024-03-15").

- "due_in_days": an integer number of days from the invoice date until payment is due. Convert \
whatever phrasing appears: "Net 30" -> 30, "Net 15" -> 15, "payable within 45 days" -> 45, \
"due in two weeks" -> 14, "due on receipt" / "COD" / "immediately" -> 0, "N weeks" -> N * 7.

- "is_paid": boolean. Phrases like "paid in full", "payment received", "settled", "paid" -> true. \
Phrases like "awaiting payment", "unpaid", "outstanding balance", "please remit payment", \
"due upon receipt" (with no payment mentioned) -> false. If payment status isn't mentioned at \
all, default to false (an invoice is presumed unpaid unless the text says otherwise).

- "priority": one of low, normal, high, urgent, inferred from the wording/tone:
  * "urgent" — words like "urgent", "ASAP", "immediately", "critical", "overdue emergency"
  * "high" — words like "please expedite", "high priority", "important", "time-sensitive"
  * "low" — words like "no rush", "low priority", "whenever convenient", "not urgent"
  * "normal" — no explicit urgency language either way (the default)

- "contact_email": the invoice's contact email address, LOWERCASED exactly.

- "line_items": an array of {"sku": string, "quantity": integer, "unit_price": integer}, in the \
EXACT order they appear in the text. "unit_price" is an integer in the main unit (same numeric \
parsing rules as total_amount, but per unit).

- "item_count": the number of line items (this will simply equal the length of "line_items").

Never invent values that aren't supported by the text. If something is truly absent, make your \
best reasonable inference using the defaults above (is_paid -> false, priority -> normal) — \
every field must still be present in the output. Output must be valid JSON and nothing else.
"""

app = FastAPI(title="Invoice-to-ERP JSON API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EMPTY_RESPONSE = {
    "vendor": None,
    "currency": None,
    "total_amount": None,
    "invoice_date": None,
    "due_in_days": None,
    "is_paid": False,
    "priority": "normal",
    "contact_email": None,
    "line_items": [],
    "item_count": 0,
}


def _model_url(model: str) -> str:
    return f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _extract_json_object(text: str) -> Optional[dict]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


ORDINAL_RE = re.compile(r"(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
DATE_FORMATS = [
    "%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y",
    "%B %d %Y", "%b %d %Y", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d",
]

CURRENCY_HINTS = {
    "$": "USD", "usd": "USD", "dollar": "USD",
    "€": "EUR", "eur": "EUR", "euro": "EUR",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "sterling": "GBP",
    "₹": "INR", "inr": "INR", "rupee": "INR", "rs.": "INR", "rs ": "INR",
    "¥": "JPY", "jpy": "JPY", "yen": "JPY",
}


def _coerce_date(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    s_clean = ORDINAL_RE.sub(r"\1", s)
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s_clean, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s  # last resort: pass through whatever the model gave us


def _coerce_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(round(v))
    if isinstance(v, str):
        s = v.strip().lower()
        mult = 1
        if s.endswith("k"):
            mult = 1000
            s = s[:-1]
        cleaned = re.sub(r"[^\d.\-]", "", s)
        if not cleaned or cleaned in ("-", "."):
            return None
        try:
            return int(round(float(cleaned) * mult))
        except ValueError:
            return None
    return None


def _coerce_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1", "paid")
    return bool(v)


def _coerce_string(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def _coerce_currency(v: Any, source_text: str) -> Optional[str]:
    s = _coerce_string(v)
    if s and s.upper() in VALID_CURRENCIES:
        return s.upper()
    lowered = (source_text or "").lower()
    for hint, code in CURRENCY_HINTS.items():
        if hint in lowered:
            return code
    return s.upper() if s else None


def _coerce_priority(v: Any) -> str:
    s = _coerce_string(v)
    if s and s.lower() in VALID_PRIORITIES:
        return s.lower()
    return "normal"


def _coerce_line_items(v: Any) -> list:
    if not isinstance(v, list):
        return []
    out = []
    for item in v:
        if not isinstance(item, dict):
            continue
        out.append({
            "sku": _coerce_string(item.get("sku")) or "",
            "quantity": _coerce_int(item.get("quantity")) or 0,
            "unit_price": _coerce_int(item.get("unit_price")) or 0,
        })
    return out


def normalize_output(raw: dict, source_text: str) -> dict:
    raw = raw or {}
    line_items = _coerce_line_items(raw.get("line_items"))
    return {
        "vendor": _coerce_string(raw.get("vendor")),
        "currency": _coerce_currency(raw.get("currency"), source_text),
        "total_amount": _coerce_int(raw.get("total_amount")),
        "invoice_date": _coerce_date(raw.get("invoice_date")),
        "due_in_days": _coerce_int(raw.get("due_in_days")),
        "is_paid": _coerce_bool(raw.get("is_paid")),
        "priority": _coerce_priority(raw.get("priority")),
        "contact_email": (_coerce_string(raw.get("contact_email")) or "").lower() or None,
        "line_items": line_items,
        "item_count": len(line_items),  # always derived, never trust the model's count
    }


def ask_gemini(text: str) -> dict:
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": f"Invoice text:\n\n{text}"}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }

    last_err = None
    with httpx.Client(timeout=90) as client:
        for model in GEMINI_MODELS:
            try:
                resp = client.post(
                    _model_url(model), params={"key": GEMINI_API_KEY}, json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
            except httpx.HTTPStatusError as e:
                last_err = e
                body = e.response.text[:300] if e.response is not None else ""
                print(f"[{model}] {e.response.status_code}: {body}")
                continue
            try:
                parts = data["candidates"][0]["content"]["parts"]
                out_text = "".join(p.get("text", "") for p in parts)
            except (KeyError, IndexError):
                out_text = ""
            parsed = _extract_json_object(out_text)
            if parsed is not None:
                return normalize_output(parsed, text)
    if last_err is not None:
        raise last_err
    return dict(EMPTY_RESPONSE)


@app.get("/")
def root_get():
    return {"status": "ok", "endpoint": "POST / with {document_id, text, schema}"}


@app.get("/health")
def health():
    return {"status": "healthy", "gemini_key_set": bool(GEMINI_API_KEY)}


async def _handle(request: Request):
    body = await request.json()
    text = body.get("text", "")
    try:
        result = ask_gemini(text)
    except Exception as e:  # noqa: BLE001
        print(f"Error: {e}")
        result = dict(EMPTY_RESPONSE)
    return JSONResponse({k: result.get(k) for k in REQUIRED_KEYS})


@app.post("/")
async def root_post(request: Request):
    return await _handle(request)


@app.post("/extract")
async def extract(request: Request):
    return await _handle(request)


@app.post("/analyze")
async def analyze(request: Request):
    return await _handle(request)

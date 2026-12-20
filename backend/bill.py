"""
Electricity-bill analysis backend (Task 1).

Pipeline
--------
1. Read the uploaded PDF / image.
2. Get text: embedded PDF text first, OCR for scans and photos
   (RapidOCR -> Tesseract -> Groq vision, whichever is installed/available).
3. Bar-graph / history visual pass (when Groq key is available):
   render the bill page and ask Groq Vision to read the 12-month consumption
   bar graph / reading-history table directly so column/graph alignment is preserved.
4. Split the text into overlapping chunks and rank them with TF-IDF vectors
   against a bill-specific query (consumption history, bill amount, address).
5. Send the best chunks to Groq and ask for strict JSON.
   If Groq is not configured or fails, fall back to regex extraction.
6. Pull each month and its unit consumption individually into a RAG-based
   vector store (`month_vectors`: TF-IDF vectors with month + kWh metadata).
7. Calculate `average_monthly_consumption` and `annual_consumption` strictly
   from those individual monthly vectors.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any, Optional

MONTH_FULL = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_ABBR = [m[:3] for m in MONTH_FULL]  # Jan, Feb, ...

DEFAULT_LLM_MODEL = "llama-3.3-70b-versatile"
DEFAULT_VISION_MODEL = os.getenv(
    "GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"
)

MIN_TEXT_CHARS = 40          # below this we assume the page is a scan
MAX_PDF_PAGES = 3            # bills are 1-2 pages; limit OCR cost
CONTEXT_BUDGET_CHARS = 7000  # text sent to the LLM
RETRIEVAL_QUERY = (
    "consumer address location city billing month units consumed kWh "
    "reading history last twelve months consumption bar graph chart "
    "bill amount payable within due date total current bill"
)


class BillAnalysisError(Exception):
    """Raised when nothing useful can be read from the uploaded bill."""


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------

def _read_upload(uploaded_file: Any) -> tuple[bytes, str]:
    """Accept a Streamlit UploadedFile, file object, path or raw bytes."""
    name = getattr(uploaded_file, "name", "") or ""

    if isinstance(uploaded_file, (bytes, bytearray)):
        data = bytes(uploaded_file)
    elif isinstance(uploaded_file, (str, os.PathLike)):
        name = str(uploaded_file)
        with open(uploaded_file, "rb") as handle:
            data = handle.read()
    elif hasattr(uploaded_file, "getvalue"):
        data = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        data = uploaded_file.read()
    else:
        raise BillAnalysisError("Unsupported upload type.")

    if not data:
        raise BillAnalysisError("The uploaded file is empty.")

    ext = os.path.splitext(name)[1].lower().lstrip(".")
    if not ext:
        ext = "pdf" if data[:4] == b"%PDF" else "png"
    return data, ext


# ---------------------------------------------------------------------------
# Text extraction: PDF text layer, OCR, vision fallback
# ---------------------------------------------------------------------------

def _pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages[:MAX_PDF_PAGES]:
            pages.append(page.extract_text() or "")
        return "\n".join(pages).strip()
    except Exception:
        return ""


def _pdf_to_images(data: bytes, scale: float = 2.5) -> list:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise BillAnalysisError(
            "This PDF is a scan and needs pypdfium2 to be OCR'd. "
            "Install pypdfium2 or upload a JPG/PNG photo of the bill."
        ) from exc
    pdf = pdfium.PdfDocument(data)
    images = []
    for index in range(min(len(pdf), MAX_PDF_PAGES)):
        images.append(pdf[index].render(scale=scale).to_pil().convert("RGB"))
    return images


_RAPID_ENGINE = None


def _rapid_engine():
    global _RAPID_ENGINE
    if _RAPID_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR  # lazy: heavy import
        _RAPID_ENGINE = RapidOCR()
    return _RAPID_ENGINE


def _boxes_to_lines(items: list[tuple[float, float, float, str]]) -> str:
    """
    items: (x_left, y_center, height, text).
    Group boxes that share a baseline into one line so table rows such as
    "NOV25   420   6,850" stay together.
    """
    if not items:
        return ""
    heights = sorted(h for _, _, h, _ in items if h > 0)
    median_h = heights[len(heights) // 2] if heights else 10.0
    tolerance = max(median_h * 0.6, 4.0)

    items = sorted(items, key=lambda it: it[1])
    lines: list[list[tuple[float, float, float, str]]] = []
    for item in items:
        if lines and abs(item[1] - _mean_y(lines[-1])) <= tolerance:
            lines[-1].append(item)
        else:
            lines.append([item])

    out = []
    for line in lines:
        line.sort(key=lambda it: it[0])
        out.append("   ".join(text for _, _, _, text in line))
    return "\n".join(out)


def _mean_y(line) -> float:
    return sum(it[1] for it in line) / len(line)


def _ocr_rapid(image) -> str:
    import numpy as np
    result, _ = _rapid_engine()(np.array(image))
    items = []
    for box, text, _score in result or []:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append((min(xs), sum(ys) / len(ys), max(ys) - min(ys), str(text)))
    return _boxes_to_lines(items)


def _ocr_tesseract(image) -> str:
    import pytesseract
    return pytesseract.image_to_string(image, config="--psm 6")


def _image_to_png_bytes(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _vision_transcribe(image, api_key: str) -> str:
    """Last-resort OCR: ask a Groq vision model to transcribe the page."""
    from groq import Groq
    encoded = base64.b64encode(_image_to_png_bytes(image)).decode()
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=DEFAULT_VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    "Transcribe all text on this electricity bill exactly as printed. "
                    "Keep table rows on one line, with columns separated by three spaces. "
                    "Do not summarise or add anything.")},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            ],
        }],
        temperature=0,
        max_tokens=2000,
    )
    return response.choices[0].message.content or ""


def _vision_extract_history_from_graph(image, api_key: str) -> dict[str, Any]:
    """
    Use Groq Vision directly on the rendered bill page to extract the
    monthly units from the bar graph / 12-month consumption history section.
    """
    from groq import Groq
    encoded = base64.b64encode(_image_to_png_bytes(image)).decode()
    client = Groq(api_key=api_key)
    prompt = """Look carefully at the BAR GRAPH / CHART and/or 12-MONTH CONSUMPTION HISTORY TABLE on this electricity bill (e.g. K-Electric, LESCO, IESCO, FESCO, MEPCO, HESCO, PESCO).

Return ONLY a JSON object with this exact shape:
{
  "history": [
    {"month": "NOV 25", "units": 420, "bill_amount": 6850}
  ],
  "latest_units": 420,
  "latest_bill_amount": 6850
}

Rules:
- Read EVERY bar / row in the consumption bar graph or 12-month history table from oldest to newest.
- Put ONLY the kWh / units consumed (NOT meter readings, NOT rupee amounts, NOT dates) in "units".
- Read the exact number printed on top of each bar or in the Units/kWh column.
- Do NOT invent values. Omit months that have no printed unit value.
- If bill_amount for a month is not shown, use null.
- Numbers must be plain numbers with no commas or currency symbols."""
    response = client.chat.completions.create(
        model=DEFAULT_VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            ],
        }],
        temperature=0,
        max_tokens=1500,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or "{}"
    return json.loads(content)


def _ocr_image(image, api_key: Optional[str]) -> tuple[str, str]:
    """Return (text, engine_name). Tries engines in order of preference."""
    errors = []
    try:
        text = _ocr_rapid(image)
        if text.strip():
            return text, "RapidOCR"
    except Exception as exc:  # ImportError or runtime failure
        errors.append(f"RapidOCR: {exc}")
    try:
        text = _ocr_tesseract(image)
        if text.strip():
            return text, "Tesseract"
    except Exception as exc:
        errors.append(f"Tesseract: {exc}")
    if api_key:
        try:
            text = _vision_transcribe(image, api_key)
            if text.strip():
                return text, "Groq vision"
        except Exception as exc:
            errors.append(f"Groq vision: {exc}")
    raise BillAnalysisError(
        "OCR is not available or could not read the image. "
        + " | ".join(errors)
    )


def extract_text(data: bytes, ext: str, api_key: Optional[str] = None) -> tuple[str, str]:
    """Return (text, method) for a PDF or image."""
    from PIL import Image

    if ext == "pdf":
        text = _pdf_text(data)
        if len(text) >= MIN_TEXT_CHARS:
            return text, "PDF text layer"
        pages, engine = [], ""
        for image in _pdf_to_images(data):
            page_text, engine = _ocr_image(image, api_key)
            pages.append(page_text)
        return "\n".join(pages), f"OCR ({engine})"

    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise BillAnalysisError(f"Could not open the image: {exc}") from exc
    text, engine = _ocr_image(image, api_key)
    return text, f"OCR ({engine})"


# ---------------------------------------------------------------------------
# Chunking and vector retrieval (RAG)
# ---------------------------------------------------------------------------

def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    """Split on line boundaries into ~size-character chunks with overlap."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    chunks, current = [], ""
    for line in lines:
        if current and len(current) + len(line) + 1 > size:
            chunks.append(current)
            current = current[-overlap:] if overlap else ""
        current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


def retrieve_relevant_chunks(
    chunks: list[str],
    query: str = RETRIEVAL_QUERY,
    budget_chars: int = CONTEXT_BUDGET_CHARS,
) -> list[str]:
    """
    Rank chunks by TF-IDF cosine similarity to the query and keep the best
    ones that fit the budget, restored to document order.
    """
    if not chunks:
        return []
    if sum(len(c) for c in chunks) <= budget_chars:
        return chunks
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        matrix = TfidfVectorizer(stop_words="english").fit_transform(chunks + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        order = scores.argsort()[::-1]
    except Exception:
        order = range(len(chunks))

    chosen, used = [], 0
    for index in order:
        if used + len(chunks[index]) > budget_chars:
            continue
        chosen.append(int(index))
        used += len(chunks[index])
    return [chunks[i] for i in sorted(chosen)]


def build_monthly_rag_vectors(
    history: list[dict[str, Any]],
    source: str = "extracted",
) -> list[dict[str, Any]]:
    """
    Convert each month and its unit consumption into an individual RAG vector
    entry so average monthly consumption is always computed from verified,
    per-month records.
    """
    if not history:
        return []

    docs = []
    for row in history:
        amount_txt = (
            f"{row['bill_amount']:,.0f} PKR"
            if row.get("bill_amount") is not None
            else "N/A"
        )
        docs.append(
            f"Month: {row['label']} | Units consumed: {row['units']} kWh | Bill amount: {amount_txt}"
        )

    vectors: list[list[float]] = []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        mat = TfidfVectorizer(stop_words="english").fit_transform(docs).toarray()
        vectors = [[round(float(x), 5) for x in vec] for vec in mat]
    except Exception:
        vectors = [[] for _ in docs]

    records = []
    for row, doc, vec in zip(history, docs, vectors):
        records.append({
            "month": row["label"],
            "units": int(row["units"]),
            "bill_amount": row.get("bill_amount"),
            "source": source,
            "text": doc,
            "vector": vec,
        })
    return records


def average_from_rag_vectors(month_vectors: list[dict[str, Any]]) -> tuple[Optional[float], Optional[int]]:
    """Compute (average_monthly_units, annual_units) from individual monthly RAG vectors."""
    units_list = [
        int(rec["units"])
        for rec in month_vectors
        if rec.get("units") is not None and int(rec["units"]) > 0
    ]
    if not units_list:
        return None, None
    total = sum(units_list)
    avg = round(total / len(units_list), 1)
    annual = int(total) if len(units_list) >= 12 else int(round(avg * 12))
    return avg, annual


# ---------------------------------------------------------------------------
# LLM extraction (Groq) and regex fallback
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You extract data from electricity bills (for example LESCO, IESCO, FESCO, "
    "MEPCO, K-Electric, HESCO, PESCO). Return ONLY a JSON object. "
    "Never invent values: use null when something is not printed on the bill."
)

_USER_PROMPT = """Extract these fields from the bill text below.

{{
  "consumer_name": string or null,
  "address": string or null,          // service/premises address as printed
  "city": string or null,             // city or town of the premises
  "billing_month": string or null,    // e.g. "NOV 25"
  "latest_bill_amount": number or null,  // amount payable within due date, in rupees, no commas
  "latest_units": number or null,     // units (kWh) consumed in the latest billing month
  "history": [                        // consumption history table / bar graph labels, one entry per month
    {{"month": "NOV 25", "units": 420, "bill_amount": 6850}}
  ]
}}

Rules:
- "history" is the table or bar graph of previous months (often titled reading history,
  consumption history or last 12 months). Include the latest month too if it
  is listed. Use the month label exactly as printed. At most 12 entries.
- Put ONLY kWh / units consumed (NOT meter readings and NOT rupee amounts) in "units".
- Do NOT put 0 for months where usage was not printed; omit those rows.
- Numbers must be plain numbers without commas or currency symbols.
- If bill_amount for a month is not printed, use null.

BILL TEXT:
{context}
"""


def _llm_extract(context: str, api_key: str, model: str) -> dict[str, Any]:
    from groq import Groq

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _USER_PROMPT.format(context=context)},
        ],
        temperature=0,
        max_tokens=1500,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or "{}"
    return json.loads(content)


_MONTH_PATTERN = "|".join(m.upper() for m in MONTH_ABBR)
_HISTORY_ROW = re.compile(
    rf"\b({_MONTH_PATTERN})[A-Z]*[\s\-'/.,]*((?:20)?\d{{2}})?\s+(\d{{2,5}})\b(?:\s+([\d,]{{3,9}}))?",
    re.IGNORECASE,
)
_AMOUNT_PATTERNS = [
    r"payable\s+within\s+due\s+date\D{0,20}([\d,]{3,10})",
    r"(?:total|net)\s+(?:amount\s+)?payable\D{0,20}([\d,]{3,10})",
    r"current\s+bill\D{0,20}([\d,]{3,10})",
    r"gross\s+amount\D{0,20}([\d,]{3,10})",
]
_ADDRESS_PATTERN = re.compile(r"address\s*[:\-]?\s*(.+)", re.IGNORECASE)


def _regex_extract(text: str) -> dict[str, Any]:
    history = []
    for line in text.splitlines():
        match = _HISTORY_ROW.search(line)
        if not match:
            continue
        month, year, units, amount = match.groups()
        units_val = int(units)
        if units_val > 0:
            history.append({
                "month": f"{month}{(' ' + year) if year else ''}",
                "units": units_val,
                "bill_amount": _to_number(amount),
            })

    amount = None
    for pattern in _AMOUNT_PATTERNS:
        found = re.search(pattern, text, re.IGNORECASE)
        if found:
            amount = _to_number(found.group(1))
            if amount:
                break

    address = None
    found = _ADDRESS_PATTERN.search(text)
    if found:
        address = found.group(1).strip(" :-")[:200] or None

    return {
        "address": address,
        "latest_bill_amount": amount,
        "history": history[:12],
    }


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def _to_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[^\d.]", "", str(value))
    if cleaned.count(".") > 1 or cleaned in {"", "."}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_month(label: Any) -> Optional[tuple[int, Optional[int]]]:
    """Return (month_number 1-12, year or None) from labels like NOV25, Nov-2025, 11/25."""
    if label is None:
        return None
    text = str(label).strip()

    named = re.search(rf"({_MONTH_PATTERN})[A-Z]*[\s\-'/.,]*((?:20)?\d{{2}})?", text, re.IGNORECASE)
    if named:
        month = MONTH_ABBR.index(named.group(1).title()) + 1
        year = named.group(2)
        if year:
            year_int = int(year)
            year_int = year_int + 2000 if year_int < 100 else year_int
            return month, year_int
        return month, None

    numeric = re.match(r"^(\d{1,2})[/\-.](\d{2,4})$", text)
    if numeric and 1 <= int(numeric.group(1)) <= 12:
        year_int = int(numeric.group(2))
        year_int = year_int + 2000 if year_int < 100 else year_int
        return int(numeric.group(1)), year_int
    return None


def _label(month: int, year: Optional[int]) -> str:
    return f"{MONTH_ABBR[month - 1]} {year}" if year else MONTH_ABBR[month - 1]


def _clean_history(raw_history: Any) -> list[dict[str, Any]]:
    """Validate rows, drop duplicates, drop non-positive units, sort chronologically."""
    rows, seen = [], set()
    for entry in raw_history or []:
        if not isinstance(entry, dict):
            continue
        parsed = _parse_month(entry.get("month"))
        units = _to_number(entry.get("units"))
        if not parsed or units is None or not (0 < units <= 200000):
            continue
        month, year = parsed
        label = _label(month, year)
        if label in seen:
            continue
        seen.add(label)
        rows.append({
            "label": label,
            "month": month,
            "year": year,
            "units": int(round(units)),
            "bill_amount": _to_number(entry.get("bill_amount")),
        })

    if rows and all(r["year"] for r in rows):
        rows.sort(key=lambda r: (r["year"], r["month"]))
        rows = rows[-12:]
    else:
        rows = rows[:12]
    return rows


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_bill(
    uploaded_file: Any,
    groq_api_key: Optional[str] = None,
    model: str = DEFAULT_LLM_MODEL,
) -> dict[str, Any]:
    """
    Read an electricity bill (PDF or image), extract monthly units from the bar
    graph / consumption history into individual RAG vectors, and compute the
    average monthly consumption directly from those vectors.
    """
    api_key = groq_api_key or os.getenv("GROQ_API_KEY")
    warnings: list[str] = []

    data, ext = _read_upload(uploaded_file)
    text, method = extract_text(data, ext, api_key)
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise BillAnalysisError(
            "Very little text could be read from this file. "
            "Upload a clearer photo or the original PDF, or enter the details manually."
        )

    chunks = chunk_text(text)
    context = "\n\n".join(retrieve_relevant_chunks(chunks))

    extracted: dict[str, Any] = {}
    if api_key:
        try:
            extracted = _llm_extract(context, api_key, model)
        except Exception as exc:
            warnings.append(f"AI extraction failed ({exc}); pattern matching was used instead.")
    else:
        warnings.append("GROQ_API_KEY is not configured; pattern matching was used instead.")

    # Dedicated bar-graph / history vision pass when Groq key is available
    vision_history: list[dict[str, Any]] = []
    vision_data: dict[str, Any] = {}
    if api_key:
        try:
            if ext == "pdf":
                images = _pdf_to_images(data, scale=2.5)
                page_img = images[0] if images else None
            else:
                from PIL import Image
                page_img = Image.open(io.BytesIO(data)).convert("RGB")
            if page_img is not None:
                vision_data = _vision_extract_history_from_graph(page_img, api_key)
                vision_history = _clean_history(vision_data.get("history"))
        except Exception:
            vision_history = []

    regex_data = _regex_extract(text)
    text_history = _clean_history(extracted.get("history"))
    regex_history = _clean_history(regex_data["history"])

    # Prefer the bar-graph vision extraction when it returns a richer/cleaner history
    history_source = "llm_text"
    if len(vision_history) >= max(len(text_history), 3):
        history = vision_history
        history_source = "bar_graph_vision"
    elif text_history:
        history = text_history
        history_source = "llm_text"
    elif vision_history:
        history = vision_history
        history_source = "bar_graph_vision"
    else:
        history = regex_history
        history_source = "regex"
        if history and api_key:
            warnings.append("Consumption history was read by pattern matching; please verify.")

    # Build individual RAG-based vectors for each month & its unit consumption
    month_vectors = build_monthly_rag_vectors(history, source=history_source)

    amount = _to_number(extracted.get("latest_bill_amount"))
    if amount is None:
        amount = _to_number(vision_data.get("latest_bill_amount"))
    if amount is None:
        amount = regex_data["latest_bill_amount"]
    if amount is not None and amount <= 0:
        amount = None

    address = (extracted.get("address") or regex_data["address"] or "").strip()
    city = (extracted.get("city") or "").strip()

    latest_units = _to_number(extracted.get("latest_units"))
    if latest_units is None:
        latest_units = _to_number(vision_data.get("latest_units"))
    if latest_units is None and history:
        latest_units = history[-1]["units"] if all(r["year"] for r in history) else history[0]["units"]
    latest_units = int(round(latest_units)) if latest_units is not None else None

    monthly_consumption = {rec["month"]: rec["units"] for rec in month_vectors}
    monthly_bills = {
        rec["month"]: rec["bill_amount"]
        for rec in month_vectors
        if rec.get("bill_amount") is not None
    }

    # Calculate average monthly consumption directly from the monthly RAG vectors
    average, annual = average_from_rag_vectors(month_vectors)
    if average is not None:
        if len(month_vectors) < 12:
            warnings.append(
                f"Only {len(month_vectors)} month(s) of history were found; "
                "annual consumption is estimated from their average."
            )
    elif latest_units and latest_units > 0:
        average = float(latest_units)
        annual = int(latest_units * 12)
        warnings.append("No consumption history found; only the latest month's units are available.")

    if not (address or city or amount or history):
        raise BillAnalysisError(
            "No bill details could be recognised in this file. "
            "Please enter your details manually."
        )
    if not address:
        warnings.append("No address was found on the bill; enter the location manually.")
    if amount is None:
        warnings.append("The latest bill amount was not found; enter it manually.")

    method_label = method
    if history_source == "bar_graph_vision":
        method_label += " + Bar-graph Vision + RAG vectors"
    elif extracted:
        method_label += " + Groq + RAG vectors"
    else:
        method_label += " + patterns + RAG vectors"

    return {
        "location": address,
        "city": city,
        "consumer_name": (extracted.get("consumer_name") or "").strip(),
        "latest_bill_amount": amount,
        "latest_units": latest_units,
        "monthly_consumption": monthly_consumption,
        "monthly_bills": monthly_bills,
        "month_vectors": month_vectors,
        "annual_consumption": annual,
        "average_monthly_consumption": average,
        "months_found": len(month_vectors),
        "history_source": history_source,
        "method": method_label,
        "warnings": warnings,
        "text_preview": text[:1500],
    }

"""
Solar quotation backend.

This module deliberately contains no Streamlit code. It reads the Excel catalogue,
selects catalogue products using deterministic rules, calculates prices with Decimal,
and optionally asks Groq to explain the already-calculated configuration.

Important:
- The Excel workbook is the source of product names and prices.
- The LLM never selects prices, changes quantities, or calculates totals.
- Some electrical design information is not present in the workbook. The function
  reports limitations rather than inventing compatibility or performance data.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Optional
import os
import re

import pandas as pd


DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "solar_catalog.xlsx"
MONEY_QUANT = Decimal("0.01")

REQUIRED_CATALOG_COLUMNS = {
    "category", "brand", "model", "unit", "unit_price", "currency",
    "power_w", "energy_kwh", "nominal_v", "phase", "warranty_yrs",
    "rag_summary",
}
REQUIRED_STANDARD_COLUMNS = {"param_key", "label", "value", "unit", "applies_to", "notes"}


class QuotationError(ValueError):
    """Raised when a valid quotation cannot be generated from the supplied data."""


def _decimal(value: Any, field_name: str) -> Decimal:
    """Convert an Excel/Python number to Decimal with a useful validation error."""
    if pd.isna(value):
        raise QuotationError(f"Missing numeric value for {field_name}.")
    try:
        result = Decimal(str(value))
    except Exception as exc:
        raise QuotationError(f"Invalid numeric value for {field_name}: {value}") from exc
    if not result.is_finite():
        raise QuotationError(f"Invalid numeric value for {field_name}: {value}")
    return result


def _money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def _plain_number(value: Decimal) -> float:
    return float(value)


def load_catalog(catalog_path: Optional[str | Path] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the two required worksheets from the Excel workbook."""
    path = Path(catalog_path) if catalog_path else DEFAULT_CATALOG_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Catalogue not found: {path}. Place solar_catalog.xlsx beside quote.py "
            "or pass catalog_path explicitly."
        )

    try:
        items = pd.read_excel(path, sheet_name="catalog_items")
        standards = pd.read_excel(path, sheet_name="quote_standards")
    except ValueError as exc:
        raise QuotationError(
            "The Excel workbook must contain 'catalog_items' and 'quote_standards' worksheets."
        ) from exc

    missing_items = REQUIRED_CATALOG_COLUMNS - set(items.columns)
    missing_standards = REQUIRED_STANDARD_COLUMNS - set(standards.columns)
    if missing_items:
        raise QuotationError(f"catalog_items is missing columns: {sorted(missing_items)}")
    if missing_standards:
        raise QuotationError(f"quote_standards is missing columns: {sorted(missing_standards)}")

    items["category"] = items["category"].fillna("").astype(str).str.strip()
    items["unit"] = items["unit"].fillna("").astype(str).str.strip()
    items["currency"] = items["currency"].fillna("PKR").astype(str).str.strip()
    return items, standards


def _standard_value(standards: pd.DataFrame, key: str) -> Decimal:
    row = standards.loc[standards["param_key"].astype(str).str.strip() == key]
    if row.empty:
        raise QuotationError(f"Quotation standard '{key}' is missing from the workbook.")
    return _decimal(row.iloc[0]["value"], f"quote_standards.{key}")


def _find_category(items: pd.DataFrame, category: str) -> pd.DataFrame:
    """Case-insensitive exact category match."""
    return items[items["category"].str.casefold() == category.casefold()].copy()


def _product_record(row: pd.Series, quantity: Decimal, notes: str = "") -> dict[str, Any]:
    unit_price = _money(_decimal(row["unit_price"], f"{row.get('model', row['category'])} unit_price"))
    subtotal = _money(unit_price * quantity)
    model = "" if pd.isna(row.get("model")) else str(row.get("model"))
    brand = "" if pd.isna(row.get("brand")) else str(row.get("brand"))
    warranty = None if pd.isna(row.get("warranty_yrs")) else int(float(row["warranty_yrs"]))
    return {
        "category": str(row["category"]),
        "brand": brand,
        "model": model,
        "quantity": _plain_number(quantity),
        "unit": str(row["unit"]),
        "unit_price": _plain_number(unit_price),
        "subtotal": _plain_number(subtotal),
        "currency": str(row.get("currency", "PKR")),
        "warranty_yrs": warranty,
        "notes": notes,
    }


def _select_panel(
    items: pd.DataFrame,
    panel_brand: Optional[str] = None,
    panel_model: Optional[str] = None,
) -> pd.Series:
    panels = _find_category(items, "panel")
    if panels.empty:
        raise QuotationError("No solar panels were found in the catalogue.")
    panels = panels[pd.to_numeric(panels["power_w"], errors="coerce").notna()]
    if panels.empty:
        raise QuotationError("Panel power_w values are missing from the catalogue.")
    # Prefer the exact panel chosen in Roof & Capacity when provided
    if panel_brand or panel_model:
        b = (panel_brand or "").strip().lower()
        m = (panel_model or "").strip().lower()
        brand_col = panels["brand"].fillna("").astype(str).str.strip().str.lower()
        model_col = panels["model"].fillna("").astype(str).str.strip().str.lower()
        matched = panels
        if b and m:
            matched = panels[(brand_col == b) & (model_col == m)]
        elif m:
            matched = panels[model_col == m]
        elif b:
            matched = panels[brand_col == b]
        if not matched.empty:
            return matched.iloc[0]
    # Deterministic fallback: highest-wattage panel; among ties, lowest unit price.
    panels = panels.assign(
        _power=pd.to_numeric(panels["power_w"], errors="coerce"),
        _price=pd.to_numeric(panels["unit_price"], errors="coerce"),
    ).sort_values(["_power", "_price"], ascending=[False, True])
    return panels.iloc[0]


def get_reference_panel(
    catalog_path: Optional[str | Path] = None,
    panel_brand: Optional[str] = None,
    panel_model: Optional[str] = None,
) -> dict[str, Any]:
    """
    Return the catalogue panel that generate_quote() will price (wattage, model, price).

    The UI uses this to convert a requested capacity into a panel count that
    matches the quotation engine exactly.
    """
    items, _ = load_catalog(catalog_path)
    panel = _select_panel(items, panel_brand=panel_brand, panel_model=panel_model)
    return {
        "brand": "" if pd.isna(panel.get("brand")) else str(panel.get("brand")),
        "model": "" if pd.isna(panel.get("model")) else str(panel.get("model")),
        "power_w": float(panel["power_w"]),
        "unit_price": float(panel["unit_price"]),
        "currency": str(panel.get("currency", "PKR")),
    }


def _select_inverter(items: pd.DataFrame, system_type: str, dc_capacity_kw: Decimal) -> pd.Series:
    category_map = {
        "hybrid": "Hybrid inverter",
        "ongrid": "OnGrid inverter",
        "isolated": "Isolated inverter",
    }
    candidates = _find_category(items, category_map[system_type])
    if candidates.empty:
        raise QuotationError(f"No {category_map[system_type]} products are available.")

    candidates = candidates.copy()
    candidates["_power"] = pd.to_numeric(candidates["power_w"], errors="coerce")
    candidates = candidates[candidates["_power"].notna()]
    # Do not assume a PV oversizing ratio unless the workbook documents it.
    # The 6 kW Nitrox summary explicitly states a 1.2x PV limit.
    if system_type == "hybrid":
        valid_indices = []
        for idx, row in candidates.iterrows():
            rating_kw = Decimal(str(row["_power"])) / Decimal("1000")
            model_text = f"{row.get('brand', '')} {row.get('model', '')}".casefold()
            summary = "" if pd.isna(row.get("rag_summary")) else str(row["rag_summary"]).casefold()
            if "nitrox 6" in model_text or ("6kw" in summary and "1.2times" in summary):
                if dc_capacity_kw <= rating_kw * Decimal("1.2"):
                    valid_indices.append(idx)
            elif rating_kw >= dc_capacity_kw:
                valid_indices.append(idx)
        candidates = candidates.loc[valid_indices]
    else:
        candidates = candidates[candidates["_power"] / 1000 >= float(dc_capacity_kw)]

    if candidates.empty:
        raise QuotationError(
            f"No inverter in the {category_map[system_type]} category meets the "
            f"{float(dc_capacity_kw):.2f} kW DC capacity under documented sizing rules."
        )
    # Choose the smallest qualifying inverter to avoid unnecessary oversizing.
    candidates = candidates.sort_values(["_power", "unit_price"], ascending=[True, True])
    return candidates.iloc[0]


def _select_battery(items: pd.DataFrame, inverter: pd.Series) -> pd.Series:
    batteries = _find_category(items, "battery")
    if batteries.empty:
        raise QuotationError("Battery was requested, but no batteries are listed in the catalogue.")
    inverter_voltage = inverter.get("nominal_v")
    if pd.isna(inverter_voltage):
        raise QuotationError("The selected inverter has no nominal voltage; battery compatibility cannot be checked.")
    batteries = batteries[
        pd.to_numeric(batteries["nominal_v"], errors="coerce") == float(inverter_voltage)
    ].copy()
    if batteries.empty:
        raise QuotationError(
            f"No battery with a matching nominal voltage ({inverter_voltage} V) is listed."
        )
    batteries["_energy"] = pd.to_numeric(batteries["energy_kwh"], errors="coerce")
    batteries["_price"] = pd.to_numeric(batteries["unit_price"], errors="coerce")
    batteries = batteries[batteries["_energy"].notna()]
    if batteries.empty:
        raise QuotationError("Battery energy_kwh is missing; a battery cannot be selected.")
    # One module is quoted as a starting configuration. No backup duration/load
    # was supplied, so this is not a calculated autonomy recommendation.
    batteries = batteries.sort_values(["_price", "_energy"], ascending=[True, False])
    return batteries.iloc[0]


def generate_quote(
    capacity_kw: float,
    num_panels: int,
    system_type: str,
    battery_required: bool,
    catalog_path: Optional[str | Path] = None,
    panel_brand: Optional[str] = None,
    panel_model: Optional[str] = None,
) -> dict[str, Any]:
    """
    Generate a deterministic itemized quotation from solar_catalog.xlsx.

    capacity_kw is treated as the requested DC array capacity. The panel count
    is authoritative for the actual DC capacity; a mismatch greater than 5%
    raises QuotationError. One battery module is included when requested.
    """
    try:
        requested_capacity = Decimal(str(capacity_kw))
    except Exception as exc:
        raise QuotationError("capacity_kw must be a valid positive number.") from exc
    if not requested_capacity.is_finite() or requested_capacity <= 0:
        raise QuotationError("capacity_kw must be greater than zero.")
    if isinstance(num_panels, bool) or not isinstance(num_panels, int) or num_panels <= 0:
        raise QuotationError("num_panels must be a positive integer.")
    normalized_type = str(system_type).strip().casefold()
    if normalized_type not in {"hybrid", "ongrid", "isolated"}:
        raise QuotationError("system_type must be hybrid, ongrid, or isolated.")
    if not isinstance(battery_required, bool):
        raise QuotationError("battery_required must be True or False.")
    if battery_required and normalized_type == "ongrid":
        raise QuotationError(
            "The catalogue does not identify a battery-compatible on-grid configuration. "
            "Choose Hybrid or Isolated, or update the catalogue with a supported AC/DC-coupled design."
        )

    items, standards = load_catalog(catalog_path)
    panel = _select_panel(items, panel_brand=panel_brand, panel_model=panel_model)
    panel_w = _decimal(panel["power_w"], "panel.power_w")
    actual_capacity = (panel_w * Decimal(num_panels)) / Decimal("1000")
    difference_ratio = abs(actual_capacity - requested_capacity) / requested_capacity
    if difference_ratio > Decimal("0.05"):
        raise QuotationError(
            f"Requested capacity ({requested_capacity} kW) does not match {num_panels} "
            f"selected panels. Using {panel_w} W panels gives {actual_capacity:.3f} kW "
            f"({difference_ratio * 100:.1f}% difference). Adjust the capacity or panel count."
        )

    inverter = _select_inverter(items, normalized_type, actual_capacity)
    component_rows: list[dict[str, Any]] = [
        _product_record(panel, Decimal(num_panels)),
        _product_record(inverter, Decimal("1")),
    ]

    warnings: list[str] = [
        "Panel selection uses the highest-wattage catalogue panel (lowest price if wattage is tied).",
        "Inverter sizing follows only the power and PV oversizing information documented in the workbook. "
        "Final design must be checked against inverter datasheets, string voltage/current and MPPT limits.",
        "Structure and wiring are priced using the catalogue's per-kW units; actual site lengths and mounting conditions are not assessed.",
    ]

    if battery_required:
        battery = _select_battery(items, inverter)
        component_rows.append(
            _product_record(
                battery, Decimal("1"),
                "One module included as a provisional allowance; battery quantity cannot be sized "
                "without load profile and required backup duration."
            )
        )
        warnings.append(
            "Battery quantity is provisional (one module). Provide daily energy use, peak load "
            "and desired backup hours for proper battery sizing."
        )

    # Structure: prefer the per-kW structure because it is explicitly priced by
    # array capacity. The alternative per-panel ground-mount structure is not
    # automatically included to avoid charging for two mounting solutions.
    structures = _find_category(items, "Structure")
    per_kw_structure = structures[structures["unit"].str.casefold().str.contains("per kw", na=False)]
    if not per_kw_structure.empty:
        component_rows.append(_product_record(per_kw_structure.iloc[0], actual_capacity))

    wiring_category = {
        "hybrid": "Hybrid Wiring",
        "ongrid": "OnGrid Wiring",
        "isolated": "isolated Wiring",
    }[normalized_type]
    wiring = _find_category(items, wiring_category)
    if wiring.empty:
        raise QuotationError(f"Missing catalogue category: {wiring_category}.")
    component_rows.append(_product_record(wiring.iloc[0], actual_capacity))

    grounding_category = {
        "hybrid": "Hybrid Grounding",
        "ongrid": "OnGrid Grounding",
        "isolated": "Isolated Grounding",
    }[normalized_type]
    grounding = _find_category(items, grounding_category)
    if grounding.empty:
        raise QuotationError(f"Missing catalogue category: {grounding_category}.")
    component_rows.append(_product_record(grounding.iloc[0], Decimal("1")))

    # Installation Cost exists in catalog_items and LABOR_RATE exists in
    # quote_standards. Use the standard only, never both.
    labor_rate = _standard_value(standards, "LABOR_RATE")
    labor_cost = _money(labor_rate * actual_capacity)
    component_rows.append({
        "category": "Installation Cost",
        "brand": "Services",
        "model": "Standard installation labor",
        "quantity": _plain_number(actual_capacity),
        "unit": "per kW",
        "unit_price": _plain_number(labor_rate),
        "subtotal": _plain_number(labor_cost),
        "currency": "PKR",
        "warranty_yrs": None,
        "notes": "Calculated using quote_standards.LABOR_RATE; catalogue installation row not added again.",
    })

    net_metering_fee = Decimal("0")
    # The workbook says grid_tied. Hybrid and on-grid are treated as grid-tied;
    # isolated/off-grid is not.
    if normalized_type in {"hybrid", "ongrid"}:
        net_metering_fee = _money(_standard_value(standards, "NET_METERING_FEE"))
        component_rows.append({
            "category": "Net Metering & Paperwork",
            "brand": "Services",
            "model": "Utility application and meter coordination",
            "quantity": 1,
            "unit": "job",
            "unit_price": _plain_number(net_metering_fee),
            "subtotal": _plain_number(net_metering_fee),
            "currency": "PKR",
            "warranty_yrs": None,
            "notes": "Applied because quote_standards marks this fee as grid_tied.",
        })

    subtotal = _money(sum((Decimal(str(row["subtotal"])) for row in component_rows), Decimal("0")))
    tax_rate_pct = _standard_value(standards, "TAX_RATE_PCT")
    tax = _money(subtotal * tax_rate_pct / Decimal("100"))
    total = _money(subtotal + tax)
    validity = int(_standard_value(standards, "QUOTE_VALID_DAYS"))

    currency_values = [str(v) for v in items["currency"].dropna().unique()]
    currency = currency_values[0] if currency_values else "PKR"
    if any(str(v) != currency for v in items["currency"].dropna().unique()):
        warnings.append("Multiple currencies exist in the catalogue; verify currency consistency.")

    return {
        "system_type": normalized_type,
        "requested_capacity_kw": float(requested_capacity),
        "actual_capacity_kw": round(float(actual_capacity), 3),
        "panel_wattage": float(panel_w),
        "num_panels": num_panels,
        "battery_required": battery_required,
        "components": component_rows,
        "quantities": {row["model"] or row["category"]: row["quantity"] for row in component_rows},
        "unit_prices": {row["model"] or row["category"]: row["unit_price"] for row in component_rows},
        "subtotal": _plain_number(subtotal),
        "tax_rate_pct": float(tax_rate_pct),
        "tax": _plain_number(tax),
        "net_metering_fee": _plain_number(net_metering_fee),
        "total_cost": _plain_number(total),
        "currency": currency,
        "quote_valid_days": validity,
        "warnings": warnings,
    }


def retrieve_catalog_context(query: str, catalog_path: Optional[str | Path] = None, top_k: int = 5) -> list[dict[str, Any]]:
    """
    Lightweight RAG retrieval over catalogue descriptions.

    Uses TF-IDF lexical retrieval to avoid requiring a separate embedding service.
    This context is for explanation only; quotation calculations remain deterministic.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    items, _ = load_catalog(catalog_path)
    docs = []
    for _, row in items.iterrows():
        summary = "" if pd.isna(row["rag_summary"]) else str(row["rag_summary"])
        docs.append(" ".join([
            str(row.get("category", "")), str(row.get("brand", "")),
            str(row.get("model", "")), summary,
        ]))
    if not docs:
        return []
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(docs + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = scores.argsort()[::-1][:max(1, top_k)]
    results = []
    for index in ranked:
        row = items.iloc[int(index)]
        results.append({
            "category": str(row["category"]),
            "brand": "" if pd.isna(row["brand"]) else str(row["brand"]),
            "model": "" if pd.isna(row["model"]) else str(row["model"]),
            "unit_price": None if pd.isna(row["unit_price"]) else float(row["unit_price"]),
            "currency": str(row["currency"]),
            "rag_summary": "" if pd.isna(row["rag_summary"]) else str(row["rag_summary"]),
            "relevance_score": round(float(scores[index]), 4),
        })
    return results


def generate_quote_explanation(
    quote: dict[str, Any],
    groq_api_key: Optional[str] = None,
    model: str = "llama-3.3-70b-versatile",
    catalog_path: Optional[str | Path] = None,
) -> str:
    """
    Generate a customer-facing explanation using Groq and retrieved catalogue text.
    Returns an informative fallback if Groq is not configured or fails.
    """
    api_key = groq_api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        return "AI explanation unavailable: configure GROQ_API_KEY. The itemized quotation was generated without the LLM."

    try:
        from groq import Groq
        query = (
            f"{quote['system_type']} solar system, {quote['actual_capacity_kw']} kW, "
            f"{quote['num_panels']} panels, battery required: {quote['battery_required']}"
        )
        retrieved = retrieve_catalog_context(query, catalog_path=catalog_path, top_k=8)
        client = Groq(api_key=api_key)
        prompt = f"""
You are a solar quotation assistant. Explain the configuration in clear customer-friendly
language. Use only the supplied quotation and retrieved catalogue context. Do not add
products, specifications, warranties, prices, savings, generation estimates, or compatibility
claims that are not explicitly present. Do not recalculate or modify any amount.
If technical information is missing, say it needs engineering verification.

CALCULATED QUOTATION (authoritative):
{quote}

RETRIEVED CATALOGUE CONTEXT:
{retrieved}

Write a concise explanation with:
1. System overview.
2. Main selected components and their stated purpose/specifications.
3. Important assumptions and engineering checks.
4. Quotation validity and grand total.
"""
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You explain solar quotations accurately and never invent catalogue facts."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=900,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return f"AI explanation unavailable due to a Groq/retrieval error: {exc}. The calculated quotation remains available."


def generate_quote_pdf(
    quote: dict[str, Any],
    customer_name: str = "Valued Customer",
    property_address: str = "",
    system_label: str = "",
) -> bytes:
    """
    Generate a styled, branded PDF quotation matching SolarAI's forest/emerald/amber palette.
    """
    from datetime import datetime
    import io
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    forest = colors.HexColor("#123B32")
    emerald = colors.HexColor("#15966A")
    soft = colors.HexColor("#EAF3EE")
    amber_bg = colors.HexColor("#FDF1D6")
    line = colors.HexColor("#DFE9E3")
    muted = colors.HexColor("#5B6C64")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    elements = []

    title_style = ParagraphStyle("SolarTitle", parent=styles["Heading1"], textColor=colors.white, fontSize=22, leading=26)
    sub_style = ParagraphStyle("SolarSub", parent=styles["Normal"], textColor=colors.HexColor("#C9DDD3"), fontSize=10, leading=14)
    note_style = ParagraphStyle("SolarNote", parent=styles["Normal"], textColor=muted, fontSize=8.5, leading=12)

    date_str = datetime.now().strftime("%B %d, %Y")
    banner = Table(
        [
            [Paragraph("<b>SolarAI — Solar Installation Quotation</b>", title_style)],
            [Paragraph(f"Prepared for: <b>{customer_name}</b> &nbsp;|&nbsp; {property_address} &nbsp;|&nbsp; {date_str}", sub_style)],
        ],
        colWidths=[523],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), forest),
        ("TOPPADDING", (0, 0), (-1, 0), 18),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 16),
        ("LEFTPADDING", (0, 0), (-1, -1), 18),
        ("RIGHTPADDING", (0, 0), (-1, -1), 18),
    ]))
    elements.append(banner)
    elements.append(Spacer(1, 14))

    currency = quote.get("currency", "PKR")
    summary_data = [
        ["SYSTEM SIZE", "PANEL COUNT", "CATEGORY", "VALIDITY", "GRAND TOTAL"],
        [
            f"{quote.get('actual_capacity_kw', 0):,.2f} kW DC",
            f"{quote.get('num_panels', 0):,} panels",
            system_label or str(quote.get("system_type", "")).title(),
            f"{quote.get('quote_valid_days', 15)} days",
            f"{currency} {quote.get('total_cost', 0):,.0f}",
        ],
    ]
    summary_tbl = Table(summary_data, colWidths=[100, 95, 118, 80, 130])
    summary_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), soft),
        ("TEXTCOLOR", (0, 0), (-1, 0), forest),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, 1), 10),
        ("TEXTCOLOR", (-1, 1), (-1, 1), emerald),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, line),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    elements.append(summary_tbl)
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("<b>Itemised Quotation Breakdown</b>", styles["Heading3"]))
    elements.append(Spacer(1, 4))

    rows = [["Item", "Product", "Qty", "Unit", f"Unit Price ({currency})", f"Subtotal ({currency})"]]
    for comp in quote.get("components", []):
        product = " ".join(p for p in (comp.get("brand", ""), comp.get("model", "")) if p).strip()
        qty = comp.get("quantity", 0)
        qty_str = f"{qty:,.0f}" if float(qty).is_integer() else f"{qty:,.2f}"
        rows.append([
            str(comp.get("category", "")),
            product or "-",
            qty_str,
            str(comp.get("unit", "")),
            f"{comp.get('unit_price', 0):,.0f}",
            f"{comp.get('subtotal', 0):,.0f}",
        ])

    rows.append(["", "", "", "", "Subtotal", f"{quote.get('subtotal', 0):,.0f}"])
    rows.append(["", "", "", "", f"Tax ({quote.get('tax_rate_pct', 0):g}%)", f"{quote.get('tax', 0):,.0f}"])
    rows.append(["", "", "", "", "TOTAL ESTIMATE", f"{currency} {quote.get('total_cost', 0):,.0f}"])

    boq_tbl = Table(rows, colWidths=[98, 155, 42, 52, 88, 88])
    boq_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), forest),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("FONTSIZE", (0, 1), (-1, -1), 8.5),
        ("ALIGN", (2, 1), (2, -1), "RIGHT"),
        ("ALIGN", (4, 1), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -4), [colors.white, colors.HexColor("#F8FAF8")]),
        ("GRID", (0, 0), (-1, -4), 0.4, line),
        ("LINEABOVE", (4, -3), (-1, -3), 0.6, line),
        ("BACKGROUND", (0, -1), (-1, -1), amber_bg),
        ("TEXTCOLOR", (0, -1), (-1, -1), forest),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(boq_tbl)
    elements.append(Spacer(1, 14))

    warnings = quote.get("warnings") or []
    if warnings:
        elements.append(Paragraph("<b>Engineering Notes & Assumptions</b>", styles["Heading4"]))
        for w in warnings:
            elements.append(Paragraph(f"• {w}", note_style))
        elements.append(Spacer(1, 10))

    elements.append(Paragraph(
        "<i>SolarAI provides preliminary planning information. Quotations are generated deterministically from "
        "the supplied catalogue and are valid for the stated period; final engineering design must be verified on site.</i>",
        note_style,
    ))

    doc.build(elements)
    buf.seek(0)
    return buf.getvalue()

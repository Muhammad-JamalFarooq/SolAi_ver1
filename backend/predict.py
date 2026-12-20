from __future__ import annotations

import calendar
import json
import math
from typing import Any, Mapping, Optional
from urllib.error import URLError
from urllib.request import urlopen

MONTHS: list[str] = list(calendar.month_name)[1:]

MONTH_KEYS: tuple[str, ...] = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)

DEFAULT_MONTHLY_GHI_KWH_M2: dict[str, float] = {
    "JAN": 115.0, "FEB": 135.0, "MAR": 170.0, "APR": 195.0,
    "MAY": 215.0, "JUN": 210.0, "JUL": 185.0, "AUG": 175.0,
    "SEP": 165.0, "OCT": 150.0, "NOV": 125.0, "DEC": 110.0,
}

PANEL_WATTAGE_MAP: dict[str, float] = {
    "585w": 585.0,
    "n-type 585w": 585.0,
    "topcon 585w": 585.0,
    "720w": 720.0,
    "hjt 720w": 720.0,
}

DEFAULT_TARIFF_PKR = 58.0
DEFAULT_EXPORT_PKR = 22.0


def _positive_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0.0:
        return None
    return num


def _panel_wattage(panel_type: str | None) -> float:
    if not panel_type:
        return 585.0
    key = panel_type.strip().lower()
    if key in PANEL_WATTAGE_MAP:
        return PANEL_WATTAGE_MAP[key]
    for token in key.replace("-", " ").split():
        if token.endswith("w"):
            parsed = _positive_float(token[:-1])
            if parsed is not None:
                return parsed
    return 585.0


def fetch_nasa_power_2025_monthly(
    latitude: float,
    longitude: float,
    year: int = 2025,
    timeout_s: float = 15.0,
) -> tuple[dict[str, float], str]:
    """Fetch monthly solar irradiance (kWh/m2/month) for a specific calendar year from NASA POWER."""
    url = (
        "https://power.larc.nasa.gov/api/temporal/monthly/point"
        f"?parameters=ALLSKY_SFC_SW_DWN&community=RE"
        f"&longitude={longitude}&latitude={latitude}"
        f"&start={year}&end={year}&format=JSON"
    )
    try:
        with urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        param = (
            payload.get("properties", {})
            .get("parameter", {})
            .get("ALLSKY_SFC_SW_DWN", {})
        )
        monthly_kwh: dict[str, float] = {}
        for idx, m in enumerate(MONTH_KEYS):
            ym_key = f"{year}{idx + 1:02d}"
            val = _positive_float(param.get(ym_key))
            if val is None:
                raise ValueError(f"Missing NASA POWER value for {ym_key}")
            days = calendar.monthrange(year, idx + 1)[1]
            monthly_kwh[m] = round(val * days, 2)
        return monthly_kwh, f"nasa_power_{year}_monthly"
    except (URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
        return dict(DEFAULT_MONTHLY_GHI_KWH_M2), "fallback_climatology"


def consumption_by_calendar_month(
    monthly_consumption: Optional[Mapping[str, float]],
    monthly_units: Optional[float],
) -> Optional[list[float]]:
    """Return 12 monthly consumption values (Jan..Dec) or None."""
    if monthly_consumption:
        by_month: dict[int, float] = {}
        for label, units in monthly_consumption.items():
            prefix = str(label).strip()[:3].upper()
            if prefix in MONTH_KEYS and units is not None:
                parsed = _positive_float(units)
                if parsed is not None:
                    by_month[MONTH_KEYS.index(prefix)] = parsed
        if by_month:
            avg = sum(by_month.values()) / len(by_month)
            return [by_month.get(i, avg) for i in range(12)]
    units = _positive_float(monthly_units)
    if units is not None:
        return [units] * 12
    return None


def _daily_profile(avg_daily_kwh: float) -> list[dict[str, float]]:
    hours = list(range(5, 20))
    shape = [
        math.sin(math.pi * (h + 0.5 - 6) / 12) ** 1.3 if 6 <= h + 0.5 <= 18 else 0.0
        for h in hours
    ]
    total = sum(shape) or 1.0
    return [
        {"hour": h, "generation_kw": round(avg_daily_kwh * s / total, 3)}
        for h, s in zip(hours, shape)
    ]


def predict_generation(
    latitude: float,
    longitude: float,
    capacity_kw: float,
    panel_type: str = "N-Type 585W",
    system_type: str = "Hybrid",
    *,
    monthly_consumption: Optional[Mapping[str, float]] = None,
    monthly_units: Optional[float] = None,
    tariff_per_unit: Optional[float] = None,
    tariff_import_pkr: float = DEFAULT_TARIFF_PKR,
    tariff_export_pkr: float = DEFAULT_EXPORT_PKR,
    self_consumption_ratio: float = 0.65,
    reference_year: int = 2025,
) -> dict[str, Any]:
    """Match teammate's predict_generation contract (2025 monthly basis) plus app.py fields."""
    kw = max(0.5, _positive_float(capacity_kw) or 5.0)
    mode = (system_type or "Hybrid").strip().lower().replace("_", "-").replace(" ", "-")

    if mode in {"on-grid", "ongrid", "grid-tied", "gridtied"}:
        pr = 0.82
        effective_self_ratio = 0.45
    elif mode in {"off-grid", "offgrid", "isolated"}:
        pr = 0.75
        effective_self_ratio = 1.0
    else:
        pr = 0.80
        effective_self_ratio = min(1.0, max(0.0, float(self_consumption_ratio)))

    tariff_import = _positive_float(tariff_per_unit) or tariff_import_pkr
    monthly_ghi, source = fetch_nasa_power_2025_monthly(
        latitude=latitude,
        longitude=longitude,
        year=reference_year,
    )

    monthly_abbr_gen: dict[str, float] = {}
    monthly_full_gen: dict[str, float] = {}
    annual_generation_kwh = 0.0
    estimated_annual_savings = 0.0

    consumption = consumption_by_calendar_month(monthly_consumption, monthly_units)

    for idx, m in enumerate(MONTH_KEYS):
        gen_kwh = monthly_ghi[m] * kw * pr
        used_kwh = gen_kwh * effective_self_ratio
        if consumption is not None:
            used_kwh = min(used_kwh, consumption[idx])
        exported_kwh = 0.0 if mode in {"off-grid", "offgrid", "isolated"} else max(0.0, gen_kwh - used_kwh)
        savings_pkr = (used_kwh * tariff_import) + (exported_kwh * tariff_export_pkr)

        rounded_gen = round(gen_kwh, 2)
        monthly_abbr_gen[m] = rounded_gen
        monthly_full_gen[MONTHS[idx]] = rounded_gen
        annual_generation_kwh += gen_kwh
        estimated_annual_savings += savings_pkr

    annual_rounded = round(annual_generation_kwh, 2)
    offset_pct = None
    if consumption is not None and sum(consumption) > 0:
        offset_pct = round(100.0 * min(annual_rounded, sum(consumption)) / sum(consumption), 1)

    panel_w = _panel_wattage(panel_type)
    recommended_panel_count = max(1, math.ceil((kw * 1000.0) / panel_w))
    is_estimate = source.startswith("fallback_")
    source_label = (
        f"NASA POWER ({reference_year} monthly)"
        if not is_estimate
        else "Fallback climatology (NASA POWER unavailable)"
    )

    return {
        "annual_generation_kwh": annual_rounded,
        "monthly_generation": monthly_full_gen,
        "monthly_generation_abbr": monthly_abbr_gen,
        "estimated_annual_savings": round(estimated_annual_savings, 2),
        "annual_savings": round(estimated_annual_savings, 2),
        "performance_ratio": pr,
        "panel_type": panel_type,
        "system_type": system_type,
        "recommended_panel_count": recommended_panel_count,
        "reference_year": reference_year,
        "source": source,
        "data_source": source_label,
        "data_is_estimate": is_estimate,
        "tariff_used": tariff_import,
        "export_rate_used": tariff_export_pkr,
        "consumption_offset_pct": offset_pct,
        "daily_profile": _daily_profile(annual_rounded / 365.0),
        "assumptions": [
            f"Reference year: {reference_year} ({source_label}).",
            f"Performance ratio: {pr:.2f}, self-consumption ratio: {effective_self_ratio:.2f}.",
        ],
    }


def recommend_system(
    annual_consumption_kwh: float,
    latitude: float,
    longitude: float,
    panel_type: str = "N-Type 585W",
    grid_reliability: str = "reliable",
    roof_max_capacity_kw: Optional[float] = None,
    target_offset: float = 1.0,
    step_kw: float = 0.5,
) -> dict[str, Any]:
    """Recommend system category and capacity using the 2025 NASA POWER yield basis."""
    annual_use = _positive_float(annual_consumption_kwh)
    if annual_use is None:
        raise ValueError("Annual consumption must be greater than zero.")

    reliability = (grid_reliability or "reliable").strip().lower()
    if reliability == "reliable":
        system_type = "On-Grid"
        system_key = "ongrid"
    elif reliability == "none":
        system_type = "Off-Grid"
        system_key = "isolated"
    else:
        system_type = "Hybrid"
        system_key = "hybrid"

    base = predict_generation(
        latitude=latitude,
        longitude=longitude,
        capacity_kw=1.0,
        panel_type=panel_type,
        system_type=system_type,
    )
    yield_per_kwp = max(1.0, float(base["annual_generation_kwh"]))
    needed_kw = (annual_use * target_offset) / yield_per_kwp
    min_kw = math.ceil(needed_kw / step_kw) * step_kw

    rec_kw = min_kw
    limited = False
    roof_cap = _positive_float(roof_max_capacity_kw)
    if roof_cap is not None and min_kw > roof_cap:
        rec_kw = math.floor(roof_cap / step_kw) * step_kw or roof_cap
        limited = True

    labels = {
        "ongrid": "On-Grid",
        "hybrid": "Hybrid with batteries",
        "isolated": "Off-Grid with batteries",
    }

    return {
        "minimum_capacity_kw": round(min_kw, 2),
        "recommended_capacity_kw": round(rec_kw, 2),
        "system_type": system_key,
        "system_label": labels[system_key],
        "battery_required": system_key != "ongrid",
        "expected_offset_pct": round(min(100.0, (rec_kw * yield_per_kwp / annual_use) * 100.0), 1),
        "limited_by_roof": limited,
        "specific_yield_kwh_per_kwp": round(yield_per_kwp, 1),
        "reasons": [f"Sized against {base['data_source']} at ({latitude:.4f}, {longitude:.4f})."],
        "data_source": base["data_source"],
    }


def predict_nasa_previous_year_monthly(
    latitude: float,
    longitude: float,
    capacity_kw: float,
    panel_type: str,
    system_type: str,
    year: int = 2025,
) -> tuple[dict[str, float], str]:
    """Compatibility wrapper for app.py using the 2025 NASA POWER monthly forecast."""
    result = predict_generation(
        latitude=latitude,
        longitude=longitude,
        capacity_kw=capacity_kw,
        panel_type=panel_type,
        system_type=system_type,
        reference_year=year,
    )
    return result["monthly_generation"], result["data_source"]

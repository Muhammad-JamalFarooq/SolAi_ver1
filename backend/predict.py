"""
Solar generation forecast, savings and system recommendation (Task 3).

Data sources for the energy yield of a 1 kWp array at the site, tried in order:
1. PVGIS (EU JRC) PVcalc  - modelled PV output at the optimum fixed tilt
2. NASA POWER climatology - solar irradiance converted with a performance ratio
3. Latitude-based estimate - last resort, flagged clearly in the result

Everything after the yield lookup (panel type, system type, savings) is plain,
documented arithmetic. Assumptions are returned with every result so the UI
can show them.

No Streamlit imports; safe to unit-test.
"""

from __future__ import annotations

import calendar
import datetime
import math
from typing import Any, Mapping, Optional

MONTHS = list(calendar.month_name)[1:]  # January .. December
MONTH_ABBR = [m[:3] for m in MONTHS]

PVGIS_URLS = (
    "https://re.jrc.ec.europa.eu/api/v5_3/PVcalc",
    "https://re.jrc.ec.europa.eu/api/v5_2/PVcalc",
)
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/climatology/point"
NASA_MONTHLY_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"

# Relative performance versus the PVGIS baseline (crystalline silicon, 14 % losses).
PANEL_FACTORS = {
    "monocrystalline": 1.00,
    "polycrystalline": 0.96,
    "topcon": 1.03,
}

# Share of DC energy that reaches the load: inverter, battery round-trip, etc.
SYSTEM_FACTORS = {
    "ongrid": 1.00,
    "hybrid": 0.97,
    "isolated": 0.94,
}

# Share of generation consumed on site at the time it is produced.
SELF_USE_RATIO = {
    "ongrid": 0.60,    # no storage: evening/night load cannot use daytime power
    "hybrid": 0.85,    # battery shifts most surplus to the evening
    "isolated": 1.00,  # everything produced is used or stored (capped by load)
}

SYSTEM_LABELS = {
    "ongrid": "On-Grid",
    "hybrid": "Hybrid with batteries",
    "isolated": "Off-Grid with batteries",
}

# Defaults are assumptions for Pakistan; override per call when known.
DEFAULT_TARIFF_PKR = 50.0        # effective Rs per unit when the bill is not available
DEFAULT_EXPORT_PKR = 11.0        # Rs per exported unit under net billing
NASA_PERFORMANCE_RATIO = 0.78    # includes ~8 % tilt gain over horizontal irradiance


class PredictionError(RuntimeError):
    """Raised when no solar resource data can be obtained or inputs are invalid."""


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------

def normalize_system_type(system_type: str) -> str:
    key = str(system_type).strip().casefold().replace("-", "").replace(" ", "").replace("_", "")
    aliases = {
        "ongrid": "ongrid", "gridtied": "ongrid", "gridtie": "ongrid",
        "hybrid": "hybrid", "hybridwithbatteries": "hybrid",
        "isolated": "isolated", "offgrid": "isolated", "offgridwithbatteries": "isolated",
    }
    if key not in aliases:
        raise PredictionError(f"Unknown system type: {system_type!r}.")
    return aliases[key]


def _panel_factor(panel_type: str) -> float:
    return PANEL_FACTORS.get(str(panel_type).strip().casefold(), 1.0)


# ---------------------------------------------------------------------------
# Solar resource lookup
# ---------------------------------------------------------------------------

def _fetch_pvgis(lat: float, lon: float) -> dict[str, Any]:
    import requests

    params = {
        "lat": lat, "lon": lon, "peakpower": 1, "loss": 14,
        "optimalangles": 1, "outputformat": "json",
    }
    last_error: Optional[Exception] = None
    for url in PVGIS_URLS:
        try:
            response = requests.get(url, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
            monthly = payload["outputs"]["monthly"]["fixed"]
            values = [float(row["E_m"]) for row in sorted(monthly, key=lambda r: r["month"])]
            if len(values) != 12:
                raise ValueError("PVGIS returned an incomplete year.")
            mounting = payload.get("inputs", {}).get("mounting_system", {}).get("fixed", {})
            return {
                "monthly_kwh_per_kwp": values,
                "source": "PVGIS (EU JRC)",
                "tilt_deg": (mounting.get("slope") or {}).get("value"),
                "azimuth_deg": (mounting.get("azimuth") or {}).get("value"),
                "is_estimate": False,
            }
        except Exception as exc:
            last_error = exc
    raise PredictionError(f"PVGIS unavailable: {last_error}")


def _fetch_nasa(lat: float, lon: float) -> dict[str, Any]:
    import requests

    params = {
        "parameters": "ALLSKY_SFC_SW_DWN", "community": "RE",
        "longitude": lon, "latitude": lat, "format": "JSON",
    }
    response = requests.get(NASA_POWER_URL, params=params, timeout=20)
    response.raise_for_status()
    series = response.json()["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
    values = []
    for index, abbr in enumerate(MONTH_ABBR):
        irradiance = float(series[abbr.upper()])  # kWh/m2/day
        if irradiance < 0:
            raise ValueError("NASA POWER returned missing data.")
        days = calendar.monthrange(2023, index + 1)[1]
        values.append(irradiance * days * NASA_PERFORMANCE_RATIO)
    return {
        "monthly_kwh_per_kwp": values,
        "source": "NASA POWER irradiance (converted)",
        "tilt_deg": None,
        "azimuth_deg": None,
        "is_estimate": False,
    }


def _fetch_nasa_previous_year(lat: float, lon: float, year: Optional[int] = None) -> dict[str, Any]:
    """Fetch previous calendar year's monthly solar irradiance from NASA POWER and convert to kWh/kWp."""
    import requests

    target_year = year or (datetime.date.today().year - 1)
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": target_year,
        "end": target_year,
        "format": "JSON",
    }
    response = requests.get(NASA_MONTHLY_URL, params=params, timeout=20)
    response.raise_for_status()
    series = response.json()["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]

    values = []
    for index in range(12):
        key = f"{target_year}{index + 1:02d}"
        irradiance = float(series[key])  # kWh/m2/day
        if irradiance < 0:
            raise ValueError(f"NASA POWER missing data for {key}.")
        days = calendar.monthrange(target_year, index + 1)[1]
        values.append(irradiance * days * NASA_PERFORMANCE_RATIO)

    return {
        "monthly_kwh_per_kwp": values,
        "source": f"NASA POWER ({target_year} actuals)",
        "tilt_deg": None,
        "azimuth_deg": None,
        "is_estimate": False,
        "year": target_year,
    }


def _latitude_estimate(lat: float) -> dict[str, Any]:
    """Coarse offline estimate: ~1,550 kWh/kWp near the tropics, falling with latitude."""
    annual = max(700.0, 1550.0 - 9.0 * max(0.0, abs(lat) - 20.0))
    amplitude = min(0.45, 0.10 + abs(lat) / 120.0)
    peak_month = 5 if lat >= 0 else 11  # June (index 5) in the north, December in the south
    weights = []
    for index in range(12):
        weights.append(
            (1 + amplitude * math.cos(2 * math.pi * (index - peak_month) / 12))
            * calendar.monthrange(2023, index + 1)[1]
        )
    scale = annual / sum(weights)
    return {
        "monthly_kwh_per_kwp": [w * scale for w in weights],
        "source": "Latitude-based estimate (online data unavailable)",
        "tilt_deg": None,
        "azimuth_deg": None,
        "is_estimate": True,
    }


_RESOURCE_CACHE: dict[tuple[float, float], dict[str, Any]] = {}


def get_solar_resource(latitude: float, longitude: float) -> dict[str, Any]:
    """
    Monthly kWh produced by 1 kWp at the site, plus the data source.

    Successful online lookups are cached per ~1 km cell. The offline estimate is
    never cached, so a temporary outage does not stick.
    """
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise PredictionError("Latitude/longitude out of range.")
    key = (round(float(latitude), 2), round(float(longitude), 2))
    if key in _RESOURCE_CACHE:
        return dict(_RESOURCE_CACHE[key])

    errors = []
    for fetch in (_fetch_pvgis, _fetch_nasa):
        try:
            resource = fetch(*key)
            _RESOURCE_CACHE[key] = resource
            return dict(resource)
        except Exception as exc:
            errors.append(str(exc))
    estimate = _latitude_estimate(key[0])
    estimate["lookup_errors"] = errors
    return estimate


def predict_nasa_previous_year_monthly(
    latitude: float,
    longitude: float,
    capacity_kw: float,
    panel_type: str,
    system_type: str,
    year: Optional[int] = None,
) -> tuple[dict[str, float], str]:
    """Return ({month_name: kwh}, source_label) using previous year's NASA POWER data."""
    if capacity_kw is None or capacity_kw <= 0:
        raise PredictionError("capacity_kw must be greater than zero.")
    system = normalize_system_type(system_type)
    factor = _panel_factor(panel_type) * SYSTEM_FACTORS[system]

    try:
        nasa = _fetch_nasa_previous_year(float(latitude), float(longitude), year=year)
        monthly = {
            month: round(kwh_per_kwp * factor * capacity_kw, 1)
            for month, kwh_per_kwp in zip(MONTHS, nasa["monthly_kwh_per_kwp"])
        }
        return monthly, nasa["source"]
    except Exception:
        resource = get_solar_resource(latitude, longitude)
        monthly = {
            month: round(kwh_per_kwp * factor * capacity_kw, 1)
            for month, kwh_per_kwp in zip(MONTHS, resource["monthly_kwh_per_kwp"])
        }
        return monthly, resource["source"]


# ---------------------------------------------------------------------------
# Forecast and savings
# ---------------------------------------------------------------------------

def consumption_by_calendar_month(
    monthly_consumption: Optional[Mapping[str, float]],
    monthly_units: Optional[float],
) -> Optional[list[float]]:
    """12 values (Jan..Dec). Uses the bill history when it names months, else a flat average."""
    if monthly_consumption:
        by_month: dict[int, float] = {}
        for label, units in monthly_consumption.items():
            prefix = str(label).strip()[:3].title()
            if prefix in MONTH_ABBR and units is not None:
                by_month[MONTH_ABBR.index(prefix)] = float(units)
        if by_month:
            average = sum(by_month.values()) / len(by_month)
            return [by_month.get(i, average) for i in range(12)]
    if monthly_units and monthly_units > 0:
        return [float(monthly_units)] * 12
    return None


def _daily_profile(avg_daily_kwh: float) -> list[dict[str, float]]:
    """Typical-day output (kW by hour) shaped as a sine arch between 6:00 and 18:00."""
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
    panel_type: str,
    system_type: str,
    monthly_consumption: Optional[Mapping[str, float]] = None,
    monthly_units: Optional[float] = None,
    tariff_per_unit: Optional[float] = None,
    export_rate: float = DEFAULT_EXPORT_PKR,
) -> dict[str, Any]:
    """
    Forecast generation and savings for a PV system at a site.

    Required: latitude, longitude, capacity_kw, panel_type, system_type
    Optional (improve the savings estimate): monthly_consumption from the bill
    ({"Nov 2025": 420, ...}), or monthly_units as a flat average,
    tariff_per_unit (effective Rs per unit from the bill) and export_rate.

    Returns:
        monthly_generation        {"January": kWh, ...}
        annual_generation_kwh
        annual_savings            Rs per year
        estimated_annual_savings  alias of annual_savings for contract compatibility
        performance_ratio         effective overall performance ratio
        monthly_savings           {"January": Rs, ...}
        specific_yield_kwh_per_kwp
        daily_profile             [{"hour", "generation_kw"}, ...] typical day
        consumption_offset_pct    share of annual usage covered (None without usage data)
        data_source, data_is_estimate, tilt_deg, tariff_used, export_rate_used
        assumptions               list[str]
    """
    if capacity_kw is None or capacity_kw <= 0:
        raise PredictionError("capacity_kw must be greater than zero.")
    system = normalize_system_type(system_type)
    resource = get_solar_resource(latitude, longitude)

    factor = _panel_factor(panel_type) * SYSTEM_FACTORS[system]
    per_kwp = [v * factor for v in resource["monthly_kwh_per_kwp"]]
    generation = [round(v * capacity_kw, 1) for v in per_kwp]
    annual_generation = round(sum(generation), 1)

    consumption = consumption_by_calendar_month(monthly_consumption, monthly_units)
    tariff = tariff_per_unit if tariff_per_unit and tariff_per_unit > 0 else DEFAULT_TARIFF_PKR
    tariff_from_bill = bool(tariff_per_unit and tariff_per_unit > 0)

    self_use = SELF_USE_RATIO[system]
    monthly_savings = []
    used_total = 0.0
    for index, gen in enumerate(generation):
        used = gen * self_use
        if consumption is not None:
            used = min(used, consumption[index])
        exported = 0.0 if system == "isolated" else gen - used
        used_total += used
        monthly_savings.append(round(used * tariff + exported * export_rate))

    annual_savings = float(sum(monthly_savings))
    base_pr = 0.86 if resource.get("source") == "PVGIS (EU JRC)" else NASA_PERFORMANCE_RATIO
    performance_ratio = round(factor * base_pr, 3)

    offset_pct = None
    if consumption is not None and sum(consumption) > 0:
        offset_pct = round(100.0 * min(annual_generation, sum(consumption)) / sum(consumption), 1)

    assumptions = [
        f"Energy yield from {resource['source']}"
        + (f", fixed tilt about {resource['tilt_deg']}°." if resource.get("tilt_deg") is not None else "."),
        f"Panel type factor {_panel_factor(panel_type):.2f} and system factor "
        f"{SYSTEM_FACTORS[system]:.2f} applied to the baseline yield (14 % system losses).",
        f"{int(self_use * 100)} % of generation is assumed to be used on site as it is produced"
        + ("" if system == "isolated" else "; the rest is exported."),
        (
            f"Units used on site are valued at Rs {tariff:,.1f}"
            + (" (effective rate from your bill)." if tariff_from_bill else " (assumed average tariff).")
        ),
    ]
    if system != "isolated":
        assumptions.append(f"Exported units are valued at Rs {export_rate:,.1f} (assumed net-billing rate).")
    if consumption is None:
        assumptions.append("No consumption data provided; savings assume all on-site generation is usable.")
    if resource.get("is_estimate"):
        assumptions.append("Online solar data could not be reached; this is a coarse estimate.")

    return {
        "monthly_generation": dict(zip(MONTHS, generation)),
        "annual_generation_kwh": annual_generation,
        "annual_savings": annual_savings,
        "estimated_annual_savings": annual_savings,
        "performance_ratio": performance_ratio,
        "monthly_savings": dict(zip(MONTHS, monthly_savings)),
        "specific_yield_kwh_per_kwp": round(sum(per_kwp), 1),
        "daily_profile": _daily_profile(annual_generation / 365.0),
        "consumption_offset_pct": offset_pct,
        "data_source": resource["source"],
        "data_is_estimate": bool(resource.get("is_estimate")),
        "tilt_deg": resource.get("tilt_deg"),
        "tariff_used": tariff,
        "export_rate_used": export_rate,
        "system_type": system,
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------------
# Recommendation (needs the bill)
# ---------------------------------------------------------------------------

def recommend_system(
    annual_consumption_kwh: float,
    latitude: float,
    longitude: float,
    panel_type: str = "Monocrystalline",
    grid_reliability: str = "reliable",
    roof_max_capacity_kw: Optional[float] = None,
    target_offset: float = 1.0,
    step_kw: float = 0.5,
) -> dict[str, Any]:
    """
    Recommend a minimum capacity and a system category.

    grid_reliability: "reliable" | "outages" | "none"
        reliable -> On-Grid; outages -> Hybrid with batteries; none -> Off-Grid with batteries.

    Minimum capacity is the size whose annual output equals `target_offset`
    (default 100 %) of the yearly consumption, rounded up to `step_kw`.
    """
    if annual_consumption_kwh is None or annual_consumption_kwh <= 0:
        raise PredictionError("Annual consumption is required for a recommendation.")

    reliability = str(grid_reliability).strip().casefold()
    if reliability not in {"reliable", "outages", "none"}:
        raise PredictionError("grid_reliability must be 'reliable', 'outages' or 'none'.")
    system = {"reliable": "ongrid", "outages": "hybrid", "none": "isolated"}[reliability]

    resource = get_solar_resource(latitude, longitude)
    yield_per_kwp = sum(resource["monthly_kwh_per_kwp"]) * _panel_factor(panel_type) * SYSTEM_FACTORS[system]
    needed_kw = annual_consumption_kwh * target_offset / yield_per_kwp
    minimum_kw = math.ceil(needed_kw / step_kw) * step_kw

    recommended_kw = minimum_kw
    limited_by_roof = False
    if roof_max_capacity_kw is not None and roof_max_capacity_kw > 0 and minimum_kw > roof_max_capacity_kw:
        recommended_kw = math.floor(roof_max_capacity_kw / step_kw) * step_kw or roof_max_capacity_kw
        limited_by_roof = True

    reasons = {
        "ongrid": [
            "Your grid supply is reliable, so batteries are not needed.",
            "On-Grid has the lowest upfront cost and the fastest payback; "
            "surplus daytime power is exported under net metering.",
        ],
        "hybrid": [
            "Frequent outages make backup valuable: the batteries keep essential loads running.",
            "Hybrid still exports surplus and uses the grid when needed, "
            "and raises self-consumption so more of your solar energy offsets the bill.",
        ],
        "isolated": [
            "With no usable grid connection the system must supply all loads from solar and batteries.",
            "Off-Grid needs larger battery storage and generation margin for cloudy days.",
        ],
    }[system]
    if limited_by_roof:
        reasons.append(
            f"Your roof fits about {roof_max_capacity_kw:.1f} kW, below the "
            f"{minimum_kw:.1f} kW needed to cover {int(target_offset * 100)} % of usage, "
            "so the recommendation is limited by roof space."
        )

    achieved_offset = round(
        100.0 * min(1.0, recommended_kw * yield_per_kwp / annual_consumption_kwh), 1
    )
    return {
        "minimum_capacity_kw": round(minimum_kw, 2),
        "recommended_capacity_kw": round(recommended_kw, 2),
        "system_type": system,
        "system_label": SYSTEM_LABELS[system],
        "battery_required": system in {"hybrid", "isolated"},
        "expected_offset_pct": achieved_offset,
        "limited_by_roof": limited_by_roof,
        "specific_yield_kwh_per_kwp": round(yield_per_kwp, 1),
        "reasons": reasons,
        "data_source": resource["source"],
    }

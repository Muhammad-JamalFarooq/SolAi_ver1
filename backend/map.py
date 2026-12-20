"""
Map and roof-capacity backend (Task 2).

* geocode_address()           address text -> latitude/longitude (OpenStreetMap Nominatim)
* build_roof_map()            folium satellite map with polygon / rectangle drawing tools
* drawings_to_polygon()       converts what streamlit-folium returns into (lat, lon) points
* calculate_roof_capacity()   roof polygon + panel spec -> usable area, panel count, kW
* render_roof_panel_image()   crops Esri satellite imagery around the polygon and draws panels

No Streamlit imports here, so everything can be unit-tested in isolation.
"""

from __future__ import annotations

import io
import math
from typing import Any, Iterable, Optional, Sequence

import requests
from PIL import Image, ImageDraw

EARTH_RADIUS_M = 6_371_008.8

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "SolarAI-Hackathon/1.0 (solar planning demo)"

ESRI_IMAGERY_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
ESRI_ATTRIBUTION = "Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics"

PANEL_SPECS: dict[str, dict[str, float]] = {
    "Monocrystalline": {"wattage": 550.0, "area_sqm": 2.58},
    "Polycrystalline": {"wattage": 380.0, "area_sqm": 1.98},
    "TOPCon": {"wattage": 580.0, "area_sqm": 2.58},
}

DEFAULT_USABLE_FACTOR = 0.80


# ---------------------------------------------------------------------------
# Geocoding
# ---------------------------------------------------------------------------

def _nominatim(query: str, country_codes: Optional[str]) -> Optional[dict[str, Any]]:
    params = {"q": query, "format": "jsonv2", "limit": 1}
    if country_codes:
        params["countrycodes"] = country_codes
    response = requests.get(
        NOMINATIM_URL,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=10,
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        return None
    top = results[0]
    return {
        "latitude": float(top["lat"]),
        "longitude": float(top["lon"]),
        "display_name": top.get("display_name", query),
    }


def geocode_address(
    address: str,
    city: str = "",
    country_codes: Optional[str] = "pk",
) -> Optional[dict[str, Any]]:
    address = (address or "").strip()
    city = (city or "").strip()
    if not address and not city:
        return None

    parts = [p.strip() for p in address.replace("\n", ",").split(",") if p.strip()]
    attempts: list[tuple[str, bool]] = []

    def add(query: str, approximate: bool) -> None:
        query = query.strip(" ,")
        if query and all(query != q for q, _ in attempts):
            attempts.append((query, approximate))

    add(", ".join(parts + ([city] if city and city.lower() not in address.lower() else [])), False)
    for drop in range(1, min(len(parts), 4)):
        remaining = parts[drop:]
        add(", ".join(remaining + ([city] if city else [])), drop >= 2)
    add(city, True)

    last_error: Optional[Exception] = None
    for query, approximate in attempts:
        try:
            found = _nominatim(query, country_codes)
        except Exception as exc:
            last_error = exc
            continue
        if found:
            found.update({"query": query, "approximate": approximate})
            return found
    if last_error:
        raise ConnectionError(f"Geocoding service unavailable: {last_error}") from last_error
    return None


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _clean_polygon(polygon_coordinates: Iterable[Sequence[float]]) -> list[tuple[float, float]]:
    points = [(float(p[0]), float(p[1])) for p in polygon_coordinates]
    if len(points) > 1 and points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3:
        raise ValueError("A roof boundary needs at least three points.")
    for lat, lon in points:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"Invalid coordinate: ({lat}, {lon}). Expected (latitude, longitude).")
    return points


def polygon_centroid(polygon_coordinates: Iterable[Sequence[float]]) -> tuple[float, float]:
    points = _clean_polygon(polygon_coordinates)
    return (
        sum(p[0] for p in points) / len(points),
        sum(p[1] for p in points) / len(points),
    )


def polygon_area_sqm(polygon_coordinates: Iterable[Sequence[float]]) -> float:
    points = _clean_polygon(polygon_coordinates)
    lat0, lon0 = polygon_centroid(points)
    cos_lat0 = math.cos(math.radians(lat0))

    xy = [
        (
            EARTH_RADIUS_M * math.radians(lon - lon0) * cos_lat0,
            EARTH_RADIUS_M * math.radians(lat - lat0),
        )
        for lat, lon in points
    ]
    twice_area = sum(
        xy[i][0] * xy[(i + 1) % len(xy)][1] - xy[(i + 1) % len(xy)][0] * xy[i][1]
        for i in range(len(xy))
    )
    return abs(twice_area) / 2.0


def _point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_int = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < x_int:
                inside = not inside
    return inside


def _latlon_to_world_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    lat = max(-85.0511, min(85.0511, lat))
    n = 2 ** zoom
    x = (lon + 180.0) / 360.0 * n * 256.0
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * 256.0
    return x, y


def render_roof_panel_image(
    polygon_coordinates: Iterable[Sequence[float]],
    panel_area: float = 2.58,
    usable_area_factor: float = DEFAULT_USABLE_FACTOR,
    max_panels: Optional[int] = None,
    zoom: int = 19,
    canvas_size: tuple[int, int] = (760, 480),
) -> Image.Image:
    """
    Crop the satellite view around the drawn roof polygon and overlay
    blue solar panel rectangles placed inside the roof boundary.
    Falls back to a clean dark slate background if tile fetch fails.
    """
    points = _clean_polygon(polygon_coordinates)
    lat0, lon0 = polygon_centroid(points)
    cos_lat0 = math.cos(math.radians(lat0))

    # World pixel coordinates for the polygon
    px_pts = [_latlon_to_world_px(lat, lon, zoom) for lat, lon in points]
    min_wx = min(p[0] for p in px_pts)
    max_wx = max(p[0] for p in px_pts)
    min_wy = min(p[1] for p in px_pts)
    max_wy = max(p[1] for p in px_pts)

    pad = 80
    cx = (min_wx + max_wx) / 2.0
    cy = (min_wy + max_wy) / 2.0
    half_w = max((max_wx - min_wx) / 2.0 + pad, canvas_size[0] / 2.0)
    half_h = max((max_wy - min_wy) / 2.0 + pad, canvas_size[1] / 2.0)

    crop_x0 = int(cx - half_w)
    crop_y0 = int(cy - half_h)
    crop_x1 = int(cx + half_w)
    crop_y1 = int(cy + half_h)
    crop_w = max(1, crop_x1 - crop_x0)
    crop_h = max(1, crop_y1 - crop_y0)

    tx0, tx1 = crop_x0 // 256, crop_x1 // 256
    ty0, ty1 = crop_y0 // 256, crop_y1 // 256

    base = Image.new("RGBA", (crop_w, crop_h), (24, 34, 30, 255))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            url = ESRI_IMAGERY_URL.format(z=zoom, y=ty, x=tx)
            try:
                resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=5)
                if resp.status_code == 200:
                    tile = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                    base.paste(tile, (tx * 256 - crop_x0, ty * 256 - crop_y0))
            except Exception:
                pass

    overlay = Image.new("RGBA", (crop_w, crop_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    local_poly = [(x - crop_x0, y - crop_y0) for x, y in px_pts]
    draw.polygon(local_poly, fill=(242, 181, 68, 45), outline=(242, 181, 68, 240))

    # Place solar panel grid in local metres, then project onto image pixels
    xy_m = [
        (
            EARTH_RADIUS_M * math.radians(lon - lon0) * cos_lat0,
            EARTH_RADIUS_M * math.radians(lat - lat0),
        )
        for lat, lon in points
    ]
    min_mx = min(p[0] for p in xy_m)
    max_mx = max(p[0] for p in xy_m)
    min_my = min(p[1] for p in xy_m)
    max_my = max(p[1] for p in xy_m)

    panel_w = math.sqrt(max(panel_area, 0.5) / 2.0)
    panel_h = max(panel_area, 0.5) / panel_w
    gap = 0.15

    placed_count = 0
    y = min_my + gap
    while y + panel_h <= max_my:
        x = min_mx + gap
        while x + panel_w <= max_mx:
            if max_panels is not None and placed_count >= max_panels:
                break
            corners_m = [
                (x, y),
                (x + panel_w, y),
                (x + panel_w, y + panel_h),
                (x, y + panel_h),
            ]
            if all(_point_in_polygon(cx_m, cy_m, xy_m) for cx_m, cy_m in corners_m):
                corners_px = []
                for cx_m, cy_m in corners_m:
                    plat = lat0 + math.degrees(cy_m / EARTH_RADIUS_M)
                    plon = lon0 + math.degrees(cx_m / (EARTH_RADIUS_M * cos_lat0))
                    wx, wy = _latlon_to_world_px(plat, plon, zoom)
                    corners_px.append((wx - crop_x0, wy - crop_y0))
                draw.polygon(corners_px, fill=(18, 72, 145, 220), outline=(145, 205, 255, 255))
                placed_count += 1
            x += panel_w + gap
        if max_panels is not None and placed_count >= max_panels:
            break
        y += panel_h + gap

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    if combined.size != canvas_size:
        combined.thumbnail(canvas_size, Image.Resampling.LANCZOS)
    return combined


def calculate_capacity_from_area(
    roof_area_sqm: float,
    panel_wattage: float,
    panel_area: float,
    usable_area_factor: float = DEFAULT_USABLE_FACTOR,
) -> dict[str, float]:
    if roof_area_sqm < 0:
        raise ValueError("Roof area cannot be negative.")
    if panel_wattage <= 0 or panel_area <= 0:
        raise ValueError("Panel wattage and area must be greater than zero.")
    if not 0 < usable_area_factor <= 1:
        raise ValueError("usable_area_factor must be between 0 and 1.")

    usable = roof_area_sqm * usable_area_factor
    max_panels = int(usable // panel_area)
    return {
        "roof_area_sqm": round(roof_area_sqm, 2),
        "usable_area_sqm": round(usable, 2),
        "maximum_panels": max_panels,
        "maximum_capacity_kw": round(max_panels * panel_wattage / 1000.0, 3),
    }


def calculate_roof_capacity(
    polygon_coordinates: Iterable[Sequence[float]],
    panel_wattage: float,
    panel_area: float,
    usable_area_factor: float = DEFAULT_USABLE_FACTOR,
) -> dict[str, Any]:
    area = polygon_area_sqm(polygon_coordinates)
    result: dict[str, Any] = calculate_capacity_from_area(
        area, panel_wattage, panel_area, usable_area_factor
    )
    lat, lon = polygon_centroid(polygon_coordinates)
    result["centroid_latitude"] = round(lat, 6)
    result["centroid_longitude"] = round(lon, 6)
    return result


# ---------------------------------------------------------------------------
# Map for drawing the roof
# ---------------------------------------------------------------------------

def build_roof_map(
    center_lat: float,
    center_lon: float,
    zoom: int = 19,
    polygon: Optional[Sequence[Sequence[float]]] = None,
):
    import folium
    from folium.plugins import Draw

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        max_zoom=21,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        tiles=ESRI_IMAGERY_URL,
        attr=ESRI_ATTRIBUTION,
        name="Satellite",
        max_native_zoom=19,
        max_zoom=21,
    ).add_to(fmap)
    folium.TileLayer(
        "OpenStreetMap", name="Street map", max_zoom=21, max_native_zoom=19
    ).add_to(fmap)

    folium.Marker(
        [center_lat, center_lon],
        tooltip="Property location",
        icon=folium.Icon(color="green", icon="home"),
    ).add_to(fmap)

    if polygon:
        folium.Polygon(
            locations=[(p[0], p[1]) for p in polygon],
            color="#F2B544",
            weight=3,
            dash_array="6",
            fill=True,
            fill_color="#F2B544",
            fill_opacity=0.25,
            tooltip="Saved roof boundary",
        ).add_to(fmap)

    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polygon": {
                "allowIntersection": False,
                "shapeOptions": {"color": "#15966A", "weight": 3, "fillOpacity": 0.3},
            },
            "rectangle": {"shapeOptions": {"color": "#15966A", "weight": 3, "fillOpacity": 0.3}},
            "polyline": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def drawings_to_polygon(drawings: Optional[Sequence[dict]]) -> Optional[list[tuple[float, float]]]:
    if not drawings:
        return None
    for feature in reversed(list(drawings)):
        geometry = (feature or {}).get("geometry") or {}
        if geometry.get("type") != "Polygon":
            continue
        rings = geometry.get("coordinates") or []
        if not rings or len(rings[0]) < 4:
            continue
        points = [(float(lat), float(lon)) for lon, lat, *_ in rings[0]]
        if points[0] == points[-1]:
            points = points[:-1]
        if len(points) >= 3:
            return points
    return None

"""
Map and roof-capacity backend (Task 2).

* geocode_address()              address text -> latitude/longitude (OpenStreetMap Nominatim)
* build_roof_map()               folium satellite map with polygon / rectangle drawing tools
* drawings_to_polygon()          converts what streamlit-folium returns into (lat, lon) points
* place_panels_in_polygon()      places rotated Portrait / Landscape solar panels inside polygon
* find_best_panel_layout()       searches orientation & angle (0-175 deg) to maximise panel count
* build_panel_layout_map()       interactive folium map showing the drawn roof + placed panels
* calculate_roof_capacity()      roof polygon + panel spec -> usable area, panel count, kW
* render_roof_panel_image()      static satellite crop + panel overlay (backup / PDF snapshot)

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

# Google Satellite tiles (high coverage in Pakistan; max_native_zoom=20)
GOOGLE_SAT_URL = "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
GOOGLE_ATTRIBUTION = "Google Satellite"

# Esri World Imagery fallback (max_native_zoom=18 to avoid "Map data not yet available" tiles)
ESRI_IMAGERY_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
ESRI_ATTRIBUTION = "Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics"

PANEL_SPECS: dict[str, dict[str, float]] = {
    "Monocrystalline": {"wattage": 550.0, "area_sqm": 2.58, "width_m": 1.134, "height_m": 2.278},
    "Polycrystalline": {"wattage": 380.0, "area_sqm": 1.98, "width_m": 1.000, "height_m": 1.980},
    "TOPCon": {"wattage": 580.0, "area_sqm": 2.58, "width_m": 1.134, "height_m": 2.278},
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
# Geometry & Panel Placement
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


def _rotate(x: float, y: float, angle_rad: float) -> tuple[float, float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return x * c - y * s, x * s + y * c


def _panel_dimensions(panel_area: float, orientation: str) -> tuple[float, float]:
    """Return (width_m, height_m) in the panel's local grid frame."""
    short = math.sqrt(max(panel_area, 0.5) / 2.0)
    long = max(panel_area, 0.5) / short
    if orientation.lower() == "landscape":
        return long, short
    return short, long


def place_panels_in_polygon(
    polygon_coordinates: Iterable[Sequence[float]],
    panel_area: float = 2.58,
    orientation: str = "Portrait",
    rotation_deg: float = 0.0,
    gap_m: float = 0.12,
    row_gap_m: float = 0.25,
    max_panels: Optional[int] = None,
) -> list[list[tuple[float, float]]]:
    """
    Place rotated rectangular solar panels strictly inside the roof polygon.
    Returns a list of panels, where each panel is 4 (lat, lon) corner tuples.
    """
    points = _clean_polygon(polygon_coordinates)
    lat0, lon0 = polygon_centroid(points)
    cos_lat0 = math.cos(math.radians(lat0))

    xy_m = [
        (
            EARTH_RADIUS_M * math.radians(lon - lon0) * cos_lat0,
            EARTH_RADIUS_M * math.radians(lat - lat0),
        )
        for lat, lon in points
    ]

    rad = math.radians(rotation_deg)
    # Rotate polygon into panel-aligned frame
    poly_rot = [_rotate(x, y, -rad) for x, y in xy_m]

    min_x = min(p[0] for p in poly_rot)
    max_x = max(p[0] for p in poly_rot)
    min_y = min(p[1] for p in poly_rot)
    max_y = max(p[1] for p in poly_rot)

    pw, ph = _panel_dimensions(panel_area, orientation)

    placed_latlon: list[list[tuple[float, float]]] = []
    y = min_y + 0.05
    while y + ph <= max_y:
        x = min_x + 0.05
        while x + pw <= max_x:
            if max_panels is not None and len(placed_latlon) >= max_panels:
                return placed_latlon

            corners_rot = [
                (x, y),
                (x + pw, y),
                (x + pw, y + ph),
                (x, y + ph),
            ]
            # Check all 4 corners + midpoint are inside the rotated roof polygon
            cx, cy = x + pw / 2.0, y + ph / 2.0
            if (
                _point_in_polygon(cx, cy, poly_rot)
                and all(_point_in_polygon(px, py, poly_rot) for px, py in corners_rot)
            ):
                corners_ll = []
                for px, py in corners_rot:
                    mx, my = _rotate(px, py, rad)
                    plat = lat0 + math.degrees(my / EARTH_RADIUS_M)
                    plon = lon0 + math.degrees(mx / (EARTH_RADIUS_M * cos_lat0))
                    corners_ll.append((plat, plon))
                placed_latlon.append(corners_ll)
            x += pw + gap_m
        y += ph + row_gap_m
    return placed_latlon


def find_best_panel_layout(
    polygon_coordinates: Iterable[Sequence[float]],
    panel_area: float = 2.58,
    step_deg: int = 5,
    max_panels: Optional[int] = None,
) -> tuple[str, float, list[list[tuple[float, float]]]]:
    """
    Search Portrait and Landscape across 0..175 deg to find the orientation and
    rotation angle that fits the maximum number of solar panels.
    """
    best_orient = "Portrait"
    best_angle = 0.0
    best_panels: list[list[tuple[float, float]]] = []

    for orient in ("Portrait", "Landscape"):
        for angle in range(0, 180, step_deg):
            panels = place_panels_in_polygon(
                polygon_coordinates,
                panel_area=panel_area,
                orientation=orient,
                rotation_deg=float(angle),
                max_panels=max_panels,
            )
            if len(panels) > len(best_panels):
                best_panels = panels
                best_orient = orient
                best_angle = float(angle)
    return best_orient, best_angle, best_panels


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
    orientation: str = "Portrait",
    rotation_deg: float = 0.0,
    zoom: int = 18,
    canvas_size: tuple[int, int] = (760, 460),
) -> Image.Image:
    """
    Crop satellite imagery around the drawn roof polygon and overlay rotated panels.
    Uses Google Satellite tiles first, falling back to Esri z=18.
    """
    points = _clean_polygon(polygon_coordinates)
    placed_panels = place_panels_in_polygon(
        points,
        panel_area=panel_area,
        orientation=orientation,
        rotation_deg=rotation_deg,
        max_panels=max_panels,
    )

    px_pts = [_latlon_to_world_px(lat, lon, zoom) for lat, lon in points]
    min_wx = min(p[0] for p in px_pts)
    max_wx = max(p[0] for p in px_pts)
    min_wy = min(p[1] for p in px_pts)
    max_wy = max(p[1] for p in px_pts)

    pad = 90
    cx = (min_wx + max_wx) / 2.0
    cy = (min_wy + max_wy) / 2.0
    half_w = max((max_wx - min_wx) / 2.0 + pad, canvas_size[0] / 2.0)
    half_h = max((max_wy - min_wy) / 2.0 + pad, canvas_size[1] / 2.0)

    crop_x0, crop_y0 = int(cx - half_w), int(cy - half_h)
    crop_x1, crop_y1 = int(cx + half_w), int(cy + half_h)
    crop_w, crop_h = max(1, crop_x1 - crop_x0), max(1, crop_y1 - crop_y0)

    tx0, tx1 = crop_x0 // 256, crop_x1 // 256
    ty0, ty1 = crop_y0 // 256, crop_y1 // 256

    base = Image.new("RGBA", (crop_w, crop_h), (28, 38, 34, 255))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            for tile_url in (
                GOOGLE_SAT_URL.format(x=tx, y=ty, z=zoom),
                ESRI_IMAGERY_URL.format(z=zoom, y=ty, x=tx),
            ):
                try:
                    resp = requests.get(tile_url, headers={"User-Agent": USER_AGENT}, timeout=5)
                    if resp.status_code == 200 and len(resp.content) > 1000:
                        tile = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                        base.paste(tile, (tx * 256 - crop_x0, ty * 256 - crop_y0))
                        break
                except Exception:
                    continue

    overlay = Image.new("RGBA", (crop_w, crop_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    local_poly = [(x - crop_x0, y - crop_y0) for x, y in px_pts]
    draw.polygon(local_poly, fill=(242, 181, 68, 45), outline=(242, 181, 68, 255))

    for corners_ll in placed_panels:
        corners_px = []
        for plat, plon in corners_ll:
            wx, wy = _latlon_to_world_px(plat, plon, zoom)
            corners_px.append((wx - crop_x0, wy - crop_y0))
        draw.polygon(corners_px, fill=(25, 118, 210, 230), outline=(225, 245, 255, 255))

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
# Maps (Drawing Map + Panel Layout Map)
# ---------------------------------------------------------------------------

def build_roof_map(
    center_lat: float,
    center_lon: float,
    zoom: int = 18,
    polygon: Optional[Sequence[Sequence[float]]] = None,
):
    import folium
    from folium.plugins import Draw

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=min(zoom, 19),
        max_zoom=21,
        tiles=None,
        control_scale=True,
    )
    # Google Satellite as default (reliable coverage in Pakistan at high zoom)
    folium.TileLayer(
        tiles=GOOGLE_SAT_URL,
        attr=GOOGLE_ATTRIBUTION,
        name="Google Satellite",
        max_native_zoom=20,
        max_zoom=21,
    ).add_to(fmap)
    folium.TileLayer(
        tiles=ESRI_IMAGERY_URL,
        attr=ESRI_ATTRIBUTION,
        name="Esri Satellite",
        max_native_zoom=18,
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


def build_panel_layout_map(
    polygon: Sequence[Sequence[float]],
    placed_panels: list[list[tuple[float, float]]],
    zoom: int = 19,
):
    """
    Build an interactive folium satellite map showing the yellow roof outline
    and every placed blue solar panel rectangle cleanly inside it.
    """
    import folium

    points = _clean_polygon(polygon)
    lat0, lon0 = polygon_centroid(points)

    fmap = folium.Map(
        location=[lat0, lon0],
        zoom_start=min(zoom, 20),
        max_zoom=22,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        tiles=GOOGLE_SAT_URL,
        attr=GOOGLE_ATTRIBUTION,
        name="Google Satellite",
        max_native_zoom=20,
        max_zoom=22,
    ).add_to(fmap)
    folium.TileLayer(
        tiles=ESRI_IMAGERY_URL,
        attr=ESRI_ATTRIBUTION,
        name="Esri Satellite",
        max_native_zoom=18,
        max_zoom=22,
    ).add_to(fmap)

    folium.Polygon(
        locations=[(p[0], p[1]) for p in points],
        color="#F2B544",
        weight=3,
        fill=True,
        fill_color="#F2B544",
        fill_opacity=0.18,
        tooltip="Selected Roof Area",
    ).add_to(fmap)

    for idx, corners in enumerate(placed_panels, start=1):
        folium.Polygon(
            locations=corners,
            color="#FFFFFF",
            weight=1,
            fill=True,
            fill_color="#1E88E5",
            fill_opacity=0.88,
            tooltip=f"Panel #{idx}",
        ).add_to(fmap)

    # Fit bounds tightly around the drawn roof polygon
    lats = [p[0] for p in points]
    lons = [p[1] for p in points]
    fmap.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(30, 30))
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

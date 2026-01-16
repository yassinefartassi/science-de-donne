import argparse
import os
import time
from dataclasses import dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class LatLon:
    lat: float
    lon: float


KNOWN_LOCATIONS: dict[str, LatLon] = {
    "rabat": LatLon(lat=34.020882, lon=-6.841650),
    "casablanca": LatLon(lat=33.573110, lon=-7.589843),
}


def _slug(text: str) -> str:
    return " ".join(text.strip().lower().split())


def geocode_nominatim(query: str) -> LatLon:
    """Best-effort geocoder (no API key).

    Nominatim has usage policies/rate limits. This function is meant for light usage.
    """
    url = "https://nominatim.openstreetmap.org/search"
    params = {"q": query, "format": "json", "limit": 1}
    headers = {"User-Agent": "road-accident-risk-practical/1.0"}

    resp = requests.get(url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    results = resp.json()
    if not results:
        raise ValueError(f"No geocoding results for: {query}")

    return LatLon(lat=float(results[0]["lat"]), lon=float(results[0]["lon"]))


def resolve_location(name_or_query: str) -> LatLon:
    key = _slug(name_or_query)
    if key in KNOWN_LOCATIONS:
        return KNOWN_LOCATIONS[key]
    return geocode_nominatim(name_or_query)


def osrm_route(from_ll: LatLon, to_ll: LatLon) -> dict[str, Any]:
    """Route distance & duration via OSRM (no traffic).

    Public endpoint: router.project-osrm.org
    """
    base = "https://router.project-osrm.org/route/v1/driving"
    coords = f"{from_ll.lon},{from_ll.lat};{to_ll.lon},{to_ll.lat}"
    params = {
        "overview": "full",
        "geometries": "geojson",
    }
    resp = requests.get(f"{base}/{coords}", params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise RuntimeError(f"OSRM routing failed: {payload}")

    route = payload["routes"][0]
    distance_m = float(route["distance"])
    duration_s = float(route["duration"])
    geometry = route.get("geometry")

    return {
        "distance_km": round(distance_m / 1000.0, 3),
        "duration_min": round(duration_s / 60.0, 1),
        "geometry": geometry,
    }


def _pick_sample_points(geometry: dict[str, Any], sample_size: int = 5) -> list[LatLon]:
    if not geometry or geometry.get("type") != "LineString":
        return []
    coords = geometry.get("coordinates") or []
    if not coords:
        return []

    # Uniform sampling across the polyline index
    if sample_size <= 1:
        lon, lat = coords[len(coords) // 2]
        return [LatLon(lat=float(lat), lon=float(lon))]

    idxs = [round(i * (len(coords) - 1) / (sample_size - 1)) for i in range(sample_size)]
    points: list[LatLon] = []
    for idx in idxs:
        lon, lat = coords[int(idx)]
        points.append(LatLon(lat=float(lat), lon=float(lon)))
    return points


def tomtom_flow_segment(api_key: str, ll: LatLon) -> dict[str, Any]:
    """Fetch traffic flow at a point using TomTom Flow Segment Data.

    Requires TOMTOM_API_KEY env var.
    Docs: https://developer.tomtom.com/traffic-api/traffic-api-documentation-traffic-flow/flow-segment-data
    """
    url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
    params = {"point": f"{ll.lat},{ll.lon}", "key": api_key}
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    fsd = payload.get("flowSegmentData") or {}

    return {
        "currentSpeed": fsd.get("currentSpeed"),
        "freeFlowSpeed": fsd.get("freeFlowSpeed"),
        "currentTravelTime": fsd.get("currentTravelTime"),
        "freeFlowTravelTime": fsd.get("freeFlowTravelTime"),
        "confidence": fsd.get("confidence"),
    }


def traffic_summary_tomtom(api_key: str, geometry: dict[str, Any]) -> dict[str, Any]:
    points = _pick_sample_points(geometry, sample_size=5)
    if not points:
        return {"traffic_available": False, "reason": "No route geometry to sample"}

    ratios: list[float] = []
    samples: list[dict[str, Any]] = []

    for p in points:
        data = tomtom_flow_segment(api_key, p)
        samples.append({"lat": p.lat, "lon": p.lon, **data})

        cur = data.get("currentSpeed")
        free = data.get("freeFlowSpeed")
        if isinstance(cur, (int, float)) and isinstance(free, (int, float)) and free:
            ratios.append(float(cur) / float(free))

        # polite pacing (avoid hammering the API)
        time.sleep(0.2)

    if not ratios:
        return {
            "traffic_available": False,
            "reason": "TomTom returned no usable speed data",
            "samples": samples,
        }

    avg_ratio = sum(ratios) / len(ratios)
    slowdown_pct = max(0.0, (1.0 - avg_ratio) * 100.0)

    return {
        "traffic_available": True,
        "avg_speed_ratio_current_to_freeflow": round(avg_ratio, 3),
        "estimated_slowdown_pct": round(slowdown_pct, 1),
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Get road distance and (optional) traffic between two locations"
    )
    parser.add_argument("--from", dest="from_loc", default="Rabat", help="Start location")
    parser.add_argument("--to", dest="to_loc", default="Casablanca", help="End location")
    parser.add_argument(
        "--with-traffic",
        action="store_true",
        help="Include traffic (requires TOMTOM_API_KEY env var)",
    )
    args = parser.parse_args()

    from_ll = resolve_location(args.from_loc)
    to_ll = resolve_location(args.to_loc)

    route = osrm_route(from_ll, to_ll)

    result: dict[str, Any] = {
        "from": {"name": args.from_loc, "lat": from_ll.lat, "lon": from_ll.lon},
        "to": {"name": args.to_loc, "lat": to_ll.lat, "lon": to_ll.lon},
        "distance_km": route["distance_km"],
        "duration_min_no_traffic": route["duration_min"],
    }

    if args.with_traffic:
        api_key = os.environ.get("TOMTOM_API_KEY")
        if not api_key:
            result["traffic"] = {
                "traffic_available": False,
                "reason": "Set TOMTOM_API_KEY environment variable to enable traffic",
            }
        else:
            result["traffic"] = traffic_summary_tomtom(api_key, route.get("geometry"))

    # Print a readable summary
    print("\n=== Road Summary ===")
    print(f"From: {result['from']['name']} ({from_ll.lat:.5f}, {from_ll.lon:.5f})")
    print(f"To:   {result['to']['name']} ({to_ll.lat:.5f}, {to_ll.lon:.5f})")
    print(f"Distance: {result['distance_km']} km")
    print(f"ETA (no traffic): {result['duration_min_no_traffic']} min")

    if "traffic" in result:
        t = result["traffic"]
        if t.get("traffic_available"):
            print(
                "Traffic: slowdown ~"
                f"{t.get('estimated_slowdown_pct')}% "
                f"(avg ratio {t.get('avg_speed_ratio_current_to_freeflow')})"
            )
        else:
            print(f"Traffic: unavailable ({t.get('reason')})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

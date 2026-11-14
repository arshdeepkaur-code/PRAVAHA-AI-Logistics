#main.py
from pathlib import Path
from typing import List
import math
import os
from datetime import datetime
from typing import Optional
import joblib
import numpy as np
import pandas as pd
import re
import requests
import time
from collections import deque
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
ENCODER_PATH = Path(__file__).resolve().parent / "label_encoder.pkl"
DATA_PATH = BASE / "data" / "final_merged_training_data.csv"

MODEL = joblib.load(MODEL_PATH)
LABEL_ENCODER = joblib.load(ENCODER_PATH)
ROAD_FEATURES = list(getattr(MODEL, "feature_names_in_", [
    "slope_proxy", "condition_score", "avg_rainfall", "road_type_encoded"
]))
def clean_road_name(name, road_type, state):
    if pd.isna(name) or not str(name).strip() or str(name).strip().lower() == "unnamed":
        return f"{str(road_type).title()} Road, {state}"
    name = str(name).strip()
    non_ascii_ratio = sum(1 for c in name if ord(c) > 127) / max(len(name), 1)
    if non_ascii_ratio > 0.3:
        return f"{str(road_type).title()} Road, {state}"
    return name


def clean_location_name(name, loc_type, state):
    if pd.isna(name) or not str(name).strip() or str(name).strip().lower() == "unnamed":
        return f"{str(loc_type).replace('_', ' ').title()}, {state}"
    name = str(name).strip()
    non_ascii_ratio = sum(1 for c in name if ord(c) > 127) / max(len(name), 1)
    if non_ascii_ratio > 0.3:
        return f"{str(loc_type).replace('_', ' ').title()}, {state}"
    return name
# Load only the columns needed for nearest-road lookup and display.
ROADS = pd.read_csv(
    DATA_PATH,
    usecols=[
        "road_id", "state", "road_type", "name", "lat", "lon",
        "elevation_m", "slope_proxy", "avg_rainfall", "condition_score",
        "road_type_encoded"
    ],
).dropna(subset=["lat", "lon"])

ROADS["name"] = ROADS.apply(lambda r: clean_road_name(r["name"], r["road_type"], r["state"]), axis=1)
ROAD_LAT = ROADS["lat"].to_numpy(dtype=float)
ROAD_LON = ROADS["lon"].to_numpy(dtype=float)


 
# --- Load real vehicle data if available, else generate a small realistic set ---
VEHICLES_PATH = BASE / "data" / "dataset6_vehicle_tracking_REAL.csv"
if VEHICLES_PATH.exists():
    VEHICLES_DF = pd.read_csv(VEHICLES_PATH)
else:
    sample_roads = ROADS.sample(min(12, len(ROADS)), random_state=42).reset_index(drop=True)
    n = len(sample_roads)
    VEHICLES_DF = pd.DataFrame({
        "vehicle_id": [f"VEH{i:03d}" for i in range(n)],
        "vehicle_type": (["truck", "van", "mini_truck", "motorbike_courier"] * (n//4 + 1))[:n],
        "cargo_type": (["medical_supplies", "food_relief", "general_cargo", "construction_material"] * (n//4 + 1))[:n],
        "current_lat": sample_roads["lat"],
        "current_lon": sample_roads["lon"],
        "destination": sample_roads["name"],
        "dest_lat": sample_roads["lat"] + 0.05,
        "dest_lon": sample_roads["lon"] + 0.05,
        "status": (["in_transit", "loading", "delayed", "delivered"] * (n//4 + 1))[:n],
    })

# --- Load real locations (hospitals, warehouses, markets, etc. from OpenStreetMap) ---
LOCATIONS_PATH = BASE / "data" / "real_locations_combined.csv"
if LOCATIONS_PATH.exists():
    LOCATIONS_DF = pd.read_csv(LOCATIONS_PATH).dropna(subset=["lat", "lon"])
    LOCATIONS_DF["name"] = LOCATIONS_DF.apply(lambda r: clean_location_name(r["name"], r["type"], r["state"]), axis=1)
else:
    LOCATIONS_DF = pd.DataFrame(columns=["location_id", "state", "type", "name", "lat", "lon"])


# --- In-memory incident store (resets when the server restarts -- fine for a prototype) ---
INCIDENTS: list[dict] = []
INCIDENT_SUBMIT_TIMES = deque(maxlen=50)
RATE_LIMIT_COUNT = 5
RATE_LIMIT_WINDOW_SEC = 60

def check_rate_limit() -> bool:
    now = time.time()
    while INCIDENT_SUBMIT_TIMES and now - INCIDENT_SUBMIT_TIMES[0] > RATE_LIMIT_WINDOW_SEC:
        INCIDENT_SUBMIT_TIMES.popleft()
    if len(INCIDENT_SUBMIT_TIMES) >= RATE_LIMIT_COUNT:
        return False
    INCIDENT_SUBMIT_TIMES.append(now)
    return True

INCIDENT_KEYWORDS = {
    "landslide": ["landslide", "slide", "debris"],
    "flood": ["flood", "water level", "submerged"],
    "road_blockage": ["block", "closed", "obstruct"],
    "accident": ["accident", "collision", "crash"],
    "bridge_damage": ["bridge"],
    "traffic": ["traffic", "jam", "congestion"],
}
 
 
def classify_incident(description: str) -> str:
    desc = description.lower()
    for label, keywords in INCIDENT_KEYWORDS.items():
        if any(k in desc for k in keywords):
            return label
    return "other"
def looks_like_gibberish(text: str) -> bool:
    """Basic protection against empty, repeated, or meaningless reports."""
    text = text.strip().lower()

    if len(text) < 8:
        return True

    letters = re.sub(r"[^a-z]", "", text)

    if len(letters) < 5:
        return True

    # Detect repeated characters such as "aaaaaaa"
    if re.search(r"(.)\1{4,}", text):
        return True

    # Detect text containing almost no character variety
    if len(set(letters)) <= 2:
        return True

    return False
 
class IncidentRequest(BaseModel):
    road_id: Optional[str] = None
    road_name: Optional[str] = None
    severity: str = "medium"
    description: str

app = FastAPI(title="PRAVAHA AI Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Point(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    name: str | None = None


class RouteRequest(BaseModel):
    source: Point
    destination: Point
    cargo_type: str = "Medical Supplies"
    priority: str = "Critical"


class RiskRequest(BaseModel):
    slope_proxy: float
    condition_score: float
    avg_rainfall: float
    road_type_encoded: int


def nearest_road(lat: float, lon: float) -> int:
    """Return the index of the closest training-data road using a fast local metric."""
    lat0 = math.radians(lat)
    dy = np.radians(ROAD_LAT - lat)
    dx = np.radians(ROAD_LON - lon) * math.cos(lat0)
    d2 = dx * dx + dy * dy
    return int(np.argmin(d2))


def get_weather_rainfall(lat: float, lon: float) -> float:
    """Get current precipitation from Open-Meteo."""
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "precipitation",
        "timezone": "auto",
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()

        data = response.json()
        current = data.get("current", {})

        return float(current.get("precipitation", 0.0))

    except Exception as exc:
        print(f"Weather API error: {exc}")
        return 0.0


def model_predict_rows(rows: pd.DataFrame) -> list[dict]:
    X = rows[ROAD_FEATURES].astype(float)
    pred_ids = MODEL.predict(X).astype(int)
    probs = MODEL.predict_proba(X)
    results = []
    for i, pred_id in enumerate(pred_ids):
        label = str(LABEL_ENCODER.inverse_transform([pred_id])[0])
        class_probs = {
            str(LABEL_ENCODER.inverse_transform([int(cls)])[0]): float(probs[i, j])
            for j, cls in enumerate(MODEL.classes_)
        }
        results.append({
            "risk_level": label,
            "probabilities": class_probs,
            "risk_probability": float(class_probs.get("high", 0.0)),
        })
    return results

_all_predictions = model_predict_rows(ROADS)
ROADS_WITH_RISK = ROADS.copy()
ROADS_WITH_RISK["risk_level"] = [p["risk_level"] for p in _all_predictions]


def predict_one(payload: RiskRequest) -> dict:
    row = pd.DataFrame([payload.model_dump()])[ROAD_FEATURES]
    pred_id = int(MODEL.predict(row)[0])
    probs = MODEL.predict_proba(row)[0]
    label = str(LABEL_ENCODER.inverse_transform([pred_id])[0])
    probability_map = {
        str(LABEL_ENCODER.inverse_transform([int(cls)])[0]): float(probs[j])
        for j, cls in enumerate(MODEL.classes_)
    }
    return {
        "risk_level": label,
        "risk_probability": probability_map.get("high", 0.0),
        "probabilities": probability_map,
    }


def sample_geometry(coords: list[list[float]], max_samples: int = 28) -> list[tuple[float, float]]:
    if not coords:
        return []
    if len(coords) <= max_samples:
        return [(float(lat), float(lon)) for lon, lat in coords]
    idxs = np.linspace(0, len(coords) - 1, max_samples).astype(int)
    return [(float(coords[i][1]), float(coords[i][0])) for i in idxs]


def osrm_routes(source: Point, destination: Point) -> list[dict]:
    """Get up to three driving alternatives from the public OSRM demo service."""
    url = (
        "https://router.project-osrm.org/route/v1/driving/"
        f"{source.lon},{source.lat};{destination.lon},{destination.lat}"
    )

    params = {
        "alternatives": "true",
        "overview": "full",
        "geometries": "geojson",
        "steps": "false",
    }

    response = requests.get(url, params=params, timeout=12)
    response.raise_for_status()

    data = response.json()

    if data.get("code") != "Ok" or not data.get("routes"):
        raise RuntimeError("Routing service returned no route")

    return data["routes"][:3]


def fallback_routes(source: Point, destination: Point) -> list[dict]:
    """Offline-safe visual fallback. It is clearly marked as DEMO geometry."""
    a = [source.lon, source.lat]
    b = [destination.lon, destination.lat]
    mid_lat = (source.lat + destination.lat) / 2
    mid_lon = (source.lon + destination.lon) / 2
    dx = destination.lon - source.lon
    dy = destination.lat - source.lat
    length = max(math.hypot(dx, dy), 0.001)
    # Small perpendicular offset for the second visual alternative.
    off_lon = -dy / length * 0.35
    off_lat = dx / length * 0.35
    return [
        {"distance": 0, "duration": 0, "geometry": {"coordinates": [a, b]}, "demo": True},
        {
            "distance": 0,
            "duration": 0,
            "geometry": {"coordinates": [a, [mid_lon + off_lon, mid_lat + off_lat], b]},
            "demo": True,
        },
    ]


def enrich_route(route: dict, source: Point, destination: Point) -> dict:
    coords = route.get("geometry", {}).get("coordinates", [])
    points = sample_geometry(coords)
    if not points:
        points = [(source.lat, source.lon), (destination.lat, destination.lon)]

    nearest_indices = [nearest_road(lat, lon) for lat, lon in points]
    # Keep duplicate nearest roads out of the aggregate to avoid overweighting dense geometry.
    unique_indices = list(dict.fromkeys(nearest_indices))
    road_rows = ROADS.iloc[unique_indices].copy()
    predictions = model_predict_rows(road_rows)

    high = np.array([p["probabilities"].get("high", 0) for p in predictions])
    medium = np.array([p["probabilities"].get("medium", 0) for p in predictions])
    low = np.array([p["probabilities"].get("low", 0) for p in predictions])
    risk_score = float(np.clip(100 * (0.80 * high + 0.20 * medium).mean(), 0, 100))
    avg_condition = float(road_rows["condition_score"].mean())
    avg_rainfall = float(road_rows["avg_rainfall"].mean())
    avg_slope = float(road_rows["slope_proxy"].mean())

    # Use the model's aggregate risk as the main signal.
    if risk_score >= 60:
        risk_level = "high"
    elif risk_score >= 30:
        risk_level = "medium"
    else:
        risk_level = "low"

    duration_sec = float(route.get("duration", 0))
    distance_m = float(route.get("distance", 0))
    # The demo fallback has no routing duration; estimate conservatively.
    if duration_sec <= 0:
        distance_m = math.hypot(
            (destination.lon - source.lon) * 111_000 * math.cos(math.radians((source.lat + destination.lat) / 2)),
            (destination.lat - source.lat) * 111_000,
        )
        duration_sec = distance_m / (45 / 3.6)

    return {
        "distance_km": round(distance_m / 1000, 1),
        "eta_minutes": round(duration_sec / 60),
        "risk_score": round(risk_score, 1),
        "risk_level": risk_level,
        "avg_condition": round(avg_condition, 1),
        "avg_rainfall": round(avg_rainfall, 1),
        "avg_slope": round(avg_slope, 1),
        "sampled_segments": len(road_rows),
        "geometry": coords,
        "demo_geometry": bool(route.get("demo", False)),
        "road_samples": [
            {
                "name": str(row["name"]),
                "state": str(row["state"]),
                "road_type": str(row["road_type"]),
                "slope_proxy": round(float(row["slope_proxy"]), 1),
                "condition_score": round(float(row["condition_score"]), 1),
                "avg_rainfall": round(float(row["avg_rainfall"]), 1),
                "risk_level": predictions[i]["risk_level"],
            }
            for i, (_, row) in enumerate(road_rows.iterrows())
        ],
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "model": type(MODEL).__name__, "features": ROAD_FEATURES}


@app.get("/api/model-info")
def model_info():
    return {
        "model": type(MODEL).__name__,
        "features": ROAD_FEATURES,
        "classes": [str(x) for x in LABEL_ENCODER.classes_],
        "training_rows": int(len(ROADS)),
    }

@app.get("/api/locations")
def list_locations(state: Optional[str] = None, type: Optional[str] = None, map_sample: bool = True):
    """
    Real locations from OpenStreetMap (hospitals, warehouses, markets, etc.).
    map_sample=true (default) caps to ~500 evenly-spread points for map performance.
    """
    df = LOCATIONS_DF.copy()
    if state:
        df = df[df["state"] == state]
    if type:
        df = df[df["type"] == type]

    if map_sample and len(df) > 500:
        step = max(1, len(df) // 500)
        df = df.iloc[::step]

    return df[["location_id", "state", "type", "name", "lat", "lon"]].to_dict(orient="records")


@app.get("/api/locations/summary")
def locations_summary():
    """Real counts per location type -- backs up the '8 datasets' claim honestly."""
    return {
        "total_locations": int(len(LOCATIONS_DF)),
        "by_type": LOCATIONS_DF["type"].value_counts().to_dict(),
        "by_state": LOCATIONS_DF["state"].value_counts().to_dict(),
    }

@app.post("/api/predict-risk")
def api_predict_risk(payload: RiskRequest):
    try:
        return predict_one(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/optimize-route")
def optimize_route(payload: RouteRequest):
    try:
        # Live weather indicator for the source location.
        live_rainfall = get_weather_rainfall(
            payload.source.lat,
            payload.source.lon
        )

        try:
            raw_routes = osrm_routes(
                payload.source,
                payload.destination
            )
            routing_source = "OSRM"
        except Exception:
            raw_routes = fallback_routes(
                payload.source,
                payload.destination
            )
            routing_source = "DEMO_FALLBACK"

        enriched = [
            enrich_route(
                r,
                payload.source,
                payload.destination
            )
            for r in raw_routes
        ]

        if not enriched:
            raise RuntimeError("No candidate routes available")

        # Multi-objective ranking:
        # risk is dominant, followed by ETA and distance.
        etas = np.array(
            [r["eta_minutes"] for r in enriched],
            dtype=float
        )

        distances = np.array(
            [r["distance_km"] for r in enriched],
            dtype=float
        )

        def normalize(values):
            span = values.max() - values.min()

            if span < 1e-9:
                return np.zeros_like(values)

            return (values - values.min()) / span

        eta_n = normalize(etas)
        dist_n = normalize(distances)

        priority_weight = {
            "Critical": 0.70,
            "High": 0.60,
            "Normal": 0.50
        }.get(payload.priority, 0.60)

        for i, route in enumerate(enriched):
            route["optimization_score"] = round(
                100 * (
                    priority_weight * route["risk_score"] / 100
                    + 0.20 * eta_n[i]
                    + 0.10 * dist_n[i]
                ),
                1
            )

        best_idx = int(
            np.argmin(
                [r["optimization_score"] for r in enriched]
            )
        )

        for i, route in enumerate(enriched):
            route["recommended"] = i == best_idx
            route["label"] = (
                "AI RECOMMENDED"
                if i == best_idx
                else "ALTERNATIVE ROUTE"
            )

        best = enriched[best_idx]

        reasons = []

        if best["risk_score"] < 30:
            reasons.append("lowest predicted disruption risk")
        elif best["risk_score"] < 60:
            reasons.append(
                "moderate predicted risk with a practical travel time"
            )
        else:
            reasons.append(
                "best available risk-time trade-off"
            )

        if best["avg_rainfall"] > 7:
            reasons.append(
                "elevated rainfall exposure considered"
            )

        if best["avg_slope"] > 8:
            reasons.append(
                "steeper terrain considered"
            )

        if best["avg_condition"] < 80:
            reasons.append(
                "road condition considered"
            )

        return {
            "source": payload.source.model_dump(),
            "destination": payload.destination.model_dump(),
            "cargo_type": payload.cargo_type,
            "priority": payload.priority,

            "weather": {
                "rainfall_mm": live_rainfall,
                "source": "Open-Meteo"
            },

            "routing_source": routing_source,
            "model": type(MODEL).__name__,
            "routes": enriched,
            "recommended_index": best_idx,
            "recommendation_reason": reasons,

            "disclaimer": (
                "Prototype decision-support output. "
                "Risk is predicted from the supplied XGBoost model "
                "and nearest training-data road features; routing "
                "geometry comes from the routing service when available."
            ),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc
    # ============================================================
# ROAD APIs
# ============================================================

@app.get("/api/roads")
def list_roads(
    risk_level: Optional[str] = None,
    limit: int = 150,
    map_sample: bool = False
):
    df = ROADS_WITH_RISK.copy()

    if risk_level:
        df = df[df["risk_level"] == risk_level.lower()]

    # Risk-first ordering
    risk_order = {"high": 0, "medium": 1, "low": 2}
    df["_risk_order"] = df["risk_level"].map(risk_order).fillna(9)

    df = df.sort_values("_risk_order")

    if map_sample:
        if len(df) > 400:
            step = max(1, len(df) // 400)
            df = df.iloc[::step]
    else:
        df = df.head(max(1, min(limit, 500)))

    return df[
        [
            "road_id",
            "state",
            "road_type",
            "name",
            "lat",
            "lon",
            "slope_proxy",
            "avg_rainfall",
            "condition_score",
            "risk_level",
        ]
    ].to_dict(orient="records")


@app.get("/api/roads/summary")
def roads_summary():
    return {
        "total_roads": int(len(ROADS_WITH_RISK)),
        "high_risk_count": int(
            (ROADS_WITH_RISK["risk_level"] == "high").sum()
        ),
        "medium_risk_count": int(
            (ROADS_WITH_RISK["risk_level"] == "medium").sum()
        ),
        "low_risk_count": int(
            (ROADS_WITH_RISK["risk_level"] == "low").sum()
        ),
        "avg_condition_score": round(
            float(ROADS["condition_score"].mean()), 1
        ),
        "active_incidents": len(INCIDENTS),
    }


# ============================================================
# VEHICLE API
# ============================================================

@app.get("/api/vehicles")
def list_vehicles():
    vehicles = []

    for _, row in VEHICLES_DF.iterrows():

        current_lat = float(row["current_lat"])
        current_lon = float(row["current_lon"])
        dest_lat = float(row.get("dest_lat", current_lat))
        dest_lon = float(row.get("dest_lon", current_lon))

        road_idx = nearest_road(current_lat, current_lon)
        road = ROADS_WITH_RISK.iloc[road_idx]
        risk = str(road["risk_level"])

        if risk == "high":
            route_status = "HIGH RISK"
        elif risk == "medium":
            route_status = "CAUTION"
        else:
            route_status = "SAFE"

        # Real ETA: haversine distance to destination, adjusted by risk multiplier
        dist_km = math.hypot(
            (dest_lon - current_lon) * 111 * math.cos(math.radians(current_lat)),
            (dest_lat - current_lat) * 111,
        )
        multiplier = {"high": 1.8, "medium": 1.3, "low": 1.0}.get(risk, 1.0)
        eta_minutes = max(1, round((dist_km / 40 * 60) * multiplier))

        destination = str(row.get("destination", "Unknown"))

        vehicles.append({
            "vehicle_id": str(row.get("vehicle_id", "N/A")),
            "vehicle_type": str(row.get("vehicle_type", "truck")),
            "cargo_type": str(row.get("cargo_type", "general_cargo")),
            "destination": destination,
            "status": str(row.get("status", "in_transit")),
            "eta_minutes": eta_minutes,
            "route_status": route_status,
        })

    return vehicles


# ============================================================
# INCIDENT APIs
# ============================================================

@app.get("/api/incidents")
def list_incidents():
    return INCIDENTS


@app.post("/api/incidents")
def create_incident(payload: IncidentRequest):
    if not check_rate_limit():
        raise HTTPException(
            status_code=429,
            detail=f"Too many reports submitted. Please wait before submitting again "
                    f"(max {RATE_LIMIT_COUNT} per {RATE_LIMIT_WINDOW_SEC} seconds)."
        )

    
    description = payload.description.strip()

    if looks_like_gibberish(description):
        raise HTTPException(
            status_code=400,
            detail="Please enter a meaningful incident description."
        )

    severity = payload.severity.strip().lower()

    if severity not in {"low", "medium", "high", "critical"}:
        raise HTTPException(
            status_code=400,
            detail="Severity must be low, medium, high, or critical."
        )

    road_name = (
        payload.road_name.strip()
        if payload.road_name and payload.road_name.strip()
        else payload.road_id or "Unspecified road"
    )

    incident_type = classify_incident(description)

    incident = {
        "incident_id": f"INC-{len(INCIDENTS) + 1:04d}",
        "road_id": payload.road_id,
        "road_name": road_name,
        "severity": severity,
        "description": description,
        "incident_type": incident_type,
        "status": "REPORTED",
        "created_at": datetime.now().isoformat(),
    }

    INCIDENTS.append(incident)

    return incident


# ============================================================
# ANALYTICS API
# ============================================================

@app.get("/api/analytics")
def analytics():

    risk_distribution = (
        ROADS_WITH_RISK["risk_level"]
        .value_counts()
        .to_dict()
    )

    condition_buckets = {
        "Excellent (90-100)": int(
            (ROADS["condition_score"] >= 90).sum()
        ),
        "Good (80-89)": int(
            (
                (ROADS["condition_score"] >= 80)
                & (ROADS["condition_score"] < 90)
            ).sum()
        ),
        "Moderate (60-79)": int(
            (
                (ROADS["condition_score"] >= 60)
                & (ROADS["condition_score"] < 80)
            ).sum()
        ),
        "Poor (<60)": int(
            (ROADS["condition_score"] < 60).sum()
        ),
    }

    high_risk_by_state = (
        ROADS_WITH_RISK[
            ROADS_WITH_RISK["risk_level"] == "high"
        ]["state"]
        .value_counts()
        .to_dict()
    )

    incident_types = {}

    for incident in INCIDENTS:
        incident_type = incident.get(
            "incident_type",
            "other"
        )

        incident_types[incident_type] = (
            incident_types.get(incident_type, 0) + 1
        )

    return {
        "risk_distribution": {
            "low": int(risk_distribution.get("low", 0)),
            "medium": int(risk_distribution.get("medium", 0)),
            "high": int(risk_distribution.get("high", 0)),
        },
        "incident_types": incident_types,
        "condition_buckets": condition_buckets,
        "high_risk_by_state": high_risk_by_state,
    }

    
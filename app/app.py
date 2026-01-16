import streamlit as st
import pandas as pd
import os
import sys
from pathlib import Path
import joblib

ROOT_DIR = Path(__file__).resolve().parents[1]

# Ensure project root is importable when running via `streamlit run app/app.py`
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scrape_weather import scrape_historic_weather
from scrape_road import LatLon, resolve_location, osrm_route, traffic_summary_tomtom

from app.visualtion import render as render_visualisations

try:
    import pydeck as pdk
except Exception:  # pydeck is bundled with Streamlit, but guard just in case
    pdk = None


def get_tomtom_api_key() -> str | None:
    """Return TomTom API key from Streamlit secrets or environment.

    Streamlit raises if `st.secrets` is accessed without any secrets file,
    so we must guard access and gracefully fall back to env vars.
    """
    try:
        api_key = st.secrets.get("TOMTOM_API_KEY")
        if api_key:
            return str(api_key)
    except Exception:
        pass

    return os.environ.get("TOMTOM_API_KEY")

# ============================
# Configuration
# ============================
st.set_page_config(
    page_title="Weather & Road Collector",
    layout="wide"
)

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Aller à",
    [
        "Prédiction",
        "Météo",
        "Route",
        "Visualisations",
    ],
    index=0,
)


def render_prediction() -> None:
    st.title("Prédiction")
    st.write("Prédire le niveau de risque à partir des entrées.")

    st.caption(
        "Charge le modèle depuis models/ et prédit un niveau de risque à partir des entrées. "
        "Si les fichiers de modèle ou le dataset n'existent pas, cette section sera désactivée."
    )

    DATA_PATH = ROOT_DIR / "data" / "accidents_enriched.csv"
    MODEL_PATH = ROOT_DIR / "models" / "risk_model.pkl"
    ENCODERS_PATH = ROOT_DIR / "models" / "encoders.pkl"

    @st.cache_data(show_spinner=False)
    def _load_accidents_enriched() -> pd.DataFrame:
        return pd.read_csv(DATA_PATH)

    @st.cache_resource(show_spinner=False)
    def _load_model_and_encoders():
        model = joblib.load(MODEL_PATH)
        encoders = joblib.load(ENCODERS_PATH)
        return model, encoders

    prediction_ready = DATA_PATH.exists() and MODEL_PATH.exists() and ENCODERS_PATH.exists()
    if not prediction_ready:
        st.info(
            "Fichiers manquants pour la prédiction. Attendu: "
            f"{DATA_PATH.name}, {MODEL_PATH.name}, {ENCODERS_PATH.name}."
        )
        return

    df = _load_accidents_enriched()
    model, encoders = _load_model_and_encoders()

    with st.form("risk_prediction_form"):
        rain = st.selectbox("Pluie", [0, 1], index=0)
        vehicles = st.slider("Nombre de véhicules impliqués", 1, 10, 2)

        traffic_min = float(df["Traffic Volume"].min())
        traffic_max = float(df["Traffic Volume"].max())
        traffic_default = float(df["Traffic Volume"].median())
        traffic = st.number_input(
            "Volume de trafic",
            min_value=traffic_min,
            max_value=traffic_max,
            value=traffic_default,
            step=1.0,
        )

        density = st.number_input(
            "Densité de population",
            min_value=float(df["Population Density"].min()),
            max_value=float(df["Population Density"].max()),
            value=float(df["Population Density"].median()),
            step=1.0,
        )

        time_of_day = st.selectbox(
            "Moment de la journée", sorted(df["Time of Day"].dropna().unique())
        )
        area = st.selectbox("Zone", sorted(df["Urban/Rural"].dropna().unique()))
        road_type = st.selectbox("Type de route", sorted(df["Road Type"].dropna().unique()))
        weather = st.selectbox(
            "Conditions météo", sorted(df["Weather Conditions"].dropna().unique())
        )
        visibility = st.selectbox(
            "Niveau de visibilité", sorted(df["Visibility Level"].dropna().unique())
        )
        road_condition = st.selectbox(
            "État de la route", sorted(df["Road Condition"].dropna().unique())
        )

        predict_clicked = st.form_submit_button("Prédire")

    if predict_clicked:
        try:
            input_data = pd.DataFrame(
                [
                    {
                        "rain": rain,
                        "Number of Vehicles Involved": vehicles,
                        "Traffic Volume": traffic,
                        "Population Density": density,
                        "Time of Day": time_of_day,
                        "Urban/Rural": area,
                        "Road Type": road_type,
                        "Weather Conditions": weather,
                        "Visibility Level": visibility,
                        "Road Condition": road_condition,
                    }
                ]
            )

            for col, encoder in encoders.items():
                input_data[col] = encoder.transform(input_data[col].astype(str))

            prediction = model.predict(input_data)[0]
            st.success(f"Niveau de risque prédit : {prediction}")
        except Exception as e:
            st.error(f"Erreur pendant la prédiction: {e}")


def render_weather() -> None:
    st.title("Météo")
    st.caption(
        "Récupère les observations météo 'historic' depuis timeanddate.com. "
        "Tu peux télécharger les résultats en CSV."
    )

    w_col1, w_col2, w_col3 = st.columns([2, 2, 1])
    with w_col1:
        weather_country = st.text_input("Pays", value="Morocco")
    with w_col2:
        weather_city = st.text_input("Ville", value="Casablanca")
    with w_col3:
        fetch_weather_clicked = st.button("Charger météo")

    @st.cache_data(show_spinner=False)
    def load_weather_for_city(country: str, city: str) -> pd.DataFrame:
        return scrape_historic_weather(country, city)

    weather_df = None
    if fetch_weather_clicked:
        with st.spinner("Chargement de la météo..."):
            try:
                weather_df = load_weather_for_city(weather_country, weather_city)
            except Exception as e:
                st.error(f"Impossible de charger la météo: {e}")
                weather_df = None

    if weather_df is not None and not weather_df.empty:
        st.dataframe(weather_df)
        st.download_button(
            "Télécharger CSV météo",
            data=weather_df.to_csv(index=False).encode("utf-8"),
            file_name=f"weather_{weather_country}_{weather_city}.csv".replace(" ", "_"),
            mime="text/csv",
        )


def render_road() -> None:
    st.title("Route")
    st.caption(
        "Distance et durée estimée via OSRM (sans trafic). "
        "Trafic via TomTom si TOMTOM_API_KEY est défini."
    )

    # User provides only 2 inputs: start + end
    r_col1, r_col2, r_col3 = st.columns([2, 2, 1])
    with r_col1:
        from_place = st.text_input("Départ", value="Rabat")
    with r_col2:
        to_place = st.text_input("Arrivée", value="Casablanca")
    with r_col3:
        get_route_clicked = st.button("Calculer")

    if not get_route_clicked:
        st.info("Saisis Départ + Arrivée puis clique sur Calculer.")
        return

    with st.spinner("Calcul de la route..."):
        try:
            a = _resolve_location_cached(from_place)
            b = _resolve_location_cached(to_place)
            route = _osrm_route_cached(a["lat"], a["lon"], b["lat"], b["lon"])

            st.success(
                f"Distance: {route['distance_km']} km | "
                f"Durée estimée (sans trafic): {route['duration_min']} min"
            )

            st.subheader("Visualisation de la route")
            _render_route_map(route.get("geometry") or {})

            st.subheader("Trafic")
            api_key = get_tomtom_api_key()
            if not api_key:
                st.warning("TOMTOM_API_KEY n'est pas défini. Impossible de récupérer le trafic.")
            else:
                with st.spinner("Récupération trafic TomTom..."):
                    traffic = _traffic_cached(api_key, route.get("geometry") or {})

                if traffic.get("traffic_available"):
                    st.info(
                        "Ralentissement estimé: "
                        f"{traffic.get('estimated_slowdown_pct')}% "
                        f"(ratio vitesse {traffic.get('avg_speed_ratio_current_to_freeflow')})"
                    )
                else:
                    st.warning(f"Trafic indisponible: {traffic.get('reason')}")

        except Exception as e:
            st.error(f"Erreur route: {e}")


def _sample_line_coords(coords: list[list[float]], max_points: int = 500) -> list[list[float]]:
    if len(coords) <= max_points:
        return coords
    step = max(1, len(coords) // max_points)
    sampled = coords[::step]
    if sampled[-1] != coords[-1]:
        sampled.append(coords[-1])
    return sampled


def _render_route_map(geometry: dict) -> None:
    """Render OSRM GeoJSON LineString as a map (if pydeck is available)."""
    if pdk is None:
        st.info("Carte indisponible (pydeck non disponible).")
        return
    if not geometry or geometry.get("type") != "LineString":
        st.info("Pas de géométrie de route à visualiser.")
        return

    coords = geometry.get("coordinates") or []  # list of [lon, lat]
    if not coords:
        st.info("Pas de points de route à visualiser.")
        return

    coords = _sample_line_coords(coords, max_points=600)
    path_df = pd.DataFrame(
        [
            {
                "name": "route",
                "path": coords,
            }
        ]
    )
    start_lon, start_lat = coords[0]

    layer = pdk.Layer(
        "PathLayer",
        data=path_df,
        get_path="path",
        get_width=6,
        width_min_pixels=2,
        get_color=[0, 120, 255],
        pickable=False,
    )
    view_state = pdk.ViewState(latitude=float(start_lat), longitude=float(start_lon), zoom=8)
    deck = pdk.Deck(layers=[layer], initial_view_state=view_state)

    st.pydeck_chart(deck)


@st.cache_data(show_spinner=False)
def _resolve_location_cached(query: str):
    ll = resolve_location(query)
    return {"lat": ll.lat, "lon": ll.lon}


@st.cache_data(show_spinner=False)
def _osrm_route_cached(from_lat: float, from_lon: float, to_lat: float, to_lon: float):
    from_ll = LatLon(lat=from_lat, lon=from_lon)
    to_ll = LatLon(lat=to_lat, lon=to_lon)
    return osrm_route(from_ll, to_ll)


@st.cache_data(show_spinner=False)
def _traffic_cached(api_key: str, geometry: dict):
    return traffic_summary_tomtom(api_key, geometry)


def render_home() -> None:
    st.title("Weather & Road Collector")
    st.write(
        "Cette application contient plusieurs composants. "
        "Utilise la barre latérale pour naviguer."
    )


if page == "Prédiction":
    render_prediction()
elif page == "Météo":
    render_weather()
elif page == "Route":
    render_road()
else:
    render_visualisations()

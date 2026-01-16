# Road Accident Risk Practical

This project combines:
- A **Streamlit dashboard** with sidebar navigation (Prediction, Weather, Route, Visualisations)
- Data collectors:
	- **Historic weather** scraping (timeanddate.com)
	- **Road distance/ETA** (OSRM) + optional **traffic** (TomTom)
- Notebooks for exploration and model training.

## Project structure

```
requirements.txt
scrape_weather.py
scrape_road.py
app/
	app.py
	visualtion.py
data/
	road_accident_dataset.csv
	accidents_enriched.csv
	weather_scraped.csv
models/
	risk_model.pkl
	encoders.pkl
notebook/
	practical_pipeline.ipynb
```

## Setup

### 1) Create a virtual environment (recommended)

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

## Run the Streamlit app

From the project root:

```powershell
streamlit run app/app.py
```

The app uses a **sidebar** to navigate between:
- **Prédiction** (uses `models/risk_model.pkl` + `models/encoders.pkl`)
- **Météo** (scrapes historic weather)
- **Route** (distance + traffic if configured)
- **Visualisations** (EDA charts)

## Configure TomTom traffic (optional)

Traffic is fetched only if `TOMTOM_API_KEY` is available.

### Option A — Streamlit secrets (recommended)

Create the file:

```
.streamlit/secrets.toml
```

With content:

```toml
TOMTOM_API_KEY = "YOUR_KEY_HERE"
```

Notes:
- Do **not** commit secrets.
- A template exists at `.streamlit/secrets.toml.example`.

### Option B — Environment variable

PowerShell (current session only):

```powershell
$env:TOMTOM_API_KEY = "YOUR_KEY_HERE"
```

## Data collectors (CLI)

### Weather scraper

Scrapes timeanddate historic weather for a city/country.

```powershell
py -3.11 scrape_weather.py --country "Morocco" --city "Casablanca"
```

Output is appended/upserted into:

```
data/weather_scraped.csv
```

### Road distance / traffic

Computes OSRM distance/ETA between two locations (traffic optional via TomTom).

```powershell
py -3.11 scrape_road.py --from "Rabat" --to "Casablanca"
```

With traffic:

```powershell
py -3.11 scrape_road.py --from "Rabat" --to "Casablanca" --with-traffic
```

## Notebooks

- `notebook/practical_pipeline.ipynb`: pipeline + exploration.

## Troubleshooting

### Streamlit port already in use

Run on another port:

```powershell
streamlit run app/app.py --server.port 8505
```

### Visualisations not showing

Use the sidebar in the Streamlit app. The visualisation module is `app/visualtion.py`.


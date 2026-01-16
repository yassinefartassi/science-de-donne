import argparse
import os
import re
import unicodedata
from datetime import datetime, timezone

import pandas as pd
import requests
from bs4 import BeautifulSoup

DEFAULT_COUNTRY = "morocco"
DEFAULT_CITY = "rabat"
DEFAULT_OUTPUT_CSV = "data/weather_scraped.csv"


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(c for c in value if not unicodedata.combining(c))
    value = re.sub(r"[^a-z0-9\s-]", "", value)
    value = re.sub(r"[\s]+", "-", value)
    value = re.sub(r"-+", "-", value)
    return value.strip("-")


def build_timeanddate_historic_url(country: str, city: str) -> str:
    return f"https://www.timeanddate.com/weather/{slugify(country)}/{slugify(city)}/historic"

def fetch_historic_weather_html(url: str) -> str:
    response = requests.get(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept-Language": "en-US,en;q=0.9",
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.text

# ==============================
# PARSING TABLE
# ==============================
def _select_weather_table(page_soup: BeautifulSoup):
    # Prefer the historic observations table (robust against extra CSS classes).
    table = page_soup.select_one("table.zebra.tb-wt.fw.va-m")
    if table is not None:
        return table

    # Fallback: pick a zebra weather table that contains expected headers.
    for candidate in page_soup.select("table.zebra.tb-wt"):
        headers = [th.get_text(" ", strip=True).lower() for th in candidate.select("tr th")]
        if any("temp" in h for h in headers) and any("weather" in h or "conditions" in h for h in headers):
            return candidate
    return None


def _extract_temp_celsius(text: str):
    # Examples: '13 °C', '13\xa0°C'
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def parse_historic_weather_table(html: str) -> pd.DataFrame:
    soup = BeautifulSoup(html, "html.parser")
    table = _select_weather_table(soup)
    if table is None:
        raise RuntimeError(
            "Weather table not found on the page. The site layout may have changed. "
            "Try opening the URL in a browser to confirm it loads."
        )

    rows = table.find_all("tr")
    data = []
    for row in rows:
        # Historic observations table uses <th> for time, <td> for measurements.
        time_cells = row.find_all("th")
        cols = row.find_all("td")
        if not time_cells or len(cols) < 3:
            continue

        date = time_cells[0].get_text(" ", strip=True)
        # Layout observed (as of Jan 2026): ['', '13 °C', 'Broken clouds.', ...]
        temp = cols[1].get_text(" ", strip=True) if len(cols) > 1 else ""
        condition = cols[2].get_text(" ", strip=True) if len(cols) > 2 else ""

        rain = 1 if "rain" in condition.lower() else 0
        data.append(
            {
                "date": date,
                "weather_condition": condition,
                "rain": rain,
                "temperature": _extract_temp_celsius(temp),
                "temperature_raw": temp,
            }
        )

    return pd.DataFrame(data)


def scrape_historic_weather(country: str, city: str) -> pd.DataFrame:
    url = build_timeanddate_historic_url(country, city)
    html = fetch_historic_weather_html(url)
    return parse_historic_weather_table(html)


def upsert_weather_csv(
    new_df: pd.DataFrame,
    out_path: str,
    *,
    country: str,
    city: str,
    dedupe_keys: list[str] | None = None,
) -> pd.DataFrame:
    """Append weather data into an existing CSV (same file), de-duplicating rows.

    Note: We rewrite the same CSV file after merge for header consistency.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    df = new_df.copy()
    df["country"] = country
    df["city"] = city
    df["scraped_at_utc"] = datetime.now(timezone.utc).isoformat()

    if os.path.exists(out_path):
        try:
            existing = pd.read_csv(out_path)
        except Exception:
            existing = pd.DataFrame()
    else:
        existing = pd.DataFrame()

    # Backfill legacy files that don't have metadata yet.
    if not existing.empty:
        if "country" not in existing.columns:
            existing["country"] = country
        else:
            existing["country"] = existing["country"].fillna(country)

        if "city" not in existing.columns:
            existing["city"] = city
        else:
            existing["city"] = existing["city"].fillna(city)

        if "scraped_at_utc" not in existing.columns:
            existing["scraped_at_utc"] = ""
        else:
            existing["scraped_at_utc"] = existing["scraped_at_utc"].fillna("")

    combined = pd.concat([existing, df], ignore_index=True)

    # Drop completely empty rows if any.
    if "date" in combined.columns:
        combined = combined[combined["date"].notna() & (combined["date"].astype(str).str.strip() != "")]

    # Default de-dupe: same observation key per city.
    if dedupe_keys is None:
        dedupe_keys = ["country", "city", "date"]

    # Keep the most recently scraped record.
    if "scraped_at_utc" in combined.columns:
        combined["scraped_at_utc"] = combined["scraped_at_utc"].astype(str)
        combined = combined.sort_values("scraped_at_utc", ascending=True)

    for key in dedupe_keys:
        if key not in combined.columns:
            # If an old CSV lacks keys, skip de-dupe safely.
            dedupe_keys = []
            break

    if dedupe_keys:
        combined = combined.drop_duplicates(subset=dedupe_keys, keep="last")

    combined.to_csv(out_path, index=False)
    return combined

def main() -> int:
    parser = argparse.ArgumentParser(description="Scrape historic weather from timeanddate.com")
    parser.add_argument("--country", default=DEFAULT_COUNTRY, help="Country name or slug (e.g., 'morocco')")
    parser.add_argument("--city", default=DEFAULT_CITY, help="City name or slug (e.g., 'casablanca')")
    parser.add_argument("--out", default=DEFAULT_OUTPUT_CSV, help="Output CSV path")
    parser.add_argument(
        "--append",
        action="store_true",
        default=True,
        help="Append/upsert into the CSV instead of overwriting (default: enabled)",
    )
    args = parser.parse_args()

    df = scrape_historic_weather(args.country, args.city)
    if args.append:
        combined = upsert_weather_csv(df, args.out, country=args.country, city=args.city)
    else:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        df.to_csv(args.out, index=False)
        combined = df
    print("✅ Scraping terminé")
    print(f"URL: {build_timeanddate_historic_url(args.country, args.city)}")
    print(f"Saved: {args.out}")
    print(combined.head())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

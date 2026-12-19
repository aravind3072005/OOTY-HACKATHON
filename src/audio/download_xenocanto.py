"""Download real, attributed Xeno-canto bird recordings for local experiments.

Audio stays under the git-ignored data/raw directory. Recording-specific
creator, source, and license details are retained in the generated CSV.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests


SPECIES = [
    "Acridotheres tristis",
    "Copsychus saularis",
    "Copsychus malabaricus",
    "Pycnonotus cafer",
    "Pycnonotus jocosus",
    "Turdoides striata",
    "Orthotomus sutorius",
    "Prinia inornata",
    "Centropus sinensis",
    "Eudynamys scolopaceus",
    "Halcyon smyrnensis",
    "Dendrocopos macei",
    "Dicrurus macrocercus",
    "Corvus splendens",
    "Gracula religiosa",
    "Myophonus horsfieldii",
    "Psilopogon zeylanicus",
    "Ocyceros griseus",
    "Irena puella",
    "Leptocoma zeylonica",
    "Cinnyris asiaticus",
    "Psittacula krameri",
    "Columba livia",
    "Pavo cristatus",
]
API_URL = "https://xeno-canto.org/api/3/recordings"
USER_AGENT = "OotyHackathon biodiversity research contact: project maintainers"


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _request_recordings(session: requests.Session, query: str, api_key: str) -> list[dict]:
    """Fetch all result pages without printing or exposing the API key."""
    page = 1
    results: list[dict] = []
    while True:
        try:
            response = session.get(
                API_URL,
                params={"query": query, "key": api_key, "page": page},
                timeout=60,
            )
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Xeno-canto API request failed on page {page}: {type(exc).__name__}"
            ) from None
        if response.status_code != 200:
            raise RuntimeError(
                f"Xeno-canto API returned HTTP {response.status_code}; "
                "check API access and XENO_CANTO_API_KEY."
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError("Xeno-canto API returned invalid JSON") from exc
        results.extend(payload.get("recordings", []))
        pages = int(payload.get("numPages", 1))
        if page >= pages:
            return results
        page += 1
        time.sleep(0.25)


def download_xenocanto(
    output_dir: str | Path = "data/raw/xeno_canto",
    metadata_csv: str | Path = "data/processed/xenocanto.csv",
    per_species: int = 30,
    species: list[str] | None = None,
) -> pd.DataFrame:
    """Download 30+ openly licensed recordings per species and save attribution."""
    api_key = os.environ.get("XENO_CANTO_API_KEY")
    if not api_key:
        raise RuntimeError(
            "XENO_CANTO_API_KEY is not set. Set it in the local environment; "
            "do not put API keys in source files or command arguments."
        )
    if per_species < 30:
        raise ValueError("per_species must be at least 30 for this dataset request")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    rows: list[dict] = []
    insufficient: list[str] = []

    for scientific_name in species or SPECIES:
        query = f'sp:"{scientific_name}" cnt:India q:A,B'
        recordings = _request_recordings(session, query, api_key)
        # A non-CC recording is not used. Preserve full license URLs for attribution.
        eligible = [
            item for item in recordings
            if "creativecommons.org/licenses/" in str(item.get("lic", "")).lower()
            and item.get("file")
        ]
        if len(eligible) < per_species:
            insufficient.append(f"{scientific_name} ({len(eligible)} eligible)")
            continue

        downloaded = 0
        for item in eligible:
            if downloaded >= per_species:
                break
            recording_id = str(item.get("id", ""))
            if not recording_id:
                continue
            parsed = urlparse(str(item["file"]))
            suffix = Path(parsed.path).suffix.lower()
            extension = suffix if suffix in {".mp3", ".wav", ".flac", ".ogg"} else ".mp3"
            target = output / _safe_name(scientific_name) / f"{recording_id}{extension}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    audio_response = session.get(str(item["file"]), timeout=120)
                    audio_response.raise_for_status()
                    target.write_bytes(audio_response.content)
                except requests.RequestException as exc:
                    raise RuntimeError(
                        f"Download failed for recording {recording_id}: "
                        f"{type(exc).__name__}"
                    ) from None
            rows.append({
                "path": str(target),
                "label": f"{item.get('gen', '')} {item.get('sp', '')}".strip(),
                "scientific_name": scientific_name,
                "recording_id": recording_id,
                "recordist": item.get("rec", ""),
                "country": item.get("cnt", ""),
                "location": item.get("loc", ""),
                "date": item.get("date", ""),
                "recording_url": item.get("url", ""),
                "license_url": item.get("lic", ""),
                "quality_grade": item.get("q", ""),
            })
            downloaded += 1
            time.sleep(0.1)

    if insufficient:
        raise RuntimeError(
            "Fewer than the required 30 CC-licensed India recordings were "
            "available for: " + ", ".join(insufficient)
        )
    metadata = pd.DataFrame(rows)
    target_csv = Path(metadata_csv)
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(target_csv, index=False)
    return metadata


if __name__ == "__main__":
    result = download_xenocanto()
    print(f"Downloaded {len(result)} real recordings across {result['label'].nunique()} species.")

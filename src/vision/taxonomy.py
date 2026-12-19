"""Resolve species names to a real taxonomic hierarchy for lineage output."""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

INAT_BASE_URL = "https://api.inaturalist.org/v1"
RANKS = ("class", "order", "family", "genus")
_MIN_REQUEST_INTERVAL_SECONDS = 0.65
_last_request_at = 0.0
# These CUB labels are abbreviated or group-level names, so resolve them
# conservatively to an accepted iNaturalist taxon.
_TAXON_NAME_ALIASES = {
    "artic tern": "Sterna paradisaea",
    "forster tern": "Sterna forsteri",
    "mockingbird": "Mimidae",
    "whip poor will": "Antrostomus vociferus",
    "yellow warbler": "Setophaga",
}


def readable_species_name(label: str) -> str:
    """Convert dataset folder names such as `001.Black_footed_Albatross` to common names."""
    without_id = re.sub(r"^\d+\.", "", label)
    return re.sub(r"\s+", " ", re.sub(r"[_-]+", " ", without_id)).strip()


def _normalized_name(name: str) -> str:
    """Normalize punctuation and capitalization only for exact common-name matching."""
    lowered = re.sub(r"(?<=[a-z])['’]s\b", "", name.lower())
    tokens = re.sub(r"[^a-z0-9]+", " ", lowered).split()
    normalized_tokens = [
        token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss")
        else token
        for token in tokens
    ]
    return " ".join(normalized_tokens)


def _same_common_name(left: str, right: str) -> bool:
    """Match exact normalized names, allowing singular/plural common-name variants."""
    left_name, right_name = _normalized_name(left), _normalized_name(right)
    return left_name == right_name or left_name.rstrip("s") == right_name.rstrip("s")


def _get_json(url: str) -> Dict[str, object]:
    """Fetch one public iNaturalist taxonomy response with bounded retries."""
    global _last_request_at
    request = Request(url, headers={"User-Agent": "OotyBiodiversityHackathon/1.0"})
    for attempt in range(3):
        try:
            wait = _MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _last_request_at)
            if wait > 0:
                time.sleep(wait)
            _last_request_at = time.monotonic()
            with urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise RuntimeError(f"Taxonomy API returned HTTP {exc.code} for {url}") from exc
            time.sleep(2 ** attempt)
        except (TimeoutError, URLError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not retrieve taxonomy from iNaturalist: {exc}") from exc
            time.sleep(2 ** attempt)
    raise RuntimeError("Taxonomy lookup stopped without a response.")


def _lookup_lineage(label: str) -> Dict[str, Optional[str]]:
    """Resolve a common name at its most specific exact taxonomic rank."""
    readable = readable_species_name(label)
    query_name = _TAXON_NAME_ALIASES.get(_normalized_name(readable), readable)
    query = urlencode({"q": query_name, "per_page": 10, "rank": "species"})
    matches = _get_json(f"{INAT_BASE_URL}/taxa/autocomplete?{query}")
    results = matches.get("results", [])
    broader_results = results
    selected_detail: Optional[Dict[str, object]] = None
    exact = [
        item for item in results
        if (
            _same_common_name(str(item.get("preferred_common_name") or ""), query_name)
            or _same_common_name(str(item.get("name") or ""), query_name)
        )
        and item.get("rank") == "species"
    ]
    if not exact:
        broader_query = urlencode({"q": query_name, "per_page": 20})
        broader_matches = _get_json(f"{INAT_BASE_URL}/taxa/autocomplete?{broader_query}")
        broader_results = broader_matches.get("results", [])
        exact = [
            item for item in broader_results
            if (
                _same_common_name(str(item.get("preferred_common_name") or ""), query_name)
                or _same_common_name(str(item.get("name") or ""), query_name)
            )
            and item.get("rank") in {"species", "subspecies", "genus", "family", "order", "class"}
        ]
    if not exact:
        for item in broader_results:
            if item.get("rank") not in {"species", "subspecies", "genus", "family", "order", "class"}:
                continue
            taxon_id = item.get("id")
            if not isinstance(taxon_id, int):
                continue
            detail = _get_json(f"{INAT_BASE_URL}/taxa/{taxon_id}?all_names=true")
            details = detail.get("results", [{}])[0]
            if any(
                _same_common_name(str(name.get("name") or ""), query_name)
                for name in details.get("names", [])
            ):
                exact = [item]
                selected_detail = detail
                break
    if not exact:
        candidates = [
            str(item.get("preferred_common_name") or item.get("name") or "")
            for item in broader_results
        ]
        raise ValueError(
            f"No exact iNaturalist taxon match for {label!r}; "
            f"nearby results were {candidates}."
        )
    rank_order = {"species": 0, "subspecies": 1, "genus": 2, "family": 3, "order": 4, "class": 5}
    chosen = min(
        (item for item in exact if item.get("is_active")),
        key=lambda item: rank_order.get(str(item.get("rank")), 99),
        default=min(exact, key=lambda item: rank_order.get(str(item.get("rank")), 99)),
    )
    taxon_id = chosen.get("id")
    if not isinstance(taxon_id, int):
        raise ValueError(f"iNaturalist returned no taxon ID for {label!r}.")
    detail = selected_detail or _get_json(f"{INAT_BASE_URL}/taxa/{taxon_id}")
    details = detail.get("results", [{}])[0]
    ancestors = details.get("ancestors", [])
    hierarchy = list(ancestors) + [details]
    ranks = {
        str(item.get("rank")): str(item.get("name"))
        for item in hierarchy
        if item.get("rank") in RANKS and item.get("name")
    }
    missing = [rank for rank in ("class", "order") if rank not in ranks]
    if missing:
        raise ValueError(f"Taxonomy for {label!r} is missing ranks: {missing}.")
    return {
        "label": label,
        "scientific_name": str(chosen.get("name") or detail.get("name") or ""),
        "taxon_id": str(taxon_id),
        **{rank: ranks.get(rank) for rank in RANKS},
    }


def _write_taxonomy_cache(
    path: Path, rows: Dict[str, Dict[str, Optional[str]]]
) -> None:
    """Persist resolved names as they arrive so a later lookup can resume safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        columns = ("label", "scientific_name", "taxon_id", *RANKS)
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows[label] for label in sorted(rows))


def resolve_taxonomy(
    labels: Iterable[str],
    cache_path: Path,
    taxonomy_csv: Optional[Path] = None,
) -> List[Dict[str, Optional[str]]]:
    """Load a supplied taxonomy CSV or resolve/cache complete lineages via iNaturalist."""
    requested = sorted(set(str(label) for label in labels))
    if not requested:
        return []
    if taxonomy_csv is not None:
        if not Path(taxonomy_csv).is_file():
            raise FileNotFoundError(f"Taxonomy CSV does not exist: {taxonomy_csv}")
        source_path = Path(taxonomy_csv)
    else:
        source_path = Path(cache_path)

    existing: Dict[str, Dict[str, Optional[str]]] = {}
    if source_path.is_file():
        with source_path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                label = (row.get("label") or "").strip()
                if label:
                    existing[label] = {
                        key: (row.get(key) or None)
                        for key in ("label", "scientific_name", "taxon_id", *RANKS)
                    }

    resolved = dict(existing)
    required_ranks = ("class", "order")
    if taxonomy_csv is None:
        for label in requested:
            if label not in resolved or any(not resolved[label].get(rank) for rank in required_ranks):
                resolved[label] = _lookup_lineage(label)
                _write_taxonomy_cache(source_path, resolved)

    missing = [label for label in requested if label not in resolved]
    incomplete = [
        label for label in requested
        if any(not resolved[label].get(rank) for rank in required_ranks)
    ]
    if missing or incomplete:
        raise ValueError(
            f"Taxonomy CSV is incomplete; missing labels={missing}, incomplete lineages={incomplete}."
        )
    return [resolved[label] for label in requested]


if __name__ == "__main__":
    print(readable_species_name("001.Black_footed_Albatross"))

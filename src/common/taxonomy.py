"""WHAT: Species lineage lookup and nearest-known inheritance."""
from typing import Dict, Optional


def lineage_for_species(species: str, table: Optional[Dict[str, dict]] = None) -> dict:
    """Return lineage fields for a known species; unknown values stay null."""
    if table and species in table:
        row = table[species]
        return {
            "class": row.get("class"),
            "order": row.get("order"),
            "family": row.get("family"),
            "genus": row.get("genus"),
        }
    return {"class": None, "order": None, "family": None, "genus": None}


def inherit_nearest_lineage(nearest_species: str, table: Optional[Dict[str, dict]] = None) -> dict:
    """Audio lineages are inherited from the nearest known species."""
    return lineage_for_species(nearest_species, table)

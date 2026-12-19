"""WHAT: Species lineage lookup and nearest-known inheritance."""
from typing import Dict, Optional


_ESC50_LINEAGE = {
    "cat": {"class": "Mammalia", "order": "Carnivora",
            "family": "Felidae", "genus": "Felis"},
    "cow": {"class": "Mammalia", "order": "Artiodactyla",
            "family": "Bovidae", "genus": "Bos"},
    "dog": {"class": "Mammalia", "order": "Carnivora",
            "family": "Canidae", "genus": "Canis"},
    "crow": {"class": "Aves", "order": "Passeriformes",
             "family": "Corvidae", "genus": "Corvus"},
    "frog": {"class": "Amphibia", "order": "Anura",
             "family": None, "genus": None},
    "hen": {"class": "Aves", "order": "Galliformes",
            "family": "Phasianidae", "genus": "Gallus"},
    "pig": {"class": "Mammalia", "order": "Artiodactyla",
            "family": "Suidae", "genus": "Sus"},
    "rooster": {"class": "Aves", "order": "Galliformes",
                "family": "Phasianidae", "genus": "Gallus"},
    "sheep": {"class": "Mammalia", "order": "Artiodactyla",
              "family": "Bovidae", "genus": "Ovis"},
    "chirping_birds": {"class": "Aves", "order": None,
                       "family": None, "genus": None},
    "insects": {"class": "Insecta", "order": None,
                "family": None, "genus": None},
    "crickets": {"class": "Insecta", "order": "Orthoptera",
                 "family": "Gryllidae", "genus": None},
}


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
    if species in _ESC50_LINEAGE:
        return dict(_ESC50_LINEAGE[species])
    scientific_name = species.split()
    if len(scientific_name) >= 2 and scientific_name[0][0].isupper():
        return {
            "class": "Aves",
            "order": None,
            "family": None,
            "genus": scientific_name[0],
        }
    return {"class": None, "order": None, "family": None, "genus": None}


def inherit_nearest_lineage(nearest_species: str, table: Optional[Dict[str, dict]] = None) -> dict:
    """Audio lineages are inherited from the nearest known species."""
    return lineage_for_species(nearest_species, table)

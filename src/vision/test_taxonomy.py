from src.vision.taxonomy import _normalized_name, _same_common_name, readable_species_name


def test_cub_common_names_match_inaturalist_possessive_punctuation():
    cub_name = readable_species_name("009.Brewer_Blackbird")

    assert _normalized_name(cub_name) == _normalized_name("Brewer's Blackbird")


def test_generic_cub_taxon_allows_singular_plural_common_name_variants():
    assert _same_common_name("Frigatebirds", "Frigatebird")
    assert _same_common_name("Forsters Tern", "Forster's Tern")

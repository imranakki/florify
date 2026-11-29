import numpy as np

from src.data_collection import parse_bouquet_caption, parse_dumont, parse_greenaway
from src.preprocessing import extract_color, labels_to_multi_hot, load_catalog, match_flower, normalize_text, split_phrases


def test_normalize_text_keeps_punctuation_negation_and_case():
    assert normalize_text("  I'm NOT   happy!!  ") == "I'm NOT happy!!"
    assert normalize_text(None) == ""


def test_labels_to_multi_hot():
    vector = labels_to_multi_hot("15,18")
    assert vector.shape == (28,)
    assert vector[15] == 1 and vector[18] == 1 and vector.sum() == 2


def test_extract_color_variants():
    assert extract_color("Rose, Yellow")[0] == "Yellow"
    assert extract_color("Deep, dark\xa0crimson rose")[0] == "Dark Red"
    assert extract_color("Tulip")[0] == "Any"


def test_match_flower_handles_plural_color_and_non_bouquet_names():
    catalog = load_catalog()
    assert match_flower("Roses, Pink", catalog) == ("Rose", "Pink")
    assert match_flower("Carnation, Red carnation", catalog) == ("Carnation", "Red")
    assert match_flower("Orange blossom", catalog) == ("Orange Blossom", "Any")
    assert match_flower("Lily of the Valley", catalog)[0] == "Lily of the Valley"
    assert match_flower("Rose, Guelder", catalog)[0] is None
    assert match_flower("Rhododendron", catalog)[0] is None


def test_split_phrases():
    assert split_phrases("friendship, gladness, and joy") == ["friendship", "gladness", "joy"]


def test_book_parsers():
    greenaway = "Abecedary   _Volatility._\n\nRose, Maiden Blush   _If you love me, you will\n   find it out._\n\nZinnia   _Thoughts of absent friends._\n"
    records = parse_greenaway(greenaway)
    assert records[1] == {"raw_name": "Rose, Maiden Blush", "meaning": "If you love me, you will find it out"}
    dumont = "Dictionary of Flowers,\n\nWITH\n\n\nAcacia                    Friendship.\n---- Rose                 Elegance.\nYew                       Sorrow.\n"
    assert parse_dumont(dumont)[1]["raw_name"] == "Acacia, Rose"


def test_parse_bouquet_caption():
    assert parse_bouquet_caption("A flower bouquet consisting of 5 peonies, 7 lisianthuses") == {"peonies": 5, "lisianthuses": 7}

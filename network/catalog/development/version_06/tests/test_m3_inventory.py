"""M3 sample inventory lists the toolkit CSVs in GCS with period and classes."""
import sys
from pathlib import Path

import pandas as pd

CORE = Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"
sys.path.insert(0, str(CORE))

import M3_inventory as inv
import M_lang


def test_period_of_names():
    assert inv.period_of("sample_v1_amazonia_2025_06") == "2025_06"
    assert inv.period_of("sample_v1_2024") == "2024"
    assert inv.period_of("sample_v1") == ""


def test_build_inventory_counts_classes_and_skips_other_files():
    files = [
        {"name": "b/LIBRARY_SAMPLES/s_a_2025_06.csv", "size": 2048, "updated": "2026-11-20T10:00:00Z"},
        {"name": "b/LIBRARY_SAMPLES/s_b_2025_07.csv", "size": 1024},
        {"name": "b/LIBRARY_SAMPLES/notes.txt", "size": 10},
        {"name": "b/LIBRARY_SAMPLES/broken_2025_07.csv", "size": 1},
    ]
    tables = {"b/LIBRARY_SAMPLES/s_a_2025_06.csv": pd.DataFrame({"class": [1, 0, 1]}),
              "b/LIBRARY_SAMPLES/s_b_2025_07.csv": pd.DataFrame({"x": [1, 2]})}

    def read(path):
        if path not in tables:
            raise ValueError("bad csv")
        return tables[path]
    rows = inv.build_inventory(files, read)
    assert [r["sample"] for r in rows] == ["s_b_2025_07", "broken_2025_07", "s_a_2025_06"]
    by_name = {r["sample"]: r for r in rows}
    assert by_name["s_a_2025_06"]["classes"] == {"0": 1, "1": 2}
    assert by_name["s_a_2025_06"]["updated"] == "2026-11-20" and by_name["s_a_2025_06"]["size_kb"] == 2.0
    assert by_name["s_b_2025_07"]["classes"] == {"rows": 2}
    assert by_name["broken_2025_07"]["classes"] == {"error": "ValueError"}
    assert inv.by_period(rows) == {"2025_07": 2, "2025_06": 1}
    assert inv.build_inventory(files)[0]["classes"] == {}  # no read: names only


def test_inventory_html_empty_and_full():
    assert M_lang.L.M3I_EMPTY in inv.inventory_html([])
    rows = inv.build_inventory([{"name": "x/s_<a>_2025_06.csv", "size": 0}])
    text = inv.inventory_html(rows)
    assert "s_&lt;a&gt;_2025_06" in text and "1 " + M_lang.L.M3I_FILES in text
    for table in (M_lang.STRINGS_ES, M_lang.STRINGS_PT):
        assert all(k in table for k in vars(M_lang.L) if k.startswith("M3I_"))

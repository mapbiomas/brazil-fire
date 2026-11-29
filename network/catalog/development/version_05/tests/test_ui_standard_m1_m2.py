"""M1 and M2 follow the shared UI standard: theme tokens only, shared header, campaign badge."""
import re
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"
sys.path.insert(0, str(CORE))

HEX = re.compile(r"#[0-9a-fA-F]{3,6}\b")


def _source(name):
    return (CORE / name).read_text(encoding="utf-8")


def test_m1_m2_have_no_hardcoded_colors():
    for name in ("M1_export_ui.py", "M2_mosaic_ui.py"):
        code = "\n".join(line for line in _source(name).splitlines() if not line.lstrip().startswith("#"))
        assert not HEX.findall(code), f"{name} still has inline hex colors"


def test_m1_m2_use_shared_header_and_campaign_badge():
    for name in ("M1_export_ui.py", "M2_mosaic_ui.py"):
        code = _source(name)
        assert "module_header_html(" in code and "campaign_label()" in code
        assert "MapBiomas Fire Monitor</span>" not in code


def test_header_and_campaign_label():
    import M_theme
    from M0_auth_config import CONFIG
    old = dict(CONFIG)
    try:
        CONFIG["country"], CONFIG["campaign"] = "peru", "MONITOR_01"
        assert M_theme.campaign_label() == "Peru · MONITOR_01"
        html = M_theme.module_header_html("M1 · Export", "sub", "Project", M_theme.campaign_label())
        assert "Peru · MONITOR_01" in html and M_theme.TOKENS["accent"] in html
        CONFIG["country"] = CONFIG["campaign"] = None
        assert M_theme.campaign_label() == "MapBiomas Fogo"
    finally:
        CONFIG.clear(); CONFIG.update(old)

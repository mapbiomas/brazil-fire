"""The step-by-step shell shared by M1, M4, M5 and M6."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M_wizard as wz


def test_formatters():
    assert wz.fmt_minutes(30) == "< 1 min" and wz.fmt_minutes(35 * 60) == "~35 min"
    assert wz.fmt_minutes(80 * 60) == "~1 h 20 min" and wz.fmt_minutes(120 * 60) == "~2 h"
    assert wz.fmt_size(380) == "~380 MB" and wz.fmt_size(2150) == "~2,1 GB"


def test_summary_and_cards_escape():
    assert "&lt;x&gt;" in wz.summary_html([("Tasks:", "<x>")]) and wz.summary_html([]) == ""
    assert "fc-on" in wz.card_html("a", selected=True) and "2026_01" in wz.chip_html("2026_01", "ok")
    assert "~35 min" in wz.estimate_html("~35 min", "line", "detail", "warn")


def test_navigation_actions_and_enter_hooks():
    seen = []
    wiz = wz.Wizard("M1", "sub", ["Choose", "Check", "Run"], badge_value="Peru · MONITOR_01")
    wiz.on_enter(1, lambda: seen.append("check"))
    wiz.set_action(1, "Export 10 mosaics", lambda: seen.append("run"))
    assert wiz.back.disabled and wiz.next.layout.display == "" and wiz.action.layout.display == "none"
    wiz.go(1)
    assert seen == ["check"] and wiz.action.description == "Export 10 mosaics" and wiz.next.layout.display == "none"
    wiz.action.click()
    assert seen == ["check", "run"] and wiz.step == 2 and wiz.next.layout.display == "none"
    wiz.go(5)
    assert wiz.step == 2
    assert [p.layout.display for p in wiz.pages] == ["none", "none", ""]


def test_action_returning_false_stays():
    wiz = wz.Wizard("M1", "", ["A", "B"])
    wiz.set_action(0, "Go", lambda: False)
    wiz.action.click()
    assert wiz.step == 0


def test_brand_footer_links_fire_logo_and_ipam():
    import M_wizard as mw
    footer = mw.brand_footer_html()
    assert "utils/_base/logos/" in footer and "fogo.mapbiomas.org" in footer and "ipam.org.br" in footer and "IPAM_Amazonia_30anos_white.png" in footer and "partners/Google.png" in footer and "ecostage.com.br" in footer
    wiz = mw.Wizard("T", "S", ["A", "B"])
    assert any("fc-brand" in str(getattr(c, "value", "")) for c in wiz.root.children)


def test_google_logo_lists_the_google_tools_on_hover():
    import M_wizard as mw
    footer = mw.brand_footer_html()
    assert "Google Earth Engine" in footer and "Google Cloud Storage" in footer and "Google Colab" in footer and "Google Groups" in footer and "Google Workspace" in footer


def test_iamap_is_a_wordmark_supporter():
    import M_wizard as mw
    footer = mw.brand_footer_html()
    assert ">IAMap</span>" in footer and "#09371b" in footer and "iamap.org.br" in footer
    assert "Instituto de Apoio ao MapBiomas (IAMap)" in footer
    assert footer.index("IPAM_Amazonia") < footer.index("MapBiomas_") < footer.index("IAMap</span>")
    assert footer.index("IAMap</span>") < footer.index("EcoStage") < footer.index("Google.png")

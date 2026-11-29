"""fire_catalog package and cell 0 (fire_catalog.start)."""
import inspect
import json
import os
import re
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import fire_catalog  # noqa: E402
from fire_catalog import start as start_mod  # noqa: E402
import M0_auth_config  # noqa: E402
import M_campaigns  # noqa: E402

V04_NOTEBOOKS = Path(__file__).resolve().parents[2] / "version_04" / "notebooks"


class PackageTest(unittest.TestCase):
    def test_core_modules_import_by_flat_name(self):
        self.assertIn(fire_catalog.CORE_DIR, sys.path)
        self.assertTrue(M0_auth_config.__file__.startswith(fire_catalog.CORE_DIR))

    def test_campaigns_and_targets_live_inside_the_package(self):
        self.assertEqual(Path(M_campaigns.CAMPAIGNS_DIR), SRC / "fire_catalog" / "campaigns")
        self.assertEqual(len(start_mod.campaign_choices()), 16)

    def test_workplan_is_outside_the_package(self):
        import M5_workplan
        self.assertFalse(M5_workplan.get_workplan_file().startswith(str(SRC)))


class BuildOptionsTest(unittest.TestCase):
    def test_options_fit_set_global_opts(self):
        accepted = set(inspect.signature(M0_auth_config.set_global_opts).parameters)
        for campaign in start_mod.campaign_choices():
            with self.subTest(campaign=campaign):
                self.assertLessEqual(set(start_mod.build_options(campaign)), accepted)

    def test_language_labels(self):
        self.assertEqual(start_mod.language_code("Español"), "es")
        self.assertEqual(start_mod.language_code("Português"), "pt")
        self.assertEqual(start_mod.language_code("English"), "en")
        self.assertEqual(start_mod.language_code("??"), "en")

    def test_unknown_campaign_lists_the_available_ones(self):
        with self.assertRaises(ValueError) as ctx:
            start_mod.build_options("atlantis.monitor_01", language="pt")
        self.assertIn("peru.monitor_01", str(ctx.exception))

    @unittest.skipUnless(V04_NOTEBOOKS.exists(), "version_04 notebooks not available")
    def test_same_values_the_version_04_notebooks_wrote_by_hand(self):
        keys = ["sensor", "periodicity", "mosaic_methods", "personal_task_flag", "language", "gcs_bucket",
                "gcs_library_images_prefix", "gcs_campaigns_prefix", "gee_project",
                "gee_library_images_prefix", "gee_campaigns_prefix", "asset_regions"]
        checked = 0
        for path in sorted(V04_NOTEBOOKS.glob("*_0*_*.ipynb")):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            code = next("".join(c["source"]) for c in cells
                        if c["cell_type"] == "code" and "set_global_opts(" in "".join(c["source"]))
            country = re.search(r"COUNTRY_SELECTED = '(\w+)'", code).group(1)
            campaign = re.search(r"CAMPAIGN_SELECTED = '(\w+)'", code).group(1)
            call = code[code.index("set_global_opts("):]
            namespace = {"COUNTRY_SELECTED": country, "CAMPAIGN_SELECTED": campaign}
            expected = eval("dict(" + call[len("set_global_opts("):call.index("\n)") + 1] + ")", namespace)
            got = start_mod.build_options(f"{country}.{campaign.lower()}", language=expected["language"])
            with self.subTest(notebook=path.name):
                for key in keys:
                    want = expected[key]
                    if key == "mosaic_methods" and isinstance(want, str):
                        want = [want]
                    self.assertEqual(got[key], want, key)
            checked += 1
        self.assertEqual(checked, 16)


class SessionTest(unittest.TestCase):
    def make(self, fail=False, check=None):
        calls = []
        options = start_mod.build_options("peru.monitor_01", language="es")
        session = start_mod.Session("peru.monitor_01", options, show=False)

        def authenticate():
            calls.append("auth")
            if fail:
                raise RuntimeError("Falha ao inicializar o Earth Engine\nmore")
            M0_auth_config.LAST_AUTH_CHECK = check

        session.connect(set_global_opts=lambda **kw: calls.append(("opts", kw)),
                        authenticate=authenticate, print_config=lambda: calls.append("config"))
        return session, calls

    def tearDown(self):
        M0_auth_config.LAST_AUTH_CHECK = None

    def test_success(self):
        session, calls = self.make(check={"gee": True, "gcs": True})
        self.assertTrue(session.ok)
        self.assertEqual(calls[0][1]["country"], "peru")
        self.assertIn("Listo", session.summary_html())
        self.assertIs(session.require(), session)

    def test_gee_error_is_explained_not_raised(self):
        session, _ = self.make(fail=True)
        self.assertFalse(session.ok)
        self.assertIn("No fue posible conectar", session.summary_html())
        with self.assertRaises(RuntimeError):
            session.require()

    def test_gcs_warning(self):
        session, _ = self.make(check={"gee": True, "gcs": False})
        self.assertTrue(session.ok)
        self.assertIn("gs://mapbiomas-fire", session.summary_html())


class EnsureGdalTest(unittest.TestCase):
    def test_installs_only_on_colab_when_missing(self):
        calls = []
        env = {"COLAB_RELEASE_TAG": "x"}
        with unittest.mock.patch.dict(os.environ, env), \
                unittest.mock.patch("shutil.which", side_effect=lambda cmd: "/usr/bin/apt-get" if cmd == "apt-get" else None):
            start_mod.ensure_gdal("en", run=lambda cmd, **kw: calls.append(cmd))
        self.assertEqual(calls[-1][:3], ["apt-get", "install", "-y"])


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()

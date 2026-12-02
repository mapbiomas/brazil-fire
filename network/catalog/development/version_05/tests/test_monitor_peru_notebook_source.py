"""Regression checks for the setup cells of the version_05 notebooks."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

VERSION_DIR = Path(__file__).resolve().parents[1]
NOTEBOOKS = VERSION_DIR / "notebooks"


def code_cells(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return {cell.get("metadata", {}).get("id"): "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"}


class NotebookSetupTest(unittest.TestCase):
    def campaign_notebooks(self):
        paths = [p for p in sorted(NOTEBOOKS.glob("*.ipynb")) if p.name != "validate_gcs_export.ipynb"]
        self.assertEqual(len(paths), 16)
        return paths

    def test_cell_0_is_a_form_that_installs_the_package(self):
        for path in self.campaign_notebooks():
            with self.subTest(notebook=path.name):
                cells = code_cells(path)
                install, m0 = cells["m0_install"], cells["m0"]
                self.assertTrue(install.startswith("#@title 0 · Install"))
                self.assertIn("'mapbiomas-fire-catalog'", install)
                self.assertIn("#subdirectory=network/catalog/development/version_05", install)
                self.assertNotIn("pip", m0)  # installing and connecting are separate cells
                self.assertTrue(m0.startswith("#@title 0 · Connect"))
                self.assertIn("CAMPAIGN = '", m0)
                self.assertIn("GCS_BUCKET = 'mapbiomas-fire'", m0)  # advanced fields live in Connect
                self.assertNotIn("advanced", cells)
                self.assertIn("session = start(CAMPAIGN, language=LANGUAGE, gee_project=GEE_PROJECT", m0)
                self.assertIn("GEE_PROJECT = 'mapbiomas-fire-485203'", m0)
                self.assertNotIn("git\", \"clone", m0)
                self.assertNotIn("set_global_opts(", m0)

    def test_default_campaign_matches_the_notebook_name(self):
        for path in self.campaign_notebooks():
            campaign, country = path.stem.split("_", 2)[:2], path.stem.split("_", 2)[2]
            expected = f"{country}.{campaign[0]}_{campaign[1]}"
            with self.subTest(notebook=path.name):
                self.assertIn(f"CAMPAIGN = '{expected}'", code_cells(path)["m0"])

    def test_no_notebook_points_to_version_04(self):
        for path in self.campaign_notebooks():
            with self.subTest(notebook=path.name):
                self.assertNotIn("development/version_04", path.read_text(encoding="utf-8"))

    def test_generator_output_is_up_to_date(self):
        script = VERSION_DIR / "tools" / "build_notebooks.py"
        result = subprocess.run([sys.executable, "-I", str(script), "--check"],
                                capture_output=True, text=True, env={**os.environ})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

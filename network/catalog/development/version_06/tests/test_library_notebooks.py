"""The library of Colab notebooks: one notebook per step, the same for every campaign."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

VERSION_DIR = Path(__file__).resolve().parents[1]
NOTEBOOKS = VERSION_DIR / "notebooks"
sys.path.insert(0, str(VERSION_DIR / "src"))

from fire_catalog import library  # noqa: E402


def code_cells(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return {cell.get("metadata", {}).get("id"): "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"}


class LibraryNotebooksTest(unittest.TestCase):
    def notebooks(self):
        paths = [NOTEBOOKS / f"{name}.ipynb" for name in library.NAMES]
        for path in paths:
            self.assertTrue(path.exists(), path.name)
        return paths

    def test_heavy_steps_start_from_their_own_cell(self):
        expected = {"01_preparar": ("m1", "m2"), "02_mapear": ("m4", "m5", "m6")}
        for name, steps in expected.items():
            notebook = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
            ids = [cell.get("metadata", {}).get("id") for cell in notebook["cells"]]
            cells = code_cells(NOTEBOOKS / f"{name}.ipynb")
            for step in steps:
                self.assertEqual(ids[ids.index(step) + 1], f"{step}_run", name)
                self.assertIn(f"ui_{step}.run()", cells[f"{step}_run"])

    def test_only_library_notebooks_remain(self):
        names = {p.name for p in NOTEBOOKS.glob("*.ipynb")}
        self.assertEqual(names, {f"{n}.ipynb" for n in library.NAMES} | {"validate_gcs_export.ipynb"})

    def test_cell_0_is_the_same_form_everywhere(self):
        forms = set()
        for path in self.notebooks():
            with self.subTest(notebook=path.name):
                cells = code_cells(path)
                install, m0 = cells["m0_install"], cells["m0"]
                self.assertNotIn("advanced", cells)
                self.assertTrue(install.startswith("#@title 0 · Install the catalog package"))
                self.assertIn("'mapbiomas-fire-catalog'", install)
                self.assertIn("#subdirectory=network/catalog/development/version_06", install)
                self.assertTrue(m0.startswith("#@title 0 · Connect"))
                self.assertIn("{allow-input: true}", m0)
                self.assertIn("CAMPAIGN_FOLDER = ''", m0)
                self.assertIn("campaigns_source=CAMPAIGNS_SOURCE", m0)
                self.assertIn('Run "0 · Install the catalog package" first', m0)
                self.assertNotIn("pip", m0)
                self.assertNotIn("set_global_opts(", m0)
                forms.add(install + m0)
        self.assertEqual(len(forms), 1)

    def test_step_cells_take_years_from_the_campaign(self):
        for path in self.notebooks():
            for cell_id, source in code_cells(path).items():
                if cell_id in ("m0", "m0_install"):
                    continue
                with self.subTest(notebook=path.name, cell=cell_id):
                    self.assertNotIn("years=[", source)

    def test_every_module_has_a_home(self):
        text = "".join(src for path in self.notebooks() for src in code_cells(path).values())
        for call in ("run_panel(", "run_m1(", "run_m2(years=", 'show_gee_steps(["m3"])', 'show_gee_steps(["ft00", "filters"])', 'show_gee_steps(["m8", "m9"])', "show_sample_inventory()",
                     "run_m4()", "run_m5(", "run_m6()", "run_m7_ui()", "run_m8_ui()", "run_m9_ui()",
                     "run_new_campaign()"):
            with self.subTest(call=call):
                self.assertIn(call, text)

    def test_navigation_links_point_to_existing_notebooks(self):
        for name in library.NAMES:
            previous, following = library.neighbours(name)
            for other in (previous, following):
                if other:
                    self.assertIn(other, library.NAMES)
        self.assertEqual(library.NAMES, ("01_preparar", "02_mapear", "03_revisar_publicar", "90_nova_campanha"))
        self.assertEqual(library.neighbours("01_preparar"), (None, "02_mapear"))
        self.assertEqual(library.neighbours("03_revisar_publicar"), ("02_mapear", None))
        self.assertTrue(library.colab_url("02_mapear.ipynb").endswith("/version_06/notebooks/02_mapear.ipynb"))

    def test_the_panel_opens_every_pipeline_notebook(self):
        for name in library.NAMES:
            notebook = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
            ids = [cell.get("metadata", {}).get("id") for cell in notebook["cells"]]
            with self.subTest(notebook=name):
                if name.startswith("9"):
                    self.assertNotIn("panel", ids)
                else:
                    self.assertEqual(ids[ids.index("m0") + 1: ids.index("m0") + 3], ["panel_md", "panel"])

    def test_no_notebook_points_to_an_old_version(self):
        for path in self.notebooks():
            text = path.read_text(encoding="utf-8")
            with self.subTest(notebook=path.name):
                self.assertNotIn("development/version_04", text)
                self.assertNotIn("development/version_05", text)

    def test_generator_output_is_up_to_date(self):
        script = VERSION_DIR / "tools" / "build_notebooks.py"
        result = subprocess.run([sys.executable, "-I", str(script), "--check"],
                                capture_output=True, text=True, env={**os.environ})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

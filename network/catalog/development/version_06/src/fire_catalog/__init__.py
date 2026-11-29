"""MapBiomas Fire Catalog: burned-area mapping pipeline (M0-M9) for any campaign.

Colab usage (cell 0 of the catalog notebooks):

    from fire_catalog.start import start
    session = start("peru.monitor_01", language="Español", gee_project="my-gee-project")

The pipeline modules (``M0_auth_config``, ``M1_export_ui``...) keep their flat
names, as in version_04: importing ``fire_catalog`` puts ``fire_catalog/core``
on ``sys.path`` so ``from M1_export_ui import run_ui`` keeps working in the
notebooks.
"""
import os
import sys
from importlib.metadata import PackageNotFoundError, version

CORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "core")

if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)

try:
    __version__ = version("mapbiomas-fire-catalog")
except PackageNotFoundError:  # running from the repository source
    __version__ = "0+local"

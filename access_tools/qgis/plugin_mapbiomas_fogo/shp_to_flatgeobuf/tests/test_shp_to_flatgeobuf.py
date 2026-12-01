import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
from shapely.geometry import Point

import shp_to_flatgeobuf as tool


class ShpToFlatGeobufTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.shp = self.dir / "points.shp"
        gpd.GeoDataFrame({"id": [1, 2]}, geometry=[Point(-50, -10), Point(-51, -11)], crs="EPSG:4326").to_file(self.shp)

    def tearDown(self):
        self.tmp.cleanup()

    def test_converts_and_keeps_data(self):
        out = tool.convert(self.shp, self.dir / "out")
        gdf = gpd.read_file(out)
        self.assertEqual(out.suffix, ".fgb")
        self.assertEqual(list(gdf["id"]), [1, 2])
        self.assertEqual(gdf.crs.to_epsg(), 4326)

    def test_reproject(self):
        out = tool.convert(self.shp, self.dir / "out", crs="EPSG:5880")
        self.assertEqual(gpd.read_file(out).crs.to_epsg(), 5880)

    def test_refuses_overwrite(self):
        tool.convert(self.shp, self.dir / "out")
        with self.assertRaises(FileExistsError):
            tool.convert(self.shp, self.dir / "out")
        tool.convert(self.shp, self.dir / "out", overwrite=True)

    def test_folder_search(self):
        self.assertEqual(tool.find_shapefiles(self.dir), [self.shp])


if __name__ == "__main__":
    unittest.main()

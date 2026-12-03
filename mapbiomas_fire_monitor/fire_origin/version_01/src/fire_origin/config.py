"""Configuration of one run: window of months, parameters and every GCS/GEE path of the version."""
from dataclasses import dataclass

from .months import month_range


@dataclass
class Config:
    # --- what to process (inclusive)
    start_year: int = 2026
    start_month: int = 10
    end_year: int = 2026
    end_month: int = 10
    last_month: tuple = (2026, 11)          # last month with hotspots available

    # --- version and projects
    version: str = "v1"
    bucket: str = "mapbiomas-fire"
    gee_project: str = "mapbiomas-fire-485203"

    # --- ST-DBSCAN: two hotspots are neighbours up to eps_spatial degrees and eps_temporal hours
    eps_spatial: float = 0.02               # ~2.2 km
    eps_temporal: int = 48                  # hours
    min_samples: int = 2                    # hotspots (counting itself) to form an event
    date_field: str = "DataHora"

    # --- step 1
    overwrite_step1: bool = False           # True: export again even if the CSV already exists
    poll_seconds: int = 120                 # seconds between GEE task status checks

    # --- trajectory search around the scar month: backwards first, then forwards
    search_order: tuple = (0, -1, -2, -3, 1, 2, 3)

    # --- inputs
    hotspots_asset: str = "projects/{project}/assets/DATABASE/monthly-focus-sul-america"
    burned_asset_col: str = "projects/mapbiomas-public/assets/brazil/fire/monitor/mapbiomas_fire_monthly_burned_v1"
    biomes_asset: str = "projects/ee-ipam/assets/IBGE/IBGE_Biomas"
    gee_workspace: str = "projects/mapbiomas-workspace/FOGO/MONITORAMENTO"

    # ------------------------------------------------------------------ derived paths
    @property
    def gcs_root(self):
        return f"gs://{self.bucket}/monitor/fire_origin/{self.version}"

    @property
    def gcs_hotspots(self):
        return f"{self.gcs_root}/01_hotspots"

    @property
    def gcs_events(self):
        return f"{self.gcs_root}/02_events"

    @property
    def gcs_raster(self):
        return f"{self.gcs_root}/03_trajectory_raster"

    @property
    def gcs_changed_months(self):
        return f"{self.gcs_events}/_changed_months.json"

    @property
    def gee_hotspots_asset(self):
        return self.hotspots_asset.format(project=self.gee_project)

    @property
    def gee_root(self):
        return f"{self.gee_workspace}/fire_origin_{self.version}"

    @property
    def gee_events_folder(self):
        return f"{self.gee_root}/fire_events"

    @property
    def gee_raster_collection(self):
        return f"{self.gee_root}/trajectory_fire_hotspots_events"

    @property
    def gee_product_collection(self):
        return f"{self.gee_root}/burned_area_trajectory_and_origin"

    # ------------------------------------------------------------------ helpers
    def months(self):
        """[(year, month), ...] of the window."""
        return month_range(self.start_year, self.start_month, self.end_year, self.end_month)

    def with_window(self, start_year, start_month, end_year, end_month):
        """Copy of this config with the window (start, end) given, with the end limited to last_month."""
        end = min((end_year, end_month), tuple(self.last_month))
        start = min((start_year, start_month), end)
        return Config(**{**self.__dict__, "start_year": start[0], "start_month": start[1], "end_year": end[0], "end_month": end[1]})

    def for_year(self, year):
        """Copy of this config whose window is January to December of `year` (to last_month in the last year)."""
        last_year, last_m = self.last_month
        end_m = last_m if year == last_year else 12
        return Config(**{**self.__dict__, "start_year": year, "start_month": 1, "end_year": year, "end_month": end_m})

    def region(self):
        """Export region of the final product (Brazilian biomes)."""
        import ee
        return ee.FeatureCollection(self.biomes_asset).geometry()

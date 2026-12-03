"""Offline tests for the From / to / All years bar of the M1, M2 and M5 wizards."""

import os
import sys
import unittest
from unittest import mock

CORE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src', 'fire_catalog', 'core'))
sys.path.insert(0, CORE)

import M0_auth_config  # noqa: E402
import M_wizard  # noqa: E402
from M_wizard import YearRange, default_years, sensor_year_bounds  # noqa: E402


class SensorBoundsTests(unittest.TestCase):
    def test_landsat_starts_in_1985_and_sentinel2_in_2019(self):
        self.assertEqual(sensor_year_bounds('landsat')[0], 1985)
        self.assertEqual(sensor_year_bounds('sentinel2')[0], 2019)

    def test_several_sensors_use_the_earliest(self):
        self.assertEqual(sensor_year_bounds(['sentinel2', 'landsat'])[0], 1985)


class DefaultYearsTests(unittest.TestCase):
    def test_campaign_years_when_the_cell_gives_none(self):
        with mock.patch.object(M0_auth_config, 'CONFIG', {'campaign_years': [2018, 2019, 2020]}):
            self.assertEqual(default_years(None, bounds=(2019, 2026)), [2019, 2020])

    def test_last_two_years_without_campaign(self):
        with mock.patch.object(M0_auth_config, 'CONFIG', {}):
            self.assertEqual(default_years(None, bounds=(1985, 2026)), [2025, 2026])

    def test_years_from_the_cell_win(self):
        with mock.patch.object(M0_auth_config, 'GLOBAL_OPTS', {'SENSOR': ['landsat']}):
            self.assertEqual(default_years([2000, 1999], bounds=(1985, 2026)), [1999, 2000])


class YearRangeTests(unittest.TestCase):
    def test_range_and_all_years(self):
        seen = []
        bar = YearRange([2025, 2026], on_change=seen.append, bounds=(2019, 2026))
        self.assertEqual(bar.years, [2025, 2026])
        bar.all.click()
        self.assertEqual(seen[-1], list(range(2019, 2027)))
        self.assertEqual(len(seen), 1)  # one rebuild per click, not one per dropdown

    def test_from_after_to_moves_the_other_end(self):
        seen = []
        bar = YearRange([2020, 2021], on_change=seen.append, bounds=(1985, 2026))
        bar.start.value = 2024
        self.assertEqual(bar.years, [2024])
        bar.end.value = 1990
        self.assertEqual(bar.years, [1990])
        self.assertEqual(seen[-1], [1990])

    def test_years_outside_the_sensor_are_clamped(self):
        bar = YearRange([2010, 2030], bounds=(2019, 2026))
        self.assertEqual((bar.start.value, bar.end.value), (2019, 2026))


if __name__ == '__main__':
    unittest.main()

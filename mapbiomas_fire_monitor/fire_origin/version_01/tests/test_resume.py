"""A rerun skips outputs written after their source (resume after a lost connection)."""
from datetime import datetime, timezone

from fire_origin import gee


def test_parse_time_handles_gee_and_gcs_formats():
    a = gee._parse_time("2026-12-02T18:00:00.123456789Z")
    b = gee._parse_time("2026-12-02T18:00:00.123Z")
    c = gee._parse_time(datetime(2026, 12, 2, 18, 0, 0))
    assert a == b == c == datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)


def test_up_to_date():
    old, new = gee._parse_time("2026-12-01T00:00:00Z"), gee._parse_time("2026-12-02T00:00:00Z")
    assert gee.up_to_date(new, old) and not gee.up_to_date(old, new)
    assert not gee.up_to_date(None, old) and not gee.up_to_date(new, None)


def test_gcs_time_missing_file():
    class FS:
        def info(self, path):
            raise FileNotFoundError(path)
    assert gee.gcs_time(FS(), "x") is None


def test_steps_use_only_the_chosen_period(monkeypatch):
    from fire_origin.config import Config
    monkeypatch.setattr(gee, "read_changed_months", lambda cfg: {(2026, 1), (2026, 2)})
    cfg = Config().with_window(2023, 7, 2023, 12)
    assert gee.months_to_redo(cfg) == [(2023, m) for m in range(7, 13)]

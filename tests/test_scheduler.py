import datetime as dt
import json

from smartcine import scheduler


class FakeStore:
    def __init__(self, at=None):
        self.v = json.dumps({"at": at}) if at else None

    def get_meta(self, k):
        return self.v


def test_first_run_is_due():
    assert scheduler.is_due(FakeStore(), dt.datetime(2026, 12, 7, 10))


def test_not_due_mid_month_after_refresh():
    assert not scheduler.is_due(FakeStore("2026-12-01T09:00:00"), dt.datetime(2026, 12, 15, 10))


def test_due_at_month_end_evening():
    s = FakeStore("2026-12-01T09:00:00")
    assert not scheduler.is_due(s, dt.datetime(2026, 12, 31, 17, 59))
    assert scheduler.is_due(s, dt.datetime(2026, 12, 31, 18, 0))
    assert not scheduler.is_due(FakeStore("2026-12-31T18:05:00"), dt.datetime(2026, 12, 31, 23, 0))


def test_catch_up_when_month_end_was_missed():
    assert scheduler.is_due(FakeStore("2026-11-10T09:00:00"), dt.datetime(2026, 12, 2, 8))


def test_february_and_leap_years():
    assert scheduler.is_due(FakeStore("2028-02-01T00:00:00"), dt.datetime(2028, 2, 29, 19))
    assert not scheduler.is_due(FakeStore("2027-02-01T00:00:00"), dt.datetime(2027, 2, 27, 19))

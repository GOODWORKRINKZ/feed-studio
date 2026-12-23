"""Профиль канала: расписание настраивается и считается правильно."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from feedstudio import profile

ROOT = Path(__file__).resolve().parent.parent


def test_robbox_profile_loads_and_slots_are_in_order():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    assert prof.id == "robbox"
    # суббота 19.12.2026 10:00 UTC = 11:00 UTC+1 — слот этого дня уже наступил
    now = datetime(2026, 12, 19, 10, 0, 1, tzinfo=timezone.utc)
    upcoming = prof.schedule.next_slots(now, 3)
    labels = [(moment.strftime("%a %d.%m %H:%M"), slot.format) for moment, slot in upcoming]
    assert labels == [("Tue 22.12 11:00", "story"), ("Thu 24.12 11:00", "story"), ("Sat 26.12 11:00", "weekly_digest")]
    assert prof.schedule.preview_at(upcoming[0][0]).hour == 8


def test_a_profile_is_named_by_its_file_or_by_its_folder():
    folder = ROOT / "profiles" / "robbox"
    assert profile.load_profile(folder) == profile.load_profile(folder / "profile.json")


def test_bad_slot_is_explained(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"id": "x", "schedule": {"slots": [{"day": "пт", "time": "11:00"}]}}), encoding="utf-8")
    with pytest.raises(profile.ProfileError, match="день"):
        profile.load_profile(path)


def test_fixed_offset_timezone():
    tz = profile.parse_timezone("UTC-03:30")
    assert datetime(2026, 1, 1, tzinfo=tz).utcoffset().total_seconds() == -3.5 * 3600

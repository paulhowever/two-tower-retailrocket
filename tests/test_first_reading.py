"""The report files of the first test reading (version 1) stay as they were written."""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent / "artifacts" / "reports" / "retailrocket"


def test_first_reading_has_not_changed():
    lines = (HERE / "first_reading.sha256").read_text().splitlines()
    assert len(lines) == 11
    for line in lines:
        expected, name = line.split()
        actual = hashlib.sha256((REPORTS / name).read_bytes()).hexdigest()
        assert actual == expected, f"{name} differs from the first reading"

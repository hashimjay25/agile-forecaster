import pandas as pd
import pytest

from agile.config import load_settings, utc


def test_settings():
    settings = load_settings()
    assert settings.paths.raw.is_absolute()
    assert settings.charger.efficiency == 0.9
    assert utc("2026-01-01T01:00+01:00") == pd.Timestamp("2026-01-01T00:00Z")
    with pytest.raises(ValueError, match="timezone"):
        utc("2026-01-01")

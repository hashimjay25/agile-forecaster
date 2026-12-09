import pandas as pd

from agile.config import vat_multipliers


def test_vat_policy_boundaries(settings):
    slots = pd.DatetimeIndex(
        [
            "2026-09-30T22:30Z",
            "2026-09-30T23:00Z",
            "2027-03-31T22:30Z",
            "2027-03-31T23:00Z",
        ]
    )
    assert vat_multipliers(slots, settings).tolist() == [1.05, 1, 1, 1.05]

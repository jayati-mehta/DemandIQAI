"""Boundary checks for inventory planning."""
import pytest

from model import inventory


def test_exact_stock_requires_no_purchase():
    assert inventory(10, 0, 3, 30)["suggested_order"] == 0


def test_uncertainty_and_rounding():
    # Two units of standard deviation over a four-day lead time.
    assert inventory(2.5, 1, 4, 6, z=1.645) == {
        "safety_stock": 4, "reorder_point": 14, "suggested_order": 8
    }


@pytest.mark.parametrize("days", [0, -1])
def test_nonpositive_lead_time(days):
    with pytest.raises(ValueError):
        inventory(10, 1, days, 0)

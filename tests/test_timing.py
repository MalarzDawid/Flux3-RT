import pytest

from flux3_rt.timing import summarize


def test_summarize_with_one_spike():
    stats = summarize([10, 10, 10, 10, 100])

    assert stats["p50"] == pytest.approx(10.0)
    assert stats["mean"] == pytest.approx(28.0)


def test_summarize_rejects_empty_list():
    with pytest.raises(ValueError, match="times_ms is empty"):
        summarize([])
from __future__ import annotations

import pytest

from swift_recover.core import errors
from swift_recover.core.errors import AnalysisCancelled, LimitError, ParseError, cancel_poll


def test_parse_error_carries_the_offset():
    error = ParseError("bad", 0x40)
    assert error.message == "bad" and error.offset == 0x40 and str(error) == "bad (at 0x40)"
    assert str(ParseError("plain")) == "plain" and ParseError("plain").offset is None
    assert issubclass(LimitError, ParseError) and not issubclass(AnalysisCancelled, ParseError)


def test_cancel_poll_without_a_callback_is_none():
    assert cancel_poll(None) is None


def test_cancel_poll_asks_at_most_every_interval(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(errors.time, "monotonic", lambda: now[0])
    asked = []

    def should_cancel():
        asked.append(now[0])
        return now[0] >= 100.3

    tick = cancel_poll(should_cancel, "stop", interval=0.1)
    tick()  # not due yet
    assert asked == []
    now[0] = 100.15
    tick()
    assert asked == [100.15]
    now[0] = 100.2
    tick()  # due only at 100.25
    assert asked == [100.15]
    now[0] = 100.3
    with pytest.raises(AnalysisCancelled, match="stop"):
        tick()

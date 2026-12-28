"""Unit tests for the standardized Plotato deprecation framework."""

from __future__ import annotations

import pytest

import plotato as plt
from plotato import PlotatoDeprecationWarning
from plotato.deprecations import warn_deprecated


def test_exports_and_warning_hierarchy() -> None:
    assert issubclass(PlotatoDeprecationWarning, DeprecationWarning)
    assert plt.PlotatoDeprecationWarning is PlotatoDeprecationWarning
    assert "PlotatoDeprecationWarning" in plt.__all__
    for internal_sym in ("warn_deprecated", "deprecated"):
        assert internal_sym not in plt.__all__


def test_warn_deprecated_with_rosti_messages_enabled() -> None:
    with plt.rc.context(rosti_messages=True):
        with pytest.warns(PlotatoDeprecationWarning) as record:
            warn_deprecated(
                "old_api",
                new="new_api",
                since="0.2",
                remove_in="1.0",
            )

    assert len(record) == 1
    msg = str(record[0].message)
    assert isinstance(record[0].message, DeprecationWarning)
    assert "Rösti" in msg
    assert "'old_api'" in msg
    assert "'new_api'" in msg
    assert "0.2" in msg
    assert "1.0" in msg


def test_warn_deprecated_with_rosti_messages_disabled() -> None:
    with plt.rc.context(rosti_messages=False):
        with pytest.warns(PlotatoDeprecationWarning) as record:
            warn_deprecated(
                "old_api",
                new="new_api",
                since="0.2",
                remove_in="1.0",
            )

    assert len(record) == 1
    msg = str(record[0].message)
    assert "Rösti" not in msg
    assert (
        msg
        == "'old_api' is deprecated since 0.2 and will be removed in 1.0. Use 'new_api' instead."
    )


def test_warn_deprecated_minimal_message() -> None:
    with plt.rc.context(rosti_messages=False):
        with pytest.warns(
            PlotatoDeprecationWarning, match=r"^'legacy_flag' is deprecated\.$"
        ):
            warn_deprecated("legacy_flag")

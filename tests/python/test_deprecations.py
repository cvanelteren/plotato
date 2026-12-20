"""Unit tests for the standardized Plotato deprecation framework."""

from __future__ import annotations

import warnings

import pytest

import plotato as plt
from plotato import PlotatoDeprecationWarning, deprecated, warn_deprecated
from plotato.deprecations import rename_kwarg


def test_exports_and_warning_hierarchy() -> None:
    assert issubclass(PlotatoDeprecationWarning, DeprecationWarning)
    assert plt.PlotatoDeprecationWarning is PlotatoDeprecationWarning
    assert plt.warn_deprecated is warn_deprecated
    assert plt.deprecated is deprecated
    for sym in ("PlotatoDeprecationWarning", "warn_deprecated", "deprecated"):
        assert sym in plt.__all__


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


def test_deprecated_decorator_preserves_metadata_and_warns_on_call() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @deprecated(since="0.3", remove_in="0.5", alternative="modern_fn")
        def legacy_fn(x: int, y: int = 1) -> int:
            """Add two integers."""
            return x + y

    # Decoration itself must not emit a warning.
    assert caught == []
    assert legacy_fn.__name__ == "legacy_fn"
    assert legacy_fn.__doc__ == "Add two integers."
    assert hasattr(legacy_fn, "__wrapped__")

    with plt.rc.context(rosti_messages=False):
        with pytest.warns(PlotatoDeprecationWarning) as record:
            result = legacy_fn(2, y=3)

    assert result == 5
    assert len(record) == 1
    msg = str(record[0].message)
    assert "'legacy_fn'" in msg
    assert "0.3" in msg
    assert "0.5" in msg
    assert "'modern_fn'" in msg
    assert record[0].filename == __file__


def test_deprecated_decorator_custom_name_and_method() -> None:
    class Demo:
        @deprecated(since="0.2", alternative="Demo.new_method", name="Demo.old_method")
        def old_method(self, value: str) -> str:
            """Legacy method."""
            return value.upper()

    obj = Demo()
    assert obj.old_method.__name__ == "old_method"
    assert obj.old_method.__doc__ == "Legacy method."

    with plt.rc.context(rosti_messages=True):
        with pytest.warns(PlotatoDeprecationWarning) as record:
            out = obj.old_method("plotato")

    assert out == "PLOTATO"
    msg = str(record[0].message)
    assert "Rösti" in msg
    assert "'Demo.old_method'" in msg
    assert "'Demo.new_method'" in msg
    assert "0.2" in msg


def test_rename_kwarg_warns_and_forwards_value() -> None:
    def helper(**kwargs: object) -> tuple[object, dict[str, object]]:
        val = rename_kwarg("lw_old", "linewidth", kwargs, since="0.2", remove_in="1.0")
        return val, kwargs

    with plt.rc.context(rosti_messages=False):
        with pytest.warns(PlotatoDeprecationWarning) as record:
            val, remaining = helper(lw_old=2.5, color="navy")

    assert val == 2.5
    assert "lw_old" not in remaining
    assert remaining["linewidth"] == 2.5
    assert remaining["color"] == "navy"
    assert len(record) == 1
    msg = str(record[0].message)
    assert "'lw_old'" in msg
    assert "'linewidth'" in msg
    assert "0.2" in msg
    assert "1.0" in msg
    assert record[0].filename == __file__


def test_rename_kwarg_handles_none_and_new_without_warning() -> None:
    kw_none: dict[str, object] = {"old_arg": None}
    with pytest.warns(PlotatoDeprecationWarning):
        val = rename_kwarg("old_arg", "new_arg", kw_none)
    assert val is None
    assert "old_arg" not in kw_none
    assert "new_arg" in kw_none and kw_none["new_arg"] is None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kw_new: dict[str, object] = {"new_arg": 7}
        assert rename_kwarg("old_arg", "new_arg", kw_new) == 7
        kw_empty: dict[str, object] = {}
        assert rename_kwarg("old_arg", "new_arg", kw_empty) is None
    assert caught == []


def test_rename_kwarg_raises_type_error_on_conflict() -> None:
    kw: dict[str, object] = {"old_arg": 1, "new_arg": 2}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError, match="old_arg.*new_arg"):
            rename_kwarg("old_arg", "new_arg", kw, since="0.2")
    assert caught == []
    assert kw == {"old_arg": 1, "new_arg": 2}

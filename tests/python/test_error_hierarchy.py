"""Tests for Plotato's backward-compatible exception hierarchy and PyO3 error bridge."""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import plotato as plt
import pytest
from plotato import _plotato, errors

ALL_ERROR_CLASSES: tuple[type[BaseException], ...] = (
    errors.PlotatoError,
    errors.PlotatoSpecError,
    errors.PlotatoDataError,
    errors.PlotatoLayoutError,
    errors.PlotatoBackendError,
    errors.PlotatoExportError,
    errors.PlotatoIOError,
    errors.PlotatoFileNotFoundError,
    errors.PlotatoPluginError,
    errors.PlotatoDependencyError,
)


@pytest.mark.parametrize(
    ("exc_cls", "expected_parents"),
    [
        (errors.PlotatoError, (Exception,)),
        (errors.PlotatoSpecError, (errors.PlotatoError, ValueError)),
        (errors.PlotatoDataError, (errors.PlotatoError, ValueError)),
        (errors.PlotatoLayoutError, (errors.PlotatoError, RuntimeError)),
        (errors.PlotatoBackendError, (errors.PlotatoError, RuntimeError)),
        (
            errors.PlotatoExportError,
            (errors.PlotatoBackendError, errors.PlotatoError, RuntimeError),
        ),
        (errors.PlotatoIOError, (errors.PlotatoError, OSError)),
        (
            errors.PlotatoFileNotFoundError,
            (errors.PlotatoIOError, errors.PlotatoError, FileNotFoundError, OSError),
        ),
        (errors.PlotatoPluginError, (errors.PlotatoError, RuntimeError)),
        (errors.PlotatoDependencyError, (errors.PlotatoError, ImportError)),
    ],
)
def test_error_hierarchy_mro_and_isinstance(
    exc_cls: type[BaseException],
    expected_parents: tuple[type[BaseException], ...],
) -> None:
    """Every Plotato exception subclasses both PlotatoError and its stdlib parent."""
    msg = f"synthetic {exc_cls.__name__} failure"
    err = exc_cls(msg)
    assert str(err) == msg
    for parent in expected_parents:
        assert issubclass(exc_cls, parent)
        assert isinstance(err, parent)


def test_top_level_lazy_reexports_and_submodule() -> None:
    """All 10 error classes and `plotato.errors` are lazily exported on `plotato`."""
    assert isinstance(plt.errors, types.ModuleType)
    assert plt.errors is errors
    assert "errors" in plt.__all__
    for cls in ALL_ERROR_CLASSES:
        name = cls.__name__
        assert name in errors.__all__
        assert name in plt.__all__
        assert getattr(plt, name) is cls


def test_disjoint_branch_semantics() -> None:
    """Spec/data errors are ValueError, backend/layout are RuntimeError, IO is OSError."""
    assert not issubclass(plt.PlotatoSpecError, RuntimeError)
    assert not issubclass(plt.PlotatoDataError, RuntimeError)
    assert not issubclass(plt.PlotatoBackendError, ValueError)
    assert not issubclass(plt.PlotatoLayoutError, ValueError)
    assert not issubclass(plt.PlotatoIOError, ValueError)
    assert not issubclass(plt.PlotatoIOError, RuntimeError)
    assert not issubclass(plt.PlotatoDependencyError, ValueError)


def test_pyo3_display_list_invalid_json_raises_spec_error() -> None:
    """Invalid DisplayList JSON propagates as PlotatoSpecError, PlotatoError, and ValueError."""
    fig, ax = plt.subplots()
    with pytest.raises(plt.PlotatoSpecError, match="invalid DisplayList JSON") as info:
        fig._handle.add_display_list_json(ax._id, "{not valid json")
    assert isinstance(info.value, plt.PlotatoSpecError)
    assert isinstance(info.value, plt.PlotatoError)
    assert isinstance(info.value, ValueError)


def test_pyo3_display_list_validation_error_raises_spec_error() -> None:
    """Unbalanced DisplayList PopClip raises PlotatoSpecError / PlotatoError / ValueError."""
    fig, ax = plt.subplots()
    bad_json = json.dumps({"commands": ["PopClip"]})
    with pytest.raises(plt.PlotatoSpecError, match="PopClip") as info:
        fig._handle.add_display_list_json(ax._id, bad_json)
    assert isinstance(info.value, plt.PlotatoError)
    assert isinstance(info.value, ValueError)


def test_pyo3_display_list_invalid_space_and_raster_errors() -> None:
    """Invalid coordinate space -> PlotatoSpecError; bad raster shape -> PlotatoDataError."""
    fig, ax = plt.subplots()
    valid_rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    with pytest.raises(plt.PlotatoSpecError, match="unknown coordinate space") as info:
        fig._handle.add_display_list_raster(
            ax._id, 0.0, 0.0, 1.0, 1.0, valid_rgba, space="invalid_space"
        )
    assert isinstance(info.value, plt.PlotatoError)
    assert isinstance(info.value, ValueError)

    bad_channels = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(plt.PlotatoDataError, match=r"\(H, W, 4\)") as data_info:
        fig._handle.add_display_list_raster(ax._id, 0.0, 0.0, 1.0, 1.0, bad_channels)
    assert isinstance(data_info.value, plt.PlotatoError)
    assert isinstance(data_info.value, ValueError)


def test_pyo3_palette_and_journal_spec_errors() -> None:
    """Unknown curated palette or journal preset raises PlotatoSpecError + ValueError."""
    with pytest.raises(plt.PlotatoSpecError, match="unknown curated palette") as p_info:
        _plotato.palette_info("definitely_nonexistent_palette_xyz")
    assert isinstance(p_info.value, plt.PlotatoError)
    assert isinstance(p_info.value, ValueError)

    with pytest.raises(plt.PlotatoSpecError, match="unknown journal preset") as j_info:
        _plotato.journal_preset_info("definitely_nonexistent_journal_xyz")
    assert isinstance(j_info.value, plt.PlotatoError)
    assert isinstance(j_info.value, ValueError)


def test_pyo3_hillshade_data_and_spec_errors() -> None:
    """Shape mismatch raises PlotatoDataError; invalid blend mode raises PlotatoSpecError."""
    base_rgba = np.full((6, 6, 4), 128, dtype=np.uint8)
    wrong_intensity = np.full((5, 6), 0.5, dtype=np.float64)
    with pytest.raises(plt.PlotatoDataError, match="intensity shape") as d_info:
        _plotato.blend_hillshade_rgba_py(base_rgba, wrong_intensity)
    assert isinstance(d_info.value, plt.PlotatoError)
    assert isinstance(d_info.value, ValueError)

    good_intensity = np.full((6, 6), 0.5, dtype=np.float64)
    with pytest.raises(plt.PlotatoSpecError, match="unknown blend_mode") as s_info:
        _plotato.blend_hillshade_rgba_py(base_rgba, good_intensity, blend_mode="bogus")
    assert isinstance(s_info.value, plt.PlotatoError)
    assert isinstance(s_info.value, ValueError)


def test_pyo3_animation_spec_and_format_errors(tmp_path: Path) -> None:
    """Animation PlotatoError maps invalid args/formats to PlotatoSpecError + ValueError."""
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0, 2.0, 3.0], [0.2, 0.8, 0.5, 1.1])

    with pytest.raises(plt.PlotatoSpecError, match="fps must be") as fps_info:
        _plotato.encode_animation_apng([fig._handle], dpi=72.0, fps=-1.0)
    assert isinstance(fps_info.value, plt.PlotatoError)
    assert isinstance(fps_info.value, ValueError)

    bad_path = tmp_path / "unsupported_movie.xyz"
    with pytest.raises(plt.PlotatoSpecError) as fmt_info:
        _plotato.save_animation_native([fig._handle], str(bad_path), dpi=72.0, fps=10.0)
    assert isinstance(fmt_info.value, plt.PlotatoError)
    assert isinstance(fmt_info.value, ValueError)


def test_pyo3_animation_missing_ffmpeg_raises_export_error(tmp_path: Path) -> None:
    """Missing ffmpeg binary propagates as PlotatoExportError / PlotatoBackendError / RuntimeError."""
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0, 2.0, 3.0], [0.2, 0.8, 0.5, 1.1])
    out_mp4 = tmp_path / "missing_ffmpeg_test.mp4"
    with pytest.raises(plt.PlotatoExportError) as info:
        _plotato.save_animation_native(
            [fig._handle],
            str(out_mp4),
            dpi=72.0,
            fps=10.0,
            ffmpeg_bin="/nonexistent/plotato-ffmpeg-binary-xyz",
        )
    assert isinstance(info.value, plt.PlotatoBackendError)
    assert isinstance(info.value, plt.PlotatoError)
    assert isinstance(info.value, RuntimeError)

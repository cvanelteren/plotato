"""Volcano, forest, Q-Q, and Bland-Altman statistical plot methods for Plotato Axes."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike, ColorLike, ColorSequence, GuidePlacement, LabelLike
from ._axes_helpers import (
    _coerce_single_color,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesStatsClinicalMixin(_MixinBase):
    """Volcano, forest, Q-Q, and Bland-Altman statistical plot methods for Plotato Axes."""

    def volcano(
        self,
        log2fc: Any,
        pvalues: ArrayLike,
        labels: LabelLike | None = None,
        *,
        fc_thresh: float = 1.0,
        p_thresh: float = 0.05,
        top_n_labels: int = 10,
        up_color: Any = None,
        down_color: Any = None,
        ns_color: Any = None,
        marker_size: float = 22.0,
        ns_marker_size: float = 14.0,
        alpha: float = 0.88,
        ns_alpha: float = 0.50,
        show_thresholds: bool = True,
        label_fontsize: float = 7.5,
        up_label: str = "Up",
        down_label: str = "Down",
        ns_label: str = "NS",
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Axes:
        r"""Draw a differential-expression volcano plot (``log2fc`` vs ``-log10(pvalues)``).

        Classifies features into up-regulated, down-regulated, and
        non-significant populations using ``fc_thresh`` and ``p_thresh``, draws
        optional threshold guidelines, and annotates the top significant hits.

        Parameters
        ----------
        log2fc : 1D array-like
            Log2 fold-change values for each feature/gene (length ``N``).
        pvalues : 1D array-like
            Raw or adjusted statistical p-values in ``(0, 1]`` matching
            ``log2fc`` (plotted as ``-log10(p)`` along the y-axis).
        labels : sequence of str or None, optional
            Optional gene/feature names of length ``N`` used to label the top
            ``top_n_labels`` significant points.
        fc_thresh : float, default 1.0
            Absolute log2 fold-change cutoff separating significant up/down
            features from background.
        p_thresh : float, default 0.05
            Statistical p-value threshold separating significant hits from
            non-significant points.
        top_n_labels : int, default 10
            Maximum number of top significant hits to annotate with text labels
            when ``labels`` is supplied.
        up_color : str or None, optional
            Marker color for significantly up-regulated features (``log2fc >= fc_thresh``
            and ``p <= p_thresh``).
        down_color : str or None, optional
            Marker color for significantly down-regulated features (``log2fc <= -fc_thresh``
            and ``p <= p_thresh``).
        ns_color : str or None, optional
            Marker color for non-significant background features.
        marker_size : float, default 22.0
            Marker area in points squared for significant up/down points.
        ns_marker_size : float, default 14.0
            Marker area in points squared for non-significant points.
        alpha : float, default 0.88
            Opacity of significant points in ``[0, 1]``.
        ns_alpha : float, default 0.50
            Opacity of non-significant background points in ``[0, 1]``.
        show_thresholds : bool, default True
            Whether to draw dashed vertical ``+/- fc_thresh`` and horizontal
            ``-log10(p_thresh)`` cutoff lines.
        label_fontsize : float, default 7.5
            Font size in points for annotated hit labels.
        up_label : str, default 'Up'
            Legend label for the up-regulated group.
        down_label : str, default 'Down'
            Legend label for the down-regulated group.
        ns_label : str, default 'NS'
            Legend label for the non-significant group.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> n = 220
        >>> log2fc = rng.normal(0.0, 1.3, size=n)
        >>> pvals = np.clip(10.0 ** (-np.abs(log2fc) * rng.uniform(0.6, 2.2, size=n)), 1e-12, 1.0)
        >>> genes = [f"GENE{i:03d}" for i in range(n)]
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.2)
        >>> ax.volcano(log2fc, pvals, labels=genes, fc_thresh=1.0, p_thresh=0.05, top_n_labels=6, legend="ur")
        >>> ax.format(xlabel="Log2 fold change ($\\log_2 \\mathrm{FC}$)", ylabel="Significance ($-\\log_{10} p$)")
        >>> fig.save("ax_volcano_rnaseq.svg")
        """
        lbl_list = [str(s) for s in labels] if labels is not None else None
        self._handle.add_volcano(
            self._id,
            log2fc,
            pvalues,
            labels=lbl_list,
            fc_thresh=float(fc_thresh),
            p_thresh=float(p_thresh),
            top_n_labels=int(top_n_labels),
            up_color=_coerce_single_color(up_color),
            down_color=_coerce_single_color(down_color),
            ns_color=_coerce_single_color(ns_color),
            marker_size=float(marker_size),
            ns_marker_size=float(ns_marker_size),
            alpha=float(alpha),
            ns_alpha=float(ns_alpha),
            show_thresholds=bool(show_thresholds),
            label_fontsize=float(label_fontsize),
            up_label=str(up_label),
            down_label=str(down_label),
            ns_label=str(ns_label),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return cast("Axes", self)

    def forest(
        self,
        labels: LabelLike,
        estimates: Any,
        ci_low: Any,
        ci_high: Any,
        *,
        weights: ArrayLike | None = None,
        is_summary: Any = None,
        null_value: float = 0.0,
        show_null_line: bool = True,
        show_ci_text: bool = True,
        decimals: int = 2,
        show_pooled: bool = False,
        pooled_label: str = "Overall",
        pooled_override: tuple[float, float, float] | None = None,
        color: ColorLike | ColorSequence | None = None,
        summary_color: Any = None,
        min_marker_size: float = 24.0,
        max_marker_size: float = 120.0,
        whisker_linewidth: float = 1.3,
        capsize: float = 3.0,
        fontsize: float = 8.0,
        xlabel: str | None = None,
    ) -> Axes:
        r"""Draw a meta-analysis / effect-size forest plot with CI whiskers and weight-scaled squares.

        Plots study point estimates with horizontal confidence interval whiskers,
        a vertical null-effect reference line, optional right-margin numeric
        ``estimate [ci_low, ci_high]`` annotations, and an optional
        inverse-variance pooled summary diamond.

        Parameters
        ----------
        labels : sequence of str
            Ordered study, subgroup, or model names listed along the y-axis
            (length ``N``).
        estimates : 1D array-like
            Point effect estimates for each row (length ``N``).
        ci_low : 1D array-like
            Lower confidence interval bounds for each row (length ``N``).
        ci_high : 1D array-like
            Upper confidence interval bounds for each row (length ``N``).
        weights : 1D array-like or None, optional
            Optional positive study weights scaling square marker areas between
            ``min_marker_size`` and ``max_marker_size``.
        is_summary : sequence of bool or None, optional
            Boolean mask marking specific rows as summary diamonds rather than
            individual study squares.
        null_value : float, default 0.0
            Vertical no-effect reference value (e.g. ``0.0`` for mean
            differences or log-odds; ``1.0`` for hazard/odds ratios).
        show_null_line : bool, default True
            Whether to draw the dashed vertical line at ``null_value``.
        show_ci_text : bool, default True
            Whether to annotate numeric ``est [lo, hi]`` text to the right of
            each whisker.
        decimals : int, default 2
            Number of decimal places formatted in right-side CI annotations.
        show_pooled : bool, default False
            If ``True``, compute and append an inverse-variance pooled summary
            row rendered as a diamond.
        pooled_label : str, default 'Overall'
            Row label for the pooled summary diamond when ``show_pooled=True``.
        pooled_override : tuple of (float, float, float) or None, optional
            Optional explicit ``(est, ci_low, ci_high)`` tuple overriding the
            automatic inverse-variance pooled calculation.
        color : str or None, optional
            Fill and whisker color for individual study rows.
        summary_color : str or None, optional
            Fill and stroke color string for summary diamond rows in the forest plot.
        min_marker_size : float, default 24.0
            Minimum square marker area in points squared when scaling by
            ``weights``.
        max_marker_size : float, default 120.0
            Maximum square marker area in points squared when scaling by
            ``weights``.
        whisker_linewidth : float, default 1.3
            Stroke width in points for confidence-interval whiskers.
        capsize : float, default 3.0
            Half-height in points of vertical whisker end caps.
        fontsize : float, default 8.0
            Font size in points for study labels and CI text annotations.
        xlabel : str or None, optional
            Optional horizontal axis label (e.g. ``'Hazard ratio (HR)'``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> studies = ["Trial 2019", "Trial 2020", "Trial 2021", "Trial 2023", "Trial 2024"]
        >>> est = [0.35, 0.52, 0.28, 0.64, 0.48]
        >>> lo = [0.08, 0.24, -0.04, 0.36, 0.22]
        >>> hi = [0.62, 0.80, 0.60, 0.92, 0.74]
        >>> weights = [18.0, 24.0, 14.0, 26.0, 22.0]
        >>> fig, ax = plt.subplots(refwidth=4.8, refheight=3.0)
        >>> ax.forest(studies, est, lo, hi, weights=weights, show_pooled=True, xlabel="Effect size ($d$)")
        >>> ax.format(title="Meta-Analysis Forest Plot")
        >>> fig.save("ax_forest_meta.svg")
        """
        lbl_list = [str(s) for s in labels]
        summary_flags = (
            [bool(v) for v in is_summary] if is_summary is not None else None
        )
        pooled_tup = (
            (
                float(pooled_override[0]),
                float(pooled_override[1]),
                float(pooled_override[2]),
            )
            if pooled_override is not None
            else None
        )
        self._handle.add_forest(
            self._id,
            lbl_list,
            estimates,
            ci_low,
            ci_high,
            weights=weights,
            is_summary=summary_flags,
            null_value=float(null_value),
            show_null_line=bool(show_null_line),
            show_ci_text=bool(show_ci_text),
            decimals=int(decimals),
            show_pooled=bool(show_pooled),
            pooled_label=str(pooled_label),
            pooled_override=pooled_tup,
            color=_coerce_single_color(color),
            summary_color=_coerce_single_color(summary_color),
            min_marker_size=float(min_marker_size),
            max_marker_size=float(max_marker_size),
            whisker_linewidth=float(whisker_linewidth),
            capsize=float(capsize),
            fontsize=float(fontsize),
            xlabel=str(xlabel) if xlabel is not None else None,
        )
        return cast("Axes", self)

    def qqplot(
        self,
        samples: ArrayLike,
        *,
        quartile_line: bool = True,
        show_ci: bool = True,
        ci_level: float = 0.95,
        point_color: Any = None,
        line_color: Any = None,
        band_color: Any = None,
        marker_size: float = 20.0,
        linewidth: float = 1.4,
        alpha: float = 0.82,
        band_alpha: float = 0.18,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Axes:
        r"""Draw a Normal Q-Q plot with reference line and pointwise confidence envelope.

        Plots empirical order statistics of ``samples`` against theoretical
        standard Normal quantiles ``z`` to diagnose skewness, kurtosis, and
        heavy tails.

        Parameters
        ----------
        samples : 1D array-like
            Empirical sample observations (flattened internally; non-finite
            values are ignored).
        quartile_line : bool, default True
            If ``True``, fit the reference line through the empirical/theoretical
            first and third quartiles (Q1, Q3); if ``False``, fit via ordinary
            least squares.
        show_ci : bool, default True
            Whether to shade the pointwise Normal order-statistic confidence
            envelope around the reference line.
        ci_level : float, default 0.95
            Two-sided confidence level in ``(0, 1)`` for the shaded envelope.
        point_color : str or None, optional
            Scatter marker color for empirical quantile points.
        line_color : str or None, optional
            Stroke color for the reference quantile line.
        band_color : str or None, optional
            Fill color for the confidence envelope polygon.
        marker_size : float, default 20.0
            Marker area in points squared for quantile scatter points.
        linewidth : float, default 1.4
            Stroke width in points for the reference line.
        alpha : float, default 0.82
            Opacity of the quantile scatter markers in ``[0, 1]``.
        band_alpha : float, default 0.18
            Opacity of the shaded confidence band in ``[0, 1]``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ul'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(31)
        >>> residuals = rng.standard_t(df=8, size=140)
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.2)
        >>> ax.qqplot(residuals, quartile_line=True, show_ci=True, ci_level=0.95, legend="ul")
        >>> ax.format(xlabel="Theoretical quantile ($z$)", ylabel="Sample quantile ($q$)")
        >>> fig.save("ax_qqplot_residuals.svg")
        """
        self._handle.add_qqplot(
            self._id,
            samples,
            quartile_line=bool(quartile_line),
            show_ci=bool(show_ci),
            ci_level=float(ci_level),
            point_color=_coerce_single_color(point_color),
            line_color=_coerce_single_color(line_color),
            band_color=_coerce_single_color(band_color),
            marker_size=float(marker_size),
            linewidth=float(linewidth),
            alpha=float(alpha),
            band_alpha=float(band_alpha),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return cast("Axes", self)

    def bland_altman(
        self,
        m1: Any,
        m2: Any,
        *,
        loa_sd: float = 1.96,
        show_band: bool = True,
        show_annotations: bool = True,
        decimals: int = 2,
        point_color: Any = None,
        mean_color: Any = None,
        loa_color: Any = None,
        band_color: Any = None,
        marker_size: float = 24.0,
        alpha: float = 0.80,
        band_alpha: float = 0.10,
        fontsize: float = 7.8,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Axes:
        r"""Draw a Bland-Altman method-agreement plot (``(m1 + m2) / 2`` vs ``m1 - m2``).

        Evaluates systematic bias and limits of agreement (``bias +/- loa_sd * SD``)
        between paired measurements from two instruments, assays, or raters.

        Parameters
        ----------
        m1 : 1D array-like
            First set of paired measurements (length ``N``; non-finite pairs
            are dropped jointly with ``m2``).
        m2 : 1D array-like
            Second set of paired measurements matching the length of ``m1``.
        loa_sd : float, default 1.96
            Standard-deviation multiplier defining the upper and lower limits
            of agreement (``1.96`` corresponds to ~95% limits).
        show_band : bool, default True
            Whether to shade the horizontal band between the lower and upper
            limits of agreement.
        show_annotations : bool, default True
            Whether to annotate numeric bias and upper/lower LoA values beside
            their horizontal guide lines.
        decimals : int, default 2
            Number of decimal places formatted in bias/LoA text annotations.
        point_color : str or None, optional
            Marker color for paired difference scatter points.
        mean_color : str or None, optional
            Stroke color for the horizontal mean-bias line.
        loa_color : str or None, optional
            Stroke color for the upper and lower limits-of-agreement lines.
        band_color : str or None, optional
            Fill color for the shaded limits-of-agreement band.
        marker_size : float, default 24.0
            Marker area in points squared for scatter points.
        alpha : float, default 0.80
            Opacity of scatter markers in ``[0, 1]``.
        band_alpha : float, default 0.10
            Opacity of the shaded LoA band in ``[0, 1]``.
        fontsize : float, default 7.8
            Font size in points for bias/LoA labels.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(19)
        >>> reference = rng.uniform(80.0, 160.0, size=70)
        >>> sensor_a = reference + rng.normal(0.0, 3.2, size=70)
        >>> sensor_b = reference + 2.1 + rng.normal(0.0, 3.6, size=70)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
        >>> ax.bland_altman(sensor_a, sensor_b, loa_sd=1.96, show_band=True)
        >>> ax.format(xlabel="Pair mean ($\\bar{x}$, mmHg)", ylabel="Difference ($\\Delta x$, mmHg)")
        >>> fig.save("ax_bland_altman_bp.svg")
        """
        self._handle.add_bland_altman(
            self._id,
            m1,
            m2,
            loa_sd=float(loa_sd),
            show_band=bool(show_band),
            show_annotations=bool(show_annotations),
            decimals=int(decimals),
            point_color=_coerce_single_color(point_color),
            mean_color=_coerce_single_color(mean_color),
            loa_color=_coerce_single_color(loa_color),
            band_color=_coerce_single_color(band_color),
            marker_size=float(marker_size),
            alpha=float(alpha),
            band_alpha=float(band_alpha),
            fontsize=float(fontsize),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return cast("Axes", self)

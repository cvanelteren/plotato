"""Smith, Skew-T, Poincare, quaternary, and broken-axis methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike, ColorLike, ColorSequence, LabelLike, ScaleLike
import numpy as np

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioSciMixin(_MixinBase):
    """Smith, Skew-T, Poincare, quaternary, and broken-axis methods for Plotato Axes."""

    def smith(self, admittance: bool = False, vswr: Any = None, **kwargs: Any) -> Axes:
        """Configure this axes as a Smith chart and render its impedance grid.

        Parameters
        ----------
        admittance : bool, default False
            When ``True``, overlay rotated constant-conductance and
            constant-susceptance admittance circles.
        vswr : float, sequence of float, or None, optional
            Optional constant-VSWR circle value(s) (for example ``[1.5, 2.0, 3.0]``)
            drawn concentrically around the matched center.
        **kwargs : Any
            Grid styling keyword arguments forwarded to
            :func:`plotato.sci_proj.smith_grid`.

        Returns
        -------
        Axes
            This axes configured as a Smith chart.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> f = np.linspace(1.0, 5.0, 40)
        >>> z = 50.0 * (0.8 + 0.4 * f + 1j * (0.9 * f - 1.8 / f))
        >>> fig, ax = plt.subplots(refwidth=3.5)
        >>> ax.smith(admittance=True, vswr=[2.0, 3.0])
        >>> _ = ax.smith_impedance(z, z0=50.0, color="#2563eb")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import smith as _smith

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _smith.smith_grid(self, admittance=admittance, vswr=vswr, **kwargs)

    def smith_impedance(
        self,
        z: ArrayLike,
        z0: float = 50.0,
        freqs: object = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Plot a complex impedance sweep ``z`` normalized by ``z0`` on a Smith chart.

        Parameters
        ----------
        z : array-like of complex
            1D complex load impedance values ``R + jX`` in Ohms (or normalized
            impedances when ``z0=1.0``).
        z0 : float, default 50.0
            Characteristic reference impedance in Ohms used to compute
            reflection coefficients ``Gamma = (z - z0) / (z + z0)``.
        freqs : array-like of float or None, optional
            Optional frequency array matching ``z`` used to annotate frequency
            markers along the locus.
        **kwargs : Any
            Curve styling keyword arguments forwarded to
            :func:`plotato.sci_proj.smith_impedance`.

        Returns
        -------
        numpy.ndarray
            Complex reflection coefficient array ``Gamma`` matching ``z``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> freqs = np.linspace(1.0, 6.0, 45)
        >>> z = 50.0 * (0.6 + 0.25 * freqs + 1j * (0.5 * freqs - 1.2 / freqs))
        >>> fig, ax = plt.subplots(refwidth=3.5)
        >>> ax.smith(vswr=[2.0])
        >>> gamma = ax.smith_impedance(z, z0=50.0, freqs=freqs, color="#e11d48")
        >>> assert gamma.shape == freqs.shape and "<svg" in fig.to_svg()
        """
        from .sci_proj import smith as _smith

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _smith.smith_impedance(self, z, z0=z0, freqs=freqs, **kwargs)

    def skewt(self, p_min: float = 100.0, p_max: float = 1050.0, **kwargs: Any) -> Axes:
        """Configure this axes as a Skew-T log-P atmospheric thermodynamic diagram.

        Parameters
        ----------
        p_min : float, default 100.0
            Upper pressure limit at the top of the diagram in hPa (mb).
        p_max : float, default 1050.0
            Surface pressure limit at the bottom of the diagram in hPa (mb).
        **kwargs : Any
            Thermodynamic background grid options forwarded to
            :func:`plotato.sci_proj.skewt_grid`.

        Returns
        -------
        Axes
            This axes configured with Skew-T log-P background adiabats and isotherms.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> p = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 200.0])
        >>> t = np.array([26.0, 16.0, 5.0, -14.0, -40.0, -56.0])
        >>> td = np.array([21.0, 12.0, -1.0, -24.0, -52.0, -68.0])
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> ax.skewt(p_min=150.0, p_max=1050.0)
        >>> _ = ax.skewt_sounding(p, t, dewpoint=td, parcel=True)
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import skewt as _skewt

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _skewt.skewt_grid(self, p_min=p_min, p_max=p_max, **kwargs)

    def skewt_sounding(
        self,
        pressure: object,
        temperature: object,
        dewpoint: object = None,
        parcel: bool = False,
        shade_cape: bool = False,
        **kwargs: Any,
    ) -> object:
        """Plot an atmospheric sounding profile on a Skew-T log-P diagram.

        Parameters
        ----------
        pressure : array-like of float
            Vertical pressure levels in hPa (mb), typically ordered from surface
            to upper troposphere.
        temperature : array-like of float
            Environmental air temperature profile in degrees Celsius matching
            ``pressure``.
        dewpoint : array-like of float or None, optional
            Optional dewpoint temperature profile in degrees Celsius matching
            ``pressure``.
        parcel : bool, default False
            When ``True``, compute and draw the lifted surface parcel trajectory.
        shade_cape : bool, default False
            When ``True``, shade positive (CAPE) and negative (CIN) buoyancy areas.
        **kwargs : Any
            Styling and wind-barb keyword arguments forwarded to
            :func:`plotato.sci_proj.skewt_sounding`.

        Returns
        -------
        SkewTSoundingSummary
            Summary dictionary with thermodynamic indices (LCL, LFC, EL, CAPE, CIN).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> p = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0])
        >>> temp = np.array([28.0, 22.0, 16.5, 5.5, -13.0, -39.0, -55.0])
        >>> dewp = np.array([22.0, 17.0, 12.0, 0.0, -23.0, -50.0, -66.0])
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> ax.skewt()
        >>> summary = ax.skewt_sounding(p, temp, dewpoint=dewp, parcel=True, shade_cape=True)
        >>> assert isinstance(summary, dict) and "<svg" in fig.to_svg()
        """
        from .sci_proj import skewt as _skewt

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _skewt.skewt_sounding(
            self,
            pressure,
            temperature,
            dewpoint=dewpoint,
            parcel=parcel,
            shade_cape=shade_cape,
            **kwargs,
        )

    def poincare(self, distance_rings: object = None, **kwargs: Any) -> Axes:
        """Configure this axes as a Poincare disk and draw its hyperbolic grid.

        Parameters
        ----------
        distance_rings : sequence of float or None, optional
            Hyperbolic geodesic radii (in hyperbolic distance units) at which
            to draw concentric reference rings inside the unit Poincare disk.
        **kwargs : Any
            Unit-circle and tiling options forwarded to
            :func:`plotato.sci_proj.poincare_grid`.

        Returns
        -------
        Axes
            This axes configured as a Poincare hyperbolic disk.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.poincare(distance_rings=[1.0, 2.0, 3.0])
        >>> pts = [(0.0, 0.0), (0.45, 0.25), (-0.42, 0.35)]
        >>> ax.poincare_geodesics([(pts[0], pts[1]), (pts[1], pts[2])])
        >>> ax.poincare_nodes(pts, labels=["Root", "A", "B"])
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import poincare as _poincare

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _poincare.poincare_grid(self, distance_rings=distance_rings, **kwargs)

    def poincare_geodesics(self, edges: object, **kwargs: Any) -> Axes:
        """Plot hyperbolic geodesic arcs between point pairs in the Poincare disk.

        Parameters
        ----------
        edges : sequence of tuple
            Sequence of endpoint pairs ``((x0, y0), (x1, y1))`` or complex-number
            pairs strictly inside the open unit disk ``|z| < 1``.
        **kwargs : Any
            Curve styling keyword arguments forwarded to
            :func:`plotato.sci_proj.poincare_geodesics`.

        Returns
        -------
        Axes
            This Poincare disk axes handle for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.poincare(distance_rings=[1.0, 2.0])
        >>> edges = [((0.0, 0.0), (0.5, 0.2)), ((0.5, 0.2), (-0.3, 0.6)), ((-0.3, 0.6), (-0.5, -0.3))]
        >>> ax.poincare_geodesics(edges, color="#0ea5e9", linewidth=1.6)
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import poincare as _poincare

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _poincare.poincare_geodesics(self, edges, **kwargs)

    def poincare_nodes(
        self, points: object, labels: LabelLike | None = None, **kwargs: Any
    ) -> Axes:
        """Plot hyperbolic nodes and optional annotations in the Poincare disk.

        Parameters
        ----------
        points : array-like of float or complex
            Sequence of 2D ``(x, y)`` coordinates or complex numbers strictly
            inside the open unit disk ``|z| < 1``.
        labels : sequence of str or None, optional
            Optional node text labels matching ``points`` in length.
        **kwargs : Any
            Marker and label styling keyword arguments forwarded to
            :func:`plotato.sci_proj.poincare_nodes`.

        Returns
        -------
        Axes
            This Poincare disk axes handle for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.poincare(distance_rings=[1.0, 2.0])
        >>> nodes = [(0.0, 0.0), (0.45, 0.15), (-0.38, 0.42), (0.12, -0.55)]
        >>> ax.poincare_nodes(nodes, labels=["O", "u", "v", "w"], color="#e11d48")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import poincare as _poincare

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _poincare.poincare_nodes(self, points, labels=labels, **kwargs)

    def quaternary(
        self,
        labels: Sequence[str] | None = ("A", "B", "C", "D"),
        azim: float = 35.0,
        elev: float = 22.0,
        **kwargs: Any,
    ) -> Axes:
        """Configure this axes as a 4-component quaternary tetrahedral diagram.

        Parameters
        ----------
        labels : sequence of 4 str or None, default ("A", "B", "C", "D")
            Vertex names for the four simplex end-members ``(A, B, C, D)``.
        azim : float, default 35.0
            Camera azimuth viewing angle in degrees.
        elev : float, default 22.0
            Camera elevation viewing angle in degrees.
        **kwargs : Any
            Wireframe and face styling keyword arguments forwarded to
            :func:`plotato.sci_proj.quaternary_frame`.

        Returns
        -------
        Axes
            This axes configured as a projected 3D quaternary tetrahedron.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(5)
        >>> comp = rng.dirichlet([2.0, 2.0, 2.0, 2.0], size=20)
        >>> fig, ax = plt.subplots(refwidth=3.6)
        >>> ax.quaternary(labels=("Fe", "Cr", "Ni", "Mn"), azim=38.0, elev=24.0)
        >>> ax.quaternary_scatter(comp[:, 0], comp[:, 1], comp[:, 2], comp[:, 3], color="#2563eb")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import quaternary as _quaternary

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _quaternary.quaternary_frame(
            self, labels=labels, azim=azim, elev=elev, **kwargs
        )

    def quaternary_scatter(
        self,
        a: ArrayLike,
        b: ArrayLike,
        c: ColorLike | ColorSequence,
        d: object,
        **kwargs: Any,
    ) -> object:
        """Plot 4-component quaternary compositions as depth-sorted scatter points.

        Parameters
        ----------
        a : array-like of float
            Composition weights or fractions for vertex A (auto-normalized with
            ``b``, ``c``, and ``d`` to sum to 1).
        b : array-like of float
            Composition weights or fractions for vertex B matching ``a``.
        c : array-like of float
            Composition weights or fractions for vertex C matching ``a``.
        d : array-like of float
            Composition weights or fractions for vertex D matching ``a``.
        **kwargs : Any
            Scatter styling options forwarded to
            :func:`plotato.sci_proj.quaternary_scatter`.

        Returns
        -------
        Mappable or Axes
            Color-mapped ``Mappable`` when ``c``/color values are supplied, or
            this quaternary ``Axes`` instance otherwise.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(19)
        >>> comp = rng.dirichlet([1.5, 2.0, 1.8, 1.2], size=24)
        >>> fig, ax = plt.subplots(refwidth=3.6)
        >>> ax.quaternary(labels=("A", "B", "C", "D"))
        >>> ax.quaternary_scatter(comp[:, 0], comp[:, 1], comp[:, 2], comp[:, 3], color="#0284c7")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import quaternary as _quaternary

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _quaternary.quaternary_scatter(self, a, b, c, d, **kwargs)

    def quaternary_line(
        self,
        a: ArrayLike,
        b: ArrayLike,
        c: ColorLike | ColorSequence,
        d: object,
        **kwargs: Any,
    ) -> object:
        """Plot a 4-component quaternary composition path inside the tetrahedron.

        Parameters
        ----------
        a : array-like of float
            Ordered composition trajectory values for vertex A (normalized with
            ``b``, ``c``, and ``d``).
        b : array-like of float
            Ordered composition trajectory values for vertex B matching ``a``.
        c : array-like of float
            Ordered composition trajectory values for vertex C matching ``a``.
        d : array-like of float
            Ordered composition trajectory values for vertex D matching ``a``.
        **kwargs : Any
            Line styling options forwarded to
            :func:`plotato.sci_proj.quaternary_line`.

        Returns
        -------
        Axes
            This quaternary axes handle for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 1.0, 30)
        >>> fig, ax = plt.subplots(refwidth=3.6)
        >>> ax.quaternary(labels=("A", "B", "C", "D"))
        >>> ax.quaternary_line(0.6 * (1.0 - t) + 0.1, 0.2 + 0.3 * t, 0.1 + 0.4 * t, 0.1 + 0.2 * t, color="#dc2626")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import quaternary as _quaternary

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _quaternary.quaternary_line(self, a, b, c, d, **kwargs)

    def broken_axis(
        self,
        xlims: Sequence[Any] | np.ndarray | None = None,
        ylims: Sequence[Any] | np.ndarray | None = None,
        *,
        wspace: float | str = 0.05,
        hspace: float | str = 0.05,
        d: float | None = 0.015,
        diag_size: float | None = None,
        tilt: float | None = None,
        width_ratios: Sequence[float] | None = None,
        height_ratios: Sequence[float] | None = None,
        despine: bool | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        grid: bool | None = None,
        xscale: ScaleLike | None = None,
        yscale: ScaleLike | None = None,
        apply_ratios: bool = True,
        **format_kw: object,
    ) -> object:
        """Convert this empty axes slot into an embedded :class:`BrokenAxes`.

        Subdivides only this axes' local ``[0..1, 0..1]`` slot into isolated
        broken-axis child sub-axes without disturbing the parent figure handle,
        sibling axes, parent grid ratios, or existing guide queues.

        Parameters
        ----------
        xlims : sequence of (lo, hi) tuples, ndarray, or None, optional
            Disjoint horizontal data intervals ``[(x0_lo, x0_hi), (x1_lo, x1_hi), ...]``
            defining horizontal axis breaks.
        ylims : sequence of (lo, hi) tuples, ndarray, or None, optional
            Disjoint vertical data intervals ``[(y0_lo, y0_hi), (y1_lo, y1_hi), ...]``
            defining vertical axis breaks.
        wspace : float or str, default 0.05
            Horizontal gap between adjacent broken-axis child columns.
        hspace : float or str, default 0.05
            Vertical gap between adjacent broken-axis child rows.
        d : float or None, default 0.015
            Diagonal break-slash mark size as a fraction of child axes size
            (pass ``0`` or ``None`` to suppress slashes).
        diag_size : float or None, optional
            Alias overriding ``d`` for diagonal break-slash size.
        tilt : float or None, optional
            Angle in degrees for the diagonal break-slash marks.
        width_ratios : sequence of float or None, optional
            Explicit relative column widths overriding span-proportional widths.
        height_ratios : sequence of float or None, optional
            Explicit relative row heights overriding span-proportional heights.
        despine : bool or None, optional
            Hide outer top/right spines on the assembled broken-axis frame.
        xlabel : str or None, optional
            Shared horizontal axis label centered beneath all child columns.
        ylabel : str or None, optional
            Shared vertical axis label centered beside all child rows.
        title : str or None, optional
            Optional title centered above the broken-axis grid.
        grid : bool or None, optional
            Enable or disable background gridlines on all child sub-axes.
        xscale : str, Scale, or None, optional
            Axis scale specification (such as ``"linear"`` or ``"log"``) applied
            across horizontal child sub-axes.
        yscale : str, Scale, or None, optional
            Axis scale specification (such as ``"linear"`` or ``"log"``) applied
            across vertical child sub-axes.
        apply_ratios : bool, default True
            When ``True``, size child sub-axes proportionally to each interval's
            data span unless explicit ratios are provided.
        **format_kw : Any
            Additional ``ax.format(...)`` keyword arguments forwarded to the
            broken-axis container.

        Returns
        -------
        BrokenAxes
            Embedded ``BrokenAxes`` controller mirroring plotting calls across
            all broken sub-axes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 20), np.linspace(95.0, 100.0, 20)])
        >>> y = np.sin(x) + 0.02 * x
        >>> fig, ax = plt.subplots(refwidth=4.0)
        >>> bax = ax.broken_axis(xlims=[(0.0, 5.5), (94.5, 100.0)], xlabel="Time ($t$)", ylabel="Signal ($y$)")
        >>> bax.plot(x, y, color="#2563eb")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import broken_axis as _broken_axis

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _broken_axis.broken_axes_in_axes(
            self,
            xlims=xlims,
            ylims=ylims,
            wspace=wspace,
            hspace=hspace,
            d=d,
            diag_size=diag_size,
            tilt=tilt,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            despine=despine,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            grid=grid,
            xscale=xscale,
            yscale=yscale,
            apply_ratios=apply_ratios,
            **format_kw,
        )

    broken_axes = broken_axis

"""Wave 1 behavioral tests for basic/advanced axis scales and color normalizers."""

from __future__ import annotations

import math

import matplotlib.colors as mcolors
import numpy as np
import pytest

from plotato._scales_advanced import (
    CutoffScale,
    DatetimeScale,
    ExpScale,
    FuncScale,
    InverseScale,
    MercatorLatitudeScale,
    SineLatitudeScale,
)
from plotato._scales_basic import (
    AsinhScale,
    BaseScale,
    LinearScale,
    LogScale,
    LogitScale,
    PowerScale,
    SymmetricalLogScale,
)
from plotato._scales_norms import (
    DiscreteNorm,
    DivergingNorm,
    LinearNorm,
    Norm,
    SegmentedNorm,
)
from plotato.norms import (
    BoundaryNorm,
    CenteredNorm,
    LogNorm,
    NoNorm,
    PowerNorm,
    SeaLevelNorm,
    SymLogNorm,
    TwoSlopeNorm,
)


class TestBasicAndAdvancedScales:
    def test_basic_scales_roundtrips_specs_and_validation(self) -> None:
        base = BaseScale()
        assert base.forward(2.5) == 2.5
        assert base.inverse(2.5) == 2.5
        assert base.to_plotato_spec() == "linear"
        assert repr(base) == "BaseScale()"
        assert LinearScale().to_plotato_spec() == "linear"

        ls = LogScale(base=2.0)
        assert ls.forward(8.0) == pytest.approx(3.0)
        assert ls.inverse(3.0) == pytest.approx(8.0)
        assert math.isnan(ls.forward(-1.0))
        assert ls.to_plotato_spec() == {"kind": "log", "base": 2.0}
        assert "LogScale" in repr(ls)
        for bad_base in (0.0, 1.0, -2.0, float("inf")):
            with pytest.raises(ValueError):
                LogScale(base=bad_base)

        sl = SymmetricalLogScale(linthresh=2.0, base=10.0, linscale=1.5)
        xs = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
        assert np.allclose(sl.inverse(sl.forward(xs)), xs, rtol=1e-6)
        assert sl.to_plotato_spec() == {
            "kind": "symlog",
            "linthresh": 2.0,
            "base": 10.0,
            "linscale": 1.5,
        }
        assert "SymmetricalLogScale" in repr(sl)
        with pytest.raises(ValueError):
            SymmetricalLogScale(linthresh=0.0)
        with pytest.raises(ValueError):
            SymmetricalLogScale(base=1.0)
        with pytest.raises(ValueError):
            SymmetricalLogScale(linscale=-1.0)

        asinh_s = AsinhScale(linear_width=2.0)
        assert np.allclose(asinh_s.inverse(asinh_s.forward(xs)), xs, rtol=1e-6)
        assert asinh_s.to_plotato_spec() == {"kind": "asinh", "linear_width": 2.0}
        assert "AsinhScale" in repr(asinh_s)
        with pytest.raises(ValueError):
            AsinhScale(linear_width=0.0)

        logit_s = LogitScale()
        ps = np.array([0.05, 0.5, 0.95])
        assert np.allclose(logit_s.inverse(logit_s.forward(ps)), ps, rtol=1e-6)
        assert math.isnan(logit_s.forward(0.0)) and math.isnan(logit_s.forward(1.0))
        assert logit_s.to_plotato_spec() == {"kind": "logit"}

        pw = PowerScale(power=2.0)
        assert pw.forward(-3.0) == pytest.approx(-9.0)
        assert pw.inverse(-9.0) == pytest.approx(-3.0)
        assert pw.to_plotato_spec() == {"kind": "power", "gamma": 2.0}
        pw_inv = PowerScale(gamma=2.0, inverse=True)
        assert pw_inv.forward(9.0) == pytest.approx(3.0)
        assert pw_inv.inverse(3.0) == pytest.approx(9.0)
        assert pw_inv.to_plotato_spec() == {
            "kind": "power",
            "gamma": 2.0,
            "inverse": True,
        }
        assert "PowerScale" in repr(pw_inv)
        with pytest.raises(ValueError):
            PowerScale(power=2.0, gamma=3.0)
        with pytest.raises(ValueError):
            PowerScale(power=0.0)

    def test_advanced_scales_exp_inverse_cutoff_func_mercator_sine_datetime(
        self,
    ) -> None:
        es = ExpScale(a=2.0, b=0.5, c=3.0)
        assert es.forward(4.0) == pytest.approx(12.0)
        assert es.inverse(12.0) == pytest.approx(4.0)
        assert math.isnan(es.inverse(-1.0))
        assert es.to_plotato_spec() == {
            "kind": "exp",
            "a": 2.0,
            "b": 0.5,
            "c": 3.0,
            "inverse": False,
        }
        assert "ExpScale" in repr(es)

        es_inv = ExpScale(a=1.0, b=1.0, c=1.0, inverse=True)
        assert es_inv.forward(math.e**2) == pytest.approx(2.0)
        assert es_inv.inverse(2.0) == pytest.approx(math.e**2)
        with pytest.raises(ValueError):
            ExpScale(a=float("nan"))
        with pytest.raises(ValueError):
            ExpScale(a=0.0)
        with pytest.raises(ValueError):
            ExpScale(b=0.0)

        inv_s = InverseScale()
        assert inv_s.forward(4.0) == pytest.approx(0.25)
        assert inv_s.inverse(0.25) == pytest.approx(4.0)
        assert math.isnan(inv_s.forward(0.0))
        assert inv_s.to_plotato_spec() == {"kind": "inverse"}

        # CutoffScale: piecewise numeric scales including infinite gap
        cs = CutoffScale(10.0, 2.0, 20.0, 0.5)
        arr = np.array([5.0, 15.0, 25.0])
        fwd = cs.forward(arr)
        assert np.allclose(cs.inverse(fwd), arr, rtol=1e-6)
        assert cs.to_plotato_spec()["kind"] == "cutoff"
        assert "CutoffScale" in repr(cs)

        cs_inf = CutoffScale(10.0, math.inf, 20.0, 1.0)
        assert cs_inf.forward(25.0) == pytest.approx(15.0)
        assert cs_inf.inverse(15.0) == pytest.approx(25.0)

        # CutoffScale legacy (thresholds, scales) form
        cs_leg = CutoffScale([10.0, 20.0], ["linear", "linear", "linear"])
        assert np.allclose(cs_leg.inverse(cs_leg.forward(arr)), arr, rtol=1e-6)
        assert cs_leg.to_plotato_spec()["kind"] == "cutoff"

        with pytest.raises(ValueError):
            CutoffScale()
        with pytest.raises(ValueError):
            CutoffScale([], ["linear"])
        with pytest.raises(ValueError):
            CutoffScale([20.0, 10.0], ["linear", "linear", "linear"])
        with pytest.raises(ValueError):
            CutoffScale(10.0, -1.0)
        with pytest.raises(ValueError):
            CutoffScale(10.0, 0.0)
        with pytest.raises(ValueError):
            CutoffScale(20.0, 1.0, 10.0, 1.0)

        # FuncScale
        fs = FuncScale((lambda v: v * 2.0, lambda v: v / 2.0))
        assert fs.forward(3.0) == 6.0 and fs.inverse(6.0) == 3.0
        assert fs.to_plotato_spec() == {"kind": "function"}
        assert "FuncScale" in repr(fs)
        with pytest.raises(ValueError):
            FuncScale((lambda v: v,))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            FuncScale((1, 2))  # type: ignore[arg-type]

        # Mercator, Sine, Datetime scales
        ms = MercatorLatitudeScale(thresh=80.0)
        lats = np.array([-45.0, 0.0, 45.0])
        assert np.allclose(ms.inverse(ms.forward(lats)), lats, rtol=1e-6)
        assert ms.to_plotato_spec() == {"kind": "mercator", "thresh": 80.0}
        assert "MercatorLatitudeScale" in repr(ms)
        with pytest.raises(ValueError):
            MercatorLatitudeScale(thresh=90.0)

        ss = SineLatitudeScale()
        assert np.allclose(ss.inverse(ss.forward(lats)), lats, rtol=1e-6)
        assert ss.to_plotato_spec() == {"kind": "sine"}
        assert DatetimeScale().to_plotato_spec() == "datetime"


class TestNormsAndFactory:
    def test_linear_discrete_diverging_and_segmented_norms(self) -> None:
        ln = LinearNorm(vmin=0.0, vmax=10.0, clip=True)
        assert ln(5.0) == pytest.approx(0.5)
        assert ln(15.0) == pytest.approx(1.0)
        assert ln.to_plotato_spec() == "linear"
        assert "LinearNorm" in repr(ln)

        # DiscreteNorm with int levels, descending levels, inner norm, unique="both"
        dn_int = DiscreteNorm(5, vmin=0.0, vmax=4.0, clip=True)
        assert dn_int(2.1) == pytest.approx(2.5 / 4.0)
        assert dn_int.to_plotato_spec()["kind"] == "boundary"

        dn_desc = DiscreteNorm([10.0, 5.0, 0.0], clip=True)
        assert dn_desc(1.0) == pytest.approx(0.75)
        assert dn_desc(8.0) == pytest.approx(0.25)

        dn_inner = DiscreteNorm(
            [1.0, 10.0, 100.0, 1000.0], norm="log", unique="both", step=0.5, clip=True
        )
        vals = dn_inner(np.array([0.5, 5.0, 50.0, 5000.0]))
        assert isinstance(vals, np.ndarray) and vals.shape == (4,)
        spec = dn_inner.to_plotato_spec()
        assert spec["kind"] == "discrete" and spec["unique"] == "both"
        assert "DiscreteNorm" in repr(dn_inner)

        with pytest.raises(ValueError):
            DiscreteNorm([0.0, 1.0], unique="bad")
        with pytest.raises(ValueError):
            DiscreteNorm(1)
        with pytest.raises(ValueError):
            DiscreteNorm([1.0])
        with pytest.raises(ValueError):
            DiscreteNorm([1.0, 1.0, 2.0])

        # DivergingNorm: fair, unfair, vcenter>=vmax, vcenter<=vmin, vmin==vmax, errors
        dv_fair = DivergingNorm(vcenter=0.0, vmin=-2.0, vmax=4.0, fair=True, clip=True)
        assert dv_fair(0.0) == pytest.approx(0.5)
        assert dv_fair(4.0) == pytest.approx(1.0)
        assert dv_fair(-2.0) == pytest.approx(0.25)
        assert dv_fair.to_plotato_spec()["clip"] is True
        assert "DivergingNorm" in repr(dv_fair)

        dv_unfair = DivergingNorm(vcenter=0.0, vmin=-2.0, vmax=4.0, fair=False)
        assert dv_unfair(-2.0) == pytest.approx(0.0)
        assert dv_unfair(4.0) == pytest.approx(1.0)
        assert DivergingNorm(vcenter=10.0, vmin=0.0, vmax=5.0)(5.0) == pytest.approx(
            0.25
        )
        assert DivergingNorm(vcenter=-5.0, vmin=0.0, vmax=5.0)(5.0) == pytest.approx(
            1.0
        )
        assert DivergingNorm(vcenter=0.0, vmin=2.0, vmax=2.0)(2.0) == pytest.approx(0.0)
        with pytest.raises(ValueError):
            DivergingNorm(vcenter=float("nan"))
        with pytest.raises(ValueError):
            DivergingNorm(vcenter=0.0, vmin=5.0, vmax=2.0)(3.0)

        # SegmentedNorm: vcenter inside (fair & unfair), vcenter <= min, vcenter >= max, inverse
        sn = SegmentedNorm([0.0, 1.0, 10.0, 100.0], clip=True)
        assert sn(1.0) == pytest.approx(1.0 / 3.0)
        assert sn.inverse(1.0 / 3.0) == pytest.approx(1.0)
        assert sn.to_plotato_spec() == {
            "kind": "segmented",
            "levels": [0.0, 1.0, 10.0, 100.0],
        }
        assert "SegmentedNorm" in repr(sn)

        sn_vc = SegmentedNorm([0.0, 2.0, 10.0], vcenter=1.0, fair=False)
        assert sn_vc(1.0) == pytest.approx(0.5)
        sn_fair = SegmentedNorm([0.0, 2.0, 10.0], vcenter=2.0, fair=True)
        assert sn_fair(2.0) == pytest.approx(0.5)
        assert SegmentedNorm([0.0, 2.0, 10.0], vcenter=-1.0)(0.0) == pytest.approx(0.5)
        assert SegmentedNorm([0.0, 2.0, 10.0], vcenter=20.0)(10.0) == pytest.approx(0.5)
        with pytest.raises(ValueError):
            SegmentedNorm([1.0])
        with pytest.raises(ValueError):
            SegmentedNorm([1.0, 1.0])
        with pytest.raises(ValueError):
            SegmentedNorm([0.0, 1.0], vcenter=float("inf"))

    def test_norm_factory_strings_tuples_and_matplotlib_coercion(self) -> None:
        assert isinstance(Norm(None), LinearNorm)
        assert isinstance(Norm("linear"), LinearNorm)
        assert isinstance(Norm("none"), NoNorm)
        assert isinstance(Norm("log"), LogNorm)
        assert isinstance(Norm("discrete", [0.0, 1.0, 2.0]), DiscreteNorm)
        assert isinstance(Norm("diverging"), DivergingNorm)
        assert isinstance(Norm("sealevel"), SeaLevelNorm)
        assert isinstance(Norm("segmented", [0.0, 1.0, 5.0]), SegmentedNorm)
        assert isinstance(Norm("power", gamma=0.5), PowerNorm)
        assert isinstance(Norm("symlog"), SymLogNorm)
        assert isinstance(Norm("centered"), CenteredNorm)
        assert isinstance(Norm(("power", 0.5)), PowerNorm)
        assert isinstance(Norm([0.0, 1.0, 2.0]), DiscreteNorm)

        # Matplotlib norm coercion
        assert isinstance(Norm(mcolors.NoNorm()), NoNorm)
        assert isinstance(Norm(mcolors.LogNorm(vmin=1.0, vmax=100.0)), LogNorm)
        assert isinstance(
            Norm(mcolors.PowerNorm(gamma=0.5, vmin=0.0, vmax=10.0)), PowerNorm
        )
        assert isinstance(
            Norm(mcolors.SymLogNorm(linthresh=1.0, vmin=-10.0, vmax=10.0)), SymLogNorm
        )
        assert isinstance(
            Norm(mcolors.TwoSlopeNorm(vcenter=0.0, vmin=-2.0, vmax=4.0)), TwoSlopeNorm
        )
        assert isinstance(
            Norm(mcolors.CenteredNorm(vcenter=1.0, halfrange=3.0)), CenteredNorm
        )
        assert isinstance(
            Norm(mcolors.BoundaryNorm([0.0, 1.0, 2.0], ncolors=256)), BoundaryNorm
        )
        assert isinstance(Norm(mcolors.Normalize(vmin=0.0, vmax=5.0)), LinearNorm)

        with pytest.raises(ValueError):
            Norm("unknown_norm_xyz")
        with pytest.raises(TypeError):
            Norm(12345)  # type: ignore[arg-type]

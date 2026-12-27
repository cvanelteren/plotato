"""Render a four-panel Neuroscience & Electrophysiology showcase plate in Plotato.

Synthesizes deterministic cortical electrophysiology data (seed 42) across four
linked publication panels:
  (a) Anatomical left-lateral human brain with masked BOLD cortical activation
      contours (wada_terra), anatomical sulci, functional-connectivity arcs
      between cortical ROIs (PFC, M1, S1, PPC, V1), and M1 recording probe
  (b) Cortical population spike raster (30 excitatory RS and 10 fast-spiking FS units)
  (c) Trial-averaged population firing rate (PSTH) with 95% confidence bands
  (d) Stimulus-evoked local field potential (LFP) Morlet time-frequency spectrogram
      with overlaid grand-average evoked LFP trace

Usage:
    python examples/neuroscience_electrophysiology.py
    python examples/neuroscience_electrophysiology.py --out neuroscience_electrophysiology.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import plotato as plt

# Sanzo Wada editorial color palette on pure white canvas
BG_WHITE = "#FFFFFF"
BRAIN_FILL = "#F4F2ED"
CEREB_FILL = "#EAE6DE"
STEM_FILL = "#EFECE6"
SULCUS_INK = "#3A424E"
FOLIA_INK = "#9B948A"
INK = "#1A1D21"
INK_MUTED = "#5C6470"
SLATE = "#6B7280"
GRID_LIGHT = "#ECEFF3"
SPINE_COLOR = "#333A45"

INDIGO = "#1D3557"      # Excitatory (RS) / functional connectivity arcs
VERMILION = "#C84B31"   # Inhibitory (FS) / recording probe tip
SAGE = "#2D6A4F"        # Secondary accent
OCHRE = "#D49A2A"       # Accent
STIM_WASH = "#F3E8E2"   # Soft stimulus window highlight
CREAM = "#F8EFE2"       # Crisp contrast overlay on dark spectrogram

EDITORIAL_RC = {
    "figure.facecolor": BG_WHITE,
    "axes.facecolor": BG_WHITE,
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "meta.color": INK,
    "grid": False,
    "grid.color": GRID_LIGHT,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.9,
    "tick.dir": "out",
    "tick.len": 2.6,
    "tick.width": 0.65,
    "tick.color": SPINE_COLOR,
    "tick.labelcolor": "#374151",
    "tick.labelsize": 6.5,
    "tick.minor": False,
    "legend.frameon": False,
    "legend.fontsize": 6.2,
    "title.color": INK,
    "title.size": 8.0,
    "title.weight": "bold",
    "title.pad": 5.5,
    "label.color": INK,
    "label.size": 7.0,
    "label.pad": 3.5,
    "font.size": 7.2,
}


def catmull_rom_spline(
    pts: np.ndarray,
    *,
    closed: bool = False,
    samples_per_seg: int = 18,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Centripetal Catmull-Rom cubic interpolation for smooth anatomical curves."""
    p = np.asarray(pts, dtype=np.float64)
    n = len(p)
    if closed:
        ctrl = np.vstack([p[-1], p, p[0], p[1]])
        n_seg = n
    else:
        p_start = 2.0 * p[0] - p[1]
        p_end = 2.0 * p[-1] - p[-2]
        ctrl = np.vstack([p_start, p, p_end])
        n_seg = n - 1

    xs = []
    ys = []
    for i in range(n_seg):
        p0, p1, p2, p3 = ctrl[i], ctrl[i + 1], ctrl[i + 2], ctrl[i + 3]

        def _tj(ti: float, pa: np.ndarray, pb: np.ndarray) -> float:
            d = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
            return ti + max(d, 1e-6) ** alpha

        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)
        ts = np.linspace(t1, t2, samples_per_seg, endpoint=(i == n_seg - 1 and not closed))
        ts = ts[:, None]

        a1 = (t1 - ts) / (t1 - t0) * p0 + (ts - t0) / (t1 - t0) * p1
        a2 = (t2 - ts) / (t2 - t1) * p1 + (ts - t1) / (t2 - t1) * p2
        a3 = (t3 - ts) / (t3 - t2) * p2 + (ts - t2) / (t3 - t2) * p3

        b1 = (t2 - ts) / (t2 - t0) * a1 + (ts - t0) / (t2 - t0) * a2
        b2 = (t3 - ts) / (t3 - t1) * a2 + (ts - t1) / (t3 - t1) * a3
        c = (t2 - ts) / (t2 - t1) * b1 + (ts - t1) / (t2 - t1) * b2
        xs.append(c[:, 0])
        ys.append(c[:, 1])

    x_out = np.concatenate(xs)
    y_out = np.concatenate(ys)
    if closed:
        x_out = np.append(x_out, x_out[0])
        y_out = np.append(y_out, y_out[0])
    return x_out, y_out


def points_in_polygon(
    xg: np.ndarray, yg: np.ndarray, poly_x: np.ndarray, poly_y: np.ndarray
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon mask for cortical activation clipping."""
    inside = np.zeros(xg.shape, dtype=bool)
    n = poly_x.size
    j = n - 1
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        xj, yj = poly_x[j], poly_y[j]
        cond = ((yi > yg) != (yj > yg)) & (
            xg < (xj - xi) * (yg - yi) / ((yj - yi) + 1e-15) + xi
        )
        inside ^= cond
        j = i
    return inside


def build_anatomical_brain():
    """Construct smooth left-lateral human brain geometry, sulci, BOLD map, and ROIs."""
    # Left-lateral cerebrum contour (anterior frontal pole left -> posterior occipital right)
    cerebrum_ctrl = np.array(
        [
            (-0.96, 0.04),   # frontal pole
            (-0.90, -0.12),  # orbital frontal curve
            (-0.73, -0.22),
            (-0.50, -0.25),
            (-0.33, -0.23),  # Sylvian stem entry
            (-0.37, -0.34),  # temporal pole
            (-0.34, -0.45),
            (-0.18, -0.52),  # inferior temporal lobe
            (0.06, -0.50),
            (0.28, -0.43),
            (0.46, -0.34),   # pre-occipital notch
            (0.60, -0.31),
            (0.80, -0.26),   # inferior occipital
            (0.93, -0.15),
            (0.97, 0.00),    # occipital pole
            (0.92, 0.18),
            (0.79, 0.37),    # parieto-occipital contour
            (0.59, 0.52),
            (0.36, 0.62),
            (0.10, 0.66),    # superior central convexity
            (-0.18, 0.64),
            (-0.46, 0.56),   # superior frontal arch
            (-0.70, 0.43),
            (-0.86, 0.27),
            (-0.94, 0.15),
        ],
        dtype=np.float64,
    )
    cx, cy = catmull_rom_spline(cerebrum_ctrl, closed=True, samples_per_seg=18)

    # Cerebellum tucked beneath the posterior temporal and occipital lobes
    cereb_ctrl = np.array(
        [
            (0.18, -0.43),
            (0.24, -0.57),
            (0.38, -0.65),
            (0.56, -0.63),
            (0.70, -0.53),
            (0.74, -0.39),
            (0.62, -0.31),
            (0.42, -0.33),
            (0.26, -0.39),
        ],
        dtype=np.float64,
    )
    cbx, cby = catmull_rom_spline(cereb_ctrl, closed=True, samples_per_seg=16)

    # Brainstem (pons bulge + tapered medulla) drawn behind cerebrum and cerebellum
    stem_ctrl = np.array(
        [
            (-0.04, -0.44),
            (-0.06, -0.55),
            (0.01, -0.63),
            (0.05, -0.73),
            (0.17, -0.73),
            (0.18, -0.61),
            (0.23, -0.49),
            (0.17, -0.40),
        ],
        dtype=np.float64,
    )
    stx, sty = catmull_rom_spline(stem_ctrl, closed=True, samples_per_seg=14)

    # Anatomical sulcal landmarks (lateral view)
    sulci_defs = [
        # Central sulcus (Rolando): separates M1 and S1
        (
            [
                (0.11, 0.64),
                (0.06, 0.49),
                (0.08, 0.35),
                (0.00, 0.21),
                (-0.04, 0.06),
                (-0.07, -0.06),
            ],
            0.90,
            0.78,
        ),
        # Lateral sulcus (Sylvian fissure)
        (
            [
                (-0.31, -0.24),
                (-0.14, -0.17),
                (0.08, -0.10),
                (0.29, -0.02),
                (0.41, 0.09),
            ],
            0.95,
            0.82,
        ),
        # Ascending ramus of Sylvian fissure
        (
            [(-0.22, -0.20), (-0.25, -0.11), (-0.30, -0.03)],
            0.65,
            0.65,
        ),
        # Precentral sulcus (anterior border of M1)
        (
            [(-0.08, 0.60), (-0.14, 0.44), (-0.13, 0.26), (-0.19, 0.09)],
            0.68,
            0.62,
        ),
        # Postcentral sulcus (posterior border of S1)
        (
            [(0.28, 0.59), (0.22, 0.43), (0.24, 0.25), (0.15, 0.08)],
            0.68,
            0.62,
        ),
        # Superior frontal sulcus
        (
            [(-0.15, 0.46), (-0.37, 0.42), (-0.59, 0.34), (-0.77, 0.22)],
            0.62,
            0.58,
        ),
        # Inferior frontal sulcus
        (
            [(-0.21, 0.24), (-0.43, 0.20), (-0.63, 0.13), (-0.79, 0.03)],
            0.62,
            0.58,
        ),
        # Intraparietal sulcus (IPS)
        (
            [(0.25, 0.32), (0.45, 0.30), (0.63, 0.23), (0.77, 0.12)],
            0.68,
            0.64,
        ),
        # Superior temporal sulcus (STS)
        (
            [
                (-0.24, -0.37),
                (-0.02, -0.32),
                (0.21, -0.23),
                (0.43, -0.12),
                (0.57, 0.01),
            ],
            0.68,
            0.62,
        ),
        # Inferior temporal sulcus
        (
            [(-0.12, -0.45), (0.11, -0.40), (0.34, -0.31)],
            0.58,
            0.52,
        ),
        # Parieto-occipital sulcus
        (
            [(0.68, 0.44), (0.74, 0.29), (0.81, 0.14)],
            0.65,
            0.60,
        ),
    ]
    sulci = [
        (*catmull_rom_spline(np.asarray(pts), closed=False, samples_per_seg=14), lw, al)
        for pts, lw, al in sulci_defs
    ]

    # Cerebellar folia lines clipped strictly inside the cerebellum
    folia = []
    for y_off in (-0.38, -0.43, -0.48, -0.53, -0.58):
        fx = np.linspace(0.20, 0.74, 90)
        fy = y_off + 0.028 * np.sin((fx - 0.20) * np.pi / 0.54)
        mask = points_in_polygon(fx, fy, cbx, cby)
        if np.count_nonzero(mask) > 4:
            idx = np.flatnonzero(mask)
            folia.append((fx[idx[1:-1]], fy[idx[1:-1]]))

    # Cortical ROIs in textbook left-lateral locations
    rois = {
        "PFC": (-0.56, 0.27),
        "M1": (-0.05, 0.40),
        "S1": (0.17, 0.22),
        "PPC": (0.50, 0.37),
        "V1": (0.83, 0.01),
    }

    # Smooth BOLD cortical activation field (z-score) masked strictly inside cerebrum
    gx = np.linspace(-1.02, 1.02, 220)
    gy = np.linspace(-0.56, 0.70, 160)
    xg, yg = np.meshgrid(gx, gy)

    hotspots = [
        # (x0, y0, sx, sy, angle_rad, amplitude)
        (-0.04, 0.38, 0.13, 0.17, 0.25, 5.1),   # M1 primary motor hotspot
        (0.16, 0.24, 0.12, 0.16, 0.20, 4.0),    # S1 somatosensory cluster
        (0.50, 0.36, 0.16, 0.13, -0.30, 3.8),   # PPC dorsal attention cluster
        (0.81, 0.01, 0.13, 0.16, 0.15, 4.6),    # V1 evoked visual pole
        (-0.56, 0.26, 0.17, 0.14, 0.35, 3.3),   # PFC executive cluster
        (-0.18, -0.28, 0.14, 0.09, -0.25, 2.0), # mild auditory/temporal activation
    ]
    bold = np.zeros_like(xg)
    for x0, y0, sx, sy, ang, amp in hotspots:
        dx = xg - x0
        dy = yg - y0
        xr = dx * np.cos(ang) + dy * np.sin(ang)
        yr = -dx * np.sin(ang) + dy * np.cos(ang)
        bold += amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))

    # Shrink polygon slightly inward so contours stay strictly inside the ink outline
    cx_m = float(np.mean(cx[:-1]))
    cy_m = float(np.mean(cy[:-1]))
    in_x = cx_m + 0.975 * (cx - cx_m)
    in_y = cy_m + 0.975 * (cy - cy_m)
    inside_cortex = points_in_polygon(xg, yg, in_x, in_y)
    bold_masked = np.where(inside_cortex & (bold >= 1.35), np.clip(bold, 0.0, 5.2), np.nan)

    # Functional-connectivity edges (src, dst, bend, linewidth, alpha)
    connections = [
        ("V1", "PPC", 0.12, 1.35, 0.86),
        ("PPC", "M1", 0.13, 1.45, 0.90),
        ("S1", "M1", -0.07, 1.25, 0.84),
        ("PFC", "M1", 0.14, 1.20, 0.82),
        ("PFC", "S1", -0.14, 0.95, 0.62),
    ]

    return (cx, cy), (cbx, cby), (stx, sty), sulci, folia, (gx, gy, bold_masked), rois, connections


def quadratic_arc(
    p0: tuple[float, float], p1: tuple[float, float], bend: float, n_pts: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth quadratic Bezier connectivity arc between two cortical ROIs."""
    x0, y0 = p0
    x1, y1 = p1
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx, dy = x1 - x0, y1 - y0
    norm = max(float(np.hypot(dx, dy)), 1e-6)
    nx, ny = -dy / norm, dx / norm
    cx = mx + bend * nx
    cy = my + bend * ny
    t = np.linspace(0.0, 1.0, n_pts)
    bx = (1.0 - t) ** 2 * x0 + 2.0 * (1.0 - t) * t * cx + t**2 * x1
    by = (1.0 - t) ** 2 * y0 + 2.0 * (1.0 - t) * t * cy + t**2 * y1
    return bx, by


def rate_profile(
    t_ms: np.ndarray,
    *,
    baseline: float,
    peak_gain: float,
    peak_t: float,
    rise_sigma: float,
    decay_tau: float,
    rebound_depth: float,
    rebound_t: float,
    rebound_sigma: float,
) -> np.ndarray:
    """Biophysically inspired asymmetric evoked firing rate envelope (Hz)."""
    dt = t_ms - peak_t
    evoked = np.where(
        dt < 0.0,
        np.exp(-0.5 * (dt / rise_sigma) ** 2),
        np.exp(-dt / decay_tau),
    )
    onset_gate = 0.5 * (1.0 + np.tanh((t_ms - 26.0) / 8.0))
    rebound = rebound_depth * np.exp(-0.5 * ((t_ms - rebound_t) / rebound_sigma) ** 2)
    rate = baseline + peak_gain * evoked * onset_gate - rebound
    return np.clip(rate, 0.8, None)


def simulate_spiking_population(
    rng: np.random.Generator,
    n_exc: int = 30,
    n_inh: int = 10,
    n_trials: int = 36,
    t_start: float = -200.0,
    t_end: float = 600.0,
    dt_ms: float = 1.0,
):
    """Simulate inhomogeneous Poisson spike trains with refractory periods."""
    pad_ms = 80.0
    t_pad = np.arange(t_start - pad_ms, t_end + pad_ms + dt_ms, dt_ms)
    keep = (t_pad >= t_start) & (t_pad <= t_end)
    t_ms = t_pad[keep]
    n_bins = t_ms.size
    dt_s = dt_ms * 1e-3

    exc_lat = np.sort(rng.normal(76.0, 12.0, n_exc))
    exc_gain = rng.uniform(0.78, 1.28, n_exc)
    exc_base = rng.uniform(5.0, 9.5, n_exc)

    inh_lat = np.sort(rng.normal(66.0, 9.0, n_inh))
    inh_gain = rng.uniform(0.84, 1.22, n_inh)
    inh_base = rng.uniform(13.0, 19.0, n_inh)

    def _draw_raster(lats, gains, bases, peak_amp, rise_s, decay_t, reb_d, reb_t):
        spikes = []
        for lat, gain, base in zip(lats, gains, bases):
            r = rate_profile(
                t_ms,
                baseline=base,
                peak_gain=peak_amp * gain,
                peak_t=lat,
                rise_sigma=rise_s,
                decay_tau=decay_t,
                rebound_depth=reb_d,
                rebound_t=reb_t,
                rebound_sigma=58.0,
            )
            raw = rng.random(n_bins) < (r * dt_s)
            idx = np.flatnonzero(raw)
            kept = []
            last = -10
            for k in idx:
                if k - last >= 3:
                    kept.append(t_ms[k])
                    last = k
            spikes.append(np.asarray(kept, dtype=np.float64))
        return spikes

    exc_raster = _draw_raster(
        exc_lat, exc_gain, exc_base, peak_amp=46.0, rise_s=18.0, decay_t=56.0, reb_d=4.6, reb_t=255.0
    )
    inh_raster = _draw_raster(
        inh_lat, inh_gain, inh_base, peak_amp=68.0, rise_s=15.0, decay_t=50.0, reb_d=7.8, reb_t=250.0
    )

    sigma_ms = 14.0
    half_w = int(4 * sigma_ms)
    k_grid = np.arange(-half_w, half_w + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (k_grid / sigma_ms) ** 2)
    kernel /= kernel.sum()

    def _simulate_psth(lats, gains, bases, peak_amp, rise_s, decay_t, reb_d, reb_t):
        unit_rates = np.vstack(
            [
                rate_profile(
                    t_pad,
                    baseline=base,
                    peak_gain=peak_amp * gain,
                    peak_t=lat,
                    rise_sigma=rise_s,
                    decay_tau=decay_t,
                    rebound_depth=reb_d,
                    rebound_t=reb_t,
                    rebound_sigma=58.0,
                )
                for lat, gain, base in zip(lats, gains, bases)
            ]
        )
        trial_psth = np.empty((n_trials, n_bins), dtype=np.float64)
        for tr in range(n_trials):
            trial_mod = rng.normal(1.0, 0.14)
            counts = rng.poisson(np.clip(unit_rates * trial_mod * dt_s, 0.0, None))
            pop_rate = counts.mean(axis=0) / dt_s
            smooth = np.convolve(pop_rate, kernel, mode="same")
            trial_psth[tr] = smooth[keep]
        mean = trial_psth.mean(axis=0)
        sem = trial_psth.std(axis=0, ddof=1) / np.sqrt(n_trials)
        return mean, 1.96 * sem

    exc_mean, exc_ci = _simulate_psth(
        exc_lat, exc_gain, exc_base, peak_amp=46.0, rise_s=18.0, decay_t=56.0, reb_d=4.6, reb_t=255.0
    )
    inh_mean, inh_ci = _simulate_psth(
        inh_lat, inh_gain, inh_base, peak_amp=68.0, rise_s=15.0, decay_t=50.0, reb_d=7.8, reb_t=250.0
    )

    return t_ms, exc_raster, inh_raster, exc_mean, exc_ci, inh_mean, inh_ci


def simulate_lfp_spectrogram(
    rng: np.random.Generator,
    n_trials: int = 32,
    fs: float = 1000.0,
    t_start: float = -200.0,
    t_end: float = 600.0,
):
    """Synthesize multi-trial LFP signals and compute Morlet wavelet power (dB)."""
    pad_ms = 200.0
    t_pad = np.arange(t_start - pad_ms, t_end + pad_ms + 1.0, 1.0)
    t_s = t_pad * 1e-3
    n_pts = t_pad.size

    freqs = np.linspace(4.0, 100.0, 88)
    fft_freqs = np.fft.rfftfreq(n_pts, d=1.0 / fs)
    pink_scale = 1.0 / np.maximum(fft_freqs, 1.5) ** 0.72
    pink_scale[0] = 0.0

    gamma_env = (
        np.exp(-0.5 * ((t_pad - 148.0) / 66.0) ** 2)
        * 0.5
        * (1.0 + np.tanh((t_pad - 42.0) / 14.0))
    )
    erp_wave = (
        -1.35 * np.exp(-0.5 * ((t_pad - 72.0) / 19.0) ** 2)
        + 0.95 * np.exp(-0.5 * ((t_pad - 148.0) / 34.0) ** 2)
        - 0.25 * np.exp(-0.5 * ((t_pad - 255.0) / 48.0) ** 2)
    )

    w_len = 513
    t_w = (np.arange(w_len) - w_len // 2) / fs
    n_fft = 1 << int(np.ceil(np.log2(n_pts + w_len - 1)))
    wavelets_fft = np.empty((freqs.size, n_fft), dtype=np.complex128)
    for idx, f0 in enumerate(freqs):
        n_cycles = np.clip(3.2 + 0.055 * f0, 3.5, 8.5)
        sigma_t = n_cycles / (2.0 * np.pi * f0)
        w = np.exp(-0.5 * (t_w / sigma_t) ** 2) * np.exp(2.0j * np.pi * f0 * t_w)
        w /= np.sqrt(np.sum(np.abs(w) ** 2))
        wavelets_fft[idx] = np.fft.fft(w, n=n_fft)

    power_accum = np.zeros((freqs.size, n_pts), dtype=np.float64)
    lfp_sum = np.zeros(n_pts, dtype=np.float64)

    for _ in range(n_trials):
        white = rng.standard_normal(n_pts)
        pink = np.fft.irfft(np.fft.rfft(white) * pink_scale, n=n_pts)
        pink = 0.54 * pink / np.std(pink)

        f_theta = rng.uniform(6.4, 7.6)
        phi_theta = rng.uniform(0.0, 2.0 * np.pi)
        theta_amp = 0.44 + 0.12 * np.exp(-0.5 * ((t_pad - 115.0) / 135.0) ** 2)
        theta = theta_amp * np.sin(2.0 * np.pi * f_theta * t_s + phi_theta)

        f_gamma = rng.uniform(47.0, 56.0)
        phi_gamma = rng.uniform(0.0, 2.0 * np.pi)
        gamma = (1.12 * gamma_env) * np.sin(2.0 * np.pi * f_gamma * t_s + phi_gamma)

        lfp = pink + theta + gamma + rng.normal(1.0, 0.12) * erp_wave
        lfp_sum += lfp

        sig_fft = np.fft.fft(lfp, n=n_fft)
        conv = np.fft.ifft(sig_fft[None, :] * wavelets_fft, axis=1)
        start = w_len // 2
        spec = conv[:, start : start + n_pts]
        power_accum += np.abs(spec) ** 2

    mean_power = power_accum / n_trials
    mean_lfp = lfp_sum / n_trials

    keep = (t_pad >= t_start) & (t_pad <= t_end)
    t_out = t_pad[keep]
    power_crop = mean_power[:, keep]
    lfp_crop = mean_lfp[keep]

    whitened = power_crop * (freqs[:, None] / 14.0) ** 0.56
    power_db = 10.0 * np.log10(np.maximum(whitened, 1e-9))
    power_db -= np.percentile(power_db, 10.0)
    max_p = float(np.percentile(power_db, 99.8))
    if max_p > 1e-6:
        power_db = power_db * (18.8 / max_p)
    power_db = np.clip(power_db, 0.0, 20.0)

    return t_out, freqs, power_db, lfp_crop


def build_figure(out_path: Path, dpi: int = 240) -> tuple[float, tuple[int, int]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)

    (
        (cx, cy),
        (cbx, cby),
        (stx, sty),
        sulci,
        folia,
        (gx, gy, bold_masked),
        rois,
        connections,
    ) = build_anatomical_brain()
    t_ms, exc_raster, inh_raster, exc_mean, exc_ci, inh_mean, inh_ci = (
        simulate_spiking_population(rng)
    )
    t_lfp, freqs, power_db, mean_lfp = simulate_lfp_spectrogram(rng)

    with plt.rc.context(EDITORIAL_RC):
        fig, axs = plt.subplots(
            nrows=2,
            ncols=2,
            figsize=(7.2, 4.6),
            share=False,
        )
        fig.subplots_adjust(
            left=0.072,
            right=0.925,
            bottom=0.095,
            top=0.795,
            wspace=0.30,
            hspace=0.47,
        )

        # Editorial header matching Plotato showcase plates
        fig.text(
            0.032,
            0.955,
            "Neuroscience and Electrophysiology",
            fontsize=12.6,
            weight="bold",
            color=INK,
            ha="left",
            va="top",
        )
        fig.text(
            0.032,
            0.896,
            "Cortical BOLD activation, functional connectivity, population spiking, and evoked LFP oscillations",
            fontsize=7.45,
            color=INK_MUTED,
            ha="left",
            va="top",
        )

        # ------------------------------------------------------------------
        # (a) Anatomical Left-Lateral Human Brain: BOLD Map, Connectivity & Probe
        # ------------------------------------------------------------------
        ax0 = axs[0]
        ax0.axis("off")

        # Brainstem & cerebellum tucked cleanly behind cerebrum
        ax0.add_polygon(
            np.column_stack([stx, sty]),
            facecolor=STEM_FILL,
            edgecolor=INK,
            linewidth=0.82,
            alpha=1.0,
            zorder=1,
        )
        ax0.add_polygon(
            np.column_stack([cbx, cby]),
            facecolor=CEREB_FILL,
            edgecolor=INK,
            linewidth=0.88,
            alpha=1.0,
            zorder=2,
        )
        for fx, fy in folia:
            ax0.plot(fx, fy, color=FOLIA_INK, lw=0.48, alpha=0.88, zorder=3)

        # Archival stone cerebrum surface fill
        ax0.add_polygon(
            np.column_stack([cx, cy]),
            facecolor=BRAIN_FILL,
            edgecolor="none",
            alpha=1.0,
            zorder=4,
        )

        # Masked BOLD cortical activation hotspots strictly inside cerebrum (silky wada_terra)
        ax0.contourf(
            gx,
            gy,
            bold_masked,
            levels=np.linspace(1.4, 5.1, 16),
            cmap="wada_terra",
            vmin=-2.6,
            vmax=5.1,
            alpha=0.82,
            discrete=False,
            zorder=5,
        )

        # Crisp anatomical sulcal landmarks rendered over the cortical wash
        for sx_arr, sy_arr, slw, sal in sulci:
            ax0.plot(sx_arr, sy_arr, color=SULCUS_INK, lw=slw, alpha=sal, zorder=6)

        # Crisp outer cerebrum ink silhouette
        ax0.plot(cx, cy, color=INK, lw=1.15, zorder=7)

        # Functional-connectivity curved arcs between labeled cortical ROIs
        for src, dst, bend, lw_arc, al_arc in connections:
            bx, by = quadratic_arc(rois[src], rois[dst], bend=bend)
            ax0.plot(bx, by, color=BG_WHITE, lw=lw_arc + 1.0, alpha=0.62, zorder=8)
            ax0.plot(bx, by, color=INDIGO, lw=lw_arc, alpha=al_arc, zorder=9)

        # Cortical ROI nodes and clean non-overlapping labels
        roi_label_offsets = {
            "PFC": (-0.04, -0.14, "center", "top"),
            "M1": (-0.15, 0.04, "right", "bottom"),
            "S1": (0.06, -0.09, "left", "top"),
            "PPC": (0.10, 0.08, "left", "bottom"),
            "V1": (-0.06, -0.12, "right", "top"),
        }
        for name, (rx, ry) in rois.items():
            is_probe = name == "M1"
            ax0.scatter(
                [rx],
                [ry],
                color=VERMILION if is_probe else INDIGO,
                edgecolor=BG_WHITE,
                linewidth=0.95,
                s=28.0 if is_probe else 19.0,
                zorder=11,
            )
            ox, oy, ha_l, va_l = roi_label_offsets[name]
            ax0.text(
                rx + ox,
                ry + oy,
                name,
                color=VERMILION if is_probe else INK,
                fontsize=6.1,
                weight="bold",
                ha=ha_l,
                va=va_l,
                bbox={
                    "facecolor": BG_WHITE,
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "pad": 0.7,
                },
                zorder=12,
            )

        # Subtle microelectrode recording probe descending into M1 gyrus
        m1x, m1y = rois["M1"]
        probe_top = (m1x - 0.07, 0.78)
        ax0.plot(
            [probe_top[0], m1x],
            [probe_top[1], m1y],
            color=INK,
            lw=1.35,
            zorder=10,
        )
        ax0.scatter(
            [probe_top[0]],
            [probe_top[1]],
            color=INK,
            marker="s",
            s=11.0,
            zorder=11,
        )
        ax0.text(
            probe_top[0] - 0.07,
            probe_top[1] - 0.01,
            "M1 probe",
            color=VERMILION,
            fontsize=5.9,
            weight="bold",
            ha="right",
            va="center",
            zorder=12,
        )

        # Subtle anatomical orientation (A = Anterior, P = Posterior) and clean visual key
        ax0.text(-1.02, 0.01, "A", color=SLATE, fontsize=5.8, weight="bold", ha="right", va="center")
        ax0.text(1.03, 0.01, "P", color=SLATE, fontsize=5.8, weight="bold", ha="left", va="center")

        # Compact inline visual key tucked cleanly in lower-left empty whitespace
        ax0.scatter([-1.36], [-0.55], color="#C85D3B", s=17.0, alpha=0.88, zorder=10)
        ax0.text(
            -1.27,
            -0.55,
            r"BOLD ($z > 1.4$)",
            color="#8A2A22",
            fontsize=5.7,
            ha="left",
            va="center",
        )
        ax0.plot([-1.41, -1.31], [-0.68, -0.68], color=INDIGO, lw=1.3, zorder=10)
        ax0.text(
            -1.27,
            -0.68,
            "Coupling",
            color=INDIGO,
            fontsize=5.7,
            ha="left",
            va="center",
        )

        ax0.format(
            xlim=(-1.46, 1.38),
            ylim=(-0.78, 0.84),
            aspect="equal",
            title="(a) Cortical activation & functional network",
            titleloc="l",
            grid=False,
        )

        # ------------------------------------------------------------------
        # (b) Cortical Population Spike Raster (n = 40 units from M1 probe)
        # ------------------------------------------------------------------
        ax1 = axs[1]
        ax1.axvspan(0.0, 200.0, color=STIM_WASH, alpha=0.85, zorder=0)
        ax1.axvline(0.0, color=SLATE, ls="--", lw=0.85, alpha=0.9, zorder=2)

        exc_x = np.concatenate(exc_raster)
        exc_y = np.concatenate(
            [np.full(sp.size, i + 1.0) for i, sp in enumerate(exc_raster)]
        )
        ax1.vlines(
            exc_x,
            exc_y - 0.36,
            exc_y + 0.36,
            color=INDIGO,
            lw=0.72,
            alpha=0.9,
            zorder=4,
        )

        inh_x = np.concatenate(inh_raster)
        inh_y = np.concatenate(
            [np.full(sp.size, 31.0 + i) for i, sp in enumerate(inh_raster)]
        )
        ax1.vlines(
            inh_x,
            inh_y - 0.36,
            inh_y + 0.36,
            color=VERMILION,
            lw=0.78,
            alpha=0.92,
            zorder=4,
        )

        ax1.axhline(30.5, color="#CBD5E1", ls=":", lw=0.75, zorder=3)
        ax1.text(
            580.0,
            35.5,
            r"FS inhibitory ($n = 10$)",
            color=VERMILION,
            fontsize=6.0,
            weight="bold",
            ha="right",
            va="center",
            bbox={"facecolor": BG_WHITE, "edgecolor": "none", "alpha": 0.92, "pad": 1.6},
        )
        ax1.text(
            580.0,
            5.0,
            r"RS excitatory ($n = 30$)",
            color=INDIGO,
            fontsize=6.0,
            weight="bold",
            ha="right",
            va="center",
            bbox={"facecolor": BG_WHITE, "edgecolor": "none", "alpha": 0.92, "pad": 1.6},
        )
        ax1.text(
            100.0,
            45.6,
            "Stimulus",
            color="#8C5A44",
            fontsize=5.9,
            ha="center",
            va="top",
        )

        ax1.format(
            xlim=(-200.0, 600.0),
            ylim=(0.0, 47.0),
            xticks=[-200, 0, 200, 400, 600],
            yticks=[1, 10, 20, 30, 40],
            xlabel=r"Time ($t$, ms)",
            ylabel=r"Neuron index ($n$)",
            title="(b) M1 population spike raster",
            titleloc="l",
            grid=False,
        )

        # ------------------------------------------------------------------
        # (c) Trial-Averaged Firing Rate (PSTH) & Population Response
        # ------------------------------------------------------------------
        ax2 = axs[2]
        ax2.axvspan(0.0, 200.0, color=STIM_WASH, alpha=0.85, zorder=0)
        ax2.axvline(0.0, color=SLATE, ls="--", lw=0.85, alpha=0.9, zorder=2)

        ax2.fill_between(
            t_ms,
            np.clip(inh_mean - inh_ci, 0.0, None),
            inh_mean + inh_ci,
            color=VERMILION,
            alpha=0.18,
            zorder=3,
        )
        ax2.fill_between(
            t_ms,
            np.clip(exc_mean - exc_ci, 0.0, None),
            exc_mean + exc_ci,
            color=INDIGO,
            alpha=0.18,
            zorder=3,
        )
        ax2.plot(
            t_ms,
            inh_mean,
            color=VERMILION,
            lw=1.7,
            label="Inhibitory (FS)",
            zorder=5,
        )
        ax2.plot(
            t_ms,
            exc_mean,
            color=INDIGO,
            lw=1.7,
            label="Excitatory (RS)",
            zorder=5,
        )

        peak_i = int(np.argmax(inh_mean))
        t_pk = float(t_ms[peak_i])
        r_pk = float(inh_mean[peak_i])
        ax2.scatter(
            [t_pk],
            [r_pk],
            color=VERMILION,
            edgecolor=BG_WHITE,
            linewidth=0.8,
            s=22.0,
            zorder=6,
        )
        ax2.annotate(
            f"Peak ({t_pk:.0f} ms)",
            xy=(t_pk + 5.0, r_pk - 1.5),
            xytext=(150.0, 49.0),
            fontsize=6.1,
            color=VERMILION,
            weight="bold",
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.75},
        )
        ax2.text(
            100.0,
            92.5,
            "Stimulus",
            color="#8C5A44",
            fontsize=5.9,
            ha="center",
            va="top",
        )
        ax2.legend(loc="ur", frameon=False, fontsize=6.2)
        ax2.format(
            xlim=(-200.0, 600.0),
            ylim=(0.0, 96.0),
            xticks=[-200, 0, 200, 400, 600],
            yticks=[0, 20, 40, 60, 80],
            xlabel=r"Time ($t$, ms)",
            ylabel=r"Firing rate ($r$, Hz)",
            title="(c) Trial-averaged population PSTH",
            titleloc="l",
            grid=True,
            gridcolor=GRID_LIGHT,
            gridlinewidth=0.5,
        )

        # ------------------------------------------------------------------
        # (d) Stimulus-Evoked LFP Time-Frequency Spectrogram & Mean LFP Trace
        # ------------------------------------------------------------------
        ax3 = axs[3]
        ax3.pcolormesh(
            t_lfp,
            freqs,
            power_db,
            cmap="wada_sunset",
            vmin=0.0,
            vmax=20.0,
            discrete=False,
            colorbar="r",
            colorbar_kw={
                "label": "Power (dB)",
                "width": 0.08,
                "pad": 0.06,
                "ticks": [0, 5, 10, 15, 20],
            },
        )
        ax3.contour(
            t_lfp,
            freqs,
            power_db,
            levels=[11.0, 15.0],
            colors=[CREAM],
            linewidths=0.6,
            alpha=0.68,
            discrete=False,
            zorder=4,
        )
        ax3.axvline(0.0, color=CREAM, ls="--", lw=0.9, alpha=0.92, zorder=5)
        ax3.axvline(200.0, color=CREAM, ls=":", lw=0.7, alpha=0.55, zorder=5)

        lfp_scaled = 85.5 + 4.2 * (mean_lfp / np.max(np.abs(mean_lfp)))
        ax3.plot(t_lfp, lfp_scaled, color=CREAM, lw=0.95, alpha=0.9, zorder=6)
        ax3.text(
            582.0,
            97.5,
            "Mean LFP",
            color=CREAM,
            fontsize=5.7,
            ha="right",
            va="top",
        )
        ax3.text(
            152.0,
            71.0,
            r"$\gamma$ burst",
            color=CREAM,
            fontsize=6.2,
            weight="bold",
            ha="center",
            va="bottom",
        )
        ax3.text(
            475.0,
            16.5,
            r"$\theta$ baseline",
            color=CREAM,
            fontsize=5.9,
            ha="center",
            va="bottom",
        )

        ax3.format(
            xlim=(-200.0, 600.0),
            ylim=(4.0, 100.0),
            xticks=[-200, 0, 200, 400, 600],
            yticks=[10, 30, 50, 70, 90],
            xlabel=r"Time ($t$, ms)",
            ylabel=r"Frequency ($f$, Hz)",
            title="(d) Evoked LFP spectrogram & mean trace",
            titleloc="l",
            grid=False,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.save(str(out_path), dpi=dpi, facecolor=BG_WHITE)

    elapsed = time.perf_counter() - t0
    return elapsed, (int(round(7.2 * dpi)), int(round(4.6 * dpi)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the Neuroscience & Electrophysiology showcase figure in Plotato."
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=None,
        help="Optional positional output image path (defaults to neuroscience_electrophysiology.png)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path (default: neuroscience_electrophysiology.png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=240,
        help="Output PNG resolution in DPI (default: 240)",
    )
    args = parser.parse_args()
    out_path = args.out or args.output or Path("neuroscience_electrophysiology.png")
    elapsed, dims = build_figure(out_path, dpi=args.dpi)
    print(f"Rendered {out_path} ({dims[0]}x{dims[1]} px @ {args.dpi} DPI) in {elapsed:.3f} s")


if __name__ == "__main__":
    main()

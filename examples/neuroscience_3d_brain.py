"""Render a standalone 3D Anatomical Human Brain showcase plate natively in Plotato.

Constructs a high-resolution, anatomically proportioned two-hemisphere human
cerebral cortex, sculpted gyral/sulcal relief (including longitudinal
interhemispheric fissure, Sylvian fissure, central sulcus, STS, and IPS),
bilateral cerebellar lobes with horizontal folia, and brainstem in MNI152
stereotactic millimeter coordinates. Overlays mocked task-evoked cortical BOLD
activation (z-score) with 3-point studio lighting and sulcal ambient occlusion,
plus 3D intra- and inter-hemispheric functional connectome arcs linking labeled
cortical ROIs (PFC, M1, S1, PPC, V1).

Usage:
    python examples/neuroscience_3d_brain.py
    python examples/neuroscience_3d_brain.py --out neuroscience_3d_brain.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import plotato as plt

# Pure white archival canvas & Sanzo Wada editorial tones
BG_WHITE = "#FFFFFF"
INK = "#1A1D21"
INK_MUTED = "#5C6470"
SLATE = "#6B7280"
SPINE_COLOR = "#333A45"

INDIGO = "#1D3557"      # Intra-hemispheric connectome pathways
VERMILION = "#C84B31"   # Primary active hub accent
TEAL = "#2D6A4F"        # Inter-hemispheric callosal bridges
OCHRE = "#D49A2A"       # Secondary highlight

# Register a cohesive Sanzo Wada archival-stone-to-terracotta cortical BOLD colormap
CORTEX_BOLD_STOPS = [
    (0.00, (0.925, 0.902, 0.863)),  # #ECE6DC archival cortical parchment
    (0.24, (0.918, 0.875, 0.816)),  # warm sandstone threshold transition
    (0.45, (0.894, 0.706, 0.514)),  # soft amber-terracotta
    (0.68, (0.824, 0.447, 0.286)),  # wada_terra vermilion-terracotta (#D27249)
    (0.86, (0.702, 0.247, 0.180)),  # deep vermilion oxide
    (1.00, (0.490, 0.118, 0.102)),  # deep wada_terra crimson (#7D1E1A)
]

cmap_cortex_bold = plt.ContinuousColormap(
    ["#ECE6DC", "#EADFD0", "#E4B483", "#D27249", "#B33F2E", "#7D1E1A"],
    name="wada_cortex_bold",
)
plt.register_cmaps({"wada_cortex_bold": cmap_cortex_bold})

EDITORIAL_RC = {
    "figure.facecolor": BG_WHITE,
    "axes.facecolor": BG_WHITE,
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 0.65,
    "text.color": INK,
    "meta.color": INK,
    "tick.dir": "out",
    "tick.len": 2.6,
    "tick.width": 0.6,
    "tick.color": SPINE_COLOR,
    "tick.labelcolor": "#374151",
    "tick.labelsize": 6.6,
    "tick.minor": False,
    "legend.frameon": False,
    "legend.fontsize": 6.5,
    "title.color": INK,
    "title.size": 8.4,
    "title.weight": "bold",
    "label.color": INK,
    "label.size": 7.2,
    "label.pad": 4.0,
    "font.size": 7.4,
}


def sample_bold_cmap(vals: np.ndarray, vmin: float = 0.0, vmax: float = 5.2) -> np.ndarray:
    """Evaluate the archival-to-terracotta cortical BOLD colormap in RGB (0..1)."""
    t = np.clip((vals - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    stops_t = np.array([s[0] for s in CORTEX_BOLD_STOPS], dtype=np.float64)
    stops_rgb = np.array([s[1] for s in CORTEX_BOLD_STOPS], dtype=np.float64)
    rgb = np.empty(t.shape + (3,), dtype=np.float64)
    for ch in range(3):
        rgb[..., ch] = np.interp(t, stops_t, stops_rgb[:, ch])
    return rgb


def compute_grid_normals(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, flip_outward: bool = True
) -> np.ndarray:
    """Compute smooth unit outward surface normals on a 2D parametric mesh grid."""
    dx_u, dx_v = np.gradient(x)
    dy_u, dy_v = np.gradient(y)
    dz_u, dz_v = np.gradient(z)

    nx = dy_u * dz_v - dz_u * dy_v
    ny = dz_u * dx_v - dx_u * dz_v
    nz = dx_u * dy_v - dy_u * dx_v

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    n = np.stack([nx / norm, ny / norm, nz / norm], axis=-1)

    if flip_outward:
        cx, cy, cz = float(np.mean(x)), float(np.mean(y)), float(np.mean(z))
        radial = np.stack([x - cx, y - cy, z - cz], axis=-1)
        if float(np.mean(np.sum(n * radial, axis=-1))) < 0.0:
            n = -n
    return n


def studio_shade(
    base_rgb: np.ndarray,
    normals: np.ndarray,
    sulc_depth: np.ndarray,
    view_dir: np.ndarray,
    *,
    ao_strength: float = 0.42,
    spec_strength: float = 0.13,
) -> np.ndarray:
    """Apply museum-grade 3-point studio lighting + sulcal ambient occlusion."""
    key_l = np.array([-0.46, 0.52, 0.72], dtype=np.float64)
    key_l /= np.linalg.norm(key_l)
    fill_l = np.array([0.65, -0.28, 0.40], dtype=np.float64)
    fill_l /= np.linalg.norm(fill_l)
    rim_l = np.array([0.25, -0.82, 0.51], dtype=np.float64)
    rim_l /= np.linalg.norm(rim_l)

    ndotl_key = np.clip(np.sum(normals * key_l, axis=-1), 0.0, 1.0)
    diff_key = 0.56 * (0.40 + 0.60 * ndotl_key)
    diff_fill = 0.24 * np.clip(np.sum(normals * fill_l, axis=-1), 0.0, 1.0)
    diff_rim = 0.14 * np.clip(np.sum(normals * rim_l, axis=-1), 0.0, 1.0)
    ambient = 0.24

    half_v = key_l + view_dir
    half_v /= np.linalg.norm(half_v)
    ndoth = np.clip(np.sum(normals * half_v, axis=-1), 0.0, 1.0)
    spec = spec_strength * (ndoth ** 18.0) * (1.0 - 0.75 * sulc_depth)

    ndotv = np.clip(np.sum(normals * view_dir, axis=-1), 0.0, 1.0)
    fresnel = 0.07 * ((1.0 - ndotv) ** 2.6)

    ao = 1.0 - ao_strength * np.clip(sulc_depth, 0.0, 1.0)
    illum = (ambient + diff_key + diff_fill + diff_rim) * ao

    rgb = base_rgb * illum[..., None] + (spec + fresnel)[..., None] * np.array(
        [1.0, 0.985, 0.96]
    )
    rgb -= (0.055 * sulc_depth)[..., None] * np.array([0.55, 0.44, 0.34])
    rgb = np.clip(rgb, 0.0, 1.0)

    rgba = np.ones(base_rgb.shape[:-1] + (4,), dtype=np.float64)
    rgba[..., :3] = rgb
    return rgba


def cortical_bold_field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Evaluate mocked task-evoked bilateral cortical BOLD z-score in MNI152 mm."""
    clusters = [
        # (x0, y0, z0, sx, sy, sz, amp)
        (-38.0, -14.0, 52.0, 17.0, 16.0, 15.0, 5.15),  # Left M1 (primary motor peak)
        (36.0, -16.0, 51.0, 16.0, 15.0, 14.0, 3.85),   # Right M1 (contralateral)
        (-48.0, -32.0, 44.0, 15.0, 14.0, 14.0, 4.15),  # Left S1 (somatosensory)
        (-36.0, -62.0, 44.0, 18.0, 17.0, 15.0, 4.10),  # Left PPC (dorsal attention)
        (34.0, -64.0, 44.0, 17.0, 16.0, 14.0, 3.45),   # Right PPC
        (-38.0, 38.0, 22.0, 18.0, 20.0, 16.0, 4.05),   # Left DLPFC (executive)
        (36.0, 40.0, 21.0, 17.0, 18.0, 15.0, 3.25),    # Right DLPFC
        (-16.0, -92.0, 4.0, 16.0, 15.0, 15.0, 4.80),   # Left V1 (visual pole)
        (16.0, -92.0, 4.0, 16.0, 15.0, 15.0, 4.50),    # Right V1
    ]
    field = np.zeros_like(x, dtype=np.float64)
    for x0, y0, z0, sx, sy, sz, amp in clusters:
        d2 = ((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2 + ((z - z0) / sz) ** 2
        field = np.maximum(field, amp * np.exp(-0.5 * d2))
    gate = 1.0 / (1.0 + np.exp(-2.8 * (field - 1.35)))
    return np.clip(field * gate, 0.0, 5.2)


def build_hemisphere(
    side: int,
    n_u: int = 112,
    n_v: int = 136,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a sculpted 3D cerebral hemisphere in MNI152 mm (side=-1 Left, +1 Right)."""
    theta = np.linspace(0.02, np.pi - 0.02, n_u)
    phi = np.linspace(0.0, 2.0 * np.pi, n_v)
    th, ph = np.meshgrid(theta, phi, indexing="ij")

    sy = np.cos(th)                  # -1 posterior (occipital) .. +1 anterior (frontal)
    sx = np.sin(th) * np.cos(ph)     # medial-lateral direction
    sz = np.sin(th) * np.sin(ph)     # inferior-superior direction

    lat = side * sx

    # Smooth medial-wall flattening with crisp dorsal parasagittal roll into longitudinal fissure
    med_blend = 0.5 * (1.0 + np.tanh(lat * 5.0))
    lat_shaped = med_blend * (np.maximum(lat, 0.0) ** 0.88) - (
        1.0 - med_blend
    ) * 0.055 * np.abs(np.minimum(lat, 0.0))

    # Realistic human A-P proportions: ~174 mm long, ~136 mm bilateral width, ~110 mm tall
    w_ap = 1.0 - 0.20 * np.maximum(sy, 0.0) ** 1.55 - 0.26 * np.maximum(-sy, 0.0) ** 1.65
    w_ap += 0.08 * np.exp(-((sy + 0.12) / 0.42) ** 2)

    h_ap = 1.0 - 0.16 * np.maximum(sy, 0.0) ** 1.75 - 0.24 * np.maximum(-sy, 0.0) ** 1.55
    h_ap += 0.07 * np.exp(-((sy + 0.06) / 0.44) ** 2)

    # Distinct longitudinal interhemispheric fissure widening gently toward poles
    fissure_gap = 3.6 + 3.4 * (sy ** 4) + 2.0 * np.maximum(-sz, 0.0) ** 2
    x = side * (
        fissure_gap
        + 63.0 * w_ap * np.maximum(lat_shaped, 0.0)
        + 63.0 * np.minimum(lat_shaped, 0.0)
    )
    y = -15.0 + 88.0 * sy
    z = 11.0 + 52.5 * h_ap * sz

    # Gentle parasagittal dip right along the longitudinal fissure rim for unmistakable cleft
    fissure_rim = np.exp(-((np.abs(x) - 5.5) / 6.5) ** 2) * np.maximum(sz, 0.0)
    z -= 4.2 * fissure_rim

    # Temporal lobe lateral-inferior bulge + rounded anterior temporal pole
    temp_y = np.exp(-((sy + 0.05) / 0.34) ** 2)
    temp_z = np.exp(-((sz + 0.48) / 0.34) ** 2)
    temp_lat = np.clip((lat - 0.16) / 0.65, 0.0, 1.0) ** 1.2
    temp_mask = temp_y * temp_z * temp_lat
    z -= 15.5 * temp_mask
    x += side * 6.0 * temp_mask
    y += 5.5 * temp_mask * np.exp(-((sy - 0.12) / 0.22) ** 2)

    # Orbital frontal upward concavity anterior to temporal pole
    orb_mask = 0.5 * (1.0 + np.tanh((sy - 0.28) * 5.0)) * np.maximum(-sz, 0.0) ** 1.35
    z += 16.0 * orb_mask

    # Tentorial bevel underneath occipital lobe to cradle cerebellum
    tent_mask = 0.5 * (1.0 + np.tanh((-sy - 0.30) * 4.5)) * np.maximum(-sz, 0.0) ** 1.25
    z += 22.0 * tent_mask

    # Gentle dorsal-pole curvature
    z -= 5.5 * np.maximum(sy, 0.0) ** 2.2 * (1.0 - 0.35 * np.maximum(sz, 0.0))
    z -= 4.5 * np.maximum(-sy, 0.0) ** 2.4 * np.maximum(sz, 0.0)

    # ------------------------------------------------------------------
    # Anatomical sulcal landmarks + crisp domain-warped cortical gyri/sulci
    # ------------------------------------------------------------------
    lat_vis = np.clip((lat + 0.08) / 0.42, 0.0, 1.0)

    # 1. Sylvian fissure (lateral sulcus)
    sylv_z = -7.0 - 0.32 * (y - 12.0) + 0.0020 * (y - 12.0) ** 2
    sylv_env = (
        np.exp(-((y + 8.0) / 34.0) ** 2)
        * np.clip((lat - 0.35) / 0.45, 0.0, 1.0)
        * (0.5 * (1.0 + np.tanh((y + 44.0) / 8.0)))
        * (0.5 * (1.0 + np.tanh((32.0 - y) / 8.0)))
    )
    sylv_groove = np.exp(-((z - sylv_z) / 4.8) ** 2) * sylv_env

    # 2. Central sulcus (Rolando) separating M1 and S1
    cent_y = -22.0 + 0.38 * (60.0 - z) + 3.0 * np.sin((z - 24.0) * 0.15)
    cent_env = (
        0.5 * (1.0 + np.tanh((z - 12.0) / 6.0))
        * np.clip((lat + 0.06) / 0.34, 0.0, 1.0)
    )
    cent_groove = np.exp(-((y - cent_y) / 4.0) ** 2) * cent_env

    # 3. Superior temporal sulcus (STS)
    sts_z = sylv_z - 15.5
    sts_env = np.exp(-((y + 14.0) / 34.0) ** 2) * np.clip((lat - 0.42) / 0.45, 0.0, 1.0)
    sts_groove = np.exp(-((z - sts_z) / 3.9) ** 2) * sts_env

    # 4. Intraparietal sulcus (IPS)
    ips_z = 42.0 - 0.22 * (-36.0 - y)
    ips_env = (
        0.5 * (1.0 + np.tanh((-26.0 - y) / 7.0))
        * 0.5 * (1.0 + np.tanh((y + 84.0) / 7.0))
        * np.clip((lat - 0.20) / 0.45, 0.0, 1.0)
    )
    ips_groove = np.exp(-((z - ips_z) / 4.0) ** 2) * ips_env

    # 5. Crisp multi-scale domain-warped gyral/sulcal folding
    xw = x * 0.125 + 0.58 * np.sin(y * 0.072 + z * 0.062)
    yw = y * 0.122 + 0.58 * np.cos(z * 0.070 - x * 0.058)
    zw = z * 0.125 + 0.52 * np.sin(x * 0.065 + y * 0.065)

    w1 = np.abs(np.sin(1.42 * yw + 0.92 * zw + 0.68 * np.sin(1.12 * xw)))
    w2 = np.abs(np.sin(1.34 * xw - 1.12 * zw + 0.72 * np.cos(1.16 * yw)))
    w3 = np.abs(np.sin(1.72 * yw - 0.84 * xw + 0.56 * np.sin(1.28 * zw)))
    sulc_organic = (
        0.46 * np.exp(-4.0 * w1)
        + 0.34 * np.exp(-4.0 * w2)
        + 0.20 * np.exp(-4.2 * w3)
    )
    pole_fade = np.clip(np.sin(th) / 0.22, 0.0, 1.0)
    sulc_organic *= (0.24 + 0.76 * lat_vis) * pole_fade

    # Add deep ambient occlusion along the medial longitudinal fissure wall
    fissure_ao = 0.55 * np.exp(-((np.abs(x) - 4.5) / 5.5) ** 2) * (1.0 - 0.5 * med_blend)

    total_sulc = np.clip(
        0.92 * sulc_organic
        + 0.98 * sylv_groove
        + 0.82 * cent_groove
        + 0.54 * sts_groove
        + 0.50 * ips_groove,
        0.0,
        1.25,
    )

    cx_h = side * 26.0
    cy_h = -15.0
    cz_h = 8.0
    rx, ry, rz = x - cx_h, y - cy_h, z - cz_h
    rn = np.sqrt(rx * rx + ry * ry + rz * rz) + 1e-9
    disp_mm = -4.0 * total_sulc
    x += disp_mm * (rx / rn)
    y += disp_mm * (ry / rn)
    z += disp_mm * (rz / rn)

    sulc_norm = np.clip(total_sulc / 1.02 + fissure_ao, 0.0, 1.0)
    return x, y, z, sulc_norm


def build_cerebellum_lobe(
    side: int, n_u: int = 46, n_v: int = 66
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct one sculpted cerebellar hemisphere with fine horizontal folia."""
    theta = np.linspace(0.03, np.pi - 0.03, n_u)
    phi = np.linspace(0.0, 2.0 * np.pi, n_v)
    th, ph = np.meshgrid(theta, phi, indexing="ij")

    sx = np.sin(th) * np.cos(ph)
    sy = np.sin(th) * np.sin(ph)
    sz = np.cos(th)

    x = side * (25.0 + 25.5 * sx)
    y = -65.0 + 22.5 * sy - 3.0 * np.abs(sx)
    z = -33.0 + 16.5 * sz - 2.5 * sy

    folia = 0.5 * (1.0 - np.cos(1.05 * (z + 0.08 * y)))
    folia *= np.clip(np.sin(th) / 0.24, 0.0, 1.0)
    r_disp = -1.25 * folia
    x += r_disp * sx
    y += r_disp * sy
    z += r_disp * sz
    return x, y, z, 0.62 * folia


def build_brainstem(
    n_u: int = 36, n_v: int = 44
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct an understated anatomical pons and tapering medulla."""
    u = np.linspace(0.0, 1.0, n_u)
    v = np.linspace(0.0, 2.0 * np.pi, n_v)
    uu, vv = np.meshgrid(u, v, indexing="ij")

    z = -18.0 - 44.0 * uu
    y_center = -24.0 - 11.5 * uu
    pons_bulge = 4.8 * np.exp(-((uu - 0.34) / 0.20) ** 2)
    rad_x = 13.5 * (1.0 - 0.40 * uu) + 0.55 * pons_bulge
    rad_y = 12.5 * (1.0 - 0.38 * uu) + pons_bulge * (0.5 + 0.5 * np.sin(vv))

    x = rad_x * np.cos(vv)
    y = y_center + rad_y * np.sin(vv)
    sulc = 0.14 * np.exp(-((np.cos(vv)) / 0.18) ** 2) * np.exp(-((uu - 0.35) / 0.25) ** 2)
    return x, y, z, sulc


def snap_to_surface(
    target: tuple[float, float, float],
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    normals: np.ndarray,
    lift_mm: float = 3.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Snap a target MNI coordinate to the nearest cortical mesh vertex + outward lift."""
    tx, ty, tz = target
    d2 = (x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2
    idx = np.unravel_index(int(np.argmin(d2)), x.shape)
    pt = np.array([x[idx], y[idx], z[idx]], dtype=np.float64)
    nrm = normals[idx]
    return pt + lift_mm * nrm, nrm


def elevated_arc_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    arch_mm: float = 20.0,
    center: tuple[float, float, float] = (0.0, -15.0, 8.0),
    n_pts: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a smooth 3D cubic Bezier connectome arc curving cleanly over the cortex."""
    c = np.array(center, dtype=np.float64)
    m = 0.5 * (p0 + p1)
    out = m - c
    out_norm = float(np.linalg.norm(out))
    out = np.array([0.0, 0.0, 1.0]) if out_norm < 1e-6 else out / out_norm

    c1 = 0.68 * p0 + 0.32 * p1 + arch_mm * out
    c2 = 0.32 * p0 + 0.68 * p1 + arch_mm * out
    t = np.linspace(0.0, 1.0, n_pts)[:, None]
    pts = (
        (1.0 - t) ** 3 * p0
        + 3.0 * (1.0 - t) ** 2 * t * c1
        + 3.0 * (1.0 - t) * t**2 * c2
        + t**3 * p1
    )
    return pts[:, 0], pts[:, 1], pts[:, 2]


def project_3d_to_axes_frac(
    pt: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    elev_deg: float,
    azim_deg: float,
    distance: float,
    aspect: float = 1.38,
    fov_deg: float = 38.0,
) -> tuple[float, float]:
    """Mirror Plotato's Camera3D perspective projection into 3D axes-fraction coordinates."""
    nx = (pt[0] - xlim[0]) / (xlim[1] - xlim[0]) - 0.5
    ny = (pt[1] - ylim[0]) / (ylim[1] - ylim[0]) - 0.5
    nz = (pt[2] - zlim[0]) / (zlim[1] - zlim[0]) - 0.5
    p = np.array([nx, ny, nz], dtype=np.float64)

    er = np.deg2rad(elev_deg)
    ar = np.deg2rad(azim_deg)
    eye = distance * np.array([np.cos(er) * np.cos(ar), np.cos(er) * np.sin(ar), np.sin(er)])
    f = -eye / np.linalg.norm(eye)
    up = np.array([0.0, 0.0, 1.0])
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)

    rel = p - eye
    xc = float(np.dot(rel, s))
    yc = float(np.dot(rel, u))
    zc = float(np.dot(rel, f))
    scale = 1.0 / np.tan(0.5 * np.deg2rad(fov_deg))
    ndc_x = (xc * scale / aspect) / max(zc, 1e-6)
    ndc_y = (yc * scale) / max(zc, 1e-6)
    return 0.5 + 0.5 * ndc_x, 0.5 + 0.5 * ndc_y


def build_figure(out_path: Path, dpi: int = 240) -> tuple[float, tuple[int, int]]:
    t0 = time.perf_counter()

    # 3/4 oblique left-anterior-superior view displaying BOTH hemispheres,
    # longitudinal interhemispheric fissure, Sylvian/temporal anatomy, and cerebellum
    elev_deg = 25.0
    azim_deg = 138.0
    distance = 2.24
    elev_r = np.deg2rad(elev_deg)
    azim_r = np.deg2rad(azim_deg)
    view_dir = np.array(
        [np.cos(elev_r) * np.cos(azim_r), np.cos(elev_r) * np.sin(azim_r), np.sin(elev_r)],
        dtype=np.float64,
    )

    # Build sculpted anatomical 3D surfaces in MNI152 stereotactic mm
    lx, ly, lz, l_sulc = build_hemisphere(-1)
    rx, ry, rz, r_sulc = build_hemisphere(+1)
    l_nrm = compute_grid_normals(lx, ly, lz)
    r_nrm = compute_grid_normals(rx, ry, rz)

    l_bold = cortical_bold_field(lx, ly, lz)
    r_bold = cortical_bold_field(rx, ry, rz)

    l_rgba = studio_shade(sample_bold_cmap(l_bold), l_nrm, l_sulc, view_dir)
    r_rgba = studio_shade(sample_bold_cmap(r_bold), r_nrm, r_sulc, view_dir)

    cb_parts = []
    for side in (-1, +1):
        cbx, cby, cbz, cb_sulc = build_cerebellum_lobe(side)
        cb_nrm = compute_grid_normals(cbx, cby, cbz)
        cb_base = np.broadcast_to(
            np.array([0.848, 0.816, 0.768], dtype=np.float64), cbx.shape + (3,)
        ).copy()
        cb_rgba = studio_shade(
            cb_base, cb_nrm, cb_sulc, view_dir, ao_strength=0.40, spec_strength=0.06
        )
        cb_parts.append((cbx, cby, cbz, cb_rgba))

    stx, sty, stz, st_sulc = build_brainstem()
    st_nrm = compute_grid_normals(stx, sty, stz)
    st_base = np.broadcast_to(
        np.array([0.884, 0.860, 0.824], dtype=np.float64), stx.shape + (3,)
    ).copy()
    st_rgba = studio_shade(
        st_base, st_nrm, st_sulc, view_dir, ao_strength=0.22, spec_strength=0.06
    )

    # Snap 3D cortical ROIs directly onto the sculpted hemisphere surfaces
    left_targets = {
        "PFC": (-42.0, 40.0, 22.0),
        "M1": (-40.0, -14.0, 52.0),
        "S1": (-50.0, -32.0, 44.0),
        "PPC": (-38.0, -64.0, 42.0),
        "V1": (-28.0, -86.0, 12.0),
    }
    right_targets = {
        "PFC_R": (40.0, 40.0, 21.0),
        "M1_R": (38.0, -16.0, 51.0),
        "PPC_R": (36.0, -64.0, 44.0),
    }
    roi_pts: dict[str, np.ndarray] = {}
    roi_nrms: dict[str, np.ndarray] = {}
    for name, tgt in left_targets.items():
        roi_pts[name], roi_nrms[name] = snap_to_surface(tgt, lx, ly, lz, l_nrm, lift_mm=3.5)
    for name, tgt in right_targets.items():
        roi_pts[name], roi_nrms[name] = snap_to_surface(tgt, rx, ry, rz, r_nrm, lift_mm=3.5)

    # Equal cubic MNI spans (176 mm each) keep 3D cortical proportions 100% undistorted
    xlim = (-88.0, 88.0)
    ylim = (-103.0, 73.0)
    zlim = (-78.0, 98.0)

    with plt.rc.context(EDITORIAL_RC):
        fig, ax = plt.subplots(
            nrows=1,
            ncols=1,
            proj="3d",
            figsize=(6.8, 5.2),
        )
        fig.subplots_adjust(left=0.05, right=0.80, bottom=0.10, top=0.79)
        axes_aspect = (0.75 * 6.8) / (0.69 * 5.2)

        # Editorial header matching Plotato showcase plates
        fig.text(
            0.036,
            0.955,
            "Human Cortical Surface & 3D Functional Connectome",
            fontsize=12.4,
            weight="bold",
            color=INK,
            ha="left",
            va="top",
        )
        fig.text(
            0.036,
            0.898,
            "Parametric two-hemisphere MNI152 cortex with task-evoked BOLD activation and white-matter pathways",
            fontsize=7.45,
            color=INK_MUTED,
            ha="left",
            va="top",
        )

        # Render brainstem, cerebellum, and both cerebral hemispheres via native Z-buffered 3D surface
        ax.plot_surface(stx, sty, stz, facecolors=st_rgba)
        for cbx, cby, cbz, cb_rgba in cb_parts:
            ax.plot_surface(cbx, cby, cbz, facecolors=cb_rgba)
        ax.plot_surface(rx, ry, rz, facecolors=r_rgba)
        ax.plot_surface(
            lx,
            ly,
            lz,
            facecolors=l_rgba,
            cmap="wada_cortex_bold",
            vmin=0.0,
            vmax=5.2,
            colorbar="r",
            colorbar_kw={
                "label": r"Cortical BOLD ($z$-score)",
                "width": 0.10,
                "pad": 0.14,
                "ticks": [0, 1, 2, 3, 4, 5],
            },
        )

        # 3D intra-hemispheric functional connectome pathways (deep indigo)
        intra_arcs = [
            ("V1", "PPC", 18.0, 3.2),
            ("PPC", "M1", 21.0, 3.4),
            ("S1", "M1", 12.0, 2.9),
            ("PFC", "M1", 23.0, 3.2),
            ("PFC", "PPC", 28.0, 2.2),
        ]
        for idx_a, (u, v, arch, lw_a) in enumerate(intra_arcs):
            ax_x, ax_y, ax_z = elevated_arc_3d(roi_pts[u], roi_pts[v], arch_mm=arch)
            ax.plot3d(
                ax_x,
                ax_y,
                ax_z,
                color=INDIGO,
                lw=lw_a,
                alpha=0.95,
                label="Intra-hemispheric pathway" if idx_a == 0 else None,
            )

        # 3D inter-hemispheric callosal bridges arching cleanly over longitudinal fissure (sage teal)
        callosal_arcs = [
            ("M1", "M1_R", 24.0, 3.0),
            ("PFC", "PFC_R", 22.0, 2.6),
            ("PPC", "PPC_R", 21.0, 2.5),
        ]
        for idx_c, (u, v, arch, lw_c) in enumerate(callosal_arcs):
            ax_x, ax_y, ax_z = elevated_arc_3d(roi_pts[u], roi_pts[v], arch_mm=arch)
            ax.plot3d(
                ax_x,
                ax_y,
                ax_z,
                color=TEAL,
                lw=lw_c,
                alpha=0.94,
                label="Callosal bridge (L to R)" if idx_c == 0 else None,
            )

        # 3D cortical ROI hub markers
        l_hub_coords = np.array([roi_pts[k] for k in ("PFC", "S1", "PPC", "V1")])
        ax.scatter3d(
            l_hub_coords[:, 0],
            l_hub_coords[:, 1],
            l_hub_coords[:, 2],
            color=INDIGO,
            s=48.0,
            alpha=0.98,
            label="Cortical ROI hub",
        )
        m1_pt = roi_pts["M1"]
        ax.scatter3d(
            [m1_pt[0]],
            [m1_pt[1]],
            [m1_pt[2]],
            color=VERMILION,
            s=64.0,
            alpha=0.98,
            label="Primary motor peak (M1)",
        )
        r_hub_coords = np.array([roi_pts[k] for k in ("PFC_R", "M1_R", "PPC_R")])
        ax.scatter3d(
            r_hub_coords[:, 0],
            r_hub_coords[:, 1],
            r_hub_coords[:, 2],
            color=TEAL,
            s=38.0,
            alpha=0.96,
        )

        # Crisp 3D leader stems and exact-projected non-overlapping ROI callout labels
        callout_specs = {
            "PFC": (np.array([-10.0, 20.0, -18.0]), "right", "top", INK),
            "M1": (np.array([-6.0, 6.0, 26.0]), "center", "bottom", VERMILION),
            "S1": (np.array([-20.0, -4.0, -24.0]), "left", "top", INK),
            "PPC": (np.array([-6.0, -16.0, 22.0]), "left", "bottom", INK),
            "V1": (np.array([-8.0, -24.0, 4.0]), "left", "center", INK),
        }
        for name, (offset_mm, ha_l, va_l, col_l) in callout_specs.items():
            p_start = roi_pts[name]
            p_end = p_start + offset_mm
            ax.plot3d(
                [p_start[0], p_end[0]],
                [p_start[1], p_end[1]],
                [p_start[2], p_end[2]],
                color=SPINE_COLOR,
                lw=0.9,
                alpha=0.85,
            )
            fx, fy = project_3d_to_axes_frac(
                p_end, xlim, ylim, zlim, elev_deg, azim_deg, distance, aspect=axes_aspect
            )
            ax.text(
                fx,
                fy,
                name,
                color=col_l,
                fontsize=7.0,
                weight="bold",
                ha=ha_l,
                va=va_l,
                bbox={"facecolor": BG_WHITE, "edgecolor": "none", "alpha": 0.86, "pad": 1.2},
                in_axes_fraction=True,
            )

        ax.view_init(elev=elev_deg, azim=azim_deg, distance=distance)
        ax.format(
            xlim=xlim,
            ylim=ylim,
            zlim=zlim,
            xticks=[-50, 0, 50],
            yticks=[-80, -40, 0, 40],
            xlabel=r"MNI $x$ (mm)",
            ylabel="",
            zlabel=r"MNI $z$ (mm)",
        )
        # Position MNI y label neatly along the lower-right projected Y-axis edge
        ax.text(
            0.78,
            0.04,
            r"MNI $y$ (mm)",
            fontsize=7.2,
            color=INK,
            ha="center",
            va="center",
            in_axes_fraction=True,
        )
        ax.legend(loc="ul", frameon=False, fontsize=6.4, bbox_to_anchor=(-0.07, 1.09))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.save(str(out_path), dpi=dpi, facecolor=BG_WHITE)

    elapsed = time.perf_counter() - t0
    return elapsed, (int(round(6.8 * dpi)), int(round(5.2 * dpi)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a standalone 3D Anatomical Human Brain figure in Plotato."
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=None,
        help="Optional positional output image path (defaults to neuroscience_3d_brain.png)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path (default: neuroscience_3d_brain.png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=240,
        help="Output PNG resolution in DPI (default: 240)",
    )
    args = parser.parse_args()
    out_path = args.out or args.output or Path("neuroscience_3d_brain.png")
    elapsed, dims = build_figure(out_path, dpi=args.dpi)
    print(f"Rendered {out_path} ({dims[0]}x{dims[1]} px @ {args.dpi} DPI) in {elapsed:.3f} s")


if __name__ == "__main__":
    main()

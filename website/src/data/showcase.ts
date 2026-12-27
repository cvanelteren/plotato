export interface ShowcaseItem {
  slug: string;
  title: string;
  image: string;
  alt: string;
  span: 6 | 4;
  renderTime: string;
  dimensions: readonly [number, number];
  dpi: number;
  code: string;
}

export const SHOWCASE_ITEMS: readonly ShowcaseItem[] = [
  {
    slug: "complexity-science",
    title: "Complexity Science",
    image: "/images/showcase/complexity-science.png",
    alt: "Three-panel complexity science figure showing a modular community network, hysteresis critical transition bifurcation diagram, and log-log power-law cascade CCDF rendered by Plotato",
    span: 6,
    renderTime: "762 ms",
    dimensions: [1644, 792],
    dpi: 240,
    code: `import numpy as np
import plotato as plt

fig, axs = plt.subplots(ncols=3, figsize=(6.85, 3.3), share=False)

# (a) Emergent modular network with inter-community bridges
axs[0].graph(
    edges,
    nodes=nodes,
    pos=layout,
    node_color=community_colors,
    node_size=node_sizes,
    edge_color=edge_colors,
    edge_width=0.9,
)
axs[0].format(title="Modular network", grid=False)

# (b) Critical transition with bistable hysteresis window
axs[1].axvspan(r_minus, r_plus, color="#e8eef5", alpha=0.65)
axs[1].plot(r_upper, x_upper, color="#1D3557", lw=2.2, label="Stable branch")
axs[1].plot(r_lower, x_lower, color="#1D3557", lw=2.2)
axs[1].plot(r_unstable, x_unstable, color="#C84B31", ls="--", lw=1.6, label="Unstable")
axs[1].legend(loc="ul", frameon=False)
axs[1].format(xlabel="Control parameter (r)", ylabel="Order parameter (x)", title="Hysteresis")

# (c) Scale-free avalanche cascade CCDF
axs[2].plot(sizes, ccdf_critical, color="#C84B31", lw=2.2, label="Critical")
axs[2].plot(sizes, ccdf_subcrit, color="#5C6B73", ls="--", lw=1.6, label="Subcritical")
axs[2].format(xscale="log", yscale="log", xlabel="Cascade size (s)", ylabel="P(S >= s)")

fig.save("complexity-science.png", dpi=240)`,
  },
  {
    slug: "atmospheric-climate",
    title: "Atmospheric & Climate",
    image: "/images/showcase/atmospheric-climate.png",
    alt: "Two-panel atmospheric and climate science figure pairing a Skew-T log-P thermodynamic sounding with CAPE shading and a global wind field with spherical streamlines and wind barbs rendered by Plotato",
    span: 6,
    renderTime: "426 ms",
    dimensions: [1596, 893],
    dpi: 240,
    code: `import plotato as plt
from plotato.sci_proj import skewt_grid, skewt_sounding

fig, axs = plt.subplots(ncols=2, figsize=(6.65, 3.72), share=False)

# (a) Skew-T log-P radiosonde sounding with CAPE shading
skewt_grid(axs[0], p_min=100, p_max=1000)
skewt_sounding(
    axs[0],
    pressure_hpa,
    temp_c,
    dewpoint_c,
    parcel=parcel_c,
    shade_cape=True,
)
axs[0].format(title="Skew-T log-P sounding")

# (b) Pole-safe spherical streamlines and meteorological wind barbs
axs[1].geo_streamplot(
    x=lon,
    y=lat,
    u=u_wind,
    v=v_wind,
    color=wind_speed,
    cmap="wada_sunset_r",
    density=1.4,
)
axs[1].barbs(lon_b, lat_b, u_b, v_b, length=11.0, flip_barb="auto")
axs[1].format(title="Upper-level jet stream & barbs")

fig.save("atmospheric-climate.png", dpi=240)`,
  },
  {
    slug: "astrophysics-cosmology",
    title: "Astrophysics & Cosmology",
    image: "/images/showcase/astrophysics-cosmology.png",
    alt: "Two-panel astrophysics and cosmology figure showing a full-sky HEALPix CMB temperature map in Mollweide projection alongside the angular power spectrum with cosmic variance envelope rendered by Plotato",
    span: 4,
    renderTime: "644 ms",
    dimensions: [1596, 852],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(
    ncols=2,
    proj=["moll", None],
    figsize=(6.65, 3.55),
    share=False,
)

# (a) Full-sky HEALPix CMB anisotropy map (NSIDE=32)
axs[0].healpix(
    cmb_microkelvin,
    cmap="wada_fjord_sunset",
    colorbar="b",
    colorbar_kw={"label": "Temperature anomaly (uK)"},
)
axs[0].format(title="CMB temperature map (HEALPix)")

# (b) Angular power spectrum with cosmic-variance envelope
axs[1].fill_between(
    ell,
    dl_model - sigma_cv,
    dl_model + sigma_cv,
    color="#1D3557",
    alpha=0.22,
)
axs[1].plot(ell, dl_model, color="#1D3557", lw=2.0, label="Lambda-CDM")
axs[1].errorbar(ell_obs, dl_obs, yerr=dl_err, fmt="o", color="#C84B31", ms=3.5)
axs[1].format(xscale="log", xlabel="Multipole (l)", ylabel="D_l (uK^2)")

fig.save("astrophysics-cosmology.png", dpi=240)`,
  },
  {
    slug: "geology-materials",
    title: "Geology & Materials",
    image: "/images/showcase/geology-materials.png",
    alt: "Three-panel geology and materials science figure combining an equal-area structural stereonet, a silicate ternary phase diagram, and Swiss multi-directional terrain hillshading rendered by Plotato",
    span: 4,
    renderTime: "453 ms",
    dimensions: [1644, 811],
    dpi: 240,
    code: `import plotato as plt
from plotato import LightSource, SeaLevelNorm
from plotato.sci_proj import stereonet_grid, stereonet_planes, stereonet_poles
from plotato.ternary import barycentric_to_cartesian, init_ternary_axes

fig, axs = plt.subplots(ncols=3, figsize=(6.85, 3.38), share=False)

# (a) Equal-area structural stereonet with planes and poles
stereonet_grid(axs[0], kind="schmidt")
stereonet_planes(axs[0], strikes, dips, color="#1D3557", lw=1.3)
stereonet_poles(axs[0], strikes, dips, from_planes=True, color="#C84B31")

# (b) Forsterite-Diopside-Anorthite ternary phase diagram
init_ternary_axes(
    axs[1],
    tlabel="Forsterite",
    llabel="Diopside",
    rlabel="Anorthite",
)
tx, ty = barycentric_to_cartesian(forsterite, diopside, anorthite)
axs[1].scatter(tx, ty, c=temp_k, cmap="wada_sunset_r", s=26)

# (c) Swiss multi-directional terrain relief with sea-level break
ls = LightSource.swiss(azdeg=315, altdeg=45)
axs[2].hillshade(
    dem_meters,
    lightsource=ls,
    cmap="swiss_relief",
    norm=SeaLevelNorm(0.0, vmin=-3000, vmax=4200),
    vert_exag=2.4,
)

fig.save("geology-materials.png", dpi=240)`,
  },
  {
    slug: "cartography-spatial",
    title: "Cartography & Spatial",
    image: "/images/showcase/cartography-spatial.png",
    alt: "Two-panel cartography and spatial data science figure with a 3x3 bivariate choropleth map with diamond legend and European inset zoom next to a Dorling area cartogram rendered by Plotato",
    span: 4,
    renderTime: "409 ms",
    dimensions: [1596, 845],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(
    ncols=2,
    proj=["robin", "robin"],
    figsize=(6.65, 3.52),
    share=False,
)

# (a) 3x3 bivariate choropleth with diamond legend and regional inset
axs[0].bivariate_choropleth(
    country_codes,
    gdp_per_capita,
    renewable_share,
    country=True,
    legend_shape="diamond",
    x_label="GDP / capita",
    y_label="Renewables",
)
axs[0].geo_inset_zoom(
    extent=(-12, 34, 35, 62),
    bounds=(0.56, 0.04, 0.34, 0.34),
    title="Europe",
)

# (b) Pure-Rust Dorling circle cartogram sized by population
axs[1].cartogram(
    country_codes,
    population,
    kind="dorling",
    color_values=gdp_per_capita,
    country=True,
    cmap="wada_fjord_sunset",
    colorbar="b",
)

fig.save("cartography-spatial.png", dpi=240)`,
  },
  {
    slug: "biosciences-clinical",
    title: "Biosciences & Clinical",
    image: "/images/showcase/biosciences-clinical.png",
    alt: "Two-panel biosciences and clinical oncology figure with Kaplan-Meier survival curves, confidence bands, and risk table alongside a differential gene expression volcano plot rendered by Plotato",
    span: 6,
    renderTime: "380 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt
from plotato.bio import kaplan_meier

fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.65), share=False)

# (a) Kaplan-Meier survival curves with confidence intervals and log-rank test
kaplan_meier(
    axs[0],
    time=survival_months,
    event=event_observed,
    group=treatment_arm,
    ci=True,
    censor_markers=True,
    logrank=True,
    risk_table=True,
    xlabel="Time (months)",
    ylabel="Survival probability",
)

# (b) Differential expression volcano plot with top hit annotations
axs[1].volcano(
    log2fc,
    pvalues,
    labels=gene_symbols,
    fc_thresh=1.0,
    p_thresh=0.05,
    top_n_labels=8,
)
axs[1].format(xlabel="log2(fold change)", ylabel="-log10(p-value)")

fig.check(strict=True)
fig.save("biosciences-clinical.png", dpi=240)`,
  },
  {
    slug: "chemistry-electrochem",
    title: "Chemistry & Electrochemistry",
    image: "/images/showcase/chemistry-electrochem.png",
    alt: "Two-panel chemistry and electrochemistry figure showing a catalytic reaction coordinate energy diagram with 2D molecular inset and a cyclic voltammogram rendered by Plotato",
    span: 6,
    renderTime: "16 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt
from plotato.chem import cyclic_voltammetry, energy_diagram, molecule2d

fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.65), share=False)

# (a) Catalytic vs. uncatalyzed reaction coordinate with 2D structure inset
energy_diagram(
    axs[0],
    [pd_pathway, uncatalyzed_pathway],
    show_values=True,
    units="kJ/mol",
    title=f"Catalytic cycle ({plt.ce('Pd(PPh3)2')})",
)
molecule2d(
    axs[0],
    atoms,
    bonds,
    box=(0.62, 0.58, 0.34, 0.36),
)

# (b) Cyclic voltammogram with sweep arrows and peak markers
cyclic_voltammetry(
    axs[1],
    potential_v,
    current_ma,
    arrows=True,
    annotate_peaks=True,
    reference_electrode="Ag/AgCl",
)

fig.save("chemistry-electrochem.png", dpi=240)`,
  },
  {
    slug: "dynamical-systems",
    title: "Dynamical Systems",
    image: "/images/showcase/dynamical-systems.png",
    alt: "Two-panel dynamical systems and nonlinear physics figure pairing a phase portrait with streamlines and classified fixed points next to a depth-buffered 3D potential energy landscape rendered by Plotato",
    span: 4,
    renderTime: "66 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(
    ncols=2,
    proj=[None, "3d"],
    figsize=(6.6, 3.65),
    share=False,
)

# (a) Phase-plane flow with classified equilibria
axs[0].streamplot(x=X, y=V, u=dX, v=dV, color="#9aa5b1", density=1.35)
axs[0].fixed_points(
    [-1.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
    stability=["stable", "saddle", "stable"],
)
axs[0].format(xlabel="Position (x)", ylabel="Velocity (v)", title="Duffing phase portrait")

# (b) Depth-buffered 3D energy surface with trajectory overlay
axs[1].plot_surface(Xg, Yg, U, cmap="wada_fjord_terra")
axs[1].plot3d(traj_x, traj_y, traj_u, color="#1D3557", lw=2.0)
axs[1].scatter3d([min_x], [min_y], [min_u], color="#C84B31", s=42)
axs[1].format(title="Double-well potential")

fig.save("dynamical-systems.png", dpi=240)`,
  },
  {
    slug: "rf-photonics",
    title: "RF & Electrical Engineering",
    image: "/images/showcase/rf-photonics.png",
    alt: "Two-panel RF and electrical engineering figure pairing a Smith impedance chart with VSWR circles and frequency markers next to a Bode magnitude and phase response rendered by Plotato",
    span: 4,
    renderTime: "22 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt
from plotato.sci_proj import smith_grid, smith_impedance

fig, axs = plt.subplots(
    [[1, 2], [1, 3]],
    figsize=(6.6, 3.65),
    share=False,
)

# (a) Smith chart with constant-VSWR circles and swept impedance locus
smith_grid(axs[0], vswr=[1.5, 2.5], admittance=True)
smith_impedance(
    axs[0],
    z_matched,
    z0=50.0,
    freqs=freqs_ghz,
    freq_unit="GHz",
    color="#1D3557",
    label="Matched network",
)

# (b) Linked Bode magnitude and phase response
plt.bode(
    freq_hz,
    z_baseline,
    axes=(axs[1], axs[2]),
    color="#7a8896",
    ls="--",
    label="Baseline",
)
plt.bode(
    freq_hz,
    z_matched,
    axes=(axs[1], axs[2]),
    color="#C84B31",
    label="Tuned",
)

fig.save("rf-photonics.png", dpi=240)`,
  },
  {
    slug: "networks-flow",
    title: "Networks & Flow",
    image: "/images/showcase/networks-flow.png",
    alt: "Two-panel complex networks and systems flow figure showing a circular chord diagram of sector couplings alongside a multi-stage Sankey energy flow diagram rendered by Plotato",
    span: 4,
    renderTime: "15 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.65), share=False)

# (a) Circular chord diagram of inter-sector coupling weights
axs[0].chord(
    coupling_matrix,
    labels=sectors,
    colors=sector_colors,
    gap_deg=4.0,
)
axs[0].format(title="Cross-sector coupling")

# (b) Multi-stage Sankey energy flow diagram
axs[1].sankey(
    nodes=stages,
    links=twh_flows,
    flow_cycle=sector_colors,
    show_values=True,
    unit="TWh",
)
axs[1].format(title="Primary-to-end-use energy flow")

fig.check(strict=True)
fig.save("networks-flow.png", dpi=240)`,
  },
  {
    slug: "statistics-econometrics",
    title: "Statistics & Econometrics",
    image: "/images/showcase/statistics-econometrics.png",
    alt: "Two-panel statistics and econometrics figure pairing a meta-analysis forest plot with pooled effect diamond next to multi-group raincloud distributions rendered by Plotato",
    span: 6,
    renderTime: "401 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.65), share=False)

# (a) Random-effects meta-analysis forest plot with pooled summary diamond
axs[0].forest(
    studies,
    effect_sizes,
    ci_low,
    ci_high,
    show_pooled=True,
    show_ci_text=True,
    xlabel="Standardized mean difference",
)
axs[0].format(title="Meta-analysis forest plot")

# (b) Half-violin, boxplot, and jittered raw observations (raincloud)
axs[1].raincloud(
    outcome_groups,
    labels=regimes,
    colors=regime_colors,
    show_box=True,
    show_means=True,
)
axs[1].format(ylabel="Treatment gain", title="Distribution across regimes")

fig.check(strict=True)
fig.save("statistics-econometrics.png", dpi=240)`,
  },
  {
    slug: "datashader-density",
    title: "High-Density Datashader",
    image: "/images/showcase/datashader-density.png",
    alt: "High-density strange attractor rasterized from 1.2 million points in pure Rust using Plotato datashade logarithmic RGBA aggregation",
    span: 6,
    renderTime: "181 ms",
    dimensions: [1392, 960],
    dpi: 240,
    code: `import numpy as np
import plotato as plt

# 1.2 million points rasterized directly in pure Rust
fig, ax = plt.subplots(figsize=(5.8, 4.0))

ax.datashade(
    x_points,
    y_points,
    nx=840,
    ny=620,
    how="log",
    cmap="wada_sunset_r",
    vmin=1.0,
    vmax=45.0,
    colorbar="r",
    colorbar_kw={"label": "Point density (log counts)"},
)
ax.format(
    xlabel="Attractor coordinate (x)",
    ylabel="Attractor coordinate (y)",
    title="1.2M-point Clifford attractor (pure-Rust datashade)",
)

fig.save("datashader-density.png", dpi=240, backend="cpu")`,
  },
];

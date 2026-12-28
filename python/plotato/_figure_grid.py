"""SubplotGrid (AxesGrid), projections, and top-level subplots/figure constructors."""

from __future__ import annotations

from ._figure_grid_apply_proj import (
    _apply_axes_projection as _apply_axes_projection,
)
from ._figure_grid_axes import (
    AxesGrid as AxesGrid,
    Proj as Proj,
    SubplotGrid as SubplotGrid,
    _MultiPanelCount as _MultiPanelCount,
)
from ._figure_grid_constructors import (
    figure as figure,
    subplot as subplot,
)
from ._figure_grid_proj import (
    _GEO_2_TO_1_PROJECTIONS as _GEO_2_TO_1_PROJECTIONS,
    _GEO_PROJECTION_ALIASES as _GEO_PROJECTION_ALIASES,
    _POLAR_THETA0_ALIASES as _POLAR_THETA0_ALIASES,
    _TAYLOR_QUADRANT_ALIASES as _TAYLOR_QUADRANT_ALIASES,
    _WCS_PROJECTION_CODES as _WCS_PROJECTION_CODES,
    _coerce_f64_pair as _coerce_f64_pair,
    _default_proj_aspect as _default_proj_aspect,
    _extract_astropy_wcs_params as _extract_astropy_wcs_params,
    _extract_cartopy_crs_params as _extract_cartopy_crs_params,
    _extract_sip_matrix as _extract_sip_matrix,
    _parse_mosaic_array as _parse_mosaic_array,
    _parse_polar_rscale as _parse_polar_rscale,
    _parse_polar_theta0 as _parse_polar_theta0,
    _parse_polar_thetadir as _parse_polar_thetadir,
    _parse_taylor_quadrant as _parse_taylor_quadrant,
)
from ._figure_grid_styles import (
    AlbersEqualArea as AlbersEqualArea,
    AzimuthalEquidistant as AzimuthalEquidistant,
    EckertIV as EckertIV,
    EqualEarth as EqualEarth,
    Geostationary as Geostationary,
    KavrayskiyVII as KavrayskiyVII,
    LambertAzimuthalEqualArea as LambertAzimuthalEqualArea,
    LambertConformal as LambertConformal,
    Mercator as Mercator,
    Miller as Miller,
    Mollweide as Mollweide,
    NorthPolarStereo as NorthPolarStereo,
    Orthographic as Orthographic,
    PlateCarree as PlateCarree,
    Robinson as Robinson,
    RotatedPole as RotatedPole,
    SouthPolarStereo as SouthPolarStereo,
    Stereographic as Stereographic,
    TransverseMercator as TransverseMercator,
    WinkelTripel as WinkelTripel,
    _apply_style_entry as _apply_style_entry,
    _load_style_json as _load_style_json,
    _make_proj_constructor as _make_proj_constructor,
    _resolve_style_file as _resolve_style_file,
    _style_search_dirs as _style_search_dirs,
    adjust_text as adjust_text,
    journal_preset as journal_preset,
    use_style as use_style,
)
from ._figure_grid_subplots import subplots as subplots

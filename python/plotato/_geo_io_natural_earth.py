"""GeoParquet, TopoJSON, and Natural Earth dataset loaders."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._typing import TransformLike

from ._geo_io_crs import _is_geographic_crs, parse_builtin_crs
from ._geo_io_shapefile import parse_wkb
from ._geo_io_warp import _get_pyproj_transformer, reproject_geojson_to_wgs84

_LOGGER = logging.getLogger("plotato")


def read_geoparquet(
    path: str | os.PathLike[str],
    geometry_column: str | None = None,
    *,
    allow_projected: bool = False,
    crs: TransformLike | None = None,
) -> dict[str, Any]:
    """Read a GeoParquet file via ``pyarrow.parquet`` or ``polars`` with pure-Rust WKB decoding.

    Requires ``pyarrow`` or ``polars`` (zero GDAL, Fiona, GeoPandas, or Shapely
    dependency). Inspects GeoParquet ``geo`` metadata (or auto-detects a binary WKB
    ``geometry``/``geom``/``wkb_geometry``/``the_geom`` column), decodes WKB geometries
    in batch via Plotato's pure-Rust WKB decoder, attaches row attributes as GeoJSON
    properties, and reprojects supported projected CRSs to WGS84 unless
    ``allow_projected=True``.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.parquet`` or ``.geoparquet`` file.
    geometry_column : str, optional
        Explicit geometry column name (defaults to GeoParquet ``primary_column`` or
        auto-detected WKB column).
    allow_projected : bool, default False
        When ``True``, preserve native projected coordinates without reprojecting to WGS84.
    crs : str, Mapping, or CRS-like, optional
        Explicit source CRS overriding GeoParquet metadata CRS.

    Returns
    -------
    dict
        GeoJSON ``FeatureCollection`` dictionary.

    Examples
    --------
    >>> import struct, tempfile
    >>> from pathlib import Path
    >>> import pyarrow as pa
    >>> import pyarrow.parquet as pq
    >>> import plotato as plt
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     gpq = Path(tmpdir) / "stations.geoparquet"
    ...     wkb_pt = struct.pack("<BIdd", 1, 1, -122.42, 37.77)
    ...     pq.write_table(pa.table({"site": ["SF-01"], "geometry": [wkb_pt]}), gpq)
    ...     fc = plt.read_geoparquet(gpq)
    >>> assert len(fc["features"]) == 1 and fc["features"][0]["properties"]["site"] == "SF-01"
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoParquet file not found: {p}")

    geo_meta: dict[str, Any] = {}
    column_names: list[str]
    col_data: dict[str, list[Any]]

    try:
        import pyarrow.parquet as pq

        table = pq.read_table(p)
        schema_meta = table.schema.metadata or {}
        if b"geo" in schema_meta:
            try:
                geo_meta = json.loads(schema_meta[b"geo"].decode("utf-8"))
            except (KeyError, TypeError, UnicodeDecodeError, ValueError):
                geo_meta = {}
        column_names = list(table.column_names)
        col_data = {c: table.column(c).to_pylist() for c in column_names}
    except ImportError:
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "Reading GeoParquet files requires `pyarrow` (`pip install pyarrow`) "
                "or `polars` (`pip install polars`)."
            ) from exc

        if hasattr(pl, "read_parquet_metadata"):
            try:
                raw_meta = pl.read_parquet_metadata(p)
                if isinstance(raw_meta, Mapping) and "geo" in raw_meta:
                    geo_meta = json.loads(str(raw_meta["geo"]))
            except (
                AttributeError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                geo_meta = {}
        df = pl.read_parquet(p)
        column_names = list(df.columns)
        col_data = {c: df[c].to_list() for c in column_names}

    geom_col = geometry_column or geo_meta.get("primary_column")
    if geom_col is None:
        for candidate in ("geometry", "geom", "wkb_geometry", "the_geom"):
            if candidate in column_names:
                geom_col = candidate
                break
    if geom_col is None or geom_col not in column_names:
        raise ValueError(
            f"Could not locate geometry column in GeoParquet `{p}`; "
            f"available columns: {column_names}"
        )

    # Effective CRS: explicit `crs` override replaces GeoParquet metadata CRS so vertices
    # are NEVER transformed twice!
    col_meta = (geo_meta.get("columns") or {}).get(geom_col) or {}
    pq_crs = crs if crs is not None else col_meta.get("crs")
    needs_reproj = (
        pq_crs is not None and not allow_projected and not _is_geographic_crs(pq_crs)
    )
    if needs_reproj and parse_builtin_crs(pq_crs) is None:
        _get_pyproj_transformer(pq_crs, "EPSG:4326", context=f"GeoParquet `{p}`")

    geom_values = col_data[geom_col]
    prop_cols = [c for c in column_names if c != geom_col]
    prop_data = {c: col_data[c] for c in prop_cols}

    # Native Rust batch WKB decoder fast path when all non-null cells are binary WKB
    non_null_indices: list[int] = []
    wkb_bytes_list: list[bytes] = []
    all_binary = True
    for i, raw_geom in enumerate(geom_values):
        if raw_geom is None:
            continue
        if isinstance(raw_geom, (bytes, bytearray, memoryview)):
            non_null_indices.append(i)
            wkb_bytes_list.append(bytes(raw_geom))
        else:
            all_binary = False
            break

    features: list[dict[str, Any]] = []
    if all_binary and wkb_bytes_list:
        from . import _plotato

        decoded_fc = json.loads(_plotato.parse_wkb_batch_geojson(wkb_bytes_list))
        decoded_feats = decoded_fc.get("features", [])
        for idx_row, feat in zip(non_null_indices, decoded_feats):
            props = {c: prop_data[c][idx_row] for c in prop_cols}
            features.append(
                {
                    "type": "Feature",
                    "geometry": feat["geometry"],
                    "properties": props,
                }
            )
    else:
        for i, raw_geom in enumerate(geom_values):
            if raw_geom is None:
                continue
            if isinstance(raw_geom, (bytes, bytearray, memoryview)):
                geom = parse_wkb(raw_geom)
            elif isinstance(raw_geom, str) and raw_geom.lstrip().startswith("{"):
                geom = json.loads(raw_geom)
            else:
                raise ValueError(
                    f"Unsupported geometry cell type {type(raw_geom).__name__} in column `{geom_col}`"
                )
            props = {c: prop_data[c][i] for c in prop_cols}
            features.append({"type": "Feature", "geometry": geom, "properties": props})

    fc = {"type": "FeatureCollection", "features": features}
    if needs_reproj:
        return reproject_geojson_to_wgs84(fc, pq_crs, context=f"GeoParquet `{p}`")
    return fc


load_geoparquet = read_geoparquet


# ─────────────────────────────────────────────────────────────────────────────
# Native Pure-Rust TopoJSON Arc Decoder & Multi-Resolution Natural Earth Cache
# ─────────────────────────────────────────────────────────────────────────────


def load_topojson(
    source: str | os.PathLike[str] | Mapping[str, Any],
    *,
    object_name: str | None = None,
    allow_projected: bool = False,
    crs: TransformLike | None = None,
) -> dict[str, Any]:
    """Decode a TopoJSON file, string, or dict into a GeoJSON ``FeatureCollection`` in pure Rust.

    Parameters
    ----------
    source : str, os.PathLike, or Mapping
        Path to a ``.topojson`` file, raw TopoJSON text, or parsed TopoJSON dictionary.
    object_name : str, optional
        Specific named object inside ``objects`` to decode (decodes all objects when ``None``).
    allow_projected : bool, default False
        When ``True``, keep projected coordinates without transforming to WGS84.
    crs : str, Mapping, or CRS-like, optional
        Optional source CRS to reproject decoded vertices into WGS84 ``(lon, lat)``.

    Returns
    -------
    dict of str to Any
        Decoded GeoJSON ``FeatureCollection`` dictionary.
    """
    from . import _plotato

    if isinstance(source, Mapping):
        text = json.dumps(source)
    elif isinstance(source, (str, os.PathLike)):
        s = os.fspath(source)
        if isinstance(s, str) and s.lstrip().startswith("{"):
            text = s
        else:
            p = Path(s)
            if not p.exists():
                raise FileNotFoundError(f"TopoJSON file not found: {p}")
            text = p.read_text(encoding="utf-8")
    else:
        raise TypeError(f"Unsupported TopoJSON source of type {type(source).__name__}")

    fc = json.loads(_plotato.topojson_to_geojson(text, object_name=object_name))
    if crs is not None and not allow_projected and not _is_geographic_crs(crs):
        fc = reproject_geojson_to_wgs84(fc, crs, context="TopoJSON source")
    return fc


def natural_earth_cache_dir() -> Path:
    """Return the local cache directory for multi-resolution (50m/10m) Natural Earth datasets.

    Returns
    -------
    Path
        Filesystem path to the active Natural Earth cache directory.
    """
    from . import _plotato

    return Path(_plotato.default_natural_earth_cache_dir())


def store_natural_earth_cache(
    resolution: str,
    layer: str,
    payload: str | Mapping[str, Any],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Persist a GeoJSON or TopoJSON Natural Earth layer into the local cache directory.

    Parameters
    ----------
    resolution : {'110m', '50m', '10m'}
        Natural Earth scale tier for the cached dataset.
    layer : {'countries', 'coastlines', 'land', 'borders', 'rivers', 'lakes'}
        Natural Earth vector layer identifier.
    payload : str or Mapping
        GeoJSON or TopoJSON content string or dictionary to write to cache.
    cache_dir : str or os.PathLike, optional
        Override target cache directory (defaults to :func:`natural_earth_cache_dir`).

    Returns
    -------
    Path
        Path to the written cached file.
    """
    from . import _plotato

    text = json.dumps(payload) if isinstance(payload, Mapping) else str(payload)
    out = _plotato.store_natural_earth_cache(
        str(resolution),
        str(layer),
        text,
        cache_dir=os.fspath(cache_dir) if cache_dir is not None else None,
    )
    return Path(out)


_NE_UPSTREAM_BASE = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson"
)


_NE_LAYER_FILES: dict[str, str] = {
    "countries": "ne_{res}_admin_0_countries.geojson",
    "coastlines": "ne_{res}_coastline.geojson",
    "land": "ne_{res}_land.geojson",
    "borders": "ne_{res}_admin_0_boundary_lines_land.geojson",
    "rivers": "ne_{res}_rivers_lake_centerlines.geojson",
    "lakes": "ne_{res}_lakes.geojson",
}


def load_natural_earth(
    layer: str = "countries",
    resolution: str = "110m",
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    download: bool = False,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Load a Natural Earth layer at ``110m``, ``50m``, or ``10m`` with offline-safe fallback.

    Checks the local cache directory for ``50m`` / ``10m`` GeoJSON or TopoJSON files.
    When ``download=True`` and ``PLOTATO_OFFLINE`` is unset, attempts an on-demand
    download into the cache directory. If unavailable or offline, cleanly falls back
    to Plotato's bundled ``110m`` dataset without raising.

    Parameters
    ----------
    layer : {'countries', 'coastlines', 'land', 'borders', 'rivers', 'lakes'}, default 'countries'
        Natural Earth vector layer to load (also accepts aliases such as ``"coast"``).
    resolution : {'110m', '50m', '10m'}, default '110m'
        Map scale resolution (also accepts ``"low"``/``"medium"``/``"high"``).
    cache_dir : str or os.PathLike, optional
        Custom cache directory overriding :func:`natural_earth_cache_dir`.
    download : bool, default False
        When ``True`` and online, download missing ``50m``/``10m`` layers into cache.
    timeout : float, default 15.0
        Network timeout in seconds when ``download=True``.

    Returns
    -------
    dict of str to Any
        Metadata dictionary describing the resolved Natural Earth layer, feature count,
        resolution, and whether the bundled ``110m`` fallback was used.
    """
    from . import _plotato

    res_norm = str(resolution).strip().lower()
    if res_norm in ("110", "low", "coarse", "bundled"):
        res_norm = "110m"
    elif res_norm in ("50", "medium", "med"):
        res_norm = "50m"
    elif res_norm in ("10", "high", "fine"):
        res_norm = "10m"

    lyr_norm = str(layer).strip().lower()
    if lyr_norm in ("country", "admin_0_countries"):
        lyr_norm = "countries"
    elif lyr_norm in ("coast", "coastline"):
        lyr_norm = "coastlines"
    elif lyr_norm in ("boundary", "admin_0_boundary_lines_land"):
        lyr_norm = "borders"
    elif lyr_norm == "rivers_lake_centerlines":
        lyr_norm = "rivers"

    cdir = os.fspath(cache_dir) if cache_dir is not None else None
    offline_env = os.environ.get("PLOTATO_OFFLINE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    def _query_rust() -> dict[str, Any]:
        if lyr_norm == "countries":
            return dict(
                _plotato.load_natural_earth_countries_info(res_norm, cache_dir=cdir)
            )
        return dict(
            _plotato.load_natural_earth_lines_info(
                res_norm, layer=lyr_norm, cache_dir=cdir
            )
        )

    info = _query_rust()
    if (
        info.get("used_fallback")
        and download
        and not offline_env
        and res_norm in ("50m", "10m")
        and lyr_norm in _NE_LAYER_FILES
    ):
        url = f"{_NE_UPSTREAM_BASE}/{_NE_LAYER_FILES[lyr_norm].format(res=res_norm)}"
        try:
            import urllib.request

            with urllib.request.urlopen(url, timeout=float(timeout)) as resp:
                payload = resp.read().decode("utf-8")
            store_natural_earth_cache(res_norm, lyr_norm, payload, cache_dir=cache_dir)
            info = _query_rust()
        except (
            ImportError,
            OSError,
            RuntimeError,
            TypeError,
            UnicodeDecodeError,
            ValueError,
        ) as exc:
            # Offline-safe: keep bundled 110m fallback intact
            _LOGGER.debug(
                "Natural Earth download unavailable (%s %s); keeping bundled fallback: %s",
                res_norm,
                lyr_norm,
                exc,
            )
    return info

//! Pure-Rust GeoTIFF reader (uncompressed, Deflate, LZW, PackBits; classic TIFF & BigTIFF; stripped & tiled).
//!
//! Parses classic TIFF (`42`) and BigTIFF (`43`) IFD tags (little-endian `II` and big-endian `MM`),
//! decompresses Uncompressed (`1`), MSB-first LZW (`5`), Adobe/legacy Deflate (`8` / `32946`),
//! and PackBits RLE (`32773`) strips and tiles, supports horizontal differencing (`Predictor=2`)
//! and IEEE-754 floating-point byte-plane predictor (`Predictor=3`, TIFF Technical Note 3), and
//! extracts GeoTIFF georeferencing metadata (`ModelPixelScaleTag` 33550, `ModelTiepointTag` 33922,
//! `ModelTransformationTag` 34264, `GeoKeyDirectoryTag` 34735, `GeoDoubleParamsTag` 34736,
//! `GeoAsciiParamsTag` 34737, and `GDAL_NODATA` 42113).

mod decode;
mod decompress;
mod encode;
mod ifd;
#[cfg(test)]
pub(crate) mod tests;

pub use decode::{
    read_geotiff_bytes, read_geotiff_file, read_geotiff_multiband_bytes,
    read_geotiff_multiband_file,
};
pub use encode::encode_geotiff_f32_bytes;
pub use ifd::{GeoTiffData, GeoTiffRaster, MultiBandGeoTiff};

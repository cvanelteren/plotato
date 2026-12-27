//! Checked little-endian and big-endian binary slice readers returning `Result<_, String>`.

#[inline]
pub(crate) fn read_array<const N: usize>(
    buf: &[u8],
    off: usize,
    what: &str,
) -> Result<[u8; N], String> {
    let end = off
        .checked_add(N)
        .ok_or_else(|| format!("offset overflow reading {what}"))?;
    buf.get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("truncated {what}"))
}

#[inline]
pub(crate) fn read_u32_be(buf: &[u8], off: usize, what: &str) -> Result<u32, String> {
    Ok(u32::from_be_bytes(read_array::<4>(buf, off, what)?))
}

#[inline]
pub(crate) fn read_i32_be(buf: &[u8], off: usize, what: &str) -> Result<i32, String> {
    Ok(i32::from_be_bytes(read_array::<4>(buf, off, what)?))
}

#[inline]
pub(crate) fn read_i32_le(buf: &[u8], off: usize, what: &str) -> Result<i32, String> {
    Ok(i32::from_le_bytes(read_array::<4>(buf, off, what)?))
}

#[inline]
pub(crate) fn read_i64_be(buf: &[u8], off: usize, what: &str) -> Result<i64, String> {
    Ok(i64::from_be_bytes(read_array::<8>(buf, off, what)?))
}

#[inline]
pub(crate) fn read_f64_be(buf: &[u8], off: usize, what: &str) -> Result<f64, String> {
    Ok(f64::from_be_bytes(read_array::<8>(buf, off, what)?))
}

use super::*;

fn cstr(s: &str) -> CString {
    CString::new(s).expect("valid CString")
}

fn take_buffer_bytes(buf: PlotatoBuffer) -> Vec<u8> {
    assert!(!buf.ptr.is_null(), "expected non-null buffer");
    assert!(buf.len > 0, "expected non-empty buffer");
    let bytes = unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec();
    unsafe { plotato_free_buffer(buf) };
    bytes
}

fn take_buffer_string(buf: PlotatoBuffer) -> String {
    assert!(!buf.ptr.is_null(), "expected non-null buffer");
    assert!(buf.len > 0, "expected non-empty buffer");
    // Verify trailing NUL convenience byte for text buffers
    assert_eq!(unsafe { *buf.ptr.add(buf.len) }, 0);
    let s = String::from_utf8(unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec())
        .expect("valid UTF-8");
    unsafe { plotato_free_buffer(buf) };
    s
}

fn last_error_string() -> Option<String> {
    let p = plotato_last_error();
    if p.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(p) }
                .to_str()
                .expect("UTF-8 error")
                .to_string(),
        )
    }
}

mod axes_and_core_series;
mod compose_cvd_and_datashade;
mod dynamical_and_geo;
mod lifecycle_and_safety;
mod patching_streaming_grammar_tiff;
mod sci_chem_bio_helpers;
mod sci_chem_bio_parity;
mod statistical_and_flow;

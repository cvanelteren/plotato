use super::*;
use std::ffi::CString;

#[test]
fn copy_cstr_array_handles_zero_null_mixed_invalid_utf8_unaligned_and_huge_bounds() {
    // Zero length returns empty regardless of pointer
    assert!(
        unsafe { copy_cstr_array(ptr::null(), 0, "labels") }
            .unwrap()
            .is_empty()
    );
    let dummy = CString::new("unused").unwrap();
    let dummy_ptr = dummy.as_ptr();
    assert!(
        unsafe { copy_cstr_array(&dummy_ptr, 0, "labels") }
            .unwrap()
            .is_empty()
    );

    // Null pointer with small n returns n empty strings
    assert_eq!(
        unsafe { copy_cstr_array(ptr::null(), 3, "labels") }.unwrap(),
        vec![String::new(), String::new(), String::new()]
    );

    // Oversized length rejects cleanly without panic or abort (both null and non-null)
    let err_max = unsafe { copy_cstr_array(ptr::null(), MAX_CSTR_ARRAY_LEN + 1, "labels") }
        .expect_err("length exceeding MAX_CSTR_ARRAY_LEN must fail");
    assert!(err_max.contains("exceeds maximum"));

    let err_usize_max = unsafe { copy_cstr_array(ptr::null(), usize::MAX, "labels") }
        .expect_err("usize::MAX must fail");
    assert!(err_usize_max.contains("exceeds maximum"));

    let err_non_null_huge =
        unsafe { copy_cstr_array(&dummy_ptr, MAX_CSTR_ARRAY_LEN + 1, "labels") }
            .expect_err("non-null oversized length must fail before reading");
    assert!(err_non_null_huge.contains("exceeds maximum"));

    // Allocator-rejected capacity inside MAX_CSTR_ARRAY_LEN fails via try_reserve_exact
    let err_oom = unsafe { copy_cstr_array(ptr::null(), MAX_CSTR_ARRAY_LEN, "labels") }
        .expect_err("MAX_CSTR_ARRAY_LEN allocation must fail via try_reserve_exact");
    assert!(err_oom.contains("failed to allocate"));

    // Mixed valid C strings and NULL entries preserve NULL as ""
    let s0 = CString::new("alpha").unwrap();
    let s2 = CString::new("gamma").unwrap();
    let arr = [s0.as_ptr(), ptr::null(), s2.as_ptr()];
    assert_eq!(
        unsafe { copy_cstr_array(arr.as_ptr(), arr.len(), "labels") }.unwrap(),
        vec!["alpha".to_string(), String::new(), "gamma".to_string()]
    );

    // Unaligned array of pointers reads safely via read_unaligned
    let elem_bytes = std::mem::size_of::<*const c_char>();
    let mut raw_buf = vec![0_u8; elem_bytes * 2 + 1];
    unsafe {
        let unaligned = raw_buf.as_mut_ptr().add(1) as *mut *const c_char;
        unaligned.write_unaligned(s0.as_ptr());
        unaligned.add(1).write_unaligned(s2.as_ptr());
        assert_eq!(
            copy_cstr_array(unaligned as *const *const c_char, 2, "unaligned").unwrap(),
            vec!["alpha".to_string(), "gamma".to_string()]
        );
    }

    // Invalid UTF-8 entry fails cleanly
    let bad = [0xff_u8, 0x00_u8];
    let bad_arr = [s0.as_ptr(), bad.as_ptr() as *const c_char];
    let err_utf8 = unsafe { copy_cstr_array(bad_arr.as_ptr(), bad_arr.len(), "labels") }
        .expect_err("invalid UTF-8 must fail");
    assert!(err_utf8.contains("invalid UTF-8"));
}

#[test]
fn with_fig_and_with_fig_mut_reject_null_and_borrow_valid_handles() {
    let null_const: *const PlotatoFigure = ptr::null();
    let null_mut: *mut PlotatoFigure = ptr::null_mut();
    assert_eq!(
        unsafe { with_fig(null_const) }.err().as_deref(),
        Some("fig pointer is null")
    );
    assert_eq!(
        unsafe { with_fig_mut(null_mut) }.err().as_deref(),
        Some("fig pointer is null")
    );

    let mut fig = PlotatoFigure::from_spec(FigureSpec::default());
    let expected_axes = fig.spec().axes.len();
    let fig_ptr: *mut PlotatoFigure = &mut fig;
    assert_eq!(
        unsafe { with_fig(fig_ptr) }.unwrap().spec().axes.len(),
        expected_axes
    );
    unsafe { with_fig_mut(fig_ptr) }.unwrap().spec_mut().dpi = 144.0;
    assert_eq!(fig.spec().dpi, 144.0);
}

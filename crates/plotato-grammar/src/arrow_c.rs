//! Apache Arrow C Data Interface & C Stream Interface zero-dependency ingestion.
//!
//! Implements the ABI-stable C structs defined by the Apache Arrow C Data
//! Interface specification (`ArrowSchema`, `ArrowArray`, `ArrowArrayStream`) so
//! Plotato can ingest PyArrow tables, Polars DataFrames, DuckDB relations, and
//! any Arrow-compatible producer directly into [`Table`] with minimal overhead
//! and zero heavy dependency bloat.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::slice;

use crate::GrammarError;
use crate::table::{Column, Table};

/// ABI-compatible Apache Arrow C Data Interface `ArrowSchema`.
#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

impl Default for ArrowSchema {
    fn default() -> Self {
        Self::empty()
    }
}

impl ArrowSchema {
    /// Construct a released/empty `ArrowSchema`.
    pub const fn empty() -> Self {
        Self {
            format: std::ptr::null(),
            name: std::ptr::null(),
            metadata: std::ptr::null(),
            flags: 0,
            n_children: 0,
            children: std::ptr::null_mut(),
            dictionary: std::ptr::null_mut(),
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }
}

impl Drop for ArrowSchema {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            unsafe { release(self) };
        }
    }
}

/// ABI-compatible Apache Arrow C Data Interface `ArrowArray`.
#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub private_data: *mut c_void,
}

impl Default for ArrowArray {
    fn default() -> Self {
        Self::empty()
    }
}

impl ArrowArray {
    /// Construct a released/empty `ArrowArray`.
    pub const fn empty() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: std::ptr::null_mut(),
            children: std::ptr::null_mut(),
            dictionary: std::ptr::null_mut(),
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }
}

impl Drop for ArrowArray {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            unsafe { release(self) };
        }
    }
}

/// ABI-compatible Apache Arrow C Stream Interface `ArrowArrayStream`.
#[repr(C)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

impl Drop for ArrowArrayStream {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            unsafe { release(self) };
        }
    }
}

#[inline]
unsafe fn bit_is_valid(bitmap: *const u8, index: usize) -> bool {
    if bitmap.is_null() {
        return true;
    }
    let byte = unsafe { *bitmap.add(index >> 3) };
    ((byte >> (index & 7)) & 1) != 0
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Result<&'a str, GrammarError> {
    if ptr.is_null() {
        return Err(GrammarError::ArrowImport(
            "unexpected null C string in ArrowSchema".to_string(),
        ));
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| GrammarError::ArrowImport(format!("invalid UTF-8 in ArrowSchema: {e}")))
}

unsafe fn stream_error(stream: *mut ArrowArrayStream, code: c_int, stage: &str) -> GrammarError {
    if let Some(get_err) = unsafe { (*stream).get_last_error } {
        let ptr = unsafe { get_err(stream) };
        if !ptr.is_null()
            && let Ok(msg) = unsafe { CStr::from_ptr(ptr) }.to_str()
        {
            return GrammarError::ArrowImport(format!("{stage} failed (errno {code}): {msg}"));
        }
    }
    GrammarError::ArrowImport(format!("{stage} failed with errno {code}"))
}

enum ColBuilder {
    Float64(Vec<f64>),
    Int64 {
        values: Vec<i64>,
        valid: Vec<bool>,
        has_null: bool,
    },
    Utf8(Vec<Option<String>>),
    Bool(Vec<Option<bool>>),
}

impl ColBuilder {
    fn for_schema(schema: &ArrowSchema) -> Result<Self, GrammarError> {
        if !schema.dictionary.is_null() {
            let dict_schema = unsafe { &*schema.dictionary };
            let dict_fmt = unsafe { cstr_to_str(dict_schema.format)? };
            return match dict_fmt {
                "u" | "U" | "vu" => Ok(Self::Utf8(Vec::new())),
                "b" => Ok(Self::Bool(Vec::new())),
                "l" | "i" | "s" | "c" => Ok(Self::Int64 {
                    values: Vec::new(),
                    valid: Vec::new(),
                    has_null: false,
                }),
                _ => Ok(Self::Float64(Vec::new())),
            };
        }
        let fmt = unsafe { cstr_to_str(schema.format)? };
        match fmt {
            "g" | "f" | "e" | "L" | "I" | "S" | "C" => Ok(Self::Float64(Vec::new())),
            "l" | "i" | "s" | "c" => Ok(Self::Int64 {
                values: Vec::new(),
                valid: Vec::new(),
                has_null: false,
            }),
            "u" | "U" | "vu" => Ok(Self::Utf8(Vec::new())),
            "b" => Ok(Self::Bool(Vec::new())),
            s if s.starts_with("td") || s.starts_with("ts") || s.starts_with("tt") => {
                Ok(Self::Float64(Vec::new()))
            }
            other => Err(GrammarError::ArrowImport(format!(
                "unsupported Arrow format string {other:?}"
            ))),
        }
    }

    unsafe fn append_array(
        &mut self,
        schema: &ArrowSchema,
        array: &ArrowArray,
    ) -> Result<(), GrammarError> {
        let len = usize::try_from(array.length)
            .map_err(|_| GrammarError::ArrowImport("negative ArrowArray length".to_string()))?;
        let offset = usize::try_from(array.offset)
            .map_err(|_| GrammarError::ArrowImport("negative ArrowArray offset".to_string()))?;
        if len == 0 {
            return Ok(());
        }
        if array.n_buffers < 2 || array.buffers.is_null() {
            return Err(GrammarError::ArrowImport(format!(
                "ArrowArray has insufficient buffers ({})",
                array.n_buffers
            )));
        }
        let buffers = unsafe { slice::from_raw_parts(array.buffers, array.n_buffers as usize) };
        let validity = buffers[0] as *const u8;

        // Dictionary-encoded column: resolve indices against dictionary values.
        if !schema.dictionary.is_null() {
            if array.dictionary.is_null() {
                return Err(GrammarError::ArrowImport(
                    "dictionary schema present without dictionary array".to_string(),
                ));
            }
            let dict_schema = unsafe { &*schema.dictionary };
            let dict_array = unsafe { &*array.dictionary };
            let mut dict_builder = Self::for_schema(dict_schema)?;
            unsafe { dict_builder.append_array(dict_schema, dict_array)? };
            let dict_col = dict_builder.finish();
            let idx_fmt = unsafe { cstr_to_str(schema.format)? };
            let data_ptr = buffers[1];
            for i in 0..len {
                let row = offset + i;
                let is_ok = unsafe { bit_is_valid(validity, row) };
                if !is_ok {
                    self.push_null();
                    continue;
                }
                let dict_idx = unsafe { read_dict_index(idx_fmt, data_ptr, row)? };
                match self {
                    Self::Utf8(dst) => dst.push(dict_col.get_category(dict_idx)),
                    Self::Float64(dst) => dst.push(dict_col.get_f64_or_nan(dict_idx)),
                    Self::Int64 {
                        values,
                        valid,
                        has_null,
                    } => {
                        if let Some(v) = dict_col.get_f64(dict_idx) {
                            values.push(v.round() as i64);
                            valid.push(true);
                        } else {
                            values.push(0);
                            valid.push(false);
                            *has_null = true;
                        }
                    }
                    Self::Bool(dst) => {
                        let b = dict_col.get_f64(dict_idx).map(|v| v != 0.0);
                        dst.push(b);
                    }
                }
            }
            return Ok(());
        }

        let fmt = unsafe { cstr_to_str(schema.format)? };
        match (self, fmt) {
            (Self::Float64(dst), "g") => {
                let ptr = buffers[1] as *const f64;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    let v = if unsafe { bit_is_valid(validity, row) } {
                        unsafe { *ptr.add(row) }
                    } else {
                        f64::NAN
                    };
                    dst.push(v);
                }
            }
            (Self::Float64(dst), "f") => {
                let ptr = buffers[1] as *const f32;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    let v = if unsafe { bit_is_valid(validity, row) } {
                        unsafe { *ptr.add(row) as f64 }
                    } else {
                        f64::NAN
                    };
                    dst.push(v);
                }
            }
            (Self::Float64(dst), "L") => {
                let ptr = buffers[1] as *const u64;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    let v = if unsafe { bit_is_valid(validity, row) } {
                        unsafe { *ptr.add(row) as f64 }
                    } else {
                        f64::NAN
                    };
                    dst.push(v);
                }
            }
            (Self::Float64(dst), "I") => {
                let ptr = buffers[1] as *const u32;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    let v = if unsafe { bit_is_valid(validity, row) } {
                        unsafe { *ptr.add(row) as f64 }
                    } else {
                        f64::NAN
                    };
                    dst.push(v);
                }
            }
            (Self::Float64(dst), "S") => {
                let ptr = buffers[1] as *const u16;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    let v = if unsafe { bit_is_valid(validity, row) } {
                        unsafe { *ptr.add(row) as f64 }
                    } else {
                        f64::NAN
                    };
                    dst.push(v);
                }
            }
            (Self::Float64(dst), "C") => {
                let ptr = buffers[1] as *const u8;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    let v = if unsafe { bit_is_valid(validity, row) } {
                        unsafe { *ptr.add(row) as f64 }
                    } else {
                        f64::NAN
                    };
                    dst.push(v);
                }
            }
            (Self::Float64(dst), fmt)
                if fmt.starts_with("td") || fmt.starts_with("ts") || fmt.starts_with("tt") =>
            {
                dst.reserve(len);
                if fmt == "tdD" || fmt == "tts" || fmt == "ttm" {
                    let ptr = buffers[1] as *const i32;
                    let scale = if fmt == "tdD" {
                        86400.0
                    } else if fmt == "ttm" {
                        1e-3
                    } else {
                        1.0
                    };
                    for i in 0..len {
                        let row = offset + i;
                        let v = if unsafe { bit_is_valid(validity, row) } {
                            unsafe { *ptr.add(row) as f64 * scale }
                        } else {
                            f64::NAN
                        };
                        dst.push(v);
                    }
                } else {
                    let ptr = buffers[1] as *const i64;
                    let scale = if fmt.starts_with("tsn") || fmt == "ttn" {
                        1e-9
                    } else if fmt.starts_with("tsu") || fmt == "ttu" {
                        1e-6
                    } else if fmt.starts_with("tsm") || fmt == "tdm" {
                        1e-3
                    } else {
                        1.0
                    };
                    for i in 0..len {
                        let row = offset + i;
                        let v = if unsafe { bit_is_valid(validity, row) } {
                            unsafe { *ptr.add(row) as f64 * scale }
                        } else {
                            f64::NAN
                        };
                        dst.push(v);
                    }
                }
            }
            (
                Self::Int64 {
                    values,
                    valid,
                    has_null,
                },
                fmt @ ("l" | "i" | "s" | "c"),
            ) => {
                values.reserve(len);
                valid.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    if unsafe { bit_is_valid(validity, row) } {
                        let v = match fmt {
                            "l" => unsafe { *(buffers[1] as *const i64).add(row) },
                            "i" => unsafe { *(buffers[1] as *const i32).add(row) as i64 },
                            "s" => unsafe { *(buffers[1] as *const i16).add(row) as i64 },
                            "c" => unsafe { *(buffers[1] as *const i8).add(row) as i64 },
                            _ => unreachable!(),
                        };
                        values.push(v);
                        valid.push(true);
                    } else {
                        values.push(0);
                        valid.push(false);
                        *has_null = true;
                    }
                }
            }
            (Self::Bool(dst), "b") => {
                let data_bits = buffers[1] as *const u8;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    if unsafe { bit_is_valid(validity, row) } {
                        let bit = unsafe { bit_is_valid(data_bits, row) };
                        dst.push(Some(bit));
                    } else {
                        dst.push(None);
                    }
                }
            }
            (Self::Utf8(dst), "u") => {
                if buffers.len() < 3 {
                    return Err(GrammarError::ArrowImport(
                        "Arrow utf8 array requires 3 buffers".to_string(),
                    ));
                }
                let offsets = buffers[1] as *const i32;
                let data = buffers[2] as *const u8;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    if !unsafe { bit_is_valid(validity, row) } {
                        dst.push(None);
                        continue;
                    }
                    let start = unsafe { *offsets.add(row) } as usize;
                    let end = unsafe { *offsets.add(row + 1) } as usize;
                    if end < start {
                        return Err(GrammarError::ArrowImport(
                            "invalid Arrow utf8 offsets".to_string(),
                        ));
                    }
                    let bytes = if end == start {
                        &[]
                    } else {
                        unsafe { slice::from_raw_parts(data.add(start), end - start) }
                    };
                    let s = std::str::from_utf8(bytes)
                        .map_err(|e| GrammarError::ArrowImport(format!("invalid UTF-8: {e}")))?;
                    dst.push(Some(s.to_string()));
                }
            }
            (Self::Utf8(dst), "U") => {
                if buffers.len() < 3 {
                    return Err(GrammarError::ArrowImport(
                        "Arrow large_utf8 array requires 3 buffers".to_string(),
                    ));
                }
                let offsets = buffers[1] as *const i64;
                let data = buffers[2] as *const u8;
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    if !unsafe { bit_is_valid(validity, row) } {
                        dst.push(None);
                        continue;
                    }
                    let start = unsafe { *offsets.add(row) } as usize;
                    let end = unsafe { *offsets.add(row + 1) } as usize;
                    if end < start {
                        return Err(GrammarError::ArrowImport(
                            "invalid Arrow large_utf8 offsets".to_string(),
                        ));
                    }
                    let bytes = if end == start {
                        &[]
                    } else {
                        unsafe { slice::from_raw_parts(data.add(start), end - start) }
                    };
                    let s = std::str::from_utf8(bytes)
                        .map_err(|e| GrammarError::ArrowImport(format!("invalid UTF-8: {e}")))?;
                    dst.push(Some(s.to_string()));
                }
            }
            (Self::Utf8(dst), "vu") => {
                // Arrow BinaryView / Utf8View: 16-byte view structs in buffer[1],
                // variadic data buffers in buffer[2..n_buffers-1].
                let views = buffers[1] as *const [u8; 16];
                dst.reserve(len);
                for i in 0..len {
                    let row = offset + i;
                    if !unsafe { bit_is_valid(validity, row) } {
                        dst.push(None);
                        continue;
                    }
                    let view = unsafe { *views.add(row) };
                    let str_len = i32::from_le_bytes([view[0], view[1], view[2], view[3]]) as usize;
                    let bytes = if str_len <= 12 {
                        &view[4..4 + str_len]
                    } else {
                        let buf_idx =
                            i32::from_le_bytes([view[8], view[9], view[10], view[11]]) as usize;
                        let buf_off =
                            i32::from_le_bytes([view[12], view[13], view[14], view[15]]) as usize;
                        let data_buf_slot = 2 + buf_idx;
                        if data_buf_slot >= buffers.len() {
                            return Err(GrammarError::ArrowImport(
                                "Arrow utf8_view buffer index out of range".to_string(),
                            ));
                        }
                        let data_ptr = buffers[data_buf_slot] as *const u8;
                        unsafe { slice::from_raw_parts(data_ptr.add(buf_off), str_len) }
                    };
                    let s = std::str::from_utf8(bytes)
                        .map_err(|e| GrammarError::ArrowImport(format!("invalid UTF-8: {e}")))?;
                    dst.push(Some(s.to_string()));
                }
            }
            (_, other) => {
                return Err(GrammarError::ArrowImport(format!(
                    "unsupported or mismatched Arrow column format {other:?}"
                )));
            }
        }
        Ok(())
    }

    fn push_null(&mut self) {
        match self {
            Self::Float64(v) => v.push(f64::NAN),
            Self::Int64 {
                values,
                valid,
                has_null,
            } => {
                values.push(0);
                valid.push(false);
                *has_null = true;
            }
            Self::Utf8(v) => v.push(None),
            Self::Bool(v) => v.push(None),
        }
    }

    fn finish(self) -> Column {
        match self {
            Self::Float64(v) => Column::Float64(v.into()),
            Self::Int64 {
                values,
                valid,
                has_null,
            } => Column::Int64 {
                values: values.into(),
                valid: if has_null { Some(valid.into()) } else { None },
            },
            Self::Utf8(v) => Column::Utf8(v.into()),
            Self::Bool(v) => Column::Bool(v.into()),
        }
    }
}

unsafe fn read_dict_index(
    fmt: &str,
    data: *const c_void,
    row: usize,
) -> Result<usize, GrammarError> {
    let raw: i64 = match fmt {
        "c" => unsafe { *(data as *const i8).add(row) as i64 },
        "C" => unsafe { *(data as *const u8).add(row) as i64 },
        "s" => unsafe { *(data as *const i16).add(row) as i64 },
        "S" => unsafe { *(data as *const u16).add(row) as i64 },
        "i" => unsafe { *(data as *const i32).add(row) as i64 },
        "I" => unsafe { *(data as *const u32).add(row) as i64 },
        "l" => unsafe { *(data as *const i64).add(row) },
        "L" => unsafe { *(data as *const u64).add(row) as i64 },
        other => {
            return Err(GrammarError::ArrowImport(format!(
                "unsupported dictionary index format {other:?}"
            )));
        }
    };
    usize::try_from(raw)
        .map_err(|_| GrammarError::ArrowImport(format!("negative dictionary index {raw}")))
}

impl Table {
    /// Import a [`Table`] from an Apache Arrow C Data Interface struct array
    /// (`schema` with format `"+s"` and matching `array`).
    ///
    /// # Safety
    /// `schema` and `array` must be valid, initialized Arrow C Data Interface pointers.
    pub unsafe fn from_arrow_c_struct(
        schema: &ArrowSchema,
        array: &ArrowArray,
    ) -> Result<Self, GrammarError> {
        let fmt = unsafe { cstr_to_str(schema.format)? };
        if fmt != "+s" {
            return Err(GrammarError::ArrowImport(format!(
                "expected struct ArrowSchema ('+s'), got {fmt:?}"
            )));
        }
        let n_cols = usize::try_from(schema.n_children).map_err(|_| {
            GrammarError::ArrowImport("negative n_children in ArrowSchema".to_string())
        })?;
        if usize::try_from(array.n_children).ok() != Some(n_cols) {
            return Err(GrammarError::ArrowImport(format!(
                "ArrowArray n_children ({}) != ArrowSchema n_children ({n_cols})",
                array.n_children
            )));
        }
        let mut table = Table::new();
        for c in 0..n_cols {
            let child_schema = unsafe { &*(*schema.children.add(c)) };
            let child_array = unsafe { &*(*array.children.add(c)) };
            let name = if child_schema.name.is_null() {
                format!("col_{c}")
            } else {
                unsafe { cstr_to_str(child_schema.name)? }.to_string()
            };
            let mut builder = ColBuilder::for_schema(child_schema)?;
            unsafe { builder.append_array(child_schema, child_array)? };
            table.add_column(name, builder.finish())?;
        }
        Ok(table)
    }

    /// Consume an Apache Arrow C Stream (`ArrowArrayStream`) into a [`Table`].
    ///
    /// Drains all record batches in the stream and concatenates them column-wise.
    ///
    /// # Safety
    /// `stream` must point to a valid, non-released `ArrowArrayStream`.
    pub unsafe fn from_arrow_c_stream(stream: *mut ArrowArrayStream) -> Result<Self, GrammarError> {
        if stream.is_null() {
            return Err(GrammarError::ArrowImport(
                "ArrowArrayStream pointer is null".to_string(),
            ));
        }
        let get_schema = unsafe { (*stream).get_schema }.ok_or_else(|| {
            GrammarError::ArrowImport("ArrowArrayStream.get_schema is null".to_string())
        })?;
        let get_next = unsafe { (*stream).get_next }.ok_or_else(|| {
            GrammarError::ArrowImport("ArrowArrayStream.get_next is null".to_string())
        })?;

        let mut schema = ArrowSchema::empty();
        let rc = unsafe { get_schema(stream, &mut schema) };
        if rc != 0 {
            return Err(unsafe { stream_error(stream, rc, "get_schema") });
        }

        let fmt = unsafe { cstr_to_str(schema.format)? };
        if fmt != "+s" {
            return Err(GrammarError::ArrowImport(format!(
                "expected struct stream schema ('+s'), got {fmt:?}"
            )));
        }
        let n_cols = usize::try_from(schema.n_children).map_err(|_| {
            GrammarError::ArrowImport("negative n_children in stream schema".to_string())
        })?;

        let mut names = Vec::with_capacity(n_cols);
        let mut builders = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let child_schema = unsafe { &*(*schema.children.add(c)) };
            let name = if child_schema.name.is_null() {
                format!("col_{c}")
            } else {
                unsafe { cstr_to_str(child_schema.name)? }.to_string()
            };
            names.push(name);
            builders.push(ColBuilder::for_schema(child_schema)?);
        }

        loop {
            let mut batch = ArrowArray::empty();
            let rc = unsafe { get_next(stream, &mut batch) };
            if rc != 0 {
                return Err(unsafe { stream_error(stream, rc, "get_next") });
            }
            if batch.release.is_none() {
                // End of stream marker per Arrow C Stream specification.
                break;
            }
            if usize::try_from(batch.n_children).ok() != Some(n_cols) {
                return Err(GrammarError::ArrowImport(format!(
                    "batch n_children ({}) != schema n_children ({n_cols})",
                    batch.n_children
                )));
            }
            for (c, builder) in builders.iter_mut().enumerate().take(n_cols) {
                let child_schema = unsafe { &*(*schema.children.add(c)) };
                let child_array = unsafe { &*(*batch.children.add(c)) };
                unsafe { builder.append_array(child_schema, child_array)? };
            }
        }

        let mut table = Table::new();
        for (name, builder) in names.into_iter().zip(builders) {
            table.add_column(name, builder.finish())?;
        }
        Ok(table)
    }
}

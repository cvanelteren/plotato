//! Minimal zero-dependency RFC-8259 JSON parser for complex nested FFI specifications.

use crate::ffi_sci_chem::parse_opt_cycle_color;
use crate::prelude::*;
use crate::*;

// ---------------------------------------------------------------------------
// Minimal zero-dependency RFC-8259 JSON parser for complex nested FFI specs
// ---------------------------------------------------------------------------

pub(crate) mod mini_json {
    use std::collections::BTreeMap;

    const MAX_DEPTH: usize = 64;

    #[derive(Debug, Clone)]
    pub(crate) enum Value {
        Null,
        Bool(bool),
        Number(f64),
        String(String),
        Array(Vec<Value>),
        Object(BTreeMap<String, Value>),
    }

    impl Value {
        pub(crate) fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
            match self {
                Self::Object(m) => Some(m),
                _ => None,
            }
        }

        pub(crate) fn as_array(&self) -> Option<&[Value]> {
            match self {
                Self::Array(v) => Some(v),
                _ => None,
            }
        }

        pub(crate) fn as_str(&self) -> Option<&str> {
            match self {
                Self::String(s) => Some(s),
                _ => None,
            }
        }

        pub(crate) fn as_f64(&self) -> Option<f64> {
            match self {
                Self::Number(x) => Some(*x),
                _ => None,
            }
        }

        pub(crate) fn as_usize(&self) -> Option<usize> {
            match self {
                Self::Number(x) if x.is_finite() && *x >= 0.0 && (*x <= (usize::MAX as f64)) => {
                    Some(*x as usize)
                }
                _ => None,
            }
        }

        pub(crate) fn as_bool(&self) -> Option<bool> {
            match self {
                Self::Bool(b) => Some(*b),
                _ => None,
            }
        }

        pub(crate) fn is_null(&self) -> bool {
            matches!(self, Self::Null)
        }

        pub(crate) fn get(&self, key: &str) -> Option<&Value> {
            self.as_object()?.get(key)
        }
    }

    pub(crate) fn parse(input: &str) -> Result<Value, String> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing characters in JSON at byte {}", p.pos));
        }
        Ok(val)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while let Some(&b) = self.bytes.get(self.pos) {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn parse_value(&mut self, depth: usize) -> Result<Value, String> {
            if depth > MAX_DEPTH {
                return Err("JSON nesting exceeds maximum depth".to_string());
            }
            self.skip_ws();
            match self.peek() {
                Some(b'n') => self.parse_lit(b"null", Value::Null),
                Some(b't') => self.parse_lit(b"true", Value::Bool(true)),
                Some(b'f') => self.parse_lit(b"false", Value::Bool(false)),
                Some(b'"') => self.parse_string().map(Value::String),
                Some(b'[') => self.parse_array(depth + 1),
                Some(b'{') => self.parse_object(depth + 1),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                Some(b) => Err(format!(
                    "unexpected byte '{}' in JSON at byte {}",
                    b as char, self.pos
                )),
                None => Err("unexpected end of JSON input".to_string()),
            }
        }

        fn parse_lit(&mut self, lit: &[u8], out: Value) -> Result<Value, String> {
            if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(out)
            } else {
                Err(format!("invalid JSON literal at byte {}", self.pos))
            }
        }

        fn parse_string(&mut self) -> Result<String, String> {
            if self.peek() != Some(b'"') {
                return Err(format!("expected '\"' at byte {}", self.pos));
            }
            self.pos += 1;
            let mut out = String::new();
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "unterminated JSON escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(
                                        "unpaired UTF-16 high surrogate in JSON".to_string()
                                    );
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid UTF-16 low surrogate in JSON".to_string());
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                char::from_u32(cp)
                                    .ok_or_else(|| "invalid unicode scalar in JSON".to_string())?
                            } else {
                                char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid unicode escape in JSON".to_string())?
                            };
                            out.push(ch);
                        }
                        other => {
                            return Err(format!("invalid JSON escape '\\{}'", other as char));
                        }
                    }
                } else if b < 0x20 {
                    return Err(format!("unescaped control byte in JSON at {}", self.pos));
                } else {
                    let start = self.pos;
                    while let Some(&c) = self.bytes.get(self.pos) {
                        if c == b'"' || c == b'\\' || c < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
                    out.push_str(chunk);
                }
            }
            Err("unterminated JSON string".to_string())
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            let slice = self
                .bytes
                .get(self.pos..self.pos + 4)
                .ok_or_else(|| "truncated \\u escape in JSON".to_string())?;
            let s = std::str::from_utf8(slice).map_err(|_| "invalid \\u escape".to_string())?;
            let v =
                u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex digits in \\u{s}"))?;
            self.pos += 4;
            Ok(v)
        }

        fn parse_number(&mut self) -> Result<Value, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            while matches!(
                self.peek(),
                Some(b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
            ) {
                self.pos += 1;
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
            let x: f64 = s
                .parse()
                .map_err(|_| format!("invalid JSON number '{s}' at byte {start}"))?;
            if !x.is_finite() {
                return Err(format!("non-finite JSON number '{s}'"));
            }
            Ok(Value::Number(x))
        }

        fn parse_array(&mut self, depth: usize) -> Result<Value, String> {
            self.pos += 1; // '['
            let mut items = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Value::Array(items));
            }
            loop {
                items.push(self.parse_value(depth)?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(Value::Array(items));
                    }
                    _ => return Err(format!("expected ',' or ']' in JSON array at {}", self.pos)),
                }
            }
        }

        fn parse_object(&mut self, depth: usize) -> Result<Value, String> {
            self.pos += 1; // '{'
            let mut map = BTreeMap::new();
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Value::Object(map));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(format!("expected ':' after key '{key}' at {}", self.pos));
                }
                self.pos += 1;
                let val = self.parse_value(depth)?;
                map.insert(key, val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(Value::Object(map));
                    }
                    _ => {
                        return Err(format!(
                            "expected ',' or '}}' in JSON object at {}",
                            self.pos
                        ));
                    }
                }
            }
        }
    }
}

pub(crate) fn json_opt_color(
    val: Option<&mini_json::Value>,
    ax: &AxesSpec,
    theme: &Theme,
) -> Result<Option<Color>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let s = v
        .as_str()
        .ok_or_else(|| "color field in JSON must be a string or null".to_string())?;
    if s.trim().is_empty() {
        return Ok(None);
    }
    parse_opt_cycle_color(Some(s.to_string()), ax, theme)
}

pub(crate) unsafe fn copy_u64_slice(
    ptr: *const u64,
    n: usize,
    name: &str,
) -> Result<Vec<u64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}` with length {n}"));
    }
    if n > MAX_F64_SLICE_LEN {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum ({MAX_F64_SLICE_LEN})"
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("failed to allocate {n} u64 values for `{name}`"))?;
    if ptr.is_aligned() {
        out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, n) });
    } else {
        for i in 0..n {
            out.push(unsafe { ptr.add(i).read_unaligned() });
        }
    }
    Ok(out)
}

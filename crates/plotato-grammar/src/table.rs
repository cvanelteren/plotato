//! Arrow-compatible columnar table abstraction for `plotato-grammar`.
//!
//! Columns are stored in reference-counted contiguous buffers (`Arc<[T]>`) so
//! cloning a [`Table`] or sharing columns across layers and facets is O(1) with
//! zero data copies.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::GrammarError;

/// A typed, immutable, reference-counted columnar buffer.
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    /// 64-bit floating point values (`f64::NAN` represents a missing/null entry).
    Float64(Arc<[f64]>),
    /// 64-bit signed integer values with optional validity mask (`false` = null).
    Int64 {
        values: Arc<[i64]>,
        valid: Option<Arc<[bool]>>,
    },
    /// UTF-8 categorical or text values (`None` represents a missing/null entry).
    Utf8(Arc<[Option<String>]>),
    /// Boolean values (`None` represents a missing/null entry).
    Bool(Arc<[Option<bool>]>),
}

impl Column {
    /// Create a `Float64` column from a `Vec<f64>` or slice.
    pub fn from_f64(values: impl Into<Arc<[f64]>>) -> Self {
        Self::Float64(values.into())
    }

    /// Create a `Float64` column from optional values (`None` maps to `NaN`).
    pub fn from_opt_f64(values: impl IntoIterator<Item = Option<f64>>) -> Self {
        let data: Vec<f64> = values.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        Self::Float64(data.into())
    }

    /// Create an `Int64` column without nulls.
    pub fn from_i64(values: impl Into<Arc<[i64]>>) -> Self {
        Self::Int64 {
            values: values.into(),
            valid: None,
        }
    }

    /// Create an `Int64` column with optional null values.
    pub fn from_opt_i64(values: impl IntoIterator<Item = Option<i64>>) -> Self {
        let mut vals = Vec::new();
        let mut valid = Vec::new();
        let mut has_null = false;
        for item in values {
            match item {
                Some(v) => {
                    vals.push(v);
                    valid.push(true);
                }
                None => {
                    vals.push(0);
                    valid.push(false);
                    has_null = true;
                }
            }
        }
        Self::Int64 {
            values: vals.into(),
            valid: if has_null { Some(valid.into()) } else { None },
        }
    }

    /// Create a `Utf8` column from string slices or owned strings.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str<S: AsRef<str>>(values: impl IntoIterator<Item = S>) -> Self {
        let data: Vec<Option<String>> = values
            .into_iter()
            .map(|s| Some(s.as_ref().to_string()))
            .collect();
        Self::Utf8(data.into())
    }

    /// Create a `Utf8` column with optional null values.
    pub fn from_opt_str<S: AsRef<str>>(values: impl IntoIterator<Item = Option<S>>) -> Self {
        let data: Vec<Option<String>> = values
            .into_iter()
            .map(|opt| opt.map(|s| s.as_ref().to_string()))
            .collect();
        Self::Utf8(data.into())
    }

    /// Create a `Bool` column without nulls.
    pub fn from_bool(values: impl IntoIterator<Item = bool>) -> Self {
        let data: Vec<Option<bool>> = values.into_iter().map(Some).collect();
        Self::Bool(data.into())
    }

    /// Create a `Bool` column with optional nulls.
    pub fn from_opt_bool(values: impl IntoIterator<Item = Option<bool>>) -> Self {
        let data: Vec<Option<bool>> = values.into_iter().collect();
        Self::Bool(data.into())
    }

    /// Number of elements in this column.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Float64(v) => v.len(),
            Self::Int64 { values, .. } => values.len(),
            Self::Utf8(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    /// Returns `true` if the column contains zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if this column has a numeric data type (`Float64` or `Int64`).
    #[inline]
    pub fn is_numeric(&self) -> bool {
        matches!(self, Self::Float64(_) | Self::Int64 { .. })
    }

    /// Returns `true` if this column is inherently categorical (`Utf8` or `Bool`).
    #[inline]
    pub fn is_categorical(&self) -> bool {
        matches!(self, Self::Utf8(_) | Self::Bool(_))
    }

    /// Read row `idx` as a finite `f64`, returning `None` if null or non-numeric/non-finite.
    #[inline]
    pub fn get_f64(&self, idx: usize) -> Option<f64> {
        match self {
            Self::Float64(v) => v.get(idx).copied().filter(|x| x.is_finite()),
            Self::Int64 { values, valid } => {
                if let Some(mask) = valid
                    && !mask.get(idx).copied().unwrap_or(false)
                {
                    return None;
                }
                values.get(idx).map(|&x| x as f64)
            }
            Self::Bool(v) => v
                .get(idx)
                .and_then(|opt| opt.map(|b| if b { 1.0 } else { 0.0 })),
            Self::Utf8(_) => None,
        }
    }

    /// Read row `idx` as an optional `f64` (preserving `NaN` for nulls in numeric series).
    #[inline]
    pub fn get_f64_or_nan(&self, idx: usize) -> f64 {
        self.get_f64(idx).unwrap_or(f64::NAN)
    }

    /// Read row `idx` as a canonical display string label without allocating for `Utf8`/`Bool`
    /// columns, or `None` if missing/null.
    #[inline]
    pub fn get_category_cow(&self, idx: usize) -> Option<Cow<'_, str>> {
        match self {
            Self::Utf8(v) => v.get(idx).and_then(|opt| opt.as_deref().map(Cow::Borrowed)),
            Self::Bool(v) => v
                .get(idx)
                .and_then(|opt| opt.map(|b| Cow::Borrowed(if b { "true" } else { "false" }))),
            Self::Int64 { values, valid } => {
                if let Some(mask) = valid
                    && !mask.get(idx).copied().unwrap_or(false)
                {
                    return None;
                }
                values.get(idx).map(|x| Cow::Owned(x.to_string()))
            }
            Self::Float64(v) => v.get(idx).copied().filter(|x| x.is_finite()).map(|x| {
                if (x - x.round()).abs() < 1e-12 && x.abs() < 1e15 {
                    Cow::Owned(format!("{}", x.round() as i64))
                } else {
                    Cow::Owned(
                        format!("{x:.6}")
                            .trim_end_matches('0')
                            .trim_end_matches('.')
                            .to_string(),
                    )
                }
            }),
        }
    }

    /// Read row `idx` as a canonical display string label, or `None` if missing/null.
    pub fn get_category(&self, idx: usize) -> Option<String> {
        self.get_category_cow(idx).map(Cow::into_owned)
    }

    /// Collect distinct non-missing string categories in deterministic first-seen order.
    pub fn unique_categories(&self) -> Vec<String> {
        match self {
            Self::Utf8(v) => {
                // Fast linear scan for small cardinality (<= 16 levels, avoiding SipHash on
                // every row); spills lazily to a HashSet<&str> for high-cardinality columns.
                let mut out: Vec<String> = Vec::new();
                let mut seen: Option<HashSet<&str>> = None;
                let mut last: Option<&str> = None;
                for opt in v.iter() {
                    let Some(s) = opt.as_deref() else {
                        continue;
                    };
                    if last == Some(s) {
                        continue;
                    }
                    last = Some(s);
                    if let Some(ref mut set) = seen {
                        if set.insert(s) {
                            out.push(s.to_owned());
                        }
                    } else if !out.iter().any(|existing| existing == s) {
                        out.push(s.to_owned());
                        if out.len() > 16 {
                            let mut set: HashSet<&str> = HashSet::with_capacity(out.len() * 2);
                            for prev in v.iter().filter_map(|o| o.as_deref()) {
                                set.insert(prev);
                                if set.len() == out.len() {
                                    break;
                                }
                            }
                            seen = Some(set);
                        }
                    }
                }
                out
            }
            Self::Bool(v) => {
                let mut out: Vec<String> = Vec::with_capacity(2);
                let mut seen_true = false;
                let mut seen_false = false;
                for opt in v.iter() {
                    match opt {
                        Some(true) if !seen_true => {
                            seen_true = true;
                            out.push("true".to_owned());
                        }
                        Some(false) if !seen_false => {
                            seen_false = true;
                            out.push("false".to_owned());
                        }
                        _ => {}
                    }
                    if seen_true && seen_false {
                        break;
                    }
                }
                out
            }
            Self::Int64 { values, valid } => {
                let mut out: Vec<String> = Vec::new();
                let mut seen: HashSet<i64> = HashSet::new();
                match valid {
                    None => {
                        for &x in values.iter() {
                            if seen.insert(x) {
                                out.push(x.to_string());
                            }
                        }
                    }
                    Some(mask) => {
                        for (&x, &ok) in values.iter().zip(mask.iter()) {
                            if ok && seen.insert(x) {
                                out.push(x.to_string());
                            }
                        }
                    }
                }
                out
            }
            Self::Float64(_) => {
                let mut out = Vec::new();
                let mut seen = HashSet::new();
                for idx in 0..self.len() {
                    if let Some(cat) = self.get_category(idx)
                        && seen.insert(cat.clone())
                    {
                        out.push(cat);
                    }
                }
                out
            }
        }
    }

    /// Compute global `(min, max)` across all finite numeric values.
    pub fn finite_bounds(&self) -> Option<(f64, f64)> {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        match self {
            Self::Float64(v) => {
                for &x in v.iter() {
                    if x.is_finite() {
                        if x < lo {
                            lo = x;
                        }
                        if x > hi {
                            hi = x;
                        }
                    }
                }
            }
            Self::Int64 { values, valid } => match valid {
                None => {
                    for &x in values.iter() {
                        let v = x as f64;
                        if v < lo {
                            lo = v;
                        }
                        if v > hi {
                            hi = v;
                        }
                    }
                }
                Some(mask) => {
                    for (&x, &ok) in values.iter().zip(mask.iter()) {
                        if ok {
                            let v = x as f64;
                            if v < lo {
                                lo = v;
                            }
                            if v > hi {
                                hi = v;
                            }
                        }
                    }
                }
            },
            Self::Bool(v) => {
                for &b in v.iter().flatten() {
                    let x = if b { 1.0 } else { 0.0 };
                    if x < lo {
                        lo = x;
                    }
                    if x > hi {
                        hi = x;
                    }
                }
            }
            Self::Utf8(_) => return None,
        }
        if lo.is_finite() && hi.is_finite() {
            Some((lo, hi))
        } else {
            None
        }
    }
}

/// JSON-serializable column payload for FFI and interchange.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "values", rename_all = "snake_case")]
pub enum JsonColumn {
    Float64(Vec<Option<f64>>),
    Int64(Vec<Option<i64>>),
    Utf8(Vec<Option<String>>),
    Bool(Vec<Option<bool>>),
}

impl From<&Column> for JsonColumn {
    fn from(col: &Column) -> Self {
        match col {
            Column::Float64(v) => Self::Float64(
                v.iter()
                    .map(|&x| if x.is_finite() { Some(x) } else { None })
                    .collect(),
            ),
            Column::Int64 { values, valid } => {
                let out = values
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let ok = valid
                            .as_ref()
                            .is_none_or(|m| m.get(i).copied().unwrap_or(false));
                        if ok { Some(v) } else { None }
                    })
                    .collect();
                Self::Int64(out)
            }
            Column::Utf8(v) => Self::Utf8(v.to_vec()),
            Column::Bool(v) => Self::Bool(v.to_vec()),
        }
    }
}

impl From<JsonColumn> for Column {
    fn from(col: JsonColumn) -> Self {
        match col {
            JsonColumn::Float64(v) => Self::from_opt_f64(v),
            JsonColumn::Int64(v) => Self::from_opt_i64(v),
            JsonColumn::Utf8(v) => Self::Utf8(v.into()),
            JsonColumn::Bool(v) => Self::Bool(v.into()),
        }
    }
}

/// Columnar tabular container shared across Rust, Python, C99 FFI, and Julia.
///
/// All columns in a `Table` are guaranteed to have the same length (`nrows`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Table {
    names: Vec<String>,
    columns: Vec<Column>,
    index: HashMap<String, usize>,
    nrows: usize,
}

impl Table {
    /// Construct an empty `Table` with zero columns and zero rows.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a `Table` from named columns, validating equal column lengths.
    pub fn from_columns<I, S>(cols: I) -> Result<Self, GrammarError>
    where
        I: IntoIterator<Item = (S, Column)>,
        S: Into<String>,
    {
        let mut table = Self::new();
        for (name, col) in cols {
            table.add_column(name, col)?;
        }
        Ok(table)
    }

    /// Insert or replace a named column, verifying row-count consistency.
    pub fn add_column(
        &mut self,
        name: impl Into<String>,
        col: Column,
    ) -> Result<&mut Self, GrammarError> {
        let name = name.into();
        if self.columns.is_empty() {
            self.nrows = col.len();
        } else if col.len() != self.nrows {
            return Err(GrammarError::ColumnLengthMismatch {
                column: name,
                len: col.len(),
                expected: self.nrows,
            });
        }
        if let Some(&pos) = self.index.get(&name) {
            self.columns[pos] = col;
        } else {
            let pos = self.columns.len();
            self.index.insert(name.clone(), pos);
            self.names.push(name);
            self.columns.push(col);
        }
        Ok(self)
    }

    /// Builder helper to append a `Float64` column.
    pub fn with_f64(
        mut self,
        name: impl Into<String>,
        values: impl Into<Arc<[f64]>>,
    ) -> Result<Self, GrammarError> {
        self.add_column(name, Column::from_f64(values))?;
        Ok(self)
    }

    /// Builder helper to append an optional `Float64` column.
    pub fn with_opt_f64(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<f64>>,
    ) -> Result<Self, GrammarError> {
        self.add_column(name, Column::from_opt_f64(values))?;
        Ok(self)
    }

    /// Builder helper to append an `Int64` column.
    pub fn with_i64(
        mut self,
        name: impl Into<String>,
        values: impl Into<Arc<[i64]>>,
    ) -> Result<Self, GrammarError> {
        self.add_column(name, Column::from_i64(values))?;
        Ok(self)
    }

    /// Builder helper to append a UTF-8 string column.
    pub fn with_str<S: AsRef<str>>(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = S>,
    ) -> Result<Self, GrammarError> {
        self.add_column(name, Column::from_str(values))?;
        Ok(self)
    }

    /// Builder helper to append an optional UTF-8 string column.
    pub fn with_opt_str<S: AsRef<str>>(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<S>>,
    ) -> Result<Self, GrammarError> {
        self.add_column(name, Column::from_opt_str(values))?;
        Ok(self)
    }

    /// Builder helper to append a boolean column.
    pub fn with_bool(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = bool>,
    ) -> Result<Self, GrammarError> {
        self.add_column(name, Column::from_bool(values))?;
        Ok(self)
    }

    /// Number of rows in the table.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns in the table.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.columns.len()
    }

    /// Returns `true` if the table has zero rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nrows == 0
    }

    /// Ordered column names.
    #[inline]
    pub fn column_names(&self) -> &[String] {
        &self.names
    }

    /// Look up a column by name.
    #[inline]
    pub fn column(&self, name: &str) -> Option<&Column> {
        self.index.get(name).map(|&pos| &self.columns[pos])
    }

    /// Look up a required column by name, returning a descriptive error when absent.
    pub fn require_column(&self, name: &str) -> Result<&Column, GrammarError> {
        self.column(name)
            .ok_or_else(|| GrammarError::MissingColumn {
                column: name.to_string(),
                available: self.names.clone(),
            })
    }

    /// Parse a JSON object mapping column names to typed [`JsonColumn`] or raw JSON arrays.
    ///
    /// Accepts either:
    /// - Typed format: `{"x": {"type": "float64", "values": [1.0, 2.0]}, ...}`
    /// - Untyped format: `{"x": [1.0, 2.0], "cat": ["A", "B"]}`
    pub fn from_json_value(value: &serde_json::Value) -> Result<Self, GrammarError> {
        let obj = value
            .as_object()
            .ok_or_else(|| GrammarError::InvalidSpec("table JSON must be an object".to_string()))?;
        let mut table = Self::new();
        for (name, col_val) in obj {
            let col = if col_val.is_object() {
                let jc: JsonColumn = serde_json::from_value(col_val.clone())
                    .map_err(|e| GrammarError::InvalidSpec(format!("column {name:?}: {e}")))?;
                Column::from(jc)
            } else if let Some(arr) = col_val.as_array() {
                parse_untyped_json_array(arr)?
            } else {
                return Err(GrammarError::InvalidSpec(format!(
                    "column {name:?} must be a JSON array or typed column object"
                )));
            };
            table.add_column(name.clone(), col)?;
        }
        Ok(table)
    }

    /// Serialize the table to a typed JSON map of columns.
    pub fn to_json_value(&self) -> serde_json::Value {
        let mut map = serde_json::Map::with_capacity(self.columns.len());
        for (name, col) in self.names.iter().zip(self.columns.iter()) {
            let jc = JsonColumn::from(col);
            if let Ok(v) = serde_json::to_value(jc) {
                map.insert(name.clone(), v);
            }
        }
        serde_json::Value::Object(map)
    }
}

fn parse_untyped_json_array(arr: &[serde_json::Value]) -> Result<Column, GrammarError> {
    let mut saw_str = false;
    let mut saw_float = false;
    let mut saw_int = false;
    let mut saw_bool = false;

    for v in arr {
        match v {
            serde_json::Value::Null => {}
            serde_json::Value::Bool(_) => saw_bool = true,
            serde_json::Value::Number(n) => {
                if n.is_i64() {
                    saw_int = true;
                } else {
                    saw_float = true;
                }
            }
            serde_json::Value::String(_) => saw_str = true,
            other => {
                return Err(GrammarError::InvalidSpec(format!(
                    "unsupported JSON cell value in column: {other}"
                )));
            }
        }
    }

    if saw_str || (saw_bool && (saw_int || saw_float)) {
        let out: Vec<Option<String>> = arr
            .iter()
            .map(|v| match v {
                serde_json::Value::Null => None,
                serde_json::Value::String(s) => Some(s.clone()),
                other => Some(other.to_string()),
            })
            .collect();
        Ok(Column::Utf8(out.into()))
    } else if saw_float {
        let out: Vec<f64> = arr
            .iter()
            .map(|v| match v {
                serde_json::Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
                _ => f64::NAN,
            })
            .collect();
        Ok(Column::Float64(out.into()))
    } else if saw_int {
        let out: Vec<Option<i64>> = arr
            .iter()
            .map(|v| match v {
                serde_json::Value::Number(n) => n.as_i64(),
                _ => None,
            })
            .collect();
        Ok(Column::from_opt_i64(out))
    } else if saw_bool {
        let out: Vec<Option<bool>> = arr
            .iter()
            .map(|v| match v {
                serde_json::Value::Bool(b) => Some(*b),
                _ => None,
            })
            .collect();
        Ok(Column::Bool(out.into()))
    } else {
        Ok(Column::Float64(vec![f64::NAN; arr.len()].into()))
    }
}

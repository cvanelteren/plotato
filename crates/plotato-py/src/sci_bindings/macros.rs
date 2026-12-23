// ============================================================================
// Declarative macros for PyDict building, dict/seq extraction, and config fns
// ============================================================================

/// Build a `Bound<'py, PyDict>` from `key => value` pairs.
macro_rules! py_dict {
    ($py:expr, { $($k:expr => $v:expr),* $(,)? }) => {{
        let d = PyDict::new($py);
        $(d.set_item($k, $v)?;)*
        d
    }};
}

/// Build a `PyResult<Py<PyAny>>` holding a `PyDict`.
macro_rules! py_dict_obj {
    ($py:expr, { $($k:expr => $v:expr),* $(,)? }) => {
        Ok(py_dict!($py, { $($k => $v),* }).into_any().unbind())
    };
}

/// Build a `Bound<'py, PyList>` of `PyDict`s from an iterator.
macro_rules! py_dict_list {
    ($py:expr, $iter:expr, |$item:ident| { $($k:expr => $v:expr),* $(,)? }) => {{
        let list = PyList::empty($py);
        for $item in $iter {
            list.append(py_dict!($py, { $($k => $v),* }))?;
        }
        list
    }};
}

/// Extract an optional value from a `PyDict` (supporting key aliases).
macro_rules! dict_opt {
    ($dict:expr, [$($key:expr),+ $(,)?]) => {
        match dict_get_any($dict, &[$($key),+])? {
            Some(v) => Some(v.extract()?),
            None => None,
        }
    };
    ($dict:expr, [$($key:expr),+ $(,)?] => $ty:ty) => {
        match dict_get_any($dict, &[$($key),+])? {
            Some(v) => Some(v.extract::<$ty>()?),
            None => None,
        }
    };
    ($dict:expr, $key:expr) => { dict_opt!($dict, [$key]) };
    ($dict:expr, $key:expr => $ty:ty) => { dict_opt!($dict, [$key] => $ty) };
}

/// Extract a required value from a `PyDict` (raising `PyValueError` if missing/None).
macro_rules! dict_req {
    ($dict:expr, [$($key:expr),+ $(,)?], $msg:expr) => {
        dict_get_any($dict, &[$($key),+])?.ok_or_else(|| val_err($msg))?.extract()?
    };
    ($dict:expr, [$($key:expr),+ $(,)?] => $ty:ty, $msg:expr) => {
        dict_get_any($dict, &[$($key),+])?.ok_or_else(|| val_err($msg))?.extract::<$ty>()?
    };
    ($dict:expr, $key:expr, $msg:expr) => { dict_req!($dict, [$key], $msg) };
    ($dict:expr, $key:expr => $ty:ty, $msg:expr) => { dict_req!($dict, [$key] => $ty, $msg) };
}

/// Overwrite non-optional struct fields from a `PyDict` whenever present and non-`None`.
macro_rules! dict_assign {
    ($dict:expr, $target:expr, { $($field:ident : $key:tt),* $(,)? }) => {
        $(if let Some(v) = dict_opt!($dict, $key) { $target.$field = v; })*
    };
}

/// Extract an optional element at `idx` from a `PySequence`.
macro_rules! seq_opt {
    ($seq:expr, $idx:expr => $ty:ty) => {
        if $idx < $seq.len()? {
            let obj = $seq.get_item($idx)?;
            if obj.is_none() {
                None
            } else {
                Some(obj.extract::<$ty>()?)
            }
        } else {
            None
        }
    };
}

/// Define a case-insensitive string-to-enum parser returning `PyResult<$ret>`.
macro_rules! str_enum_parser {
    ($fn_name:ident -> $ret:ty, $err_fmt:literal, { $($($pat:literal)|+ => $val:expr),+ $(,)? }) => {
        fn $fn_name(s: &str) -> PyResult<$ret> {
            match s.trim().to_ascii_lowercase().as_str() {
                $($($pat)|+ => Ok($val),)+
                _ => Err(val_err(format!($err_fmt, s))),
            }
        }
    };
}

/// Match a Python item as either a `PyDict` or one of several typed tuple variants.
macro_rules! parse_item_variants {
    (
        $item:expr, $err:expr,
        dict($d:ident) => $dict_expr:expr
        $(, ($pat:pat, $ty:ty) => $tup_expr:expr)* $(,)?
    ) => {
        if let Ok($d) = $item.cast::<PyDict>() {
            $dict_expr
        } $(else if let Ok($pat) = $item.extract::<$ty>() {
            $tup_expr
        })* else {
            Err(val_err($err))
        }
    };
}

/// Register a list of `#[pyfunction]`s on a `PyModule`.
macro_rules! register_pyfns {
    ($m:expr, $($f:ident),* $(,)?) => {{
        $($m.add_function(wrap_pyfunction!($f, $m)?)?;)*
        Ok(())
    }};
}

/// Generate a `FigureHandle::sci_add_*` method from a unified config field table,
/// avoiding duplicating 15–30 parameters between the function signature and `*Config` literal.
macro_rules! sci_cfg_fn {
    (
        fn $name:ident(&mut $self:ident, $py:ident : Python<'_>, $axes_id:ident : usize $(, $pre_p:ident : $pre_ty:ty)* $(,)?)
        $(suffix ($($suf_p:ident : $suf_ty:ty),+ $(,)?))?
        -> $ret:ty;
        $(pre { $($pre_stmt:tt)* })?
        cfg $cfg_ty:ident ($cycle:ident $(, $defaults:ident)?) [ $($spec:tt)* ]
        $(..$rest:expr;)?
        |$($bind:ident),+| $body:block
    ) => {
        sci_cfg_fn!(@munch
            ($name, $self, $axes_id, $ret, $cfg_ty, $cycle, ($($defaults)?), ($($($pre_stmt)*)?), ($($rest)?), ($($bind),+), $body)
            ($py : Python<'_>, $axes_id : usize, $($pre_p : $pre_ty,)*)
            ($($($suf_p : $suf_ty,)+)?)
            ()
            $($spec)*
        );
    };
    (
        fn $name:ident(&mut $self:ident, $axes_id:ident : usize $(, $pre_p:ident : $pre_ty:ty)* $(,)?)
        $(suffix ($($suf_p:ident : $suf_ty:ty),+ $(,)?))?
        -> $ret:ty;
        $(pre { $($pre_stmt:tt)* })?
        cfg $cfg_ty:ident ($cycle:ident $(, $defaults:ident)?) [ $($spec:tt)* ]
        $(..$rest:expr;)?
        |$($bind:ident),+| $body:block
    ) => {
        sci_cfg_fn!(@munch
            ($name, $self, $axes_id, $ret, $cfg_ty, $cycle, ($($defaults)?), ($($($pre_stmt)*)?), ($($rest)?), ($($bind),+), $body)
            ($axes_id : usize, $($pre_p : $pre_ty,)*)
            ($($($suf_p : $suf_ty,)+)?)
            ()
            $($spec)*
        );
    };

    // Grouped shorthands for consecutive same-tag or same-type fields
    (@munch $m:tt $p:tt $s:tt $fl:tt @color($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@color $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt @1d_def($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@1d_def $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt @str($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@str $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt @def($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@def $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt @or_def($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@or_def $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt ($($f:ident),+ $(,)?) : $ty:ty $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $($f : $ty,)+ $($($t)*)?);
    };

    // Single field spec arms
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @color $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_cy $m ($($p)* $f : Option<&str>,) $s ($($fl)*) $f opt_color $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @colors $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_cy $m ($($p)* $f : Option<Vec<String>>,) $s ($($fl)*) $f opt_color_vec $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @colors_empty $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_cy_empty $m ($($p)* $f : Option<Vec<String>>,) $s ($($fl)*) $f $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @line $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : &str,) $s ($($fl)* $f : parse_linestyle($f)?,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @marker $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : &str,) $s ($($fl)* $f : parse_marker($f)?,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @str $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : &str,) $s ($($fl)* $f : $f.to_string(),) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @1d_opt $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : Option<&Bound<'_, PyAny>>,) $s ($($fl)* $f : opt_1d_f64($f)?,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @1d_empty $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : Option<&Bound<'_, PyAny>>,) $s ($($fl)* $f : opt_1d_f64($f)?.unwrap_or_default(),) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @1d_def $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_def $m ($($p)* $f : Option<&Bound<'_, PyAny>>,) $s ($($fl)*) $f opt_1d_f64_or $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @def $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_def_method $m ($($p)* $f : Option<String>,) $s ($($fl)*) $f unwrap_or $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @or_def $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_def_method $m ($($p)* $f : Option<String>,) $s ($($fl)*) $f or $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @enum($e:path) $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : &str,) $s ($($fl)* $f : <$e>::from_name($f).map_err(core_err)?,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) $f:ident : $ty:ty => $e:expr $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : $ty,) $s ($($fl)* $f : $e,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) $f:ident : $ty:ty $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : $ty,) $s ($($fl)* $f,) $($($t)*)?);
    };

    // Helpers reading `cycle` / `defaults` from $m
    (@push_cy ($n:ident, $sl:ident, $ax:ident, $r:ty, $ct:ident, $cy:ident, $d:tt, $pr:tt, $rs:tt, $b:tt, $bd:block)
        $p:tt $s:tt ($($fl:tt)*) $f:ident $fn:ident $($t:tt)*) => {
        sci_cfg_fn!(@munch ($n, $sl, $ax, $r, $ct, $cy, $d, $pr, $rs, $b, $bd)
            $p $s ($($fl)* $f : $fn($f, &$cy)?,) $($t)*);
    };
    (@push_cy_empty ($n:ident, $sl:ident, $ax:ident, $r:ty, $ct:ident, $cy:ident, $d:tt, $pr:tt, $rs:tt, $b:tt, $bd:block)
        $p:tt $s:tt ($($fl:tt)*) $f:ident $($t:tt)*) => {
        sci_cfg_fn!(@munch ($n, $sl, $ax, $r, $ct, $cy, $d, $pr, $rs, $b, $bd)
            $p $s ($($fl)* $f : opt_color_vec($f, &$cy)?.unwrap_or_default(),) $($t)*);
    };
    (@push_def ($n:ident, $sl:ident, $ax:ident, $r:ty, $ct:ident, $cy:ident, ($def:ident), $pr:tt, $rs:tt, $b:tt, $bd:block)
        $p:tt $s:tt ($($fl:tt)*) $f:ident $fn:ident $($t:tt)*) => {
        sci_cfg_fn!(@munch ($n, $sl, $ax, $r, $ct, $cy, ($def), $pr, $rs, $b, $bd)
            $p $s ($($fl)* $f : $fn($f, $def.$f)?,) $($t)*);
    };
    (@push_def_method ($n:ident, $sl:ident, $ax:ident, $r:ty, $ct:ident, $cy:ident, ($def:ident), $pr:tt, $rs:tt, $b:tt, $bd:block)
        $p:tt $s:tt ($($fl:tt)*) $f:ident $meth:ident $($t:tt)*) => {
        sci_cfg_fn!(@munch ($n, $sl, $ax, $r, $ct, $cy, ($def), $pr, $rs, $b, $bd)
            $p $s ($($fl)* $f : $f.$meth($def.$f),) $($t)*);
    };

    // Base cases: |ax, cfg, theme| (auto-borrows ax) and |cfg, theme| (multi-axes)
    (@munch ($name:ident, $self:ident, $axes_id:ident, $ret:ty, $cfg_ty:ident, $cycle:ident, ($($def:ident)?), ($($pre:tt)*), ($($rest:expr)?), ($ax:ident, $cfg:ident, $theme:ident), $body:block)
        ($($params:tt)*) ($($suf:tt)*) ($($fields:tt)*)) => {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(&mut $self, $($params)* $($suf)*) -> PyResult<$ret> {
            let ($theme, $cycle) = $self.sci_theme_and_cycle($axes_id)?;
            let _ = &$cycle;
            $(let $def = $cfg_ty::default();)?
            $($pre)*
            let $cfg = $cfg_ty { $($fields)* $(..$rest)? };
            let $ax = $self.axes_mut($axes_id)?;
            $body
        }
    };
    (@munch ($name:ident, $self:ident, $axes_id:ident, $ret:ty, $cfg_ty:ident, $cycle:ident, ($($def:ident)?), ($($pre:tt)*), ($($rest:expr)?), ($cfg:ident, $theme:ident), $body:block)
        ($($params:tt)*) ($($suf:tt)*) ($($fields:tt)*)) => {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(&mut $self, $($params)* $($suf)*) -> PyResult<$ret> {
            let ($theme, $cycle) = $self.sci_theme_and_cycle($axes_id)?;
            let _ = &$cycle;
            $(let $def = $cfg_ty::default();)?
            $($pre)*
            let $cfg = $cfg_ty { $($fields)* $(..$rest)? };
            $body
        }
    };
}

/// Shared generator for binary and ternary tie-line methods sharing the full `TieLineConfig`.
macro_rules! tie_line_fn {
    ($name:ident, ($($extra:ident : $ety:ty),+ $(,)?), |$ax:ident, $cfg:ident, $theme:ident| $call:expr) => {
        sci_cfg_fn! {
            fn $name(&mut self, py: Python<'_>, axes_id: usize, $($extra: $ety),+) -> Py<PyAny>;
            cfg TieLineConfig(cycle) [
                @color color, linewidth: f64, @line linestyle, alpha: f32, label: Option<String>,
                (show_endpoints, show_overall): bool, @color overall_color, marker_size: f64,
                show_brackets: bool, @color bracket_color,
                (bracket_offset, bracket_tick_height): f64, drop_y: Option<f64>,
                @str(alpha_phase_name, beta_phase_name), overall_label: Option<String>,
                percent_decimals: usize, font_size: f64, ternary_scale: Option<f64>,
                zorder: Option<i32>,
            ]
            |$ax, $cfg, $theme| {
                let res = $call.map_err(core_err)?;
                lever_rule_to_pydict(py, &res)
            }
        }
    };
}

//! Curated font candidate lists, fast on-disk font paths, and family classification helpers.

/// Known fast on-disk font groups so default sans-serif fonts initialize in `< 1 ms` without
/// walking the full OS font directory tree.
pub const FAST_FONT_GROUPS: &[&[&str]] = &[
    // TeX Gyre Heros (Plotato's primary default sans-serif)
    &[
        "/usr/share/fonts/tex-gyre/texgyreheros-regular.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-bold.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-italic.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-bolditalic.otf",
    ],
    &[
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-regular.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-bold.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-italic.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-bolditalic.otf",
    ],
    // DejaVu Sans (broad Unicode / Greek / math glyph coverage)
    &[
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    ],
    // Liberation Sans (metric-compatible Helvetica/Arial + Greek/math)
    &[
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Italic.ttf",
        "/usr/share/fonts/liberation/LiberationSans-BoldItalic.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
    ],
    // Noto Sans fallback
    &[
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ],
    // macOS system fonts
    &[
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    // Windows system fonts
    &[
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\ariali.ttf",
        r"C:\Windows\Fonts\arialbi.ttf",
    ],
];

/// Fast on-disk paths for mathematical symbol fonts covering Unicode Mathematical Alphanumeric
/// Symbols (`𝔸..ℤ`, `𝒜..𝒵`), loaded lazily only when a primary/sans font lacks a glyph.
pub const FAST_MATH_FONT_PATHS: &[&str] = &[
    "/usr/share/fonts/TTF/DejaVuMathTeXGyre.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuMathTeXGyre.ttf",
    "/usr/share/fonts/tex-gyre-math/texgyretermes-math.otf",
    "/usr/share/fonts/opentype/tex-gyre-math/texgyretermes-math.otf",
    "/usr/share/fonts/OTF/STIXTwoMath-Regular.otf",
    "/usr/share/fonts/opentype/stix/STIXTwoMath-Regular.otf",
    "/usr/share/fonts/noto/NotoSansMath-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansSymbols2-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansSymbols-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf",
    "/System/Library/Fonts/Supplemental/STIXGeneral.otf",
    r"C:\Windows\Fonts\cambria.ttc",
];

/// Default sans-serif candidate order.
pub const SANS_CANDIDATES: &[&str] = &[
    "TeX Gyre Heros",
    "DejaVu Sans",
    "Helvetica",
    "Arial",
    "Liberation Sans",
    "Noto Sans",
    "Nimbus Sans",
];

/// Default serif candidate order.
pub const SERIF_CANDIDATES: &[&str] = &[
    "STIXGeneral",
    "STIX Two Text",
    "DejaVu Serif",
    "Liberation Serif",
    "Noto Serif",
    "TeX Gyre Termes",
    "Times New Roman",
    "Times",
    "Nimbus Roman",
    "Georgia",
];

/// Default monospace candidate order.
pub const MONO_CANDIDATES: &[&str] = &[
    "DejaVu Sans Mono",
    "Liberation Mono",
    "Noto Sans Mono",
    "JetBrains Mono",
    "Courier New",
    "Nimbus Mono PS",
];

/// Default Unicode sans-serif fallback candidate order.
pub const FALLBACK_SANS_CANDIDATES: &[&str] =
    &["DejaVu Sans", "Noto Sans", "FreeSans", "Liberation Sans"];

/// Default mathematical symbol fallback candidate order.
pub const FALLBACK_MATH_CANDIDATES: &[&str] = &[
    "DejaVu Math TeX Gyre",
    "TeX Gyre Termes Math",
    "STIX Two Math",
    "STIXGeneral",
    "Noto Sans Math",
    "Noto Sans Symbols 2",
    "Noto Sans Symbols",
    "Cambria Math",
];

/// Curated cross-platform CJK / East Asian fallback font families checked before dynamic
/// system font scanning.
pub const FALLBACK_CJK_CANDIDATES: &[&str] = &[
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK KR",
    "Noto Sans CJK TC",
    "Source Han Sans SC",
    "Source Han Sans JP",
    "Source Han Sans KR",
    "IBM Plex Sans JP",
    "IBM Plex Sans KR",
    "IBM Plex Sans TC",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "Droid Sans Fallback",
    "NanumSquare",
    "NanumSquare_ac",
    "NanumGothic",
    "M+ 2p",
    "M+ 1p",
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "PingFang SC",
    "PingFang TC",
    "Yu Gothic",
    "Meiryo",
    "Microsoft YaHei",
    "SimHei",
    "Malgun Gothic",
    "IPAexGothic",
    "TakaoGothic",
    "Sarasa Gothic SC",
    "AR PL UMing CN",
];

/// Returns `true` when `tok` is one of Plotato's built-in default sans-serif primary tokens.
#[inline]
pub fn is_default_sans_token(tok: &str) -> bool {
    tok.is_empty()
        || tok.eq_ignore_ascii_case("TeX Gyre Heros")
        || tok.eq_ignore_ascii_case("sans-serif")
        || tok.eq_ignore_ascii_case("Helvetica")
        || tok.eq_ignore_ascii_case("Arial")
}

/// Returns `true` only when `trimmed` is empty, a single default sans token, or a pure default
/// sans fallback stack (e.g. `"TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif"`).
pub fn is_default_sans_stack(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return true;
    }
    let mut saw_any = false;
    for (idx, raw) in trimmed.split(',').enumerate() {
        let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
        if tok.is_empty() {
            continue;
        }
        saw_any = true;
        if idx == 0 {
            if !is_default_sans_token(tok) {
                return false;
            }
        } else if !is_default_sans_token(tok) && !tok.eq_ignore_ascii_case("DejaVu Sans") {
            return false;
        }
    }
    saw_any || trimmed.is_empty()
}

/// Heuristic match for East Asian / CJK font family names during dynamic system fallback discovery.
pub fn is_cjk_family_name(family: &str) -> bool {
    let low = family.to_ascii_lowercase();
    low.contains("cjk")
        || low.contains("han")
        || low.contains("jp")
        || low.contains("kr")
        || low.contains("nanum")
        || low.contains("gothic")
        || low.contains("mincho")
        || low.contains("meiryo")
        || low.contains("pingfang")
        || low.contains("hiragino")
        || low.contains("malgun")
        || low.contains("yahei")
        || low.contains("simsun")
        || low.contains("simhei")
        || low.contains("wenquanyi")
        || low.contains("m+ ")
        || low.starts_with("ipa")
        || low.contains("takao")
        || low.contains("uming")
        || low.contains("ukai")
}

/// Returns `true` if `ch` should render italic by default in TeX/Matplotlib math mode:
/// ASCII Latin letters (`a-z`, `A-Z`) and lowercase Greek letters (`α..ω` + variants).
/// Digits, punctuation, operators, and uppercase Greek stay upright.
#[inline]
pub(crate) fn is_math_italic_char(ch: char) -> bool {
    ch.is_ascii_alphabetic()
        || matches!(
            ch,
            'α'..='ω' | 'ϵ' | 'ϑ' | 'ϰ' | 'ϕ' | 'ϱ' | 'ϖ' | 'ı' | 'ȷ'
        )
}

/// Returns `true` for Greek letter LaTeX control words (`\alpha`, `\Delta`, ...).
#[inline]
fn is_greek_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "alpha"
            | "beta"
            | "gamma"
            | "delta"
            | "epsilon"
            | "varepsilon"
            | "zeta"
            | "eta"
            | "theta"
            | "vartheta"
            | "iota"
            | "kappa"
            | "varkappa"
            | "lambda"
            | "mu"
            | "nu"
            | "xi"
            | "omicron"
            | "pi"
            | "varpi"
            | "rho"
            | "varrho"
            | "sigma"
            | "varsigma"
            | "tau"
            | "upsilon"
            | "phi"
            | "varphi"
            | "chi"
            | "psi"
            | "omega"
            | "Gamma"
            | "Delta"
            | "Theta"
            | "Lambda"
            | "Xi"
            | "Pi"
            | "Sigma"
            | "Upsilon"
            | "Phi"
            | "Psi"
            | "Omega"
    )
}

/// Returns `true` for symbol/letter/prefix control words whose immediately following
/// ASCII space/tab acts purely as a TeX control-word terminator before a variable,
/// digit, group, or Greek/accented symbol (e.g. `\Delta x` -> `Δx`, `\partial t` -> `∂t`,
/// `\hbar \omega` -> `ℏω`), rather than a binary operator/relation or named function.
#[inline]
fn is_tight_symbol_cmd(cmd: &str) -> bool {
    is_greek_cmd(cmd)
        || matches!(
            cmd,
            "partial"
                | "nabla"
                | "ell"
                | "hbar"
                | "infty"
                | "Re"
                | "Im"
                | "aleph"
                | "wp"
                | "emptyset"
                | "varnothing"
                | "neg"
                | "prime"
        )
}

#[inline]
fn is_tight_following_cmd(next_cmd: &str) -> bool {
    is_greek_cmd(next_cmd)
        || matches!(
            next_cmd,
            "ell"
                | "mathrm"
                | "mathbf"
                | "boldsymbol"
                | "mathit"
                | "mathsf"
                | "mathtt"
                | "mathbb"
                | "mathcal"
                | "hat"
                | "widehat"
                | "tilde"
                | "widetilde"
                | "bar"
                | "overline"
                | "underline"
                | "dot"
                | "ddot"
                | "vec"
                | "check"
                | "breve"
                | "acute"
                | "grave"
                | "mathring"
        )
}

/// Returns the number of leading ASCII space/tab bytes in `rest` that should be
/// swallowed as TeX control-word terminating whitespace after `\cmd`.
///
/// Swallows space when `\cmd` is a letter/Greek/prefix symbol followed by an
/// alphanumeric, opening delimiter (`{`, `(`, `[`), or another variable/Greek/
/// font/accent command (`\hbar \omega`, `-\gamma \Phi`, `\Delta \hat{x}`), while
/// preserving semantic spacing around binary operators/relations/arrows (`\theta + 1`,
/// `\lambda \ge 500`, `\mathbb{E}[X] \in \mathbb{R}`, `$a \times b$`), named upright
/// operators (`\sin x`), explicit spacing commands (`\Delta\ x`), and `\text{...}`.
pub fn command_terminating_space_len(cmd: &str, rest: &str) -> usize {
    if !is_tight_symbol_cmd(cmd) {
        return 0;
    }
    let bytes = rest.as_bytes();
    let mut ws = 0;
    while ws < bytes.len() && matches!(bytes[ws], b' ' | b'\t') {
        ws += 1;
    }
    if ws == 0 || ws >= bytes.len() {
        return 0;
    }
    let after = &rest[ws..];
    let Some(first_ch) = after.chars().next() else {
        return 0;
    };
    if first_ch.is_alphanumeric() || matches!(first_ch, '{' | '(' | '[') {
        return ws;
    }
    if first_ch == '\\' {
        let cmd_start = 1;
        let mut cmd_end = cmd_start;
        while cmd_end < after.len() && after.as_bytes()[cmd_end].is_ascii_alphabetic() {
            cmd_end += 1;
        }
        if cmd_end > cmd_start && is_tight_following_cmd(&after[cmd_start..cmd_end]) {
            return ws;
        }
        if cmd_end == cmd_start && matches!(after[1..].chars().next(), Some('{' | '}' | '|')) {
            return ws;
        }
    }
    0
}

/// Returns `true` for standard upright TeX math operator/function names (`\sin`, `\cos`, ...).
#[inline]
pub(crate) fn is_upright_math_function(cmd: &str) -> bool {
    matches!(
        cmd,
        "sin"
            | "cos"
            | "tan"
            | "cot"
            | "sec"
            | "csc"
            | "arcsin"
            | "arccos"
            | "arctan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "log"
            | "ln"
            | "lg"
            | "exp"
            | "lim"
            | "limsup"
            | "liminf"
            | "max"
            | "min"
            | "sup"
            | "inf"
            | "arg"
            | "det"
            | "dim"
            | "deg"
            | "gcd"
            | "hom"
            | "ker"
            | "Pr"
            | "mod"
            | "bmod"
            | "pmod"
    )
}

/// Returns `true` for Unicode combining diacritical marks (e.g. U+0302 circumflex
/// used by `\hat{D}` / `\hat{\lambda}` / `\hat{\alpha}`) that attach to the
/// preceding base glyph with zero horizontal advance.
#[inline]
pub fn is_combining_mark(ch: char) -> bool {
    matches!(ch, '\u{0300}'..='\u{036F}' | '\u{20D0}'..='\u{20FF}')
}

/// Returns `true` for Unicode Mathematical Alphanumeric Symbols (`U+1D400..=U+1D7FF`)
/// and letterlike Blackboard Bold / Script codepoints (`ℂℍℕℙℚℝℤℬℰℱℋℐℒℳℛ`) that require
/// a math-capable fallback font when the primary sans-serif font lacks coverage.
#[inline]
pub fn is_math_alphanumeric_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{1D400}'
            ..='\u{1D7FF}'
                | 'ℂ'
                | 'ℍ'
                | 'ℕ'
                | 'ℙ'
                | 'ℚ'
                | 'ℝ'
                | 'ℤ'
                | 'ℬ'
                | 'ℰ'
                | 'ℱ'
                | 'ℋ'
                | 'ℐ'
                | 'ℒ'
                | 'ℳ'
                | 'ℛ'
    )
}

/// Returns `true` for Unicode math, arrow, and geometric symbol codepoints (`U+2190..=U+2BFF`)
/// that are absent from Plotato's default primary sans face (`TeX Gyre Heros`), so SVG export
/// isolates them in a math-fallback `<tspan>` (preventing `usvg`/`resvg` from bleeding fallback
/// font advances onto adjacent ASCII spaces/`+` operators and ensuring `Noto Sans Math` resolves
/// cleanly on Noto-only hosts).
#[inline]
pub fn is_math_symbol_fallback_char(ch: char) -> bool {
    matches!(ch, '\u{2190}'..='\u{2BFF}')
        && crate::heros_metrics::heros_char_advance_em(ch, false, false).is_none()
}

/// Map ASCII alphanumerics to Unicode Blackboard Bold (`\mathbb{...}`):
/// `A-Z` -> `𝔸..ℤ`, `a-z` -> `𝕒..𝕫`, `0-9` -> `𝟘..𝟡`.
pub(crate) fn to_blackboard_bold(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 4);
    for ch in input.chars() {
        let mapped = match ch {
            'C' => 'ℂ',
            'H' => 'ℍ',
            'N' => 'ℕ',
            'P' => 'ℙ',
            'Q' => 'ℚ',
            'R' => 'ℝ',
            'Z' => 'ℤ',
            'A'..='Z' => char::from_u32(0x1D538 + (ch as u32 - 'A' as u32)).unwrap_or(ch),
            'a'..='z' => char::from_u32(0x1D552 + (ch as u32 - 'a' as u32)).unwrap_or(ch),
            '0'..='9' => char::from_u32(0x1D7D8 + (ch as u32 - '0' as u32)).unwrap_or(ch),
            _ => ch,
        };
        out.push(mapped);
    }
    out
}

/// Map uppercase ASCII letters to Unicode Mathematical Script/Calligraphic (`\mathcal{...}`):
/// `A-Z` -> `𝒜..𝒵`.
pub(crate) fn to_calligraphic(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 4);
    for ch in input.chars() {
        let mapped = match ch {
            'B' => 'ℬ',
            'E' => 'ℰ',
            'F' => 'ℱ',
            'H' => 'ℋ',
            'I' => 'ℐ',
            'L' => 'ℒ',
            'M' => 'ℳ',
            'R' => 'ℛ',
            'A'..='Z' => char::from_u32(0x1D49C + (ch as u32 - 'A' as u32)).unwrap_or(ch),
            _ => ch,
        };
        out.push(mapped);
    }
    out
}

pub(crate) fn apply_combining_accent(base: &str, combining: char) -> String {
    if base.is_empty() {
        return String::new();
    }
    let mut chars = base.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(base.len() + combining.len_utf8());
    out.push(first);
    out.push(combining);
    out.push_str(chars.as_str());
    out
}

pub(crate) fn lookup_accent_mark(cmd: &str) -> Option<char> {
    Some(match cmd {
        "hat" | "widehat" => '\u{0302}',     // combining circumflex accent
        "tilde" | "widetilde" => '\u{0303}', // combining tilde
        "bar" | "overline" => '\u{0304}',    // combining macron
        "dot" => '\u{0307}',                 // combining dot above
        "ddot" => '\u{0308}',                // combining diaeresis
        "vec" => '\u{20D7}',                 // combining right arrow above
        "check" => '\u{030C}',               // combining caron
        "breve" => '\u{0306}',               // combining breve
        "acute" => '\u{0301}',               // combining acute accent
        "grave" => '\u{0300}',               // combining grave accent
        "mathring" => '\u{030A}',            // combining ring above
        _ => return None,
    })
}

pub(crate) fn lookup_latex_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        // Lowercase Greek
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "vartheta" => "ϑ",
        "iota" => "ι",
        "kappa" => "κ",
        "varkappa" => "ϰ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "omicron" => "ο",
        "pi" => "π",
        "varpi" => "ϖ",
        "rho" => "ρ",
        "varrho" => "ϱ",
        "sigma" => "σ",
        "varsigma" => "ς",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" | "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",

        // Uppercase Greek
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",

        // Operators & relations
        "pm" => "±",
        "mp" => "∓",
        "times" => "×",
        "cdot" => "·",
        "div" => "÷",
        "le" | "leq" => "≤",
        "ge" | "geq" => "≥",
        "neq" | "ne" => "≠",
        "approx" => "≈",
        "equiv" => "≡",
        "sim" => "∼",
        "simeq" => "≃",
        "cong" => "≅",
        "ll" => "≪",
        "gg" => "≫",
        "propto" => "∝",
        "infty" => "∞",
        "partial" => "∂",
        "nabla" => "∇",
        "sum" => "∑",
        "prod" => "∏",
        "int" => "∫",
        "iint" => "∬",
        "iiint" => "∭",
        "oint" => "∮",
        "forall" => "∀",
        "exists" => "∃",
        "in" => "∈",
        "notin" => "∉",
        "subset" => "⊂",
        "supset" => "⊃",
        "subseteq" => "⊆",
        "supseteq" => "⊇",
        "cup" => "∪",
        "cap" => "∩",
        "emptyset" | "varnothing" => "∅",
        "setminus" => "∖",
        "wedge" => "∧",
        "vee" => "∨",
        "neg" => "¬",
        "rightarrow" | "to" => "→",
        "leftarrow" | "gets" => "←",
        "leftrightarrow" => "↔",
        "Rightarrow" | "implies" => "⇒",
        "Leftarrow" => "⇐",
        "Leftrightarrow" | "iff" => "⇔",
        "longrightarrow" => "⟶",
        "longleftarrow" => "⟵",
        "longleftrightarrow" => "⟷",
        "Longrightarrow" => "⟹",
        "Longleftarrow" => "⟸",
        "Longleftrightarrow" => "⟺",
        "longmapsto" => "⟼",
        "mapsto" => "↦",
        "hookrightarrow" => "↪",
        "hookleftarrow" => "↩",
        "uparrow" => "↑",
        "downarrow" => "↓",
        "updownarrow" => "↕",
        "Uparrow" => "⇑",
        "Downarrow" => "⇓",
        "Updownarrow" => "⇕",
        "nearrow" => "↗",
        "searrow" => "↘",
        "swarrow" => "↙",
        "nwarrow" => "↖",
        "diamond" => "⋄",
        "Diamond" => "◇",
        "lozenge" => "◊",
        "blacklozenge" => "⧫",
        "blackdiamond" => "◆",
        "square" | "Box" => "□",
        "blacksquare" => "■",
        "triangle" | "bigtriangleup" => "△",
        "triangledown" | "bigtriangledown" => "▽",
        "degree" => "°",
        "circ" => "∘",
        "ell" => "ℓ",
        "hbar" => "ℏ",
        "angstrom" | "AA" => "Å",
        "angle" => "∠",
        "langle" => "⟨",
        "rangle" => "⟩",
        "lfloor" => "⌊",
        "rfloor" => "⌋",
        "lceil" => "⌈",
        "rceil" => "⌉",
        "lvert" | "rvert" | "vert" => "|",
        "lVert" | "rVert" | "Vert" => "‖",
        "perp" | "bot" => "⊥",
        "top" => "⊤",
        "parallel" => "∥",
        "mid" => "∣",
        "nmid" => "∤",
        "ldots" | "dots" => "…",
        "cdots" => "⋯",
        "vdots" => "⋮",
        "ddots" => "⋱",
        "prime" => "′",
        "ast" => "∗",
        "star" => "⋆",
        "bullet" => "•",
        "odot" => "⊙",
        "oplus" => "⊕",
        "otimes" => "⊗",
        "ominus" => "⊖",
        "oslash" => "⊘",
        "dagger" => "†",
        "ddagger" => "‡",
        "Re" => "ℜ",
        "Im" => "ℑ",
        "aleph" => "ℵ",
        "wp" => "℘",

        // Standard math function names
        "sin" => "sin",
        "cos" => "cos",
        "tan" => "tan",
        "cot" => "cot",
        "sec" => "sec",
        "csc" => "csc",
        "arcsin" => "arcsin",
        "arccos" => "arccos",
        "arctan" => "arctan",
        "sinh" => "sinh",
        "cosh" => "cosh",
        "tanh" => "tanh",
        "log" => "log",
        "ln" => "ln",
        "lg" => "lg",
        "exp" => "exp",
        "lim" => "lim",
        "limsup" => "limsup",
        "liminf" => "liminf",
        "max" => "max",
        "min" => "min",
        "sup" => "sup",
        "inf" => "inf",
        "arg" => "arg",
        "det" => "det",
        "dim" => "dim",
        "deg" => "deg",
        "gcd" => "gcd",
        "hom" => "hom",
        "ker" => "ker",
        "Pr" => "Pr",
        "mod" | "bmod" | "pmod" => "mod",

        _ => return None,
    })
}

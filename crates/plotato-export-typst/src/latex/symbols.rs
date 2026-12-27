//! Typst math keyword predicates and LaTeX command-to-Typst symbol lookup tables.

pub(super) fn is_typst_math_keyword(word: &str) -> bool {
    matches!(
        word,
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
            | "exp"
            | "log"
            | "ln"
            | "det"
            | "max"
            | "min"
            | "sup"
            | "inf"
            | "lim"
            | "arg"
            | "deg"
            | "dim"
            | "gcd"
            | "hom"
            | "ker"
            | "mod"
            | "Pr"
            | "Re"
            | "Im"
            | "diff"
    )
}

pub(super) fn lookup_latex_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        // Big operators & calculus
        "int" => "integral",
        "iint" => "integral.double",
        "iiint" => "integral.triple",
        "oint" => "integral.cont",
        "sum" => "sum",
        "prod" => "product",
        "lim" => "lim",

        // Symbols, relations & arrows
        "partial" => "partial",
        "nabla" => "nabla",
        "infty" => "infinity",
        "pm" => "plus.minus",
        "mp" => "minus.plus",
        "times" => "times",
        "cdot" => "dot.op",
        "div" => "div",
        "le" | "leq" => "<=",
        "ge" | "geq" => ">=",
        "neq" | "ne" => "!=",
        "approx" => "approx",
        "equiv" => "equiv",
        "sim" => "tilde.op",
        "simeq" => "tilde.eq",
        "cong" => "tilde.equiv",
        "propto" => "prop",
        "rightarrow" | "to" => "->",
        "leftarrow" | "gets" => "<-",
        "leftrightarrow" => "<->",
        "Rightarrow" | "implies" => "=>",
        "Leftarrow" => "arrow.l.double",
        "Leftrightarrow" | "iff" => "<=>",
        "longrightarrow" => "arrow.r.long",
        "longleftarrow" => "arrow.l.long",
        "longleftrightarrow" => "arrow.l.r.long",
        "Longrightarrow" => "arrow.r.double.long",
        "Longleftarrow" => "arrow.l.double.long",
        "Longleftrightarrow" => "arrow.l.r.double.long",
        "longmapsto" => "arrow.r.long.bar",
        "mapsto" => "|->",
        "hookrightarrow" => "arrow.r.hook",
        "hookleftarrow" => "arrow.l.hook",
        "uparrow" => "arrow.t",
        "downarrow" => "arrow.b",
        "updownarrow" => "arrow.t.b",
        "Uparrow" => "arrow.t.double",
        "Downarrow" => "arrow.b.double",
        "Updownarrow" => "arrow.t.b.double",
        "nearrow" => "arrow.tr",
        "searrow" => "arrow.br",
        "swarrow" => "arrow.bl",
        "nwarrow" => "arrow.tl",
        "diamond" => "diamond.stroked.small",
        "Diamond" => "diamond.stroked",
        "lozenge" => "lozenge.stroked",
        "blacklozenge" => "lozenge.filled",
        "blackdiamond" => "diamond.filled",
        "square" | "Box" => "square.stroked",
        "blacksquare" => "square.filled",
        "triangle" | "bigtriangleup" => "triangle.stroked.t",
        "triangledown" | "bigtriangledown" => "triangle.stroked.b",
        "in" => "in",
        "notin" => "in.not",
        "subset" => "subset",
        "subseteq" => "subset.eq",
        "supset" => "supset",
        "supseteq" => "supset.eq",
        "cup" => "union",
        "cap" => "inter",
        "forall" => "forall",
        "exists" => "exists",
        "neg" | "lnot" => "not",
        "emptyset" | "varnothing" => "emptyset",
        "degree" => "degree",
        "circ" => "circle.small",
        "hbar" => "planck",
        "ell" => "ell",
        "angstrom" => "\"Å\"",
        "quad" => "quad",
        "qquad" => "wide",
        "ldots" | "dots" => "dots.h",
        "cdots" => "dots.c",
        "vdots" => "dots.v",
        "ddots" => "dots.down",
        "langle" => "chevron.l",
        "rangle" => "chevron.r",
        "lfloor" => "floor.l",
        "rfloor" => "floor.r",
        "lceil" => "ceil.l",
        "rceil" => "ceil.r",
        "lvert" | "rvert" | "vert" => "|",
        "lVert" | "rVert" | "Vert" => "‖",
        "star" => "star.op",
        "ast" => "ast.op",
        "bullet" => "bullet",
        "odot" => "dot.o",
        "oplus" => "plus.o",
        "otimes" => "times.o",
        "ominus" => "minus.o",
        "oslash" => "slash.o",
        "dagger" => "dagger",
        "ddagger" => "dagger.double",
        "Re" => "Re",
        "Im" => "Im",
        "aleph" => "aleph",
        "prime" => "prime",
        "backslash" => "backslash",

        // Greek lowercase
        "alpha" => "alpha",
        "beta" => "beta",
        "gamma" => "gamma",
        "delta" => "delta",
        "epsilon" | "varepsilon" => "epsilon",
        "zeta" => "zeta",
        "eta" => "eta",
        "theta" => "theta",
        "vartheta" => "theta.alt",
        "iota" => "iota",
        "kappa" => "kappa",
        "lambda" => "lambda",
        "mu" => "mu",
        "nu" => "nu",
        "xi" => "xi",
        "pi" => "pi",
        "varpi" => "pi.alt",
        "rho" => "rho",
        "varrho" => "rho.alt",
        "sigma" => "sigma",
        "varsigma" => "sigma.alt",
        "tau" => "tau",
        "upsilon" => "upsilon",
        "phi" | "varphi" => "phi",
        "chi" => "chi",
        "psi" => "psi",
        "omega" => "omega",

        // Greek uppercase
        "Gamma" => "Gamma",
        "Delta" => "Delta",
        "Theta" => "Theta",
        "Lambda" => "Lambda",
        "Xi" => "Xi",
        "Pi" => "Pi",
        "Sigma" => "Sigma",
        "Upsilon" => "Upsilon",
        "Phi" => "Phi",
        "Psi" => "Psi",
        "Omega" => "Omega",

        // Standard operators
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
        "exp" => "exp",
        "log" => "log",
        "ln" => "ln",
        "det" => "det",
        "max" => "max",
        "min" => "min",
        "sup" => "sup",
        "inf" => "inf",
        "arg" => "arg",
        "deg" => "deg",
        "dim" => "dim",
        "gcd" => "gcd",
        "ker" => "ker",
        "Pr" => "Pr",
        "mod" => "mod",

        _ => return None,
    })
}

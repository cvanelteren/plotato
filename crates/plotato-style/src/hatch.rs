//! Fill hatching patterns supporting single-character and Matplotlib repeated/combined densities.

use serde::{Deserialize, Serialize};

/// Per-primitive repetition counts for a [`HatchPattern`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HatchCounts {
    /// Forward-slash (`/`) density count (`0` = absent, `1..=8`).
    pub slash: u8,
    /// Backslash (`\`) density count (`0` = absent, `1..=8`).
    pub backslash: u8,
    /// Horizontal (`-`) density count (`0` = absent, `1..=8`).
    pub horizontal: u8,
    /// Vertical (`|`) density count (`0` = absent, `1..=8`).
    pub vertical: u8,
    /// Dot (`.` / `o`) density count (`0` = absent, `1..=8`).
    pub dots: u8,
}

impl HatchCounts {
    /// Returns the maximum non-zero primitive count (at least `0` when empty).
    #[inline]
    pub const fn max_density(self) -> u8 {
        let mut m = self.slash;
        if self.backslash > m {
            m = self.backslash;
        }
        if self.horizontal > m {
            m = self.horizontal;
        }
        if self.vertical > m {
            m = self.vertical;
        }
        if self.dots > m {
            m = self.dots;
        }
        m
    }
}

/// Fill hatching pattern supporting single-character and Matplotlib repeated/combined densities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum HatchPattern {
    #[default]
    None,
    Slash,      // "/"
    BackSlash,  // "\\"
    Cross,      // "x" / "X"
    Plus,       // "+"
    Horizontal, // "-"
    Vertical,   // "|"
    Dots,       // "." / "o"
    /// Repeated or combined Matplotlib hatch pattern (e.g. `"//"`, `"////"`, `"//xx"`).
    Custom {
        slash: u8,
        backslash: u8,
        horizontal: u8,
        vertical: u8,
        dots: u8,
    },
}

impl HatchPattern {
    /// Parse a Plotato or Matplotlib hatch specification string (including repeated
    /// density characters such as `"//"`, `"///"`, `"////"`, `"xx"`, `".."` and
    /// combinations such as `"//xx"`).
    pub fn from_str_spec(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "" | "none" => return Some(Self::None),
            // Serialized variant names (round-tripped `FigureSpec` JSON).
            "slash" => return Some(Self::Slash),
            "backslash" => return Some(Self::BackSlash),
            "cross" => return Some(Self::Cross),
            "plus" => return Some(Self::Plus),
            "horizontal" => return Some(Self::Horizontal),
            "vertical" => return Some(Self::Vertical),
            "dots" => return Some(Self::Dots),
            _ => {}
        }

        let mut slash: u8 = 0;
        let mut backslash: u8 = 0;
        let mut horizontal: u8 = 0;
        let mut vertical: u8 = 0;
        let mut dots: u8 = 0;

        for ch in trimmed.chars() {
            match ch {
                '/' => slash = slash.saturating_add(1).min(8),
                '\\' => backslash = backslash.saturating_add(1).min(8),
                'x' | 'X' => {
                    slash = slash.saturating_add(1).min(8);
                    backslash = backslash.saturating_add(1).min(8);
                }
                '+' => {
                    horizontal = horizontal.saturating_add(1).min(8);
                    vertical = vertical.saturating_add(1).min(8);
                }
                '-' => horizontal = horizontal.saturating_add(1).min(8),
                '|' => vertical = vertical.saturating_add(1).min(8),
                '.' | 'o' | 'O' => dots = dots.saturating_add(1).min(8),
                _ => return None,
            }
        }

        Some(match (slash, backslash, horizontal, vertical, dots) {
            (0, 0, 0, 0, 0) => Self::None,
            (1, 0, 0, 0, 0) => Self::Slash,
            (0, 1, 0, 0, 0) => Self::BackSlash,
            (1, 1, 0, 0, 0) => Self::Cross,
            (0, 0, 1, 1, 0) => Self::Plus,
            (0, 0, 1, 0, 0) => Self::Horizontal,
            (0, 0, 0, 1, 0) => Self::Vertical,
            (0, 0, 0, 0, 1) => Self::Dots,
            _ => Self::Custom {
                slash,
                backslash,
                horizontal,
                vertical,
                dots,
            },
        })
    }

    /// Return the per-primitive repetition counts for this hatch pattern.
    #[inline]
    pub const fn counts(self) -> HatchCounts {
        match self {
            Self::None => HatchCounts {
                slash: 0,
                backslash: 0,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            },
            Self::Slash => HatchCounts {
                slash: 1,
                backslash: 0,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            },
            Self::BackSlash => HatchCounts {
                slash: 0,
                backslash: 1,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            },
            Self::Cross => HatchCounts {
                slash: 1,
                backslash: 1,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            },
            Self::Plus => HatchCounts {
                slash: 0,
                backslash: 0,
                horizontal: 1,
                vertical: 1,
                dots: 0,
            },
            Self::Horizontal => HatchCounts {
                slash: 0,
                backslash: 0,
                horizontal: 1,
                vertical: 0,
                dots: 0,
            },
            Self::Vertical => HatchCounts {
                slash: 0,
                backslash: 0,
                horizontal: 0,
                vertical: 1,
                dots: 0,
            },
            Self::Dots => HatchCounts {
                slash: 0,
                backslash: 0,
                horizontal: 0,
                vertical: 0,
                dots: 1,
            },
            Self::Custom {
                slash,
                backslash,
                horizontal,
                vertical,
                dots,
            } => HatchCounts {
                slash,
                backslash,
                horizontal,
                vertical,
                dots,
            },
        }
    }

    /// Returns `true` when no hatch strokes or dots are active.
    pub fn is_none(self) -> bool {
        match self {
            Self::None => true,
            Self::Custom {
                slash,
                backslash,
                horizontal,
                vertical,
                dots,
            } => slash == 0 && backslash == 0 && horizontal == 0 && vertical == 0 && dots == 0,
            _ => false,
        }
    }
}

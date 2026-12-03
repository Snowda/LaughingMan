//! Edge colors (fdsm `color`): three channel bits, red = 1, green = 2, blue = 4.

/// The channels an edge contributes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color(u8);

impl Color {
    pub const BLACK: Self = Self(0);
    pub const RED: Self = Self(1);
    pub const GREEN: Self = Self(2);
    pub const YELLOW: Self = Self(3);
    pub const BLUE: Self = Self(4);
    pub const MAGENTA: Self = Self(5);
    pub const CYAN: Self = Self(6);
    pub const WHITE: Self = Self(7);

    const fn new(bits: u8) -> Self {
        Self(bits & 7)
    }

    #[must_use]
    pub const fn has_red(self) -> bool {
        self.0 & 1 != 0
    }

    #[must_use]
    pub const fn has_green(self) -> bool {
        self.0 & 2 != 0
    }

    #[must_use]
    pub const fn has_blue(self) -> bool {
        self.0 & 4 != 0
    }

    /// True when two or more channels are set.
    #[must_use]
    pub const fn is_bright(self) -> bool {
        self.0 & self.0.wrapping_sub(1) != 0
    }

    #[must_use]
    pub const fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[must_use]
    pub const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn not(self) -> Self {
        Self(self.0 ^ 7)
    }

    /// The next edge color and seed (msdfgen `switchColor`).
    #[must_use]
    pub const fn switch(self, seed: u64, banned: Self) -> (Self, u64) {
        let combined: Self = self.and(banned);
        if combined.0 == Self::RED.0 || combined.0 == Self::GREEN.0 || combined.0 == Self::BLUE.0 {
            return (combined.not(), seed);
        }
        if self.0 == Self::BLACK.0 || self.0 == Self::WHITE.0 {
            let pick: Self = match seed % 3 {
                0 => Self::CYAN,
                1 => Self::MAGENTA,
                _ => Self::YELLOW,
            };
            return (pick, seed / 3);
        }
        let shifted: u8 = self.0 << (1 + (seed & 1));
        (Self::new(shifted | (shifted >> 3)), seed >> 1)
    }
}

//! Scanlines (fdsm `bezier::scanline`): where a shape crosses a horizontal line, and the fill there.

mod crossings;
mod roots;

pub use self::roots::solve_quadratic;
use self::crossings::{Crossings, crossings};
use super::kernel::mtsdf::Seg;

/// Which winding numbers count as inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillRule {
    Nonzero,
    Odd,
}

impl FillRule {
    const fn does_fill(self, winding: i32) -> bool {
        match self {
            Self::Nonzero => winding != 0,
            Self::Odd => winding % 2 != 0,
        }
    }
}

/// The crossings of a shape with one horizontal line, sorted, with running winding totals.
pub struct Scanline {
    xs: Vec<f64>,
    totals: Vec<i32>,
}

impl Scanline {
    /// The scanline of `segs` at height `y`.
    #[must_use]
    pub fn new(segs: &[Seg], y: f64) -> Self {
        let mut points: Vec<(f64, i32)> = segs
            .iter()
            .flat_map(|s| {
                let c: Crossings = crossings(s, y);
                c.xs.into_iter().zip(c.deltas).take(c.total)
            })
            .collect();
        // fdsm sorts by the raw bits, which orders negative x wrongly. Kept for identical output.
        points.sort_unstable_by_key(|(x, _)| x.to_bits());
        let (xs, deltas): (Vec<f64>, Vec<i32>) = points.into_iter().unzip();
        let totals: Vec<i32> = deltas
            .iter()
            .scan(0, |sum, d| {
                *sum += d;
                Some(*sum)
            })
            .collect();
        Self { xs, totals }
    }

    #[must_use]
    pub const fn cursor(&self) -> Cursor<'_> {
        Cursor { scanline: self, index: 0 }
    }
}

/// Walks a scanline left to right (or back), remembering its place.
pub struct Cursor<'a> {
    scanline: &'a Scanline,
    index: usize,
}

impl Cursor<'_> {
    fn move_to(&mut self, x: f64) -> Option<usize> {
        let xs: &[f64] = &self.scanline.xs;
        let last: usize = xs.len().checked_sub(1)?;
        if x < xs[self.index] {
            while x < xs[self.index] {
                self.index = self.index.checked_sub(1)?;
            }
        } else {
            while self.index < last && x >= xs[self.index + 1] {
                self.index += 1;
            }
        }
        Some(self.index)
    }

    /// Whether the shape is inside at `x` under `rule`.
    pub fn is_filled(&mut self, x: f64, rule: FillRule) -> bool {
        let winding: i32 = self.move_to(x).map_or(0, |i| self.scanline.totals[i]);
        rule.does_fill(winding)
    }
}

//! Bézier segments of a shape outline (fdsm `bezier::Segment`), on `F64Vec2` points.

use aspire::std::F64Vec2;

use super::kernel::mtsdf::{cubic_point, dot2, quad_point, unit};

/// A point or vector in shape units.
pub type Point = F64Vec2;

/// The order of a Bézier segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Linear,
    Quadratic,
    Cubic,
}

/// A line, quadratic or cubic Bézier segment. Unused control points are zero.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    points: [Point; 4],
    order: Order,
}

/// A 2×3 affine map `[[m00, m01, tx], [m10, m11, ty]]`.
#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub rows: [[f64; 3]; 2],
}

impl Affine {
    /// The uniform scale-then-translate map.
    #[must_use]
    pub const fn scale_translate(scale: f64, tx: f64, ty: f64) -> Self {
        Self { rows: [[scale, 0.0, tx], [0.0, scale, ty]] }
    }

    /// Applies the map in nalgebra's order: column 0, then column 1, then the translation.
    #[must_use]
    pub fn apply(&self, p: Point) -> Point {
        let [r0, r1] = self.rows;
        Point::new(r0[1] * p.y + r0[0] * p.x + r0[2], r1[1] * p.y + r1[0] * p.x + r1[2])
    }
}

const ORIGIN: Point = Point { x: 0.0, y: 0.0 };

// fdsm's `Point::lerp` through nalgebra's `axpy`: `t * b + (1 - t) * a`.
fn lerp(a: Point, b: Point, t: f64) -> Point {
    let s: f64 = 1.0 - t;
    Point::new(t * b.x + s * a.x, t * b.y + s * a.y)
}

impl Segment {
    #[must_use]
    pub const fn line(p0: Point, p1: Point) -> Self {
        Self { points: [p0, p1, ORIGIN, ORIGIN], order: Order::Linear }
    }

    #[must_use]
    pub const fn quad(p0: Point, p1: Point, p2: Point) -> Self {
        Self { points: [p0, p1, p2, ORIGIN], order: Order::Quadratic }
    }

    #[must_use]
    pub const fn cubic(p0: Point, p1: Point, p2: Point, p3: Point) -> Self {
        Self { points: [p0, p1, p2, p3], order: Order::Cubic }
    }

    #[must_use]
    pub const fn order(&self) -> Order {
        self.order
    }

    /// The control points; the slice length is the order plus one.
    #[must_use]
    pub fn controls(&self) -> &[Point] {
        &self.points[..=self.last()]
    }

    const fn last(&self) -> usize {
        match self.order {
            Order::Linear => 1,
            Order::Quadratic => 2,
            Order::Cubic => 3,
        }
    }

    #[must_use]
    pub const fn start(&self) -> Point {
        self.points[0]
    }

    #[must_use]
    pub const fn end(&self) -> Point {
        self.points[self.last()]
    }

    /// The position at parameter `t`.
    #[must_use]
    pub fn get(&self, t: f64) -> Point {
        let [p0, p1, p2, p3] = self.points;
        match self.order {
            Order::Linear => p0 + (p1 - p0) * t,
            Order::Quadratic => quad_point(p0, p1, p2, t),
            Order::Cubic => cubic_point(p0, p1, p2, p3, t),
        }
    }

    #[must_use]
    pub fn direction_at_start(&self) -> Point {
        self.points[1] - self.points[0]
    }

    #[must_use]
    pub fn direction_at_end(&self) -> Point {
        let last: usize = self.last();
        self.points[last] - self.points[last - 1]
    }

    /// True when the turn from `self` into `next` is sharper than `asin(sin_alpha)`.
    #[must_use]
    pub fn has_corner_into(&self, next: &Self, sin_alpha: f64) -> bool {
        let a: Point = self.direction_at_end();
        let b: Point = next.direction_at_start();
        if dot2(a, b) <= 0.0 {
            return true;
        }
        // NaN counts as a corner, as in fdsm.
        let flat: bool = unit(a).perp_dot(unit(b)).abs() <= sin_alpha;
        !flat
    }

    /// Splits the curve at `t = 1/3` and `t = 2/3` (msdfgen `splitInThirds`).
    #[must_use]
    pub fn split_in_thirds(&self) -> [Self; 3] {
        let a: Point = self.get(1.0 / 3.0);
        let b: Point = self.get(2.0 / 3.0);
        let [p0, p1, p2, _] = self.points;
        match self.order {
            Order::Linear => [Self::line(p0, a), Self::line(a, b), Self::line(b, p1)],
            Order::Quadratic => [
                Self::quad(p0, lerp(p0, p1, 1.0 / 3.0), a),
                Self::quad(a, lerp(lerp(p0, p1, 5.0 / 9.0), lerp(p1, p2, 4.0 / 9.0), 0.5), b),
                Self::quad(b, lerp(p1, p2, 2.0 / 3.0), p2),
            ],
            Order::Cubic => split_cubic_in_thirds(self.points, a, b),
        }
    }

    /// Applies `map` to every control point.
    pub fn transform(&mut self, map: &Affine) {
        self.points = self.points.map(|p| map.apply(p));
    }
}

fn split_cubic_in_thirds(points: [Point; 4], a: Point, b: Point) -> [Segment; 3] {
    let [p0, p1, p2, p3] = points;
    let c1a: Point = lerp(p0, p1, 1.0 / 3.0);
    let c1b: Point = lerp(p0, p1, 2.0 / 3.0);
    let c2a: Point = lerp(p1, p2, 1.0 / 3.0);
    let c2b: Point = lerp(p1, p2, 2.0 / 3.0);
    let c3a: Point = lerp(p2, p3, 1.0 / 3.0);
    let c3b: Point = lerp(p2, p3, 2.0 / 3.0);
    let first_control: Point = if p0 == p1 { p0 } else { c1a };
    let last_control: Point = if p2 == p3 { p3 } else { c3b };
    [
        Segment::cubic(p0, first_control, lerp(c1a, c2a, 1.0 / 3.0), a),
        Segment::cubic(
            a,
            lerp(lerp(c1a, c2a, 1.0 / 3.0), lerp(c2a, c3a, 1.0 / 3.0), 2.0 / 3.0),
            lerp(lerp(c1b, c2b, 2.0 / 3.0), lerp(c2b, c3b, 2.0 / 3.0), 1.0 / 3.0),
            b,
        ),
        Segment::cubic(b, lerp(c2b, c3b, 2.0 / 3.0), last_control, p3),
    ]
}

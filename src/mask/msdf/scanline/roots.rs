//! Polynomial roots for scanline crossings (fdsm `solve_quadratic`, `solve_cubic_equation`).

use std::cmp::Ordering;

use crate::mask::msdf::kernel::mtsdf::solve_cubic_normed;

/// IEEE `==`: true for `0.0 == -0.0`, false when either side is NaN.
pub fn is_same(a: f64, b: f64) -> bool {
    a.partial_cmp(&b) == Some(Ordering::Equal)
}

/// Roots of `a t² + b t + c`, NaN-padded.
#[must_use]
pub fn solve_quadratic(a: f64, b: f64, c: f64) -> [f64; 2] {
    if is_same(a, 0.0) || b.abs() > 1e12 * a.abs() {
        return [-c / b, f64::NAN];
    }
    let bhalf: f64 = 0.5 * b;
    let d: f64 = bhalf * bhalf - a * c;
    if is_same(d, 0.0) {
        return [-bhalf / a, f64::NAN];
    }
    [(-bhalf - d.sqrt()) / a, (-bhalf + d.sqrt()) / a]
}

/// Real roots of `a t³ + b t² + c t + d`, NaN-padded.
pub fn solve_cubic(a: f64, b: f64, c: f64, d: f64) -> [f64; 3] {
    if is_same(a, 0.0) || (b / a).abs() > 1e6 {
        return solve_degenerate_cubic(b, c, d);
    }
    let r = solve_cubic_normed(b / a, c / a, d / a);
    [r.x, r.y, r.z]
}

fn solve_degenerate_cubic(a: f64, b: f64, c: f64) -> [f64; 3] {
    if (b / a).abs() > 1e12 {
        if is_same(b, 0.0) {
            return if is_same(c, 0.0) { [0.0, f64::NAN, f64::NAN] } else { [f64::NAN; 3] };
        }
        return [-c / b, f64::NAN, f64::NAN];
    }
    let d: f64 = b * b - 4.0 * a * c;
    if is_same(d.abs(), 0.0) {
        return [-b / (2.0 * a), f64::NAN, f64::NAN];
    }
    let sd: f64 = d.sqrt();
    [(-b + sd) / (2.0 * a), (-b - sd) / (2.0 * a), f64::NAN]
}

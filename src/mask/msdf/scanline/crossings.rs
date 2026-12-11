//! Where one segment crosses a horizontal line (fdsm `Segment::intersections`).

use std::cmp::Ordering;

use super::roots::{is_same, solve_cubic, solve_quadratic};
use crate::mask::msdf::kernel::mtsdf::Seg;
use crate::mask::msdf::segment::Point;

const KIND_LINEAR: u32 = 0;
const KIND_QUADRATIC: u32 = 1;

/// Up to three crossings of one segment with a scanline: x, and +1 entering or -1 leaving.
#[derive(Default)]
pub struct Crossings {
    pub xs: [f64; 3],
    pub deltas: [i32; 3],
    pub total: usize,
}

// Tuple `<` on floats: lexicographic, false on a NaN.
fn is_tuple_lt(a: &[f64], b: &[f64]) -> bool {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        match x.partial_cmp(y) {
            Some(Ordering::Equal) if i + 1 < a.len() => {}
            ordering => return ordering == Some(Ordering::Less),
        }
    }
    false
}

const fn step(y: f64, from: f64) -> i32 {
    if y > from { 1 } else { -1 }
}

fn linear_crossings(p0: Point, off: Point, y: f64) -> Crossings {
    let mut c: Crossings = Crossings::default();
    let dy: f64 = y - p0.y;
    if dy >= 0.0 && dy < off.y || dy >= off.y && dy < 0.0 {
        let t: f64 = dy / off.y;
        c.xs[0] = p0.x + t * off.x;
        c.deltas[0] = if off.y > 0.0 { 1 } else { -1 };
        c.total = 1;
    }
    c
}

// The shared tail of the curve crossings: a crossing exactly at the end point, then the balance.
fn finish(c: &mut Crossings, mut next_dy: i32, y: f64, ends: [Point; 2], end_below: bool, max: usize) {
    let [first, last] = ends;
    if is_same(last.y, y) {
        if next_dy > 0 && c.total > 0 {
            c.total -= 1;
            next_dy = -1;
        }
        if end_below && c.total < max {
            c.xs[c.total] = last.x;
            if next_dy < 0 {
                c.deltas[c.total] = -1;
                next_dy = 1;
                c.total += 1;
            }
        }
    }
    let settled: i32 = if y >= last.y { 1 } else { -1 };
    if next_dy != settled {
        if c.total > 0 {
            c.total -= 1;
        } else {
            if (last.y - y).abs() < (first.y - y).abs() {
                c.xs[c.total] = last.x;
            }
            c.deltas[c.total] = next_dy;
            c.total += 1;
        }
    }
}

// A crossing exactly at the start point. Returns the next expected direction.
fn start(c: &mut Crossings, p0: Point, start_below: bool, y: f64) -> i32 {
    let mut next_dy: i32 = step(y, p0.y);
    c.xs[0] = p0.x;
    if is_same(p0.y, y) {
        if start_below {
            c.deltas[0] = 1;
            c.total = 1;
        } else {
            next_dy = 1;
        }
    }
    next_dy
}

// Records each root in [0, 1] whose slope sign matches the expected direction. Returns that direction.
fn roots_into(c: &mut Crossings, roots: &[f64], mut next_dy: i32, at: impl Fn(f64) -> (f64, f64)) -> i32 {
    for &t in roots {
        if c.total >= roots.len() {
            break;
        }
        if (0.0..=1.0).contains(&t) {
            let (x, slope) = at(t);
            c.xs[c.total] = x;
            if f64::from(next_dy) * slope >= 0.0 {
                c.deltas[c.total] = next_dy;
                next_dy = -next_dy;
                c.total += 1;
            }
        }
    }
    next_dy
}

fn quad_crossings(p: [Point; 3], y: f64) -> Crossings {
    let [p0, p1, p2] = p;
    let mut c: Crossings = Crossings::default();
    let next_dy: i32 = start(&mut c, p0, is_tuple_lt(&[p0.y, p0.y], &[p1.y, p2.y]), y);
    let ab: Point = p1 - p0;
    let br: Point = p2 - p1 - ab;
    let mut roots: [f64; 2] = solve_quadratic(br.y, 2.0 * ab.y, p0.y - y);
    if roots[0] > roots[1] {
        roots.swap(0, 1);
    }
    let next_dy: i32 = roots_into(&mut c, &roots, next_dy, |t| (p0.x + 2.0 * t * ab.x + t * t * br.x, ab.y + t * br.y));
    finish(&mut c, next_dy, y, [p0, p2], is_tuple_lt(&[p2.y, p2.y], &[p1.y, p0.y]), 2);
    c
}

fn cubic_crossings(p: [Point; 4], y: f64) -> Crossings {
    let [p0, p1, p2, p3] = p;
    let mut c: Crossings = Crossings::default();
    let next_dy: i32 = start(&mut c, p0, is_tuple_lt(&[p0.y, p0.y, p0.y], &[p1.y, p2.y, p3.y]), y);
    let v12: Point = p2 - p1;
    let ab: Point = p1 - p0;
    let br: Point = v12 - ab;
    let a3: Point = (p3 - p2) - v12 - br;
    let mut roots: [f64; 3] = solve_cubic(a3.y, 3.0 * br.y, 3.0 * ab.y, p0.y - y);
    if roots[0] > roots[1] {
        roots.swap(0, 1);
    }
    if roots[1] > roots[2] {
        roots.swap(1, 2);
        if roots[0] > roots[1] {
            roots.swap(0, 1);
        }
    }
    let at = |t: f64| (p0.x + 3.0 * t * ab.x + 3.0 * t * t * br.x + t * t * t * a3.x, ab.y + 2.0 * t * br.y + t * t * a3.y);
    let next_dy: i32 = roots_into(&mut c, &roots, next_dy, at);
    finish(&mut c, next_dy, y, [p0, p3], is_tuple_lt(&[p3.y, p3.y, p3.y], &[p2.y, p1.y, p0.y]), 3);
    c
}

/// The crossings of `s` with the line at height `y`.
pub fn crossings(s: &Seg, y: f64) -> Crossings {
    match s.kind {
        KIND_LINEAR => linear_crossings(s.a, s.b, y),
        KIND_QUADRATIC => quad_crossings([s.a, s.b, s.c], y),
        _ => cubic_crossings([s.a, s.b, s.c, s.d], y),
    }
}

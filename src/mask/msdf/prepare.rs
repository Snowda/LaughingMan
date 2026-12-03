//! Flattens a colored shape into the kernel's segment buffer (fdsm `PreparedColoredShape`): by
//! edge color (white, yellow, cyan, magenta), then by order, the scan order of fdsm.

use aspire::std::{F64Vec2, UVec4};

use super::color::Color;
use super::kernel::mtsdf::{Seg, dot2};
use super::segment::{Order, Point, Segment};
use super::shape::{ColoredContour, Shape};
use crate::error::{Error, Result};

const KIND_LINEAR: u32 = 0;
const KIND_QUADRATIC: u32 = 1;
const KIND_CUBIC: u32 = 2;
// fdsm treats a quadratic as a line when `|b/3a|` of its polynomial exceeds this.
const BTHIRD_OVER_A_THRESHOLD: f64 = 1e6 / 3.0;
const ZERO: Point = F64Vec2 { x: 0.0, y: 0.0 };

/// The kernel's input: segments in scan order, the start index of each color group, and the end.
pub struct Prepared {
    pub segs: Vec<Seg>,
    pub bounds: UVec4,
    pub end: u32,
}

fn color_group(color: Color) -> Result<usize> {
    match color {
        Color::WHITE => Ok(0),
        Color::YELLOW => Ok(1),
        Color::CYAN => Ok(2),
        Color::MAGENTA => Ok(3),
        other => Err(Error::msg(format!("edge color {other:?} is not white, yellow, cyan or magenta"))),
    }
}

const fn line(p0: Point, off: Point) -> Seg {
    Seg { a: p0, b: off, c: ZERO, d: ZERO, kind: KIND_LINEAR }
}

// fdsm `Segment::prepare`: a near-straight quadratic becomes the line from its start to its end.
fn prepare_segment(s: &Segment) -> Seg {
    match (s.order(), s.controls()) {
        (Order::Quadratic, &[p0, p1, p2]) => {
            let pv1: Point = p1 - p0;
            let pv2: Point = p2 - p1 * 2.0 + p0;
            if (dot2(pv1, pv2) / dot2(pv2, pv2)).abs() > BTHIRD_OVER_A_THRESHOLD {
                line(p0, p2 - p0)
            } else {
                Seg { a: p0, b: p1, c: p2, d: ZERO, kind: KIND_QUADRATIC }
            }
        }
        (Order::Cubic, &[p0, p1, p2, p3]) => Seg { a: p0, b: p1, c: p2, d: p3, kind: KIND_CUBIC },
        _ => line(s.start(), s.end() - s.start()),
    }
}

/// Groups the segments of `shape` by color, then by kind. Errors on a color fdsm cannot prepare.
pub fn prepare(shape: &Shape<ColoredContour>) -> Result<Prepared> {
    let mut groups: [[Vec<Seg>; 3]; 4] = Default::default();
    for colored in shape.contours.iter().flat_map(|c| c.segments.iter()) {
        let seg: Seg = prepare_segment(&colored.segment);
        let kind: usize = match seg.kind {
            KIND_LINEAR => 0,
            KIND_QUADRATIC => 1,
            _ => 2,
        };
        groups[color_group(colored.color)?][kind].push(seg);
    }
    let [white, yellow, cyan, _]: [usize; 4] = groups.each_ref().map(|g| g.iter().map(Vec::len).sum());
    let to_u32 = |n: usize| u32::try_from(n).map_err(|_| Error::msg("too many segments for a u32 index"));
    let bounds: UVec4 = UVec4::new(0, to_u32(white)?, to_u32(white + yellow)?, to_u32(white + yellow + cyan)?);
    let segs: Vec<Seg> = groups.into_iter().flatten().flatten().collect();
    Ok(Prepared { end: to_u32(segs.len())?, bounds, segs })
}

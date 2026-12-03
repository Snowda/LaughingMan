//! SVG → MSDF `Shape<Contour>`.
//!
//! usvg lowers strokes and primitives to filled paths. This module sends the segments of each filled
//! path, with the absolute transform, to the MSDF fork as contours.
//! Cubics stay native, y points down, and the contour direction does not change.
//! usvg drops live `<text>`, so convert text to paths first (the logo's ring is already paths).

use crate::error::{Context as _, Error};
use crate::mask::msdf::kernel::mtsdf::dot2;
use crate::mask::msdf::segment::{Point, Segment};
use crate::mask::msdf::shape::{Contour, Shape};
use usvg::tiny_skia_path::PathSegment;
use usvg::{Group, Node, Options, Tree};

use crate::mask::bake::Fill;

// When the code closes a subpath, endpoints closer than this (in SVG units) count as the same point.
const CLOSE_EPS: f64 = 1e-6;

/// Parses `svg` into a shape in SVG user units. Returns an error if the SVG does not parse or
/// has no filled path.
pub fn shape_from_svg(svg: &[u8]) -> crate::error::Result<Shape<Contour>> {
    let tree: Tree = Tree::from_data(svg, &Options::default()).context("parsing SVG")?;
    let mut contours: Vec<Contour> = Vec::new();
    collect_group(tree.root(), &mut contours);
    contours.retain(|contour| !contour.segments.is_empty());
    if contours.is_empty() {
        return Err(Error::msg("SVG has no filled path (convert text/strokes to filled paths?)"));
    }
    Ok(Shape { contours })
}

/// Parses `svg` into one shape per filled `<path>`, each with its own fill rule.
///
/// Bake each one as a separate layer and take the union of the results. This gives SVG fill semantics.
/// Paths that overlap combine and do not XOR into holes. Each path keeps its own interior holes.
pub fn shapes_from_svg(svg: &[u8]) -> crate::error::Result<Vec<(Shape<Contour>, Fill)>> {
    let tree: Tree = Tree::from_data(svg, &Options::default()).context("parsing SVG")?;
    let mut layers: Vec<(Shape<Contour>, Fill)> = Vec::new();
    collect_layers(tree.root(), &mut layers);
    layers.retain(|(shape, _)| !shape.contours.is_empty());
    if layers.is_empty() {
        return Err(Error::msg("SVG has no filled path (convert text/strokes to filled paths?)"));
    }
    Ok(layers)
}

// Walks a group and emits one (shape, fill) per filled path, with the absolute transform.
fn collect_layers(group: &Group, out: &mut impl Extend<(Shape<Contour>, Fill)>) {
    for node in group.children() {
        match node {
            Node::Group(child) => collect_layers(child, out),
            Node::Path(path) => {
                if let Some(fill) = path.fill() {
                    let mut contours: Vec<Contour> = Vec::new();
                    append_path(path, &mut contours);
                    let rule: Fill = match fill.rule() {
                        usvg::FillRule::EvenOdd => Fill::EvenOdd,
                        usvg::FillRule::NonZero => Fill::Nonzero,
                    };
                    out.extend([(Shape { contours }, rule)]);
                }
            }
            _ => {}
        }
    }
}

/// The fill rule of the first filled path in `svg`: the bake signs by it so holes read correctly (the Laughing Man
/// logo is `fill-rule:evenodd`). Nonzero when the SVG does not parse or has no filled path.
#[must_use]
pub fn svg_fill_rule(svg: &[u8]) -> Fill {
    match Tree::from_data(svg, &Options::default()) {
        Ok(tree) => first_fill_rule(tree.root()).unwrap_or(Fill::Nonzero),
        Err(_) => Fill::Nonzero,
    }
}

// The fill rule of the first filled path in `group`, depth first.
fn first_fill_rule(group: &Group) -> Option<Fill> {
    for node in group.children() {
        match node {
            Node::Group(child) => {
                if let Some(rule) = first_fill_rule(child) {
                    return Some(rule);
                }
            }
            Node::Path(path) => {
                if let Some(fill) = path.fill() {
                    return Some(match fill.rule() {
                        usvg::FillRule::EvenOdd => Fill::EvenOdd,
                        usvg::FillRule::NonZero => Fill::Nonzero,
                    });
                }
            }
            _ => {}
        }
    }
    None
}

// Walks a group and sends the subpaths of every filled path, with the absolute transform, into contours.
fn collect_group(group: &Group, out: &mut impl Extend<Contour>) {
    for node in group.children() {
        match node {
            Node::Group(child) => collect_group(child, out),
            Node::Path(path) if path.fill().is_some() => append_path(path, out),
            _ => {}
        }
    }
}

// Sends the segments of one path into contours, one per subpath. Each subpath is closed by an explicit
// `Close`, or by an added line when the pen did not return to the start.
fn append_path(path: &usvg::Path, out: &mut impl Extend<Contour>) {
    let t: usvg::Transform = path.abs_transform();
    let map = |x: f32, y: f32| -> Point {
        Point::new(
            f64::from(t.sx * x + t.kx * y + t.tx),
            f64::from(t.ky * x + t.sy * y + t.ty),
        )
    };

    let mut segments: Vec<Segment> = Vec::new();
    let mut start: Option<Point> = None;
    let mut cur: Option<Point> = None;
    for segment in path.data().segments() {
        match segment {
            PathSegment::MoveTo(p) => {
                end_subpath(&mut segments, start, cur, out);
                let m: Point = map(p.x, p.y);
                start = Some(m);
                cur = Some(m);
            }
            PathSegment::LineTo(p) => {
                let e: Point = map(p.x, p.y);
                if let Some(s) = cur {
                    segments.push(Segment::line(s, e));
                }
                cur = Some(e);
            }
            PathSegment::QuadTo(c, p) => {
                let (control, e) = (map(c.x, c.y), map(p.x, p.y));
                if let Some(s) = cur {
                    segments.push(Segment::quad(s, control, e));
                }
                cur = Some(e);
            }
            PathSegment::CubicTo(c1, c2, p) => {
                let (a, b, e) = (map(c1.x, c1.y), map(c2.x, c2.y), map(p.x, p.y));
                if let Some(s) = cur {
                    segments.push(Segment::cubic(s, a, b, e));
                }
                cur = Some(e);
            }
            PathSegment::Close => {
                end_subpath(&mut segments, start, cur, out);
                cur = start; // pen returns to the subpath start
            }
        }
    }
    end_subpath(&mut segments, start, cur, out);
}

// Closes the current subpath and pushes it as a contour. If the pen is not back at the start,
// it adds a line to the start. It does nothing when the subpath is empty.
fn end_subpath(
    segments: &mut Vec<Segment>,
    start: Option<Point>,
    cur: Option<Point>,
    out: &mut impl Extend<Contour>,
) {
    if segments.is_empty() {
        return;
    }
    if let (Some(s), Some(c)) = (start, cur)
        && dot2(s - c, s - c).sqrt() > CLOSE_EPS
    {
        segments.push(Segment::line(c, s));
    }
    out.extend([Contour {
        segments: std::mem::take(segments),
    }]);
}

#[cfg(test)]
mod tests {
    use super::shape_from_svg;
    use crate::mask::msdf::kernel::mtsdf::dot2;
    use crate::mask::msdf::segment::Point;
    use crate::mask::msdf::shape::{Contour, Shape};

    const SQUARE: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10" fill="#000"/></svg>"##;
    const DONUT: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M0 0 H10 V10 H0 Z M3 3 V7 H7 V3 Z" fill="#000"/></svg>"##;
    const UNFILLED: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10" fill="none" stroke="black"/></svg>"##;

    #[test]
    fn square_becomes_one_closed_contour() -> crate::error::Result<()> {
        let shape: Shape<Contour> = shape_from_svg(SQUARE)?;
        assert_eq!(shape.contours.len(), 1);
        // Rect lowers to 4 sides. The contour is closed (start == end).
        let contour: &Contour = &shape.contours[0];
        assert!(contour.segments.len() >= 4);
        let first: Point = contour.segments[0].start();
        let last: Point = contour.segments[contour.segments.len() - 1].end();
        assert!(dot2(first - last, first - last).sqrt() < 1e-3, "contour must be closed");
        Ok(())
    }

    #[test]
    fn donut_yields_two_contours() -> crate::error::Result<()> {
        let shape: Shape<Contour> = shape_from_svg(DONUT)?;
        assert_eq!(shape.contours.len(), 2, "outer loop + hole");
        Ok(())
    }

    #[test]
    fn unfilled_or_garbage_errors() {
        assert!(shape_from_svg(UNFILLED).is_err());
        assert!(shape_from_svg(b"not an svg").is_err());
    }
}

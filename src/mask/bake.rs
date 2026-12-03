//! The MSDF bake pipeline: fit the shape, edge-color it, generate the MTSDF, sign + error-correct.
//! Output is RGBA8: RGB = multi-channel SDF (median = distance, 0.5 = edge), A = the true SDF.

use crate::error::Error;
use image::{ImageBuffer, Rgba, RgbaImage};

use super::msdf::prepare::{Prepared, prepare};
use super::msdf::scanline::FillRule;
use super::msdf::segment::{Affine, Point};
use super::msdf::shape::{ColoredContour, Contour, Shape};
use super::msdf::{Generator, Mtsdf, bake_gpu, correct_error, correct_sign, generate};
use core_utils::num::{float_to_int, u32_to_usize};

// Corner threshold (sine of the angle) and RNG seed for edge colors, as in msdfgen's `edgeColoringSimple`.
const SIN_ALPHA: f64 = 0.03;
const SEED: u64 = 0;
// Samples per segment for the shape's bounds.
const BOUNDS_SAMPLES: u32 = 8;

/// The SVG fill rule that decides inside/outside. It must match the source (the logo is `fill-rule:evenodd`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Nonzero,
    EvenOdd,
}

impl Fill {
    const fn to_rule(self) -> FillRule {
        match self {
            Fill::Nonzero => FillRule::Nonzero,
            Fill::EvenOdd => FillRule::Odd,
        }
    }
}

/// Atlas size (square texels), the MSDF range (texels) mapped into [0,1], and the fill rule.
pub struct BakeParams {
    pub size: u32,
    pub range: f64,
    pub fill: Fill,
}

impl Default for BakeParams {
    fn default() -> Self {
        Self {
            size: 1024,
            range: f64::from(crate::logo::DEFAULT_ATLAS_RANGE),
            fill: Fill::Nonzero,
        }
    }
}

/// Bakes `shape` (in SVG user units) into a `size`×`size` RGBA8 MTSDF, centered with a `range`-texel
/// margin, on the CPU. Errors on a degenerate (zero-extent) shape.
pub fn bake_shape(shape: Shape<Contour>, params: &BakeParams) -> crate::error::Result<RgbaImage> {
    let frame: (f64, f64, f64, f64) = shape_bounds(&shape).ok_or_else(|| Error::msg("shape has no segments"))?;
    bake_shape_in_frame(shape, params, frame, Generator::Cpu)
}

/// Like [`bake_shape`], but fits to `frame` (`(min_x,min_y,max_x,max_y)` in SVG units) as the extent.
/// One shared `frame` across layers (their combined bounds) keeps separately-baked layers pixel-aligned.
pub fn bake_shape_in_frame(
    mut shape: Shape<Contour>,
    params: &BakeParams,
    frame: (f64, f64, f64, f64),
    generator: Generator<'_>,
) -> crate::error::Result<RgbaImage> {
    let (scale, tx, ty) = fit_params_for_bounds(frame, params.size, params.range)?;
    shape.transform(&Affine::scale_translate(scale, tx, ty));

    let colored: Shape<ColoredContour> = shape.edge_coloring_simple(SIN_ALPHA, SEED);
    let prepared: Prepared = prepare(&colored)?;

    // On the GPU the field stays on the device. The CPU runs the same stages, parallel over rows.
    if let Generator::Gpu(kernels) = generator {
        return bake_gpu(kernels, &colored, &prepared, params.range, params.size, params.fill.to_rule());
    }
    let data: Vec<f32> = generate(generator, &prepared, params.range, params.size)?;
    let mut msdf: Mtsdf = ImageBuffer::from_raw(params.size, params.size, data)
        .ok_or_else(|| Error::msg("MTSDF buffer size mismatch"))?;
    correct_sign(&mut msdf, &prepared.segs, params.fill.to_rule());
    correct_error(&mut msdf, &colored, &prepared, params.range);
    Ok(to_rgba8(&msdf))
}

/// The union of the bounds of several layers' shapes in SVG user units, or `None` if all are empty.
#[must_use]
pub fn layers_bounds(layers: &[(Shape<Contour>, Fill)]) -> Option<(f64, f64, f64, f64)> {
    layers
        .iter()
        .filter_map(|(shape, _)| shape_bounds(shape))
        .reduce(|a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)))
}

/// Bakes each layer into the shared `frame` and unions them to match SVG fill semantics.
///
/// A texel is inside if it is inside *any* path. Each path resolves its own holes first, so overlaps do not XOR into holes.
/// One layer keeps its full multi-channel MSDF. More layers union over the **true SDF** (alpha = real signed
/// distance, so `max` is a real CSG union) on all channels, so corners soften.
pub fn bake_layers(
    mut layers: impl ExactSizeIterator<Item = (Shape<Contour>, Fill)>,
    size: u32,
    range: f64,
    frame: (f64, f64, f64, f64),
    generator: Generator<'_>,
) -> crate::error::Result<RgbaImage> {
    if layers.len() == 1
        && let Some((shape, fill)) = layers.next()
    {
        return bake_shape_in_frame(shape, &BakeParams { size, range, fill }, frame, generator);
    }
    let mut union_sd: Vec<u8> = vec![0u8; u32_to_usize(size * size)];
    for (shape, fill) in layers {
        let img: RgbaImage = bake_shape_in_frame(shape, &BakeParams { size, range, fill }, frame, generator)?;
        for (u, px) in union_sd.iter_mut().zip(img.pixels()) {
            *u = (*u).max(px[3]); // alpha is the true SDF, and max is the union of the inside regions.
        }
    }
    let mut out: RgbaImage = RgbaImage::new(size, size);
    for (px, &v) in out.pixels_mut().zip(&union_sd) {
        *px = Rgba([v, v, v, v]);
    }
    Ok(out)
}

/// The uniform `(scale, tx, ty)` map from SVG units to atlas texels: aspect-preserved, centered, `range` margin.
///
/// Exposed so a fidelity check can rasterize the source SVG into the same texel space as the MSDF.
pub fn fit_params(shape: &Shape<Contour>, size: u32, range: f64) -> crate::error::Result<(f64, f64, f64)> {
    let bounds: (f64, f64, f64, f64) = shape_bounds(shape).ok_or_else(|| Error::msg("shape has no segments"))?;
    fit_params_for_bounds(bounds, size, range)
}

/// [`fit_params`] against an explicit `(min_x, min_y, max_x, max_y)` frame — to align multiple layers.
pub fn fit_params_for_bounds(
    bounds: (f64, f64, f64, f64),
    size: u32,
    range: f64,
) -> crate::error::Result<(f64, f64, f64)> {
    let (min_x, min_y, max_x, max_y) = bounds;
    let (width, height) = (max_x - min_x, max_y - min_y);
    let extent: f64 = width.max(height);
    if extent <= 0.0 {
        return Err(Error::msg("shape has zero extent"));
    }
    let usable: f64 = f64::from(size) - 2.0 * range;
    if usable <= 0.0 {
        return Err(Error::msg(format!("atlas size {size} too small for range {range}")));
    }
    let scale: f64 = usable / extent;
    let tx: f64 = (f64::from(size) - width * scale) / 2.0 - min_x * scale;
    let ty: f64 = (f64::from(size) - height * scale) / 2.0 - min_y * scale;
    Ok((scale, tx, ty))
}

/// The shape's bounds `(min_x, min_y, max_x, max_y)` in SVG units, from samples of each segment. `None` if empty.
#[must_use]
pub fn shape_bounds(shape: &Shape<Contour>) -> Option<(f64, f64, f64, f64)> {
    let mut min_x: f64 = f64::INFINITY;
    let mut min_y: f64 = f64::INFINITY;
    let mut max_x: f64 = f64::NEG_INFINITY;
    let mut max_y: f64 = f64::NEG_INFINITY;
    let mut any: bool = false;
    for contour in &shape.contours {
        for segment in &contour.segments {
            for i in 0..=BOUNDS_SAMPLES {
                let t: f64 = f64::from(i) / f64::from(BOUNDS_SAMPLES);
                let p: Point = segment.get(t);
                min_x = min_x.min(p.x);
                min_y = min_y.min(p.y);
                max_x = max_x.max(p.x);
                max_y = max_y.max(p.y);
                any = true;
            }
        }
    }
    any.then_some((min_x, min_y, max_x, max_y))
}

// Converts the f32 MTSDF (channels in ~[0, 1]) to RGBA8. Each channel is clamped, then scaled to 0..=255.
pub(crate) fn to_rgba8(src: &ImageBuffer<Rgba<f32>, Vec<f32>>) -> RgbaImage {
    let mut out: RgbaImage = RgbaImage::new(src.width(), src.height());
    for (x, y, px) in src.enumerate_pixels() {
        let q = |v: f32| float_to_int::<u8>((v.clamp(0.0, 1.0) * 255.0).round());
        out.put_pixel(x, y, Rgba([q(px[0]), q(px[1]), q(px[2]), q(px[3])]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{BakeParams, Contour, Shape, bake_shape};
    use crate::error::{Context as _, Result};
    use crate::mask::shape_from_svg;
    use core_utils::num::{float_to_int, u32_to_usize};
    use image::{Rgba, RgbaImage};

    const CIRCLE: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="40" fill="#000"/></svg>"##;
    const SQUARE: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect x="10" y="10" width="80" height="80" fill="#000"/></svg>"##;
    // Two squares that overlap, as SEPARATE paths. One shape XORs the overlap into a hole. `bake_layers` unions them.
    const TWO_SQUARES: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M10 10 H60 V60 H10 Z" fill="#000"/><path d="M40 40 H90 V90 H40 Z" fill="#000"/></svg>"##;

    const SIZE: u32 = 64;
    const RANGE: f64 = 6.0;

    #[test]
    fn bake_layers_unions_overlapping_paths_instead_of_xoring() -> Result<()> {
        use crate::mask::{bake_layers, layers_bounds, shape_from_svg, shapes_from_svg};
        let shape: Shape<Contour> = shape_from_svg(TWO_SQUARES).context("parse")?;
        let merged: RgbaImage = bake_shape(shape, &BakeParams { size: SIZE, range: RANGE, fill: super::Fill::EvenOdd }).context("bake")?;
        assert!(median(merged.get_pixel(SIZE / 2, SIZE / 2)) < 0.5, "even-odd merge XORs the overlap");

        let layers: Vec<(Shape<Contour>, super::Fill)> = shapes_from_svg(TWO_SQUARES).context("layers")?;
        assert_eq!(layers.len(), 2, "two separate paths");
        let frame: (f64, f64, f64, f64) = layers_bounds(&layers).context("bounds: layers have no geometry")?;
        let unioned: RgbaImage = bake_layers(layers.into_iter(), SIZE, RANGE, frame, crate::mask::msdf::Generator::Cpu).context("bake_layers")?;
        assert!(median(unioned.get_pixel(SIZE / 2, SIZE / 2)) > 0.5, "overlap is inside the union");
        assert!(median(unioned.get_pixel(SIZE / 4, SIZE / 4)) > 0.5, "first square body is inside");
        Ok(())
    }

    fn bake(svg: &[u8]) -> Result<RgbaImage> {
        let shape: Shape<Contour> = shape_from_svg(svg).context("parse")?;
        bake_shape(shape, &BakeParams { size: SIZE, range: RANGE, fill: super::Fill::Nonzero }).context("bake")
    }

    // median(r, g, b) reconstructs the signed distance from the multi-channel SDF.
    fn median(px: &Rgba<u8>) -> f32 {
        let (r, g, b) = (f32::from(px[0]), f32::from(px[1]), f32::from(px[2]));
        r.max(g).min(r.min(g).max(b)) / 255.0
    }

    fn alpha(px: &Rgba<u8>) -> f32 {
        f32::from(px[3]) / 255.0
    }

    // Steps outward along +x from the center until the median crosses 0.5 (the shape edge).
    fn crossing_radius_x(img: &RgbaImage, cx: u32, cy: u32) -> Option<u32> {
        (0..(img.width() - cx)).find(|&r| median(img.get_pixel(cx + r, cy)) < 0.5)
    }
    fn crossing_radius_y(img: &RgbaImage, cx: u32, cy: u32) -> Option<u32> {
        (0..(img.height() - cy)).find(|&r| median(img.get_pixel(cx, cy + r)) < 0.5)
    }

    #[test]
    fn circle_inside_is_positive_outside_is_negative() -> Result<()> {
        let img: RgbaImage = bake(CIRCLE).context("bake circle")?;
        let center: &Rgba<u8> = img.get_pixel(SIZE / 2, SIZE / 2);
        let corner: &Rgba<u8> = img.get_pixel(1, 1);
        assert!(median(center) > 0.6, "center inside: {}", median(center));
        assert!(alpha(center) > 0.6, "center alpha inside: {}", alpha(center));
        assert!(median(corner) < 0.4, "corner outside: {}", median(corner));
        assert!(alpha(corner) < 0.4, "corner alpha outside: {}", alpha(corner));
        Ok(())
    }

    #[test]
    fn circle_field_is_isotropic() -> Result<()> {
        let img: RgbaImage = bake(CIRCLE).context("bake circle")?;
        let (cx, cy) = (SIZE / 2, SIZE / 2);
        let rx: u32 = crossing_radius_x(&img, cx, cy).context("x crossing")?;
        let ry: u32 = crossing_radius_y(&img, cx, cy).context("y crossing")?;
        assert!(i64::from(rx) - i64::from(ry) == 0 || (i64::from(rx) - i64::from(ry)).abs() <= 2, "rx={rx} ry={ry}");
        assert!(rx > float_to_int::<u32>(RANGE), "crossing {rx} must exceed the range");
        Ok(())
    }

    #[test]
    fn square_fills_its_corners_where_the_circle_does_not() -> Result<()> {
        let circle: RgbaImage = bake(CIRCLE).context("bake circle")?;
        let square: RgbaImage = bake(SQUARE).context("bake square")?;
        let (cx, cy) = (SIZE / 2, SIZE / 2);
        let r: u32 = crossing_radius_x(&circle, cx, cy).context("crossing")?;
        // Diagonal point at 0.8r on each axis (dist 0.8r√2 ≈ 1.13r > r): outside the circle, inside the square.
        let off: u32 = float_to_int(f64::from(r) * 0.8);
        let (px, py) = (cx + off, cy + off);
        assert!(median(circle.get_pixel(px, py)) < 0.5, "circle corner is outside");
        assert!(median(square.get_pixel(px, py)) > 0.5, "square corner is inside");
        Ok(())
    }

    #[test]
    fn circle_and_square_bakes_differ() -> Result<()> {
        let circle: RgbaImage = bake(CIRCLE).context("bake circle")?;
        let square: RgbaImage = bake(SQUARE).context("bake square")?;
        let differing: usize = circle
            .pixels()
            .zip(square.pixels())
            .filter(|(a, b)| a != b)
            .count();
        assert!(differing > u32_to_usize(SIZE * SIZE / 20), "only {differing} pixels differ");
        Ok(())
    }
}

/// Fidelity: bake an SVG to MSDF and reconstruct coverage (`median > 0.5`). Compare it (IoU) against an
/// independent resvg raster of the same SVG in the same texel space. High IoU proves faithful reproduction.
#[cfg(test)]
mod fidelity {
    use super::{BakeParams, Contour, Fill, Shape, bake_shape, fit_params};
    use crate::error::{Context as _, Result};
    use crate::mask::{shape_from_svg, svg_fill_rule};
    use core_utils::num::{f64_to_f32, usize_to_f64};
    use bitvec::vec::BitVec;
    use resvg::tiny_skia::{Pixmap, Transform};
    use resvg::usvg::{Options, Tree};

    // Median of three channels — the MSDF distance reconstruction.
    fn median_u8(r: u8, g: u8, b: u8) -> u8 {
        r.max(g).min(r.min(g).max(b))
    }

    // IoU between the baked MSDF inside-region and a resvg raster at the bake's fit and fill rule.
    fn iou_msdf_vs_raster(svg: &[u8], fill: Fill, size: u32, range: f64) -> Result<f64> {
        let shape: Shape<Contour> = shape_from_svg(svg).context("parse svg")?;
        let (scale, tx, ty) = fit_params(&shape, size, range).context("fit")?;
        let img: image::RgbaImage = bake_shape(shape, &BakeParams { size, range, fill }).context("bake")?;
        let msdf: BitVec = img
            .pixels()
            .map(|p| median_u8(p[0], p[1], p[2]) > 127)
            .collect();

        let tree: Tree = Tree::from_data(svg, &Options::default()).context("usvg parse")?;
        let mut pixmap: Pixmap = Pixmap::new(size, size).with_context(|| format!("pixmap: cannot allocate {size}x{size}"))?;
        let transform: Transform =
            Transform::from_row(f64_to_f32(scale), 0.0, 0.0, f64_to_f32(scale), f64_to_f32(tx), f64_to_f32(ty));
        resvg::render(&tree, transform, &mut pixmap.as_mut());
        let raster: BitVec = pixmap.pixels().iter().map(|px| px.alpha() > 127).collect();

        let pairs = || msdf.iter().by_vals().zip(raster.iter().by_vals());
        let inter: usize = pairs().filter(|&(a, b)| a && b).count();
        let union: usize = pairs().filter(|&(a, b)| a || b).count();
        if union == 0 {
            return Ok(1.0);
        }
        Ok(usize_to_f64(inter) / usize_to_f64(union))
    }

    const CIRCLE: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="40" fill="#000"/></svg>"##;
    const DONUT: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M10 10 H90 V90 H10 Z M35 35 V65 H65 V35 Z" fill="#000"/></svg>"##;
    const BLOB: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M20 50 C20 20 80 20 80 50 C80 80 20 80 20 50 Z" fill="#000"/></svg>"##;
    // An evenodd donut with the SAME geometry as DONUT, but both subpaths wind the same way.
    // Only the even-odd rule yields the hole. This proves that the bake honors the SVG's fill rule.
    const EVENODD_DONUT: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M10 10 H90 V90 H10 Z M35 35 H65 V65 H35 Z" fill="#000" fill-rule="evenodd"/></svg>"##;

    #[test]
    fn msdf_reproduces_a_curved_svg() -> Result<()> {
        let iou: f64 = iou_msdf_vs_raster(CIRCLE, Fill::Nonzero, 128, 8.0).context("circle IoU")?;
        assert!(iou > 0.95);
        Ok(())
    }

    #[test]
    fn msdf_reproduces_a_svg_with_a_hole() -> Result<()> {
        let iou: f64 = iou_msdf_vs_raster(DONUT, Fill::Nonzero, 128, 8.0).context("donut IoU")?;
        assert!(iou > 0.95);
        Ok(())
    }

    #[test]
    fn msdf_reproduces_a_cubic_bezier_blob() -> Result<()> {
        let iou: f64 = iou_msdf_vs_raster(BLOB, Fill::Nonzero, 128, 8.0).context("blob IoU")?;
        assert!(iou > 0.95);
        Ok(())
    }

    #[test]
    fn detects_and_honors_the_evenodd_fill_rule() -> Result<()> {
        // The rule comes from the SVG, and the resvg raster (which also honors evenodd) matches.
        // So the hole stays. A nonzero bake of this same SVG would fill the hole.
        assert_eq!(svg_fill_rule(EVENODD_DONUT), Fill::EvenOdd);
        let iou: f64 = iou_msdf_vs_raster(EVENODD_DONUT, svg_fill_rule(EVENODD_DONUT), 128, 8.0).context("evenodd donut IoU")?;
        assert!(iou > 0.95, "evenodd donut IoU too low: {iou}");
        Ok(())
    }

    // Opt-in (`--features bake -- --ignored`): the full logo's O(pixels·segments) bake takes minutes.
    #[test]
    #[ignore = "slow: bakes the full logo (minutes); run with --ignored"]
    fn real_laughing_man_svg_bakes_faithfully_if_present() -> Result<()> {
        // The copyrighted logo is not in the repo. The test runs only when the user puts `laugh.svg` in the crate root.
        let path: &std::path::Path = std::path::Path::new("laugh.svg");
        if !path.exists() {
            return Ok(());
        }
        let svg: Vec<u8> = std::fs::read(path).context("read laugh.svg")?;
        let fill: Fill = svg_fill_rule(&svg);
        // 256² keeps the bake tractable. 0.88 tolerates thin sub-texel strokes at this resolution.
        let iou: f64 = iou_msdf_vs_raster(&svg, fill, 256, 6.0).context("laugh.svg IoU")?;
        assert!(iou > 0.88, "laugh.svg MSDF vs SVG raster IoU too low ({iou}, fill {fill:?})");
        Ok(())
    }
}

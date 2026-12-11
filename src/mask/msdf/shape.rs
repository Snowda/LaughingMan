//! Contours and shapes (fdsm `shape`), and simple edge coloring (msdfgen `edgeColoringSimple`).

use super::color::Color;
use super::segment::{Affine, Segment};

/// A closed outline: segments end to end.
#[derive(Clone, Debug, Default)]
pub struct Contour {
    pub segments: Vec<Segment>,
}

/// A segment and its edge color.
#[derive(Clone, Copy, Debug)]
pub struct ColoredSegment {
    pub segment: Segment,
    pub color: Color,
}

/// A contour whose segments carry edge colors.
#[derive(Clone, Debug, Default)]
pub struct ColoredContour {
    pub segments: Vec<ColoredSegment>,
}

/// A shape: its contours.
#[derive(Clone, Debug)]
pub struct Shape<C> {
    pub contours: Vec<C>,
}

impl Shape<Contour> {
    /// Applies `map` to every segment.
    pub fn transform(&mut self, map: &Affine) {
        self.contours
            .iter_mut()
            .flat_map(|c| c.segments.iter_mut())
            .for_each(|s| s.transform(map));
    }

    /// Colors every contour with [`ColoredContour::edge_coloring_simple`].
    #[must_use]
    pub fn edge_coloring_simple(self, sin_alpha: f64, seed: u64) -> Shape<ColoredContour> {
        Shape {
            contours: self
                .contours
                .into_iter()
                .map(|c| ColoredContour::edge_coloring_simple(c, sin_alpha, seed))
                .collect(),
        }
    }
}

const fn paint(segment: Segment, color: Color) -> ColoredSegment {
    ColoredSegment { segment, color }
}

impl ColoredContour {
    /// Colors so that each corner sits between two edges of different colors. Corner 0 is moved to
    /// index 0 first (fdsm's change to msdfgen), which the error correction relies on.
    #[must_use]
    pub fn edge_coloring_simple(contour: Contour, sin_alpha: f64, seed: u64) -> Self {
        let mut segments: Vec<ColoredSegment> = contour.segments.into_iter().map(|s| paint(s, Color::WHITE)).collect();
        let mut corners: Vec<usize> = corners_of(&segments, sin_alpha);
        if let Some(&s) = corners.first()
            && s != 0
        {
            segments.rotate_left(s);
            corners.iter_mut().for_each(|c| *c -= s);
        }
        match corners.len() {
            0 => Self { segments },
            1 => Self { segments: teardrop(segments, seed) },
            _ => {
                color_splines(&mut segments, &corners, seed);
                Self { segments }
            }
        }
    }
}

// The indices `i` where the segment before `i` turns sharply into segment `i`.
fn corners_of(segments: &[ColoredSegment], sin_alpha: f64) -> Vec<usize> {
    let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
        return Vec::new();
    };
    let wrap: Option<usize> = last.segment.has_corner_into(&first.segment, sin_alpha).then_some(0);
    let inner = segments
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[0].segment.has_corner_into(&pair[1].segment, sin_alpha))
        .map(|(i, _)| i + 1);
    wrap.into_iter().chain(inner).collect()
}

// One corner: split the edge into three colored parts.
fn teardrop(segments: Vec<ColoredSegment>, seed: u64) -> Vec<ColoredSegment> {
    let (color0, seed) = Color::WHITE.switch(seed, Color::BLACK);
    let (color2, _) = color0.switch(seed, Color::BLACK);
    let colors: [Color; 3] = [color0, Color::WHITE, color2];
    match segments.as_slice() {
        [] => segments,
        [only] => only.segment.split_in_thirds().into_iter().zip(colors).map(|(s, c)| paint(s, c)).collect(),
        [a, b] => a
            .segment
            .split_in_thirds()
            .into_iter()
            .chain(b.segment.split_in_thirds())
            .enumerate()
            .map(|(i, s)| paint(s, colors[i / 2]))
            .collect(),
        _ => {
            let n: usize = segments.len();
            segments
                .into_iter()
                .enumerate()
                .map(|(i, s)| paint(s.segment, colors[(n - 1 + 46 * i) / (16 * (n - 1))]))
                .collect()
        }
    }
}

// Several corners: one color per spline between corners, the last switched off the first.
fn color_splines(segments: &mut [ColoredSegment], corners: &[usize], seed: u64) {
    let (first, seed) = Color::WHITE.switch(seed, Color::BLACK);
    let mut state: (Color, u64, usize) = (first, seed, 0);
    for (i, segment) in segments.iter_mut().enumerate() {
        let (mut color, mut seed, mut spline) = state;
        if corners.get(spline + 1) == Some(&i) {
            spline += 1;
            let banned: Color = if spline == corners.len() - 1 { first } else { Color::BLACK };
            (color, seed) = color.switch(seed, banned);
        }
        segment.color = color;
        state = (color, seed, spline);
    }
}

//! Run totals: mask and detector recall, false positives, recall by head size, class and visibility,
//! and the list of heads the mask missed.

use std::collections::BTreeMap;
use std::fmt;

use core_utils::num::usize_to_f64;

use crate::detect::Bbox;
use crate::eval::labels::Label;
use crate::eval::metric::FrameMatch;

/// Head-height bin edges in pixels. The bins are [0,32), [32,64), [64,128) and [128,∞).
pub const SIZE_EDGES: [f32; 3] = [32.0, 64.0, 128.0];
const SIZE_NAMES: [&str; 4] = ["<32px", "32-64px", "64-128px", ">=128px"];
/// A label with a visibility under this value counts as occluded.
pub const OCCLUDED_BELOW: f32 = 0.5;

/// Hits out of a total of labelled heads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub hits: usize,
    pub total: usize,
}

impl Counts {
    fn add(&mut self, is_hit: bool) {
        self.total += 1;
        self.hits += usize::from(is_hit);
    }

    /// The hit share, or `None` when there are no heads.
    pub fn recall(&self) -> Option<f64> {
        (self.total > 0).then(|| usize_to_f64(self.hits) / usize_to_f64(self.total))
    }
}

impl fmt::Display for Counts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.recall() {
            Some(r) => write!(f, "{:.1}% ({}/{})", r * 100.0, self.hits, self.total),
            None => f.write_str("n/a (0 heads)"),
        }
    }
}

/// One labelled head with no mask over it. `detector` is `None` on a frame the detector skipped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Miss {
    pub frame: u32,
    pub label: Label,
    pub detector: Option<bool>,
}

/// The totals of one evaluation run.
#[derive(Debug, Default)]
pub struct Report {
    pub frames: usize,
    pub mask: Counts,
    pub detector: Counts,
    pub false_positives: usize,
    pub by_size: [Counts; 4],
    pub by_class: BTreeMap<u32, Counts>,
    pub occluded: Counts,
    pub visible: Counts,
    pub misses: Vec<Miss>,
}

impl Report {
    /// Adds one frame. `detector` is the raw detector match, or `None` if the detector did not run.
    pub fn add_frame(&mut self, frame: u32, labels: &[Label], mask: &FrameMatch, detector: Option<&FrameMatch>) {
        self.frames += 1;
        self.false_positives += mask.false_positives;
        labels.iter().enumerate().filter(|(_, l)| !l.is_ignored).for_each(|(i, label)| {
            let is_hit: bool = mask.covered_by[i].is_some();
            let detector_hit: Option<bool> = detector.map(|d| d.covered_by[i].is_some());
            self.mask.add(is_hit);
            if let Some(hit) = detector_hit {
                self.detector.add(hit);
            }
            self.by_size[size_bin(label)].add(is_hit);
            self.by_class.entry(label.class).or_default().add(is_hit);
            let visibility: &mut Counts = if label.visibility < OCCLUDED_BELOW { &mut self.occluded } else { &mut self.visible };
            visibility.add(is_hit);
            if !is_hit {
                self.misses.push(Miss { frame, label: *label, detector: detector_hit });
            }
        });
    }

    /// The missed heads as CSV with a header row.
    pub fn misses_csv(&self) -> impl fmt::Display + '_ {
        fmt::from_fn(move |f| {
            writeln!(f, "frame,id,x,y,w,h,class,visibility,detector")?;
            self.misses.iter().try_for_each(|m| {
                let b: Bbox = m.label.bbox;
                let detector: &str = match m.detector {
                    Some(true) => "hit",
                    Some(false) => "miss",
                    None => "skipped",
                };
                writeln!(
                    f,
                    "{},{},{},{},{},{},{},{},{detector}",
                    m.frame, m.label.id, b.x1, b.y1, b.width(), b.height(), m.label.class, m.label.visibility
                )
            })
        })
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "frames            {}", self.frames)?;
        writeln!(f, "mask recall       {}", self.mask)?;
        writeln!(f, "detector recall   {}", self.detector)?;
        writeln!(f, "false positives   {} masks", self.false_positives)?;
        writeln!(f, "by head height")?;
        SIZE_NAMES.iter().zip(&self.by_size).try_for_each(|(name, c)| writeln!(f, "  {name:<10}      {c}"))?;
        writeln!(f, "by visibility")?;
        writeln!(f, "  visible         {}", self.visible)?;
        writeln!(f, "  occluded        {}", self.occluded)?;
        writeln!(f, "by class")?;
        self.by_class.iter().try_for_each(|(class, c)| writeln!(f, "  {class:<10}      {c}"))
    }
}

fn size_bin(label: &Label) -> usize {
    SIZE_EDGES.iter().filter(|&&edge| label.bbox.height() >= edge).count()
}

#[cfg(test)]
mod tests {
    use super::{Counts, Miss, Report};
    use crate::detect::Bbox;
    use crate::eval::labels::Label;
    use crate::eval::metric::FrameMatch;

    fn label(id: u32, height: f32, class: u32, visibility: f32, is_ignored: bool) -> Label {
        Label { id, bbox: Bbox { x1: 1.0, y1: 2.0, x2: 11.0, y2: 2.0 + height }, is_ignored, class, visibility }
    }

    // Three heads: a 20px hit, a 100px occluded class-2 miss the detector saw, and an ignore region.
    fn one_frame() -> Report {
        let labels: [Label; 3] = [label(1, 20.0, 1, 1.0, false), label(2, 100.0, 2, 0.25, false), label(3, 50.0, 1, 1.0, true)];
        let mask: FrameMatch = FrameMatch { covered_by: vec![Some(0), None, None], false_positives: 2 };
        let detector: FrameMatch = FrameMatch { covered_by: vec![Some(0), Some(1), None], false_positives: 0 };
        let mut report: Report = Report::default();
        report.add_frame(7, &labels, &mask, Some(&detector));
        report
    }

    #[test]
    fn a_frame_adds_to_every_breakdown_and_skips_ignored_heads() {
        let r: Report = one_frame();
        assert_eq!((r.frames, r.false_positives), (1, 2), "frame and false-positive counts");
        assert_eq!(r.mask, Counts { hits: 1, total: 2 }, "the ignore region is not a head");
        assert_eq!(r.detector, Counts { hits: 2, total: 2 }, "the detector saw both");
        assert_eq!(r.by_size.map(|c| (c.hits, c.total)), [(1, 1), (0, 0), (0, 1), (0, 0)], "20px and 100px bins");
        assert_eq!(r.by_class.get(&2), Some(&Counts { hits: 0, total: 1 }), "class 2 is the miss");
        assert_eq!((r.visible, r.occluded), (Counts { hits: 1, total: 1 }, Counts { hits: 0, total: 1 }), "visibility split");
        assert_eq!(r.misses.iter().map(|m| (m.frame, m.label.id, m.detector)).collect::<Vec<_>>(), vec![(7, 2, Some(true))], "one miss");
    }

    #[test]
    fn a_skipped_detector_frame_is_not_a_detector_miss() {
        let mut r: Report = Report::default();
        let labels: [Label; 1] = [label(1, 40.0, 1, 1.0, false)];
        r.add_frame(1, &labels, &FrameMatch { covered_by: vec![None], false_positives: 0 }, None);
        assert_eq!(r.detector, Counts::default(), "no detector run, no detector tally");
        assert_eq!(r.misses.first().map(|m: &Miss| m.detector), Some(None), "the miss records the skip");
    }

    #[test]
    fn misses_csv_has_a_header_and_one_row_per_miss() {
        let csv: String = one_frame().misses_csv().to_string();
        assert_eq!(csv, "frame,id,x,y,w,h,class,visibility,detector\n7,2,1,2,10,100,2,0.25,hit\n");
    }

    #[test]
    fn the_summary_shows_recall_and_empty_bins_as_na() {
        let text: String = one_frame().to_string();
        assert!(text.contains("mask recall       50.0% (1/2)\n"), "mask recall line: {text}");
        assert!(text.contains(&format!("  32-64px{}n/a (0 heads)\n", " ".repeat(9))), "an empty bin: {text}");
        assert!(text.contains("false positives   2 masks\n"), "false positives: {text}");
    }
}

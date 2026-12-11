//! Mask-against-label geometry. It gives the square the compositor draws for a box and the share of
//! a labelled head inside it. It also matches masks to heads one-to-one in a frame.

use std::cmp::Ordering;

use bitvec::vec::BitVec;

use crate::detect::{Bbox, Detection};
use crate::eval::labels::Label;
use crate::overlay::{DEFAULT_COVER_SCALE, FaceInstance, face_instance};

/// The mask square for `bbox`. It uses `overlay::face_instance`, so it matches the compositor.
pub fn mask_square(bbox: &Bbox) -> Bbox {
    let det: Detection = Detection { bbox: *bbox, score: 1.0, landmarks: [(0.0, 0.0); 5] };
    let fi: FaceInstance = face_instance(&det, DEFAULT_COVER_SCALE, 1.0, 1.0, 0.0, 1.0);
    let ([cx, cy], h) = (fi.center, fi.half_size);
    Bbox { x1: cx - h, y1: cy - h, x2: cx + h, y2: cy + h }
}

/// The fraction of `head`'s area inside `mask`, in [0, 1]. A zero-area head gives 0.
pub fn coverage(head: &Bbox, mask: &Bbox) -> f32 {
    let inside: Bbox = Bbox {
        x1: head.x1.max(mask.x1),
        y1: head.y1.max(mask.y1),
        x2: head.x2.min(mask.x2),
        y2: head.y2.min(mask.y2),
    };
    let area: f32 = head.area();
    if area > 0.0 { inside.area() / area } else { 0.0 }
}

/// The match of one frame's masks to its labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameMatch {
    /// Per label, the index of the mask that covers it. `None` for a miss or an ignored label.
    pub covered_by: Vec<Option<usize>>,
    /// Masks that cover no label and do not sit in an ignore region.
    pub false_positives: usize,
}

/// Matches masks to the labels that are not ignored, greedily by coverage, one mask per head.
/// A pair counts only when the coverage is at least `min_coverage`.
pub fn match_frame(labels: &[Label], masks: &[Bbox], min_coverage: f32) -> FrameMatch {
    let mut pairs: Vec<(f32, usize, usize)> = labels
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.is_ignored)
        .flat_map(|(li, l)| masks.iter().enumerate().map(move |(mi, m)| (coverage(&l.bbox, m), li, mi)))
        .filter(|&(c, _, _)| c >= min_coverage)
        .collect();
    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

    let mut covered_by: Vec<Option<usize>> = vec![None; labels.len()];
    let mut used: BitVec = BitVec::repeat(false, masks.len());
    pairs.into_iter().for_each(|(_, li, mi)| {
        if covered_by[li].is_none() && !used[mi] {
            covered_by[li] = Some(mi);
            used.set(mi, true);
        }
    });

    let false_positives: usize = masks
        .iter()
        .zip(used.iter())
        .filter(|(m, is_used)| !**is_used && !is_in_ignore_region(m, labels))
        .count();
    FrameMatch { covered_by, false_positives }
}

/// True when the mask's center lies inside an ignored label's box.
fn is_in_ignore_region(mask: &Bbox, labels: &[Label]) -> bool {
    let (cx, cy) = ((mask.x1 + mask.x2) * 0.5, (mask.y1 + mask.y2) * 0.5);
    labels
        .iter()
        .filter(|l| l.is_ignored)
        .any(|l| cx >= l.bbox.x1 && cx <= l.bbox.x2 && cy >= l.bbox.y1 && cy <= l.bbox.y2)
}

#[cfg(test)]
mod tests {
    use super::{FrameMatch, coverage, mask_square, match_frame};
    use crate::detect::Bbox;
    use crate::eval::labels::Label;

    const fn sq(x: f32, y: f32, side: f32) -> Bbox {
        Bbox { x1: x, y1: y, x2: x + side, y2: y + side }
    }

    const fn head(bbox: Bbox, is_ignored: bool) -> Label {
        Label { id: 1, bbox, is_ignored, class: 1, visibility: 1.0 }
    }

    #[test]
    fn mask_square_is_centered_with_the_longer_side_times_cover_scale() {
        let mask: Bbox = mask_square(&Bbox { x1: 150.0, y1: 75.0, x2: 250.0, y2: 125.0 });
        assert_eq!(mask, Bbox { x1: 120.0, y1: 20.0, x2: 280.0, y2: 180.0 }, "100x50 at (200,100) → 160 square");
    }

    #[test]
    fn coverage_is_the_inside_share_of_the_head() {
        let h: Bbox = sq(0.0, 0.0, 10.0);
        assert_eq!(coverage(&h, &sq(-5.0, -5.0, 20.0)).to_bits(), 1.0f32.to_bits(), "head fully inside");
        assert_eq!(coverage(&h, &sq(5.0, 0.0, 10.0)).to_bits(), 0.5f32.to_bits(), "right half inside");
        assert_eq!(coverage(&h, &sq(20.0, 20.0, 10.0)).to_bits(), 0.0f32.to_bits(), "disjoint");
        assert_eq!(coverage(&sq(0.0, 0.0, 0.0), &h).to_bits(), 0.0f32.to_bits(), "zero-area head");
    }

    #[test]
    fn one_mask_covers_one_head_and_a_duplicate_is_a_false_positive() {
        let labels: [Label; 1] = [head(sq(0.0, 0.0, 10.0), false)];
        let got: FrameMatch = match_frame(&labels, &[sq(-1.0, -1.0, 12.0), sq(-2.0, -2.0, 14.0)], 0.5);
        assert_eq!(got, FrameMatch { covered_by: vec![Some(0)], false_positives: 1 }, "first full cover wins, the second is extra");
    }

    #[test]
    fn the_best_cover_goes_to_the_head_it_covers_most() {
        let labels: [Label; 2] = [head(sq(0.0, 0.0, 10.0), false), head(sq(6.0, 0.0, 10.0), false)];
        let masks: [Bbox; 2] = [sq(5.0, 0.0, 12.0), sq(-1.0, -1.0, 12.0)];
        let got: FrameMatch = match_frame(&labels, &masks, 0.5);
        assert_eq!(got.covered_by, vec![Some(1), Some(0)], "each head takes the mask that covers it fully");
    }

    #[test]
    fn a_thin_cover_is_a_miss_and_its_mask_a_false_positive() {
        let labels: [Label; 1] = [head(sq(0.0, 0.0, 10.0), false)];
        let got: FrameMatch = match_frame(&labels, &[sq(7.0, 0.0, 10.0)], 0.5);
        assert_eq!(got, FrameMatch { covered_by: vec![None], false_positives: 1 }, "30% cover is under 0.5");
    }

    #[test]
    fn ignored_labels_are_never_hits_and_absorb_masks() {
        let labels: [Label; 1] = [head(sq(0.0, 0.0, 10.0), true)];
        let got: FrameMatch = match_frame(&labels, &[sq(1.0, 1.0, 8.0), sq(50.0, 50.0, 8.0)], 0.5);
        assert_eq!(got, FrameMatch { covered_by: vec![None], false_positives: 1 }, "only the mask outside the region counts");
    }
}

//! The eval loop: detector and tracker over every frame, in order.
//!
//! The detector runs on every Nth frame, and `dt` comes from the video timestamps. The live app
//! skips frames while the detector is busy. This loop does not, so it measures quality, not speed.

use crate::capture::Frame;
use crate::detect::smooth::MIN_DT;
use crate::detect::track::{TrackOutput, Tracker, TrackerParams};
use crate::detect::{Bbox, Detection, FaceProvider};
use crate::error::{Context as _, Result};
use crate::eval::labels::{GroundTruth, Label};
use crate::eval::metric::{FrameMatch, mask_square, match_frame};
use crate::eval::report::Report;

/// The tracker step for the first frame, before there is a timestamp difference.
const FIRST_DT: f32 = 1.0 / 30.0;

/// One decoded frame and its presentation time in seconds.
pub struct EvalFrame {
    pub timestamp: f32,
    pub frame: Frame,
}

/// The knobs of one run.
#[derive(Clone, Copy)]
pub struct EvalOptions {
    pub min_coverage: f32,
    pub detect_every: u32,
    pub tracking: TrackerParams,
}

/// Scores `provider` + tracker over `frames` against `gt`. Frame `i` of the iterator is MOT frame `i + 1`.
pub fn evaluate(
    frames: impl Iterator<Item = EvalFrame>,
    provider: &mut dyn FaceProvider,
    gt: &GroundTruth,
    opts: EvalOptions,
) -> Result<Report> {
    let mut tracker: Tracker = Tracker::new(opts.tracking);
    let every: u32 = opts.detect_every.max(1);
    let start: (Report, Option<f32>) = (Report::default(), None);
    let (report, _) = frames.zip(0u32..).try_fold(start, |(mut report, prev), (input, index)| {
        let number: u32 = index + 1;
        let dt: f32 = prev.map_or(FIRST_DT, |p| (input.timestamp - p).max(MIN_DT));
        let detections: Option<Vec<Detection>> = if index % every == 0 {
            let f: &Frame = &input.frame;
            Some(provider.detect_frame(&f.rgb, f.width, f.height, input.timestamp).with_context(|| format!("detecting frame {number}"))?)
        } else {
            None
        };
        let tracks: Vec<TrackOutput> = tracker.update(detections.as_deref().unwrap_or_default(), dt);

        let labels: &[Label] = gt.get(&number).map_or(&[], Vec::as_slice);
        let mask: FrameMatch = match_frame(labels, &masks(tracks.iter().map(|t| &t.bbox)), opts.min_coverage);
        let detector: Option<FrameMatch> =
            detections.map(|d| match_frame(labels, &masks(d.iter().map(|d| &d.bbox)), opts.min_coverage));
        report.add_frame(number, labels, &mask, detector.as_ref());
        Ok::<_, crate::error::Error>((report, Some(input.timestamp)))
    })?;
    Ok(report)
}

fn masks<'a>(boxes: impl Iterator<Item = &'a Bbox>) -> Vec<Bbox> {
    boxes.map(mask_square).collect()
}

#[cfg(test)]
mod tests {
    use core_utils::num::u32_to_f32;

    use super::{EvalFrame, EvalOptions, evaluate};
    use crate::capture::Frame;
    use crate::detect::track::TrackerParams;
    use crate::detect::{Bbox, DemoFaceProvider, Detection, FaceProvider};
    use crate::error::{Error, Result};
    use crate::eval::labels::{GroundTruth, Label};
    use crate::eval::report::{Counts, Report};

    const N: u32 = 30;
    const FPS: f32 = 30.0;
    const W: u32 = 640;
    const H: u32 = 480;

    // `n` pixel-less frames. The demo provider reads only the size and time.
    fn blank_frames(n: u32, width: u32, height: u32, fps: f32) -> impl Iterator<Item = EvalFrame> {
        (0..n).map(move |i| EvalFrame { timestamp: u32_to_f32(i) / fps, frame: Frame { width, height, rgb: Vec::new() } })
    }

    fn opts(detect_every: u32) -> EvalOptions {
        EvalOptions { min_coverage: 0.5, detect_every, tracking: TrackerParams::default() }
    }

    // Labels every frame with the demo face's own box, moved `dx` px to the right.
    fn demo_truth(dx: f32) -> Result<GroundTruth> {
        (0..N).try_fold(GroundTruth::new(), |mut gt, i| {
            let face: Detection = DemoFaceProvider.detect_frame(&[], W, H, u32_to_f32(i) / FPS)?[0];
            let bbox: Bbox = Bbox { x1: face.bbox.x1 + dx, x2: face.bbox.x2 + dx, ..face.bbox };
            gt.insert(i + 1, vec![Label { id: 1, bbox, is_ignored: false, class: 1, visibility: 1.0 }]);
            Ok(gt)
        })
    }

    fn run_demo(dx: f32, detect_every: u32) -> Result<Report> {
        evaluate(blank_frames(N, W, H, FPS), &mut DemoFaceProvider, &demo_truth(dx)?, opts(detect_every))
    }

    #[test]
    fn a_perfect_detector_misses_only_the_frames_before_confirmation() -> Result<()> {
        let r: Report = run_demo(0.0, 1)?;
        let tentative: usize = 2; // min_hits 3: frames 1 and 2 have no confirmed track.
        assert_eq!(r.mask, Counts { hits: 30 - tentative, total: 30 }, "every confirmed frame covers the head");
        assert_eq!(r.detector, Counts { hits: 30, total: 30 }, "the detector sees every head");
        assert_eq!(r.false_positives, 0, "the only mask is on the head");
        assert_eq!(r.misses.iter().map(|m| m.frame).collect::<Vec<_>>(), vec![1, 2], "the misses are the tentative frames");
        Ok(())
    }

    #[test]
    fn labels_away_from_the_face_score_zero_recall_and_count_each_mask_as_false() -> Result<()> {
        let r: Report = run_demo(400.0, 1)?;
        assert_eq!(r.mask, Counts { hits: 0, total: 30 }, "no mask covers a head 400px away");
        assert_eq!(r.false_positives, 28, "each confirmed mask is a false positive");
        Ok(())
    }

    #[test]
    fn detecting_every_third_frame_delays_confirmation_and_coasts_between() -> Result<()> {
        let r: Report = run_demo(0.0, 3)?;
        assert_eq!(r.detector.total, 10, "the detector runs on frames 1, 4, … 28");
        assert_eq!(r.mask, Counts { hits: 30 - 6, total: 30 }, "the 3rd detection is frame 7; coasting covers the rest");
        assert_eq!(r.misses.iter().filter(|m| m.detector.is_none()).count(), 4, "4 of the 6 misses are skipped frames");
        Ok(())
    }

    struct Broken;

    impl FaceProvider for Broken {
        fn detect_frame(&mut self, _: &[u8], _: u32, _: u32, _: f32) -> Result<Vec<Detection>> {
            Err(Error::msg("model gone"))
        }
    }

    #[test]
    fn a_provider_error_stops_the_run_and_names_the_frame() {
        let err: Option<String> =
            evaluate(blank_frames(3, W, H, FPS), &mut Broken, &GroundTruth::new(), opts(1)).err().map(|e| e.to_string());
        assert_eq!(err.as_deref(), Some("detecting frame 1: model gone"), "fails on the first frame with context");
    }
}

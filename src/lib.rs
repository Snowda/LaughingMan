//! LaughingMan library: capture, face detection, the MSDF logo overlay, and GPU presentation.
//! The binary is a thin shim over [`run`]. The orchestration is here, so unit tests can reach it.
//! The bulwark `ignore_regex` keeps `gpu/**` and the device and ffmpeg I/O out of the coverage floor.
//! The offscreen render test and a run of the app check them.

pub mod capture;
pub mod cli;
pub mod detect;
pub mod error;
pub mod eval;
mod gpu;
pub mod logo;
#[cfg(feature = "bake")]
pub mod mask;
pub mod overlay;
pub mod shaders;
pub mod silhouette;

use std::fmt;
use std::time::Instant;

use crate::error::Context as _;

use std::path::{Path, PathBuf};

pub use crate::error::{Error, Result};

use crate::capture::{FrameSource, TestPattern, VideoFile, Webcam};
use crate::cli::Cli;
use crate::detect::track::TrackerParams;
use crate::detect::{DemoFaceProvider, FaceProvider};

/// The detector score cutoff is the low band of the tracker, so the ByteTrack second pass gets those faces.
const fn detector_score_threshold(tracking: &TrackerParams) -> f32 {
    tracking.low_score
}

/// Builds the SCRFD detector when there is a model and the `detect` feature is on. Else a demo face.
#[cfg(feature = "detect")]
fn build_face_provider(model: Option<PathBuf>, score_threshold: f32) -> Result<Box<dyn FaceProvider>> {
    match model {
        Some(path) => Ok(Box::new(
            crate::detect::session::ScrfdDetector::from_file(&path)?.with_score_threshold(score_threshold),
        )),
        None => Ok(Box::new(DemoFaceProvider)),
    }
}

#[cfg(not(feature = "detect"))]
fn build_face_provider(model: Option<PathBuf>, _score_threshold: f32) -> Result<Box<dyn FaceProvider>> {
    if model.is_some() {
        eprintln!("--model ignored: rebuild with `--features detect` to run the SCRFD detector");
    }
    Ok(Box::new(DemoFaceProvider))
}

/// What [`run`] does for the parsed flags. Precedence: list > video > test pattern > probe > window.
#[derive(Debug, PartialEq, Eq)]
enum Mode<'a> {
    List,
    Video(&'a Path),
    TestPattern { width: u32, height: u32 },
    Probe,
    Window,
}

/// Picks the [`Mode`] for `args`. It opens no device.
fn select_mode(args: &Cli) -> Mode<'_> {
    if args.should_list {
        Mode::List
    } else if let Some(video) = &args.video {
        Mode::Video(video)
    } else if args.uses_test_pattern {
        let (width, height) = args.size.unwrap_or((640, 480));
        Mode::TestPattern { width, height }
    } else if args.should_probe {
        Mode::Probe
    } else {
        Mode::Window
    }
}

/// Runs the application for the given parsed arguments.
pub fn run(args: Cli) -> Result<()> {
    match select_mode(&args) {
        Mode::List => {
            let cameras: Vec<nokhwa::utils::CameraInfo> = capture::webcam::list_cameras()?;
            print!("{}", list_report(cameras.iter().map(capture::webcam::camera_line)));
            Ok(())
        }
        Mode::Video(video) => {
            let source: VideoFile = VideoFile::open(video)
                .with_context(|| format!("opening video {}", video.display()))?;
            present_source(Box::new(source), args)
        }
        Mode::TestPattern { width, height } => {
            // Smoke test with no camera: a synthetic pattern that scrolls, with the overlay.
            present_source(Box::new(TestPattern::new(width, height)), args)
        }
        Mode::Probe => {
            // Headless: report the size and the measured rate, with no window.
            let mut webcam: Webcam = open_webcam(&args)?;
            let reported_fps: u32 = webcam.frame_rate();
            capture_loop(&mut webcam, args.source, reported_fps, args.frames)
        }
        Mode::Window => present_source(Box::new(open_webcam(&args)?), args),
    }
}

fn open_webcam(args: &Cli) -> Result<Webcam> {
    Webcam::open(args.source, args.size).with_context(|| format!("opening webcam source {}", args.source))
}

/// Composites the mask over `source` in a window. All frame sources use this one entry point.
fn present_source(source: Box<dyn FrameSource>, args: Cli) -> Result<()> {
    let faces: Box<dyn FaceProvider> = build_face_provider(args.model, detector_score_threshold(&TrackerParams::default()))?;
    gpu::present_window(
        source,
        faces,
        args.source,
        gpu::DEFAULT_RING_OMEGA,
        gpu::LogoPaths { static_layer: args.logo_static, text: args.logo_text, front: args.logo_front },
        args.present_frames,
    )
}

/// Reports the first frame, then measures the capture rate over `frames` frames.
/// It is generic over [`FrameSource`], so tests can use a fake source with no camera.
fn capture_loop(
    source: &mut impl FrameSource,
    index: u32,
    reported_fps: u32,
    frames: u32,
) -> Result<()> {
    // Prime the stream and report what the source gave. It can differ from the requested size.
    let first: &capture::Frame = source.next_frame().context("capturing first frame")?;
    let (fw, fh, bytes) = (first.width, first.height, first.rgb.len());
    let (rw, rh) = source.dimensions();
    println!("{}", report_line(index, rw, rh, reported_fps, fw, fh, bytes));

    let n: u32 = frames.max(1);
    let start: Instant = Instant::now();
    for _ in 0..n {
        source
            .next_frame()
            .context("capturing frame during rate probe")?;
    }
    let fps: f64 = measured_fps(n, start.elapsed().as_secs_f64());
    println!("measured {fps:.1} fps over {n} frames");
    Ok(())
}

/// The `--list` report: a device count followed by one indented line per device.
fn list_report<I>(cameras: I) -> impl fmt::Display
where
    I: ExactSizeIterator<Item: fmt::Display> + Clone,
{
    fmt::from_fn(move |f| {
        writeln!(f, "{} capture device(s) found:", cameras.len())?;
        cameras.clone().try_for_each(|line| writeln!(f, "  {line}"))
    })
}

/// The post-open camera report line (reported resolution/rate and the decoded frame).
fn report_line(
    source: u32,
    reported_w: u32,
    reported_h: u32,
    fps: u32,
    frame_w: u32,
    frame_h: u32,
    bytes: usize,
) -> impl fmt::Display {
    fmt::from_fn(move |f| {
        write!(
            f,
            "camera {source}: reported {reported_w}x{reported_h} @ {fps} fps, \
             decoded frame {frame_w}x{frame_h} ({bytes} bytes RGB)"
        )
    })
}

/// Frames per second from a frame count and the elapsed seconds. `frames` has a floor of 1.
fn measured_fps(frames: u32, elapsed_secs: f64) -> f64 {
    f64::from(frames.max(1)) / elapsed_secs
}

#[cfg(test)]
mod tests {
    use super::{capture_loop, list_report, measured_fps, report_line, run, select_mode, Mode};
    use std::path::{Path, PathBuf};
    use crate::error::{Error, Result};
    use crate::capture::{Frame, FrameSource};
    use crate::cli::Cli;
    use crate::detect::scrfd;
    use crate::detect::track::{TrackOutput, Tracker, TrackerParams};
    use crate::detect::{Bbox, Detection};

    /// A source that always gives the same tiny frame and counts the polls.
    struct FakeSource {
        polls: usize,
        last: Option<Frame>,
    }

    impl FrameSource for FakeSource {
        fn next_frame(&mut self) -> Result<&Frame> {
            self.polls += 1;
            // 2x2 RGB8 = 12 bytes.
            Ok(self.last.insert(Frame {
                width: 2,
                height: 2,
                rgb: vec![0u8; 12],
            }))
        }
        fn dimensions(&self) -> (u32, u32) {
            (2, 2)
        }
    }

    /// A source that always fails, to test error propagation.
    struct FailingSource;

    impl FrameSource for FailingSource {
        fn next_frame(&mut self) -> Result<&Frame> {
            Err(Error::msg("simulated capture failure"))
        }
        fn dimensions(&self) -> (u32, u32) {
            (0, 0)
        }
    }

    #[test]
    fn capture_loop_polls_first_plus_frames() {
        let mut src: FakeSource = FakeSource { polls: 0, last: None };
        assert!(capture_loop(&mut src, 0, 30, 3).is_ok());
        // One prime read plus three probe reads.
        assert_eq!(src.polls, 4);
    }

    #[test]
    fn capture_loop_clamps_zero_frames_to_one_probe() {
        let mut src: FakeSource = FakeSource { polls: 0, last: None };
        assert!(capture_loop(&mut src, 0, 30, 0).is_ok());
        // Prime read plus one clamped probe read.
        assert_eq!(src.polls, 2);
    }

    #[test]
    fn capture_loop_propagates_source_error() {
        assert!(capture_loop(&mut FailingSource, 0, 30, 5).is_err());
    }

    /// Yields `ok` frames, then fails every later poll.
    struct FailsAfter {
        ok: usize,
        polls: usize,
        last: Option<Frame>,
    }

    impl FrameSource for FailsAfter {
        fn next_frame(&mut self) -> Result<&Frame> {
            self.polls += 1;
            if self.polls > self.ok {
                return Err(Error::msg("dropped"));
            }
            Ok(self.last.insert(Frame { width: 1, height: 1, rgb: vec![0u8; 3] }))
        }
        fn dimensions(&self) -> (u32, u32) {
            (1, 1)
        }
    }

    #[test]
    fn capture_loop_first_frame_failure_is_contextual() {
        let err: Option<String> = capture_loop(&mut FailingSource, 0, 30, 5).err().map(|e| e.to_string());
        assert_eq!(err.as_deref(), Some("capturing first frame: simulated capture failure"));
    }

    #[test]
    fn capture_loop_stops_at_a_mid_probe_failure() {
        let mut src: FailsAfter = FailsAfter { ok: 2, polls: 0, last: None };
        let err: Option<String> = capture_loop(&mut src, 0, 30, 10).err().map(|e| e.to_string());
        assert_eq!(err.as_deref(), Some("capturing frame during rate probe: dropped"), "probe failure carries its context");
        assert_eq!(src.polls, 3, "the loop stops at the first failing probe read");
    }

    #[cfg(not(feature = "detect"))]
    #[test]
    fn face_provider_is_the_demo_with_or_without_a_model() -> Result<()> {
        use crate::detect::{DemoFaceProvider, FaceProvider as _};
        let expected: Vec<Detection> = DemoFaceProvider.detect_frame(&[], 640, 480, 1.5)?;
        for model in [None, Some("no-such-model.onnx")] {
            let mut faces: Box<dyn crate::detect::FaceProvider> = super::build_face_provider(model.map(std::path::PathBuf::from), 0.5)?;
            assert_eq!(faces.detect_frame(&[], 640, 480, 1.5)?, expected, "without `detect`, {model:?} falls back to the demo face");
        }
        Ok(())
    }

    #[cfg(feature = "detect")]
    #[test]
    fn face_provider_errors_on_a_missing_model() {
        let faces: Result<Box<dyn crate::detect::FaceProvider>, Error> = super::build_face_provider(Some(std::path::PathBuf::from("no-such-model.onnx")), 0.5);
        assert!(faces.is_err(), "a missing model file is an error, not a silent demo fallback");
    }

    #[cfg(feature = "detect")]
    #[test]
    fn face_provider_without_a_model_is_the_demo() -> Result<()> {
        use crate::detect::{DemoFaceProvider, FaceProvider as _};
        let expected: Vec<Detection> = DemoFaceProvider.detect_frame(&[], 640, 480, 1.5)?;
        let mut faces: Box<dyn crate::detect::FaceProvider> = super::build_face_provider(None, 0.5)?;
        assert_eq!(faces.detect_frame(&[], 640, 480, 1.5)?, expected, "no model → demo face");
        Ok(())
    }

    // Confirms a track on a 0.9 face. Then it shows only a 0.3 face for 0.6 s through SCRFD decode at
    // `threshold`. Returns the decoded count per frame and the last tracker output.
    fn track_through_detector(threshold: f32) -> Result<(usize, Vec<TrackOutput>)> {
        const DT: f32 = 1.0 / 30.0;
        let face: Bbox = Bbox { x1: -40.0, y1: -40.0, x2: 40.0, y2: 40.0 };
        let mut tracker: Tracker = Tracker::new(TrackerParams::default());
        for _ in 0..3 {
            tracker.update(&[Detection { bbox: face, score: 0.9, landmarks: [(0.0, 0.0); 5] }], DT);
        }
        // One stride-8 cell, two anchors. Anchor 0 gives the face box (5·8 = 40) at score 0.3.
        let (scores, bbox, kps) = ([0.3f32, 0.0], [5.0f32, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0], [0.0f32; 20]);
        let (mut decoded, mut out) = (0, Vec::new());
        for _ in 0..18 {
            let none: scrfd::StrideOutputs = (&[], &[], &[], 0, 0);
            let dets: Vec<Detection> = scrfd::assemble(&[(&scores, &bbox, &kps, 1, 1), none, none], 1.0, threshold, scrfd::NMS_THRESHOLD)?;
            decoded = dets.len();
            out = tracker.update(&dets, DT);
        }
        Ok((decoded, out))
    }

    #[test]
    fn a_low_band_face_keeps_its_track_alive_through_the_detector() -> Result<()> {
        let threshold: f32 = super::detector_score_threshold(&TrackerParams::default());
        let (decoded, out) = track_through_detector(threshold)?;
        assert_eq!(decoded, 1, "the 0.3 face passes the detector cutoff {threshold}");
        assert_eq!(out.len(), 1, "the low-band face keeps the track alive past the coast window");
        assert_eq!((out[0].id, out[0].fade.to_bits()), (0, 1.0f32.to_bits()), "same track, fully solid: each frame matched");

        let (old_decoded, old_out) = track_through_detector(scrfd::SCORE_THRESHOLD)?;
        assert_eq!(old_decoded, 0, "the old 0.5 cutoff drops the 0.3 face before the tracker sees it");
        assert!(old_out.is_empty(), "so the track coasts out and is retired");
        Ok(())
    }

    #[test]
    fn list_report_zero_devices() {
        assert_eq!(list_report([""; 0].iter()).to_string(), "0 capture device(s) found:\n");
    }

    #[test]
    fn list_report_counts_and_indents() {
        let report: String = list_report(["[0] Cam — usb", "[1] Other — usb"].iter()).to_string();
        assert!(report.starts_with("2 capture device(s) found:\n"));
        assert!(report.contains("\n  [0] Cam — usb\n"));
        assert!(report.ends_with("  [1] Other — usb\n"));
    }

    #[test]
    fn report_line_formats_all_fields() {
        let line: String = report_line(0, 1280, 720, 30, 1280, 720, 2_764_800).to_string();
        assert_eq!(
            line,
            "camera 0: reported 1280x720 @ 30 fps, decoded frame 1280x720 (2764800 bytes RGB)"
        );
    }

    #[test]
    fn measured_fps_divides_count_by_time() {
        assert!((measured_fps(60, 2.0) - 30.0).abs() < 1e-9);
    }

    #[test]
    fn measured_fps_clamps_zero_frames() {
        assert!((measured_fps(0, 1.0) - 1.0).abs() < 1e-9);
    }

    /// The flags of a run with no arguments: webcam 0 in a window.
    fn cli() -> Cli {
        Cli {
            source: 0,
            size: None,
            should_list: false,
            should_probe: false,
            uses_test_pattern: false,
            present_frames: None,
            model: None,
            logo_static: None,
            logo_text: None,
            logo_front: None,
            video: None,
            frames: 1,
        }
    }

    #[test]
    fn no_flags_select_the_webcam_window() {
        assert_eq!(select_mode(&cli()), Mode::Window, "the default is the live webcam window");
    }

    #[test]
    fn list_wins_over_every_other_flag() {
        let args: Cli = Cli { should_list: true, should_probe: true, uses_test_pattern: true, video: Some(PathBuf::from("a.mp4")), ..cli() };
        assert_eq!(select_mode(&args), Mode::List, "--list exits before any source opens");
    }

    #[test]
    fn video_wins_over_test_pattern_and_probe() {
        let args: Cli = Cli { should_probe: true, uses_test_pattern: true, video: Some(PathBuf::from("clip.mkv")), ..cli() };
        assert_eq!(select_mode(&args), Mode::Video(Path::new("clip.mkv")), "--video carries its path");
    }

    #[test]
    fn test_pattern_wins_over_probe_and_defaults_to_640x480() {
        let args: Cli = Cli { should_probe: true, uses_test_pattern: true, ..cli() };
        assert_eq!(select_mode(&args), Mode::TestPattern { width: 640, height: 480 }, "default pattern size");
    }

    #[test]
    fn test_pattern_uses_the_requested_size() {
        let args: Cli = Cli { uses_test_pattern: true, size: Some((320, 200)), ..cli() };
        assert_eq!(select_mode(&args), Mode::TestPattern { width: 320, height: 200 }, "--size sets the pattern");
    }

    #[test]
    fn probe_alone_selects_probe() {
        let args: Cli = Cli { should_probe: true, size: Some((320, 200)), ..cli() };
        assert_eq!(select_mode(&args), Mode::Probe, "--size does not turn a probe into a pattern");
    }

    #[test]
    fn run_list_branch_succeeds_headless() {
        assert!(run(Cli { should_list: true, ..cli() }).is_ok(), "--list works with 0 or more devices");
    }

    /// Runs `args` against camera index 9999, which cannot open.
    fn run_on_absent_device(args: Cli) -> Option<Error> {
        run(Cli { source: 9999, ..args }).err()
    }

    fn is_source_9999_error(err: Option<&Error>) -> bool {
        err.is_some_and(|e| e.to_string().starts_with("opening webcam source 9999"))
    }

    #[test]
    fn run_capture_errors_on_absent_device() {
        let err: Option<Error> = run_on_absent_device(Cli { should_probe: true, ..cli() });
        assert!(is_source_9999_error(err.as_ref()), "open failure names the source: {err:?}");
    }

    #[test]
    fn run_window_errors_on_absent_device_before_any_window() {
        let err: Option<Error> = run_on_absent_device(cli());
        assert!(is_source_9999_error(err.as_ref()), "window mode opens the webcam first and fails with context: {err:?}");
    }
}

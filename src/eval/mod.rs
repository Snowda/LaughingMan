//! Offline recall evaluation (PLAN.md "Consensus detection", phase 0). The `laughing-eval` bin runs
//! the face provider and tracker over a labelled video and scores the mask against head boxes.

pub mod labels;
pub mod metric;
pub mod report;
pub mod run;

use std::path::{Path, PathBuf};

use clap::Parser;
use ffmpeg_sidecar::command::FfmpegCommand;

use crate::capture::Frame;
use crate::detect::FaceProvider;
use crate::detect::track::TrackerParams;
use crate::error::{Context as _, Error, Result};
use crate::eval::labels::GroundTruth;
use crate::eval::report::Report;
use crate::eval::run::{EvalFrame, EvalOptions, evaluate};

#[derive(Parser, Debug)]
#[command(
    name = "laughing-eval",
    version,
    about = "Score face detection + tracking on a video against hand-labelled head boxes."
)]
pub struct EvalArgs {
    #[arg(help = "Video file to score. ffmpeg decodes every frame, in order, with no drops or repeats.")]
    pub video: PathBuf,

    #[arg(long, help = "Head boxes for the video in MOT 1.1 form (CVAT export). Label every frame: an unlisted frame has no heads.")]
    pub labels: PathBuf,

    #[arg(long, help = "SCRFD `*_kps` ONNX model (needs the `detect` feature). Without it the synthetic demo face runs.")]
    pub model: Option<PathBuf>,

    #[arg(long, default_value_t = 0.5, help = "Share of a head box the mask must cover for a hit.")]
    pub min_coverage: f32,

    #[arg(
        long,
        default_value_t = 1,
        value_parser = clap::value_parser!(u32).range(1..),
        help = "Run the detector on every Nth frame; the tracker coasts between."
    )]
    pub detect_every: u32,

    #[arg(long, help = "Write the missed heads to this CSV file.")]
    pub misses: Option<PathBuf>,
}

/// Runs one evaluation and prints the report.
pub fn run(args: EvalArgs) -> Result<()> {
    let text: String =
        std::fs::read_to_string(&args.labels).with_context(|| format!("reading labels {}", args.labels.display()))?;
    let gt: GroundTruth = labels::parse_mot(&text)?;
    let tracking: TrackerParams = TrackerParams::default();
    let frames: Box<dyn Iterator<Item = EvalFrame>> = video_frames(&args.video)?;
    let mut provider: Box<dyn FaceProvider> = crate::build_face_provider(args.model, crate::detector_score_threshold(&tracking))?;
    let opts: EvalOptions = EvalOptions { min_coverage: args.min_coverage, detect_every: args.detect_every, tracking };
    let report: Report = evaluate(frames, provider.as_mut(), &gt, opts)?;
    check_label_range(&gt, report.frames)?;
    print!("{report}");
    if let Some(path) = &args.misses {
        std::fs::write(path, report.misses_csv().to_string()).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

/// Errors when the labels name a frame past the end of the video: the files do not belong together.
fn check_label_range(gt: &GroundTruth, frames: usize) -> Result<()> {
    match gt.keys().next_back() {
        Some(&last) if usize::try_from(last).is_ok_and(|last| last > frames) => Err(Error::msg(format!(
            "labels run to frame {last} but the video has {frames} frames; is this the right label file?"
        ))),
        _ => Ok(()),
    }
}

/// Every frame of `path` as RGB8, in order. With `-fps_mode passthrough`, ffmpeg does not drop or
/// repeat frames, so frame N here is frame N in the tool that made the labels.
fn video_frames(path: &Path) -> Result<Box<dyn Iterator<Item = EvalFrame>>> {
    if !path.is_file() {
        return Err(Error::msg(format!("video file not found: {}", path.display())));
    }
    ffmpeg_sidecar::download::auto_download().map_err(|e| Error::msg(format!("obtaining an ffmpeg binary: {e}")))?;
    let input: &str = path.to_str().context("video path is not valid UTF-8")?;
    let mut child: ffmpeg_sidecar::child::FfmpegChild = FfmpegCommand::new()
        .input(input)
        .args(["-fps_mode", "passthrough"])
        .rawvideo()
        .spawn()
        .map_err(|e| Error::msg(format!("spawning ffmpeg: {e}")))?;
    let events: ffmpeg_sidecar::iter::FfmpegIterator =
        child.iter().map_err(|e| Error::msg(format!("reading ffmpeg output: {e}")))?;
    Ok(Box::new(events.filter_frames().map(move |f| {
        let _keep_alive: &ffmpeg_sidecar::child::FfmpegChild = &child;
        EvalFrame { timestamp: f.timestamp, frame: Frame { width: f.width, height: f.height, rgb: f.data } }
    })))
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use clap::Parser as _;
    use core_utils::num::{u32_to_f32, u32_to_usize};

    use super::{EvalArgs, check_label_range, run, video_frames};
    use crate::detect::{Bbox, DemoFaceProvider, FaceProvider as _};
    use crate::error::{Context as _, Error, Result};
    use crate::eval::labels::{GroundTruth, parse_mot};
    use crate::eval::run::EvalFrame;

    // Not reached here: a failed ffmpeg spawn or read, and a video path that is not UTF-8.

    const W: u32 = 64;
    const H: u32 = 48;
    const FPS: u32 = 5;

    /// A temp dir that removes itself, so each test owns its files.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Result<Self> {
            let dir: PathBuf = std::env::temp_dir().join(format!("laughing-eval-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).map_err(Error::msg)?;
            Ok(Self(dir))
        }

        fn write(&self, file: &str, bytes: &[u8]) -> Result<PathBuf> {
            let path: PathBuf = self.0.join(file);
            std::fs::write(&path, bytes).map_err(Error::msg)?;
            Ok(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A Y4M clip at `FPS`. Each luma value gives one frame of one grey (16 is black, 235 is white).
    fn y4m(lumas: &[u8]) -> Vec<u8> {
        let header: String = format!("YUV4MPEG2 W{W} H{H} F{FPS}:1 Ip A1:1 C420jpeg\n");
        let luma_len: usize = u32_to_usize(W * H);
        lumas.iter().fold(header.into_bytes(), |mut out, &luma| {
            out.extend_from_slice(b"FRAME\n");
            out.resize(out.len() + luma_len, luma);
            out.resize(out.len() + luma_len / 2, 128);
            out
        })
    }

    /// MOT labels that put head 1 on the demo face's box in each of `frames` frames.
    fn demo_face_labels(frames: u32) -> Result<String> {
        (0..frames).try_fold(String::new(), |mut text, i| {
            let t: f32 = u32_to_f32(i) / u32_to_f32(FPS);
            let faces: Vec<crate::detect::Detection> = DemoFaceProvider.detect_frame(&[], W, H, t)?;
            let b: Bbox = faces.first().context("the demo provider gives one face")?.bbox;
            text.push_str(&format!("{},1,{},{},{},{}\n", i + 1, b.x1, b.y1, b.width(), b.height()));
            Ok(text)
        })
    }

    fn eval_args(video: &Path, labels: PathBuf, misses: Option<PathBuf>) -> EvalArgs {
        EvalArgs { video: video.to_path_buf(), labels, model: None, min_coverage: 0.5, detect_every: 1, misses }
    }

    #[test]
    fn video_frames_decodes_every_frame_in_order_with_its_pixels_and_time() -> Result<()> {
        let dir: Scratch = Scratch::new("frames")?;
        let video: PathBuf = dir.write("clip.y4m", &y4m(&[16, 235, 126]))?;
        let frames: Vec<EvalFrame> = video_frames(&video)?.collect();

        assert_eq!(frames.len(), 3, "passthrough: no dropped or repeated frames");
        assert!(
            frames.iter().all(|f| (f.frame.width, f.frame.height, f.frame.rgb.len()) == (W, H, u32_to_usize(W * H * 3))),
            "every frame is WxH rgb24"
        );
        let times: Vec<f32> = frames.iter().map(|f| f.timestamp).collect();
        assert!(
            times.iter().zip(0u32..).all(|(&t, i)| (t - u32_to_f32(i) / u32_to_f32(FPS)).abs() < 1e-3),
            "frame i is at i/fps seconds: {times:?}"
        );
        assert!(frames[0].frame.rgb.iter().all(|&v| v <= 2), "frame 1 is black");
        assert!(frames[1].frame.rgb.iter().all(|&v| v >= 253), "frame 2 is white, so order and pixels are kept");
        Ok(())
    }

    #[test]
    fn run_writes_the_misses_of_an_evaluated_video() -> Result<()> {
        let dir: Scratch = Scratch::new("misses")?;
        let video: PathBuf = dir.write("clip.y4m", &y4m(&[126, 126, 126]))?;
        let labels: PathBuf = dir.write("gt.txt", demo_face_labels(3)?.as_bytes())?;
        run(eval_args(&video, labels, Some(dir.0.join("misses.csv"))))?;

        let csv: String = std::fs::read_to_string(dir.0.join("misses.csv")).map_err(Error::msg)?;
        let mut lines = csv.lines();
        assert_eq!(lines.next(), Some("frame,id,x,y,w,h,class,visibility,detector"), "header row");
        let rows: Vec<(&str, &str)> =
            lines.filter_map(|l| Some((l.split(',').next()?, l.rsplit(',').next()?))).collect();
        assert_eq!(rows, vec![("1", "hit"), ("2", "hit")], "only the frames before the track confirms are missed");
        Ok(())
    }

    #[test]
    fn run_rejects_labels_past_the_video_end_and_accepts_the_last_frame() -> Result<()> {
        let dir: Scratch = Scratch::new("range")?;
        let video: PathBuf = dir.write("clip.y4m", &y4m(&[126, 126, 126]))?;

        let past: PathBuf = dir.write("past.txt", b"4,1,0,0,4,4\n")?;
        let err: Option<String> = run(eval_args(&video, past, None)).err().map(|e| e.to_string());
        assert_eq!(
            err.as_deref(),
            Some("labels run to frame 4 but the video has 3 frames; is this the right label file?"),
            "a label one frame past the end"
        );

        let last: PathBuf = dir.write("last.txt", b"3,1,0,0,4,4\n")?;
        run(eval_args(&video, last, None))?;
        Ok(())
    }

    #[test]
    fn run_names_an_unwritable_misses_path() -> Result<()> {
        let dir: Scratch = Scratch::new("unwritable")?;
        let video: PathBuf = dir.write("clip.y4m", &y4m(&[126]))?;
        let labels: PathBuf = dir.write("gt.txt", b"1,1,0,0,4,4\n")?;
        let sub: PathBuf = dir.0.join("sub");
        std::fs::create_dir(&sub).map_err(Error::msg)?;
        let want: String = format!("writing {}: ", sub.display());
        let err: Option<String> = run(eval_args(&video, labels, Some(sub))).err().map(|e| e.to_string());
        assert!(err.as_deref().is_some_and(|e| e.starts_with(&want)), "a directory is not a file: {err:?}");
        Ok(())
    }

    #[test]
    fn run_stops_on_a_bad_labels_file_before_the_video() {
        let dir: Option<Scratch> = Scratch::new("bad-labels").ok();
        let labels: Option<PathBuf> = dir.as_ref().and_then(|d| d.write("gt.txt", b"0,1,0,0,4,4\n").ok());
        let err: Option<String> =
            labels.and_then(|l| run(eval_args(Path::new("no-such-video.mp4"), l, None)).err()).map(|e| e.to_string());
        assert_eq!(err.as_deref(), Some("labels line 1: frame 0: MOT frames are 1-based"), "the parse error, not the video");
    }

    #[test]
    fn the_flags_parse_with_their_defaults() -> Result<()> {
        let args: EvalArgs = EvalArgs::try_parse_from(["laughing-eval", "clip.mp4", "--labels", "gt.txt"])
            .map_err(crate::error::Error::msg)?;
        assert_eq!((args.video, args.labels), (PathBuf::from("clip.mp4"), PathBuf::from("gt.txt")), "positional video");
        assert_eq!((args.min_coverage.to_bits(), args.detect_every), (0.5f32.to_bits(), 1), "defaults");
        assert!(args.model.is_none() && args.misses.is_none(), "optional paths default off");
        Ok(())
    }

    #[test]
    fn detect_every_zero_is_rejected() {
        let parsed: Result<EvalArgs, clap::Error> =
            EvalArgs::try_parse_from(["laughing-eval", "clip.mp4", "--labels", "gt.txt", "--detect-every", "0"]);
        assert!(parsed.is_err(), "0 would divide by zero in the frame cadence");
    }

    #[test]
    fn labels_past_the_video_end_are_an_error() -> Result<()> {
        let gt: GroundTruth = parse_mot("1,1,0,0,4,4\n12,1,0,0,4,4\n")?;
        assert!(check_label_range(&gt, 12).is_ok(), "the last label on the last frame is fine");
        let err: Option<String> = check_label_range(&gt, 11).err().map(|e| e.to_string());
        assert_eq!(
            err.as_deref(),
            Some("labels run to frame 12 but the video has 11 frames; is this the right label file?"),
            "one frame short"
        );
        assert!(check_label_range(&GroundTruth::new(), 0).is_ok(), "no labels, nothing to check");
        Ok(())
    }

    fn args(labels: PathBuf, video: &str) -> EvalArgs {
        EvalArgs { video: PathBuf::from(video), labels, model: None, min_coverage: 0.5, detect_every: 1, misses: None }
    }

    #[test]
    fn run_names_a_missing_labels_file_then_a_missing_video() -> Result<()> {
        let err: Option<String> = run(args(PathBuf::from("no-such-labels.txt"), "x.mp4")).err().map(|e| e.to_string());
        assert!(err.is_some_and(|e| e.starts_with("reading labels no-such-labels.txt: ")), "labels are read first");

        let labels: PathBuf = std::env::temp_dir().join(format!("laughing-eval-labels-{}.txt", std::process::id()));
        std::fs::write(&labels, "1,1,0,0,4,4\n").map_err(crate::error::Error::msg)?;
        let err: Option<String> = run(args(labels.clone(), "no-such-video.mp4")).err().map(|e| e.to_string());
        let _ = std::fs::remove_file(&labels);
        assert_eq!(err.as_deref(), Some("video file not found: no-such-video.mp4"), "then the video");
        Ok(())
    }
}

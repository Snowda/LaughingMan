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
    use std::path::PathBuf;

    use clap::Parser as _;

    use super::{EvalArgs, check_label_range, run};
    use crate::eval::labels::{GroundTruth, parse_mot};
    use crate::error::Result;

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

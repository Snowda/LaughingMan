use std::fmt;
use std::path::PathBuf;

use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "laughing-man",
    version,
    about = "Overlay the Laughing Man logo on faces in a webcam or video stream."
)]
pub struct Cli {
    #[arg(short, long, default_value_t = 0, help = "Webcam device index to capture from.")]
    pub source: u32,

    #[arg(
        long,
        value_parser = parse_size,
        help = "Requested capture resolution, e.g. `1280x720`. Defaults to the camera's highest."
    )]
    pub size: Option<(u32, u32)>,

    #[arg(long = "list", help = "List available capture devices and exit.")]
    pub should_list: bool,

    #[arg(long = "probe", help = "Print capture dimensions and the measured rate to stdout instead of opening a window.")]
    pub should_probe: bool,

    #[arg(
        long,
        help = "Decode this video file (mp4/mkv/…) as the frame source instead of the webcam. ffmpeg is auto-downloaded on first use if not installed."
    )]
    pub video: Option<PathBuf>,

    #[arg(long = "test-pattern", help = "Present a synthetic scrolling test pattern instead of the webcam (no camera needed).")]
    pub uses_test_pattern: bool,

    #[arg(long, help = "Exit after presenting this many frames (for smoke tests); default runs until the window closes.")]
    pub present_frames: Option<u32>,

    #[arg(
        long,
        help = "Path to a SCRFD `*_kps` ONNX model (requires the `detect` feature). Without it, a synthetic demo face drives the overlay."
    )]
    pub model: Option<PathBuf>,

    #[arg(
        long,
        help = "Baked static-layer MTSDF PNG (from `laughing-bake`). Given with `--logo-text`, the real logo is composited; otherwise a procedural placeholder is used."
    )]
    pub logo_static: Option<PathBuf>,

    #[arg(long, help = "Baked text-ring MTSDF PNG (from `laughing-bake`).")]
    pub logo_text: Option<PathBuf>,

    #[arg(
        long,
        help = "Baked front-layer MTSDF PNG (features + cap). Its silhouette occludes the rotating text ring so the hat reads as in front of it. Only its alpha is used, at load; not uploaded."
    )]
    pub logo_front: Option<PathBuf>,

    #[arg(long, default_value_t = 120, help = "Number of frames to sample when measuring the capture rate.")]
    pub frames: u32,
}

/// Why clap rejects a `--size` value. Clap prints the raw value next to this message.
#[derive(Debug, PartialEq, Eq)]
enum SizeError {
    NoSeparator,
    Number(std::num::ParseIntError),
    Zero,
}

impl fmt::Display for SizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SizeError::NoSeparator => f.write_str("expected WIDTHxHEIGHT"),
            SizeError::Number(e) => fmt::Display::fmt(e, f),
            SizeError::Zero => f.write_str("width and height must both be non-zero"),
        }
    }
}

impl std::error::Error for SizeError {}

impl From<std::num::ParseIntError> for SizeError {
    fn from(e: std::num::ParseIntError) -> Self {
        SizeError::Number(e)
    }
}

fn parse_size(raw: &str) -> Result<(u32, u32), SizeError> {
    let (w, h) = raw.split_once(['x', 'X']).ok_or(SizeError::NoSeparator)?;
    let width: u32 = w.trim().parse::<u32>()?;
    let height: u32 = h.trim().parse::<u32>()?;
    if width == 0 || height == 0 {
        return Err(SizeError::Zero);
    }
    Ok((width, height))
}

#[cfg(test)]
mod tests {
    use super::{Cli, SizeError, parse_size};
    use clap::Parser;

    #[test]
    fn the_mode_flags_keep_their_spelling_and_default_off() {
        let on: Cli = Cli::parse_from(["laughing-man", "--list", "--probe", "--test-pattern"]);
        let off: Cli = Cli::parse_from(["laughing-man"]);
        assert_eq!((on.should_list, on.should_probe, on.uses_test_pattern), (true, true, true));
        assert_eq!((off.should_list, off.should_probe, off.uses_test_pattern), (false, false, false));
    }

    #[test]
    fn each_rejection_names_its_cause() {
        assert_eq!(parse_size("640-480"), Err(SizeError::NoSeparator));
        assert_eq!(parse_size("0x480"), Err(SizeError::Zero));
        assert!(matches!(parse_size("wide x 480"), Err(SizeError::Number(_))), "non-numeric width");
        assert_eq!(
            parse_size("640-480").err().map(|e| e.to_string()).as_deref(),
            Some("expected WIDTHxHEIGHT"),
            "message clap shows after the raw value"
        );
    }

    #[test]
    fn number_error_is_transparent_and_zero_has_its_message() {
        use std::error::Error as _;
        let inner: String = "wide".parse::<u32>().err().map(|e| e.to_string()).unwrap_or_default();
        let err: Option<SizeError> = parse_size("wide x 480").err();
        assert_eq!(err.as_ref().map(ToString::to_string), Some(inner), "Number shows the ParseIntError text");
        assert!(err.is_some_and(|e| e.source().is_none()), "transparent: no extra source layer");
        assert_eq!(
            parse_size("0x480").err().map(|e| e.to_string()).as_deref(),
            Some("width and height must both be non-zero"),
            "Zero message"
        );
    }

    #[test]
    fn parses_lowercase_x() {
        assert_eq!(parse_size("640x480"), Ok((640, 480)));
    }

    #[test]
    fn parses_uppercase_x_and_whitespace() {
        assert_eq!(parse_size(" 1280 X 720 "), Ok((1280, 720)));
    }

    #[test]
    fn rejects_missing_separator() {
        assert!(parse_size("640-480").is_err());
    }

    #[test]
    fn rejects_zero_dimension() {
        assert!(parse_size("0x480").is_err());
        assert!(parse_size("640x0").is_err());
    }

    #[test]
    fn rejects_non_numeric() {
        assert!(parse_size("wide x tall").is_err());
    }
}

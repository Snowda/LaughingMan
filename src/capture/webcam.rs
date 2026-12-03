//! Webcam capture with nokhwa (Media Foundation on Windows) → RGB8. Format selection is apart for tests.

use std::fmt;

use crate::error::Context as _;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{
    ApiBackend, CameraFormat, CameraIndex, CameraInfo, FrameFormat, RequestedFormat, RequestedFormatType,
    Resolution,
};
use nokhwa::{Camera, query};

use crate::capture::{Frame, FrameSource};

/// A live webcam opened on one device index.
pub struct Webcam {
    camera: Camera,
    last: Option<Frame>,
}

/// The requested capture format: closest match to `size`, else the device's highest. Always RGB8.
fn requested_format(size: Option<(u32, u32)>) -> RequestedFormat<'static> {
    match size {
        Some((w, h)) => RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(
            CameraFormat::new(Resolution::new(w, h), FrameFormat::YUYV, 30),
        )),
        None => RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestResolution),
    }
}

/// One enumerated device as `[index] name — description`.
pub fn camera_line(info: &CameraInfo) -> impl fmt::Display + '_ {
    fmt::from_fn(move |f| write!(f, "[{}] {} — {}", info.index(), info.human_name(), info.description()))
}

impl Webcam {
    /// Opens device `index` at the nearest supported `size`, or at the highest resolution if `size`
    /// is `None`. Then it starts the capture stream.
    pub fn open(index: u32, size: Option<(u32, u32)>) -> crate::error::Result<Self> {
        let mut camera: Camera = Camera::new(CameraIndex::Index(index), requested_format(size))
            .with_context(|| format!("opening camera index {index}"))?;
        camera.open_stream().context("starting camera stream")?;
        Ok(Self { camera, last: None })
    }

    /// The camera's reported capture rate (frames per second).
    pub fn frame_rate(&self) -> u32 {
        self.camera.frame_rate()
    }
}

/// Lists the capture devices from the native backend. [`camera_line`] shows one.
pub fn list_cameras() -> crate::error::Result<Vec<CameraInfo>> {
    query(ApiBackend::Auto).context("querying capture devices")
}

impl FrameSource for Webcam {
    fn next_frame(&mut self) -> crate::error::Result<&Frame> {
        let buffer: nokhwa::Buffer = self.camera.frame().context("capturing frame")?;
        let image: image::ImageBuffer<image::Rgb<u8>, Vec<u8>> = buffer
            .decode_image::<RgbFormat>()
            .context("decoding frame to RGB")?;
        Ok(self.last.insert(Frame {
            width: image.width(),
            height: image.height(),
            rgb: image.into_raw(),
        }))
    }

    fn dimensions(&self) -> (u32, u32) {
        let res: Resolution = self.camera.resolution();
        (res.width(), res.height())
    }
}

#[cfg(test)]
mod tests {
    use super::{Webcam, camera_line, list_cameras, requested_format};
    use nokhwa::utils::{CameraIndex, CameraInfo};

    #[test]
    fn camera_line_layout() {
        let info: CameraInfo = CameraInfo::new("HD Webcam", "USB Video", "", CameraIndex::Index(2));
        assert_eq!(camera_line(&info).to_string(), "[2] HD Webcam — USB Video");
    }

    #[test]
    fn requested_format_builds_both_branches() {
        let _sized: nokhwa::utils::RequestedFormat<'_> = requested_format(Some((640, 480)));
        let _highest: nokhwa::utils::RequestedFormat<'_> = requested_format(None);
    }

    #[test]
    fn list_cameras_never_errors() {
        assert!(list_cameras().is_ok());
    }

    #[test]
    fn open_absent_device_errors() {
        assert!(Webcam::open(9999, None).is_err());
    }
}

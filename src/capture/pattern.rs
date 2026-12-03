//! A synthetic frame source: SMPTE-style vertical color bars that scroll. The presenter can run
//! and be checked without a camera, and the user gets a demo and smoke test with no hardware.

use crate::capture::{Frame, FrameSource};
use core_utils::num::u32_to_usize;

// Eight classic color bars (RGB), left to right.
const BARS: [[u8; 3]; 8] = [
    [255, 255, 255],
    [255, 255, 0],
    [0, 255, 255],
    [0, 255, 0],
    [255, 0, 255],
    [255, 0, 0],
    [0, 0, 255],
    [0, 0, 0],
];

/// Color bars at a fixed resolution that shift left each frame. Thus a frozen image or upload is
/// easy to see.
pub struct TestPattern {
    width: u32,
    height: u32,
    frame: u32,
    last: Option<Frame>,
}

impl TestPattern {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            frame: 0,
            last: None,
        }
    }

    // Builds one frame's RGB bytes for the current scroll offset. Pure, so it is unit-testable.
    fn render(&self) -> Vec<u8> {
        let bar_width: u32 = (self.width / 8).max(1);
        let mut rgb: Vec<u8> = Vec::with_capacity(u32_to_usize(self.width * self.height * 3));
        for _y in 0..self.height {
            for x in 0..self.width {
                let shifted: u32 = (x + self.frame * 2) % self.width;
                let index: usize = u32_to_usize((shifted / bar_width) % 8);
                rgb.extend_from_slice(&BARS[index]);
            }
        }
        rgb
    }
}

impl FrameSource for TestPattern {
    fn next_frame(&mut self) -> crate::error::Result<&Frame> {
        let rgb: Vec<u8> = self.render();
        self.frame = self.frame.wrapping_add(1);
        Ok(self.last.insert(Frame {
            width: self.width,
            height: self.height,
            rgb,
        }))
    }

    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

#[cfg(test)]
mod tests {
    use super::{BARS, TestPattern};
    use crate::capture::{Frame, FrameSource};
    use crate::error::Result;

    #[test]
    fn frame_is_correctly_sized_rgb() -> Result<()> {
        let mut pattern: TestPattern = TestPattern::new(64, 32);
        let frame: &Frame = pattern.next_frame()?;
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 32);
        assert_eq!(frame.rgb.len(), 64 * 32 * 3);
        Ok(())
    }

    #[test]
    fn scrolls_between_frames() -> Result<()> {
        let mut pattern: TestPattern = TestPattern::new(64, 8);
        let pixel_6 = |frame: &Frame| frame.rgb.get(18..21).and_then(|p| <[u8; 3]>::try_from(p).ok());
        let first: Option<[u8; 3]> = pixel_6(pattern.next_frame()?);
        let second: Option<[u8; 3]> = pixel_6(pattern.next_frame()?);
        // Bars are 8 px wide and shift left 2 px per frame, so x = 6 moves from bar 0 into bar 1.
        assert_eq!((first, second), (Some(BARS[0]), Some(BARS[1])));
        Ok(())
    }

    #[test]
    fn dimensions_are_clamped_nonzero() {
        assert_eq!(TestPattern::new(0, 0).dimensions(), (1, 1));
    }
}

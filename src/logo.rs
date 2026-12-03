//! A procedural stand-in for the logo MSDF atlases, so the compositor runs without the copyrighted art.
//!
//! The static layer is a **linework** face (outline + eyes + smile). A filled disk would hide the ring.
//! The text layer is a toothed ring. RGBA8, distance per channel (median, 0.5 = edge).

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use crate::error::{Context as _, Error};

use core_utils::num::{float_to_int, u32_to_f32, u32_to_usize};

/// The default MSDF distance range (texels) of the bake tool.
pub const DEFAULT_ATLAS_RANGE: f32 = 8.0;
// The PNG tEXt keyword under which a baked atlas records its MSDF range.
const RANGE_KEY: &str = "msdf_range";

/// A loaded MTSDF atlas: RGBA8 texels, square side length, and the baked range if the PNG records it.
pub struct Atlas {
    pub rgba: Vec<u8>,
    pub size: u32,
    pub range: Option<f32>,
}

/// An MSDF atlas that is all outside (transparent). It adds nothing. The unused text layer gets it.
#[must_use]
pub fn blank_atlas(size: u32) -> Vec<u8> {
    vec![0u8; u32_to_usize(size * size * 4)]
}

/// Loads a baked MTSDF atlas PNG and its recorded range. Errors if not square.
pub fn load_atlas(path: &Path) -> crate::error::Result<Atlas> {
    let img: image::RgbaImage = image::open(path)
        .with_context(|| format!("opening atlas {}", path.display()))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    if w != h {
        return Err(Error::msg(format!("atlas {} must be square, got {w}x{h}", path.display())));
    }
    Ok(Atlas { rgba: img.into_raw(), size: w, range: read_range(path)? })
}

// The range from the `msdf_range` tEXt chunk of the atlas. `None` for an old atlas with no chunk.
fn read_range(path: &Path) -> crate::error::Result<Option<f32>> {
    let file: File = File::open(path).with_context(|| format!("opening atlas {}", path.display()))?;
    let reader: png::Reader<BufReader<File>> = png::Decoder::new(BufReader::new(file))
        .read_info()
        .with_context(|| format!("reading the PNG header of {}", path.display()))?;
    reader
        .info()
        .uncompressed_latin1_text
        .iter()
        .find(|chunk| chunk.keyword == RANGE_KEY)
        .map(|chunk| {
            chunk.text.parse::<f32>().with_context(|| format!("atlas {} has a bad {RANGE_KEY} `{}`", path.display(), chunk.text))
        })
        .transpose()
}

/// Saves an RGBA8 atlas as PNG with `range` in its `msdf_range` tEXt chunk, for [`load_atlas`].
pub fn save_atlas(image: &image::RgbaImage, range: f64, path: &Path) -> crate::error::Result<()> {
    let file: File = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut encoder: png::Encoder<'_, BufWriter<File>> = png::Encoder::new(BufWriter::new(file), image.width(), image.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.add_text_chunk(RANGE_KEY.to_owned(), range.to_string()).context("adding the range chunk")?;
    let mut writer: png::Writer<BufWriter<File>> = encoder.write_header().with_context(|| format!("writing {}", path.display()))?;
    writer.write_image_data(image.as_raw()).with_context(|| format!("writing {}", path.display()))?;
    writer.finish().with_context(|| format!("finishing {}", path.display()))
}

/// Encodes a signed distance `d` (texels, positive inside) as a `[0,255]` MSDF channel (128 = edge, over `range`).
fn encode(d: f32, range: f32) -> u8 {
    float_to_int(((0.5 + d / range).clamp(0.0, 1.0) * 255.0).round())
}

// Fills `size`×`size` RGBA8 from a signed distance per texel, positive inside.
fn field(size: u32, range: f32, sdf: impl Fn(f32, f32) -> f32) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(u32_to_usize(size * size * 4));
    for y in 0..size {
        for x in 0..size {
            let v: u8 = encode(sdf(u32_to_f32(x) + 0.5, u32_to_f32(y) + 0.5), range);
            out.extend_from_slice(&[v, v, v, v]);
        }
    }
    out
}

fn ring_band(dist: f32, radius: f32, half_thickness: f32) -> f32 {
    half_thickness - (dist - radius).abs()
}

fn disc(x: f32, y: f32, cx: f32, cy: f32, r: f32) -> f32 {
    r - (x - cx).hypot(y - cy)
}

/// A stylized face as linework: head outline + two eyes + a smile — the static layer.
#[must_use]
pub fn synthetic_static(size: u32, range: f32) -> Vec<u8> {
    let s: f32 = u32_to_f32(size);
    let c: f32 = s * 0.5;
    let t: f32 = s * 0.025; // linework half-thickness
    let eye_r: f32 = s * 0.05;
    field(size, range, |x, y| {
        let dist: f32 = (x - c).hypot(y - c);
        let head: f32 = ring_band(dist, s * 0.46, t);
        let left_eye: f32 = disc(x, y, c - s * 0.16, c - s * 0.07, eye_r);
        let right_eye: f32 = disc(x, y, c + s * 0.16, c - s * 0.07, eye_r);
        // Smile: the lower arc of a circle centered above the middle, kept only below center.
        let smile: f32 = if y > c + s * 0.03 {
            ring_band((x - c).hypot(y - (c - s * 0.10)), s * 0.24, t)
        } else {
            -range
        };
        head.max(left_eye).max(right_eye).max(smile)
    })
}

/// The text layer: a toothed-ring distance field. The annulus is only in `teeth` angular sectors, so
/// a turn of it shows motion.
#[must_use]
pub fn synthetic_text(size: u32, range: f32, teeth: u32) -> Vec<u8> {
    let s: f32 = u32_to_f32(size);
    let c: f32 = s * 0.5;
    let r_outer: f32 = s * 0.40;
    let r_inner: f32 = s * 0.30;
    field(size, range, |x, y| {
        let (dx, dy) = (x - c, y - c);
        let dist: f32 = (dx * dx + dy * dy).sqrt();
        let ring: f32 = (r_outer - dist).min(dist - r_inner);
        if (dy.atan2(dx) * u32_to_f32(teeth)).sin() > 0.0 {
            ring
        } else {
            -range
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{synthetic_static, synthetic_text};
    use crate::error::Context as _;
    use core_utils::num::u32_to_usize;

    const SIZE: u32 = 64;
    const RANGE: f32 = 8.0;

    // The MSDF value at texel (x, y) as a fraction (all channels equal here, so channel 0 is it).
    fn value_at(buf: &[u8], x: u32, y: u32) -> f32 {
        f32::from(buf[u32_to_usize((y * SIZE + x) * 4)]) / 255.0
    }

    #[test]
    fn static_face_is_open_at_the_center_and_solid_on_the_linework() {
        let buf: Vec<u8> = synthetic_static(SIZE, RANGE);
        assert_eq!(buf.len(), u32_to_usize(SIZE * SIZE * 4));
        // Center is open (NOT a filled blob), the head outline and an eye are drawn.
        assert!(value_at(&buf, SIZE / 2, SIZE / 2) < 0.5, "center is open");
        assert!(value_at(&buf, 61, SIZE / 2) > 0.5, "head outline is drawn");
        assert!(value_at(&buf, 22, 28) > 0.5, "eye is drawn");
    }

    #[test]
    fn text_ring_hole_is_outside_band_can_be_inside() {
        let buf: Vec<u8> = synthetic_text(SIZE, RANGE, 8);
        assert!(value_at(&buf, SIZE / 2, SIZE / 2) < 0.1, "hole is outside");
        let ring_has_inside: bool = (0..SIZE)
            .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
            .any(|(x, y)| value_at(&buf, x, y) > 0.7);
        assert!(ring_has_inside, "at least one tooth reads clearly inside (past the 0.5 edge)");
    }

    #[test]
    fn blank_atlas_is_all_outside() {
        let buf: Vec<u8> = super::blank_atlas(8);
        assert_eq!(buf.len(), 8 * 8 * 4);
        assert!(buf.iter().all(|&b| b == 0), "every texel is far-outside");
    }

    #[test]
    fn load_atlas_reads_square_and_rejects_nonsquare() -> crate::error::Result<()> {
        let dir: std::path::PathBuf = std::env::temp_dir();
        let square: std::path::PathBuf = dir.join("laughing_test_atlas_square.png");
        image::RgbaImage::from_pixel(8, 8, image::Rgba([1, 2, 3, 4])).save(&square).context("saving square test atlas")?;
        let atlas: super::Atlas = super::load_atlas(&square)?;
        assert_eq!(atlas.size, 8);
        assert_eq!(atlas.rgba.len(), 8 * 8 * 4);
        assert_eq!(atlas.range, None, "a plain PNG records no range");

        let wide: std::path::PathBuf = dir.join("laughing_test_atlas_wide.png");
        image::RgbaImage::from_pixel(8, 4, image::Rgba([0, 0, 0, 0])).save(&wide).context("saving wide test atlas")?;
        assert!(super::load_atlas(&wide).is_err(), "non-square is rejected");
        Ok(())
    }

    #[test]
    fn save_atlas_records_the_range_and_keeps_the_texels() -> crate::error::Result<()> {
        let path: std::path::PathBuf = std::env::temp_dir().join("laughing_test_atlas_ranged.png");
        let img: image::RgbaImage = image::RgbaImage::from_fn(4, 4, |x, y| image::Rgba([u8::try_from(10 * x).unwrap_or(0), u8::try_from(20 * y).unwrap_or(0), 7, 200]));
        super::save_atlas(&img, 6.5, &path)?;
        let atlas: super::Atlas = super::load_atlas(&path)?;
        assert_eq!(atlas.range.map(f32::to_bits), Some(6.5f32.to_bits()), "the baked range round-trips");
        assert_eq!(atlas.rgba, img.into_raw(), "the texels round-trip unchanged");
        Ok(())
    }

    #[test]
    fn load_atlas_rejects_a_non_numeric_range() -> crate::error::Result<()> {
        let path: std::path::PathBuf = std::env::temp_dir().join("laughing_test_atlas_bad_range.png");
        let file: std::fs::File = std::fs::File::create(&path).context("creating the bad-range atlas")?;
        let mut encoder: png::Encoder<'_, std::io::BufWriter<std::fs::File>> = png::Encoder::new(std::io::BufWriter::new(file), 2, 2);
        encoder.set_color(png::ColorType::Rgba);
        encoder.add_text_chunk("msdf_range".to_owned(), "wide".to_owned()).context("adding chunk")?;
        let mut writer: png::Writer<std::io::BufWriter<std::fs::File>> = encoder.write_header().context("header")?;
        writer.write_image_data(&[0u8; 16]).context("data")?;
        writer.finish().context("finish")?;
        let err: Option<String> = super::load_atlas(&path).err().map(|e| e.to_string());
        assert!(err.as_deref().is_some_and(|e| e.contains("bad msdf_range `wide`")), "names the bad value: {err:?}");
        Ok(())
    }
}

//! MSDF error correction (fdsm `correct_error`, default configuration). The per-texel test is the
//! corrector kernel's `has_texel_error`: the GPU runs the shader, the CPU runs its shadow.

use aspire::std::{F32Vec3, F64Vec2, StorageBuffer, UVec4};
use image::RgbaImage;
use rayon::prelude::*;

use super::gpu::Kernels;
use super::kernel::mtsdf::{CorrectParams, has_texel_error, median32};
use super::prepare::Prepared;
use super::shape::{ColoredContour, Shape};
use super::sign::Mtsdf;
use crate::error::{Context as _, Error, Result};
use core_utils::num::{f64_to_f32, float_to_int, u32_to_usize};

const PROTECTION_RADIUS_TOLERANCE: f64 = 1.001;
const MIN_DEVIATION_RATIO: f64 = 10.0 / 9.0;

// Protects the 2×2 texels around each corner: where two adjacent edges share fewer than two channels.
fn protect_corners(flags: &mut [u32], width: u32, shape: &Shape<ColoredContour>, height: u32) {
    for contour in &shape.contours {
        let segments: &[super::shape::ColoredSegment] = &contour.segments;
        for (i, curr) in segments.iter().enumerate() {
            let prev = &segments[i.checked_sub(1).unwrap_or(segments.len() - 1)];
            if prev.color.and(curr.color).is_bright() {
                continue;
            }
            let p: F64Vec2 = curr.segment.start();
            let l: i64 = float_to_int((p.x - 0.5).floor());
            let b: i64 = float_to_int((p.y - 0.5).floor());
            if l >= i64::from(width) || b >= i64::from(height) || l + 1 < 0 || b + 1 < 0 {
                continue;
            }
            for (cx, cy) in [(l, b), (l + 1, b), (l, b + 1), (l + 1, b + 1)] {
                if let (Ok(x), Ok(y)) = (u32::try_from(cx), u32::try_from(cy))
                    && x < width
                    && y < height
                {
                    flags[u32_to_usize(y * width + x)] = 1;
                }
            }
        }
    }
}

/// The corrector's inputs for a `w` by `h` field of `prepared` at `range`, with fdsm's constants.
pub(super) fn kernel_params(prepared: &Prepared, range: f64, w: u32, h: u32) -> CorrectParams {
    let inv_range: f64 = 1.0 / range;
    let straight: f64 = MIN_DEVIATION_RATIO * inv_range;
    let b: UVec4 = prepared.bounds;
    CorrectParams {
        inv_range,
        straight,
        diagonal: straight * 2.0f64.sqrt(),
        radius: f64_to_f32(PROTECTION_RADIUS_TOLERANCE * inv_range),
        width: w,
        height: h,
        white: b.x,
        yellow: b.y,
        cyan: b.z,
        magenta: b.w,
        end: prepared.end,
    }
}

// 1 where a corner protects the texel, else 0: the corrector's `corners` buffer.
pub(super) fn corner_flags(shape: &Shape<ColoredContour>, w: u32, h: u32) -> Vec<u32> {
    let mut flags: Vec<u32> = vec![0; u32_to_usize(w * h)];
    protect_corners(&mut flags, w, shape, h);
    flags
}

/// [`correct_error`] and RGBA8 quantization on the device, one texel per invocation: the atlas the
/// CPU gives from `correct_error` then `to_rgba8`.
pub fn correct_error_gpu(kernels: &Kernels<'_>, sdf: &Mtsdf, shape: &Shape<ColoredContour>, prepared: &Prepared, range: f64) -> Result<RgbaImage> {
    let (w, h) = sdf.dimensions();
    if w != h {
        return Err(Error::msg(format!("the corrector takes a square field, not {w}x{h}")));
    }
    let params: CorrectParams = kernel_params(prepared, range, w, h);
    let atlas: Vec<u8> = super::gpu::correct_rgba8(kernels, prepared, sdf.as_raw(), &corner_flags(shape, w, h), &params)?;
    RgbaImage::from_raw(w, h, atlas).context("corrected atlas size")
}

/// Finds and fixes interpolation artifacts in `sdf`, generated from `shape` / `prepared` at `range`.
pub fn correct_error(sdf: &mut Mtsdf, shape: &Shape<ColoredContour>, prepared: &Prepared, range: f64) {
    let (w, h) = sdf.dimensions();
    let k: CorrectParams = kernel_params(prepared, range, w, h);
    let corners: Vec<u32> = corner_flags(shape, w, h);
    let field: Vec<f32> = sdf.as_raw().clone();
    let (segs, field_buf, corner_buf) = (StorageBuffer::new(&prepared.segs), StorageBuffer::new(&field), StorageBuffer::new(&corners));
    sdf.par_chunks_mut(4).zip(0..w * h).filter(|(_, i)| has_texel_error(segs, field_buf, corner_buf, k, i % w, i / w)).for_each(|(px, _)| {
        let m: f32 = median32(F32Vec3::new(px[0], px[1], px[2]));
        px[..3].fill(m);
    });
}

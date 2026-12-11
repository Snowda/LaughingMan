use aspire::std::StorageBuffer;
use image::{ImageBuffer, Rgba};
use rayon::prelude::*;

use super::kernel::mtsdf::{Seg, signed_lane};
use super::scanline::{Cursor, FillRule, Scanline};
use core_utils::num::u32_to_usize;

/// An f32 MTSDF: RGB the multi-channel field, A the true field.
pub type Mtsdf = ImageBuffer<Rgba<f32>, Vec<f32>>;

/// 1 where the texel center is inside `segs` under `fill`, else 0: `w` by `h`, row-major.
#[must_use]
pub fn inside_mask(segs: &[Seg], w: u32, h: u32, fill: FillRule) -> Vec<u32> {
    let mut mask: Vec<u32> = vec![0; u32_to_usize(w * h)];
    mask.par_chunks_mut(u32_to_usize(w).max(1)).zip(0..h).for_each(|(row, y)| {
        let scanline: Scanline = Scanline::new(segs, f64::from(y) + 0.5);
        let mut cursor: Cursor<'_> = scanline.cursor();
        row.iter_mut().zip(0..w).for_each(|(cell, x)| *cell = u32::from(cursor.is_filled(f64::from(x) + 0.5, fill)));
    });
    mask
}

/// fdsm `correct_sign_mtsdf` against the fill of `segs` under `fill`, run as the sign kernel's CPU shadow.
pub fn correct_sign(sdf: &mut Mtsdf, segs: &[Seg], fill: FillRule) {
    let (w, h) = sdf.dimensions();
    correct_sign_inside(sdf, &inside_mask(segs, w, h, fill));
}

pub fn correct_sign_inside(sdf: &mut Mtsdf, inside: &[u32]) {
    let (w, h) = sdf.dimensions();
    let raw: Vec<f32> = sdf.as_raw().clone();
    let (field, mask) = (StorageBuffer::new(&raw), StorageBuffer::new(inside));
    sdf.par_chunks_mut(4).zip(0..w * h).for_each(|(px, i)| {
        px.iter_mut().zip(0..4).for_each(|(v, c)| *v = signed_lane(field, mask, w, h, i % w, i / w, c));
    });
}

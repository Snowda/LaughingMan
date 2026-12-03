//! One path's bake on the device. The field stays resident, so only the RGBA8 atlas comes back.

use runtime::{BindGroup, ComputePipeline, DeviceBinding, DeviceBuffer, Executable, Gpu, dispatch_bound};

use super::gpu::{CORNERS_BINDING, CORRECTED, ENCODED, FIELD_BINDING, Kernels, SIGNED, correct_params_bytes, encode_params_bytes, seg_bytes};
use super::kernel::mtsdf::CorrectParams;
use super::prepare::Prepared;
use crate::error::{Context as _, Error, Result};
use core_utils::num::u32_to_usize;

const LOCAL_SIZE: u32 = 8;
const RAW_BINDING: u32 = 6;
const INSIDE_BINDING: u32 = 7;

fn resident(gpu: &Gpu, bytes: usize) -> Result<DeviceBuffer<'_>> {
    DeviceBuffer::new(gpu, u64::try_from(bytes).context("buffer size")?).context("device buffer")
}

fn uploaded<'g>(gpu: &'g Gpu, bytes: &[u8]) -> Result<DeviceBuffer<'g>> {
    let buffer: DeviceBuffer<'g> = resident(gpu, bytes.len())?;
    buffer.upload(gpu, bytes).context("upload")?;
    Ok(buffer)
}

fn word_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// Runs `pipeline` over a `size` by `size` grid with `bindings` (set 0) bound.
fn run(gpu: &Gpu, pipeline: &ComputePipeline<'_>, bindings: &[(u32, &DeviceBuffer<'_>)], push: &[u8], size: u32) -> Result<()> {
    let binds: Vec<DeviceBinding<'_>> = bindings.iter().map(|&(binding, buffer)| DeviceBinding { set: 0, binding, buffer }).collect();
    let group: BindGroup<'_> = BindGroup::new(gpu, Executable::Pipeline(pipeline), &binds).context("bind group")?;
    let groups: u32 = size.div_ceil(LOCAL_SIZE);
    dispatch_bound(gpu, Executable::Pipeline(pipeline), &group, push, [groups, groups, 1]).context("MTSDF dispatch")
}

/// The RGBA8 atlas of `prepared` at `k.width` texels, as the CPU bake gives it. `inside` and
/// `corners` hold 1 per inside and per corner-protected texel.
pub fn bake_rgba8(kernels: &Kernels<'_>, prepared: &Prepared, range: f64, inside: &[u32], corners: &[u32], k: &CorrectParams) -> Result<Vec<u8>> {
    if prepared.segs.is_empty() {
        return Err(Error::msg("no segments to dispatch"));
    }
    let (gpu, size): (&Gpu, u32) = (kernels.gpu, k.width);
    let texels: usize = u32_to_usize(size) * u32_to_usize(size);
    let segs: DeviceBuffer<'_> = uploaded(gpu, &prepared.segs.iter().flat_map(seg_bytes).collect::<Vec<u8>>())?;
    let raw: DeviceBuffer<'_> = resident(gpu, texels * ENCODED.texel_bytes)?;
    run(gpu, &kernels.encoded, &[(0, &segs), (ENCODED.binding, &raw)], &encode_params_bytes(prepared, size, range), size)?;

    let inside: DeviceBuffer<'_> = uploaded(gpu, &word_bytes(inside))?;
    let signed: DeviceBuffer<'_> = resident(gpu, texels * SIGNED.texel_bytes)?;
    let sign_push: Vec<u8> = word_bytes(&[size, size]);
    run(gpu, &kernels.sign, &[(RAW_BINDING, &raw), (INSIDE_BINDING, &inside), (SIGNED.binding, &signed)], &sign_push, size)?;

    let corners: DeviceBuffer<'_> = uploaded(gpu, &word_bytes(corners))?;
    let atlas: DeviceBuffer<'_> = resident(gpu, texels * CORRECTED.texel_bytes)?;
    let bound: [(u32, &DeviceBuffer<'_>); 4] = [(0, &segs), (FIELD_BINDING, &signed), (CORNERS_BINDING, &corners), (CORRECTED.binding, &atlas)];
    run(gpu, &kernels.correct, &bound, &correct_params_bytes(k), size)?;
    atlas.download(gpu, texels * CORRECTED.texel_bytes).context("atlas download")
}

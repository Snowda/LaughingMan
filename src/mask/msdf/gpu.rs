//! Runs the MTSDF kernel on a Vulkan device through Aspire's runtime.
//!
//! The device needs `shaderFloat64`. Its f64 `sqrt` and division need not round like the CPU, so the
//! output tracks the CPU shadow closely but not bit for bit.

use runtime::{BufferBinding, ComputePipeline, Executable, Gpu, dispatch};

use super::kernel::MTSDF;
use super::kernel::mtsdf::{CorrectParams, Seg};
use super::prepare::Prepared;
use crate::error::{Context as _, Error, Result};
use core_utils::num::u32_to_usize;

// std430 `Seg`: four 16-byte `F64Vec2` and a u32, then zero bytes to the 16-byte struct alignment.
const SEG_STRIDE: usize = 80;
const SEG_VECTORS: usize = 64;
const LOCAL_SIZE: u32 = 8;
/// Lanes per texel in the output: red, green, blue, true distance.
pub const LANES: usize = 4;

pub(super) fn seg_bytes(seg: &Seg) -> [u8; SEG_STRIDE] {
    let lanes: [f64; 8] = [seg.a.x, seg.a.y, seg.b.x, seg.b.y, seg.c.x, seg.c.y, seg.d.x, seg.d.y];
    let mut out: [u8; SEG_STRIDE] = [0; SEG_STRIDE];
    out[..SEG_VECTORS].copy_from_slice(lanes.map(f64::to_le_bytes).as_flattened());
    out[SEG_VECTORS..SEG_VECTORS + 4].copy_from_slice(&seg.kind.to_le_bytes());
    out
}

// The `Params` push block: width, height, the four group starts, the end.
fn params_bytes(prepared: &Prepared, size: u32) -> Vec<u8> {
    let b = prepared.bounds;
    [size, size, b.x, b.y, b.z, b.w, prepared.end].map(u32::to_le_bytes).as_flattened().to_vec()
}

// The `EncodeParams` push block: the f64 range, then the `Params` words.
pub(super) fn encode_params_bytes(prepared: &Prepared, size: u32, range: f64) -> Vec<u8> {
    [range.to_le_bytes().as_slice(), &params_bytes(prepared, size)].concat()
}

/// Where an entry point writes: the kernel's name, its output binding, and bytes per texel.
pub(super) struct Output {
    entry: &'static str,
    pub(super) binding: u32,
    pub(super) texel_bytes: usize,
}

const RAW: Output = Output { entry: "cs_main", binding: 1, texel_bytes: LANES * size_of::<f64>() };
pub(super) const ENCODED: Output = Output { entry: "cs_encoded", binding: 2, texel_bytes: LANES * size_of::<f32>() };
pub(super) const SIGNED: Output = Output { entry: "cs_sign", binding: 8, texel_bytes: LANES * size_of::<f32>() };
pub(super) const CORRECTED: Output = Output { entry: "cs_correct", binding: 5, texel_bytes: size_of::<u32>() };
pub(super) const FIELD_BINDING: u32 = 3;
pub(super) const CORNERS_BINDING: u32 = 4;

fn pipeline<'g>(gpu: &'g Gpu, output: &Output) -> Result<ComputePipeline<'g>> {
    ComputePipeline::new(gpu, MTSDF.spv, output.entry).with_context(|| format!("{} pipeline", output.entry))
}

/// The bake's kernels on one device, built once: each build compiles a shader.
pub struct Kernels<'g> {
    pub(super) gpu: &'g Gpu,
    pub(super) encoded: ComputePipeline<'g>,
    pub(super) sign: ComputePipeline<'g>,
    pub(super) correct: ComputePipeline<'g>,
}

impl<'g> Kernels<'g> {
    /// `None` when the device has no f64 support.
    pub fn new(gpu: &'g Gpu) -> Result<Option<Self>> {
        if !gpu.features().has_shader_float64 {
            return Ok(None);
        }
        let [encoded, sign, correct] = [&ENCODED, &SIGNED, &CORRECTED].map(|output| pipeline(gpu, output));
        Ok(Some(Self { gpu, encoded: encoded?, sign: sign?, correct: correct? }))
    }
}

// Runs `pipeline` over every texel, with the segments and `inputs` bound, and returns the output bytes.
fn run(gpu: &Gpu, pipeline: &ComputePipeline<'_>, prepared: &Prepared, size: u32, output: &Output, inputs: &[(u32, &[u8])], push: &[u8]) -> Result<Vec<u8>> {
    if prepared.segs.is_empty() {
        return Err(Error::msg("no segments to dispatch"));
    }
    let segs: Vec<u8> = prepared.segs.iter().flat_map(seg_bytes).collect();
    let texels: usize = u32_to_usize(size) * u32_to_usize(size);
    let out: Vec<u8> = vec![0; texels * output.texel_bytes];
    let groups: u32 = size.div_ceil(LOCAL_SIZE);
    let buffers: Vec<BufferBinding<'_>> = [(0, segs.as_slice())]
        .into_iter()
        .chain(inputs.iter().copied())
        .map(|(binding, data)| BufferBinding { set: 0, binding, data, needs_readback: false })
        .chain([BufferBinding { set: 0, binding: output.binding, data: &out, needs_readback: true }])
        .collect();
    let read: Vec<Option<Vec<u8>>> =
        dispatch(gpu, Executable::Pipeline(pipeline), &buffers, push, [groups, groups, 1]).context("MTSDF dispatch")?;
    read.into_iter().flatten().next().context("MTSDF readback missing")
}

// The `CorrectParams` push block: three f64, the f32 radius, then the u32 words.
pub(super) fn correct_params_bytes(k: &CorrectParams) -> Vec<u8> {
    let wide: [[u8; 8]; 3] = [k.inv_range, k.straight, k.diagonal].map(f64::to_le_bytes);
    let words: [u32; 7] = [k.width, k.height, k.white, k.yellow, k.cyan, k.magenta, k.end];
    [wide.as_flattened(), &k.radius.to_le_bytes(), words.map(u32::to_le_bytes).as_flattened()].concat()
}

/// Error correction and RGBA8 quantization of the f32 `field` (4 lanes per texel): the atlas
/// bytes, row-major RGBA. `corners` holds 1 per corner-protected texel.
pub fn correct_rgba8(kernels: &Kernels<'_>, prepared: &Prepared, field: &[f32], corners: &[u32], k: &CorrectParams) -> Result<Vec<u8>> {
    let field_bytes: Vec<u8> = field.iter().flat_map(|v| v.to_le_bytes()).collect();
    let corner_bytes: Vec<u8> = corners.iter().flat_map(|v| v.to_le_bytes()).collect();
    let inputs: [(u32, &[u8]); 2] = [(FIELD_BINDING, &field_bytes), (CORNERS_BINDING, &corner_bytes)];
    run(kernels.gpu, &kernels.correct, prepared, k.width, &CORRECTED, &inputs, &correct_params_bytes(k))
}

/// The raw distances of `prepared` on `gpu`, `LANES` per texel, row-major. `None` without f64.
pub fn generate_gpu(gpu: &Gpu, prepared: &Prepared, size: u32) -> Result<Option<Vec<f64>>> {
    if !gpu.features().has_shader_float64 {
        return Ok(None);
    }
    let bytes: Vec<u8> = run(gpu, &pipeline(gpu, &RAW)?, prepared, size, &RAW, &[], &params_bytes(prepared, size))?;
    let (words, _) = bytes.as_chunks::<8>();
    Ok(Some(words.iter().map(|w| f64::from_le_bytes(*w)).collect()))
}

/// [`generate_gpu`] encoded by `msdf::encode` on the device: half the readback.
pub fn generate_gpu_encoded(kernels: &Kernels<'_>, prepared: &Prepared, range: f64, size: u32) -> Result<Vec<f32>> {
    let push: Vec<u8> = encode_params_bytes(prepared, size, range);
    let bytes: Vec<u8> = run(kernels.gpu, &kernels.encoded, prepared, size, &ENCODED, &[], &push)?;
    let (words, _) = bytes.as_chunks::<4>();
    Ok(words.iter().map(|w| f32::from_le_bytes(*w)).collect())
}

#[cfg(test)]
mod tests {
    use super::{LANES, generate_gpu, seg_bytes};
    use crate::error::{Context as _, Result};
    use crate::mask::msdf::kernel::mtsdf::{Seg, Texel, texel};
    use crate::mask::msdf::prepare::{Prepared, prepare};
    use crate::mask::msdf::segment::{Point, Segment};
    use crate::mask::msdf::shape::{ColoredContour, Contour, Shape};
    use core_utils::num::{u32_to_usize, usize_to_f64};
    use aspire::std::{F64Vec2, StorageBuffer};
    use runtime::Gpu;

    const SIZE: u32 = 48;
    // Worst |GPU - shadow| distance, in texels, a correct device can give.
    const GPU_ABS: f64 = 1e-9;

    fn p(x: f64, y: f64) -> Point {
        Point::new(x, y)
    }

    // A line square with a quadratic and a cubic side, so all three segment kinds run.
    fn mixed_shape() -> Result<Prepared> {
        let segments: Vec<Segment> = vec![
            Segment::line(p(8.0, 8.0), p(40.0, 8.0)),
            Segment::quad(p(40.0, 8.0), p(46.0, 24.0), p(40.0, 40.0)),
            Segment::cubic(p(40.0, 40.0), p(30.0, 48.0), p(18.0, 32.0), p(8.0, 40.0)),
            Segment::line(p(8.0, 40.0), p(8.0, 8.0)),
        ];
        let shape: Shape<Contour> = Shape { contours: vec![Contour { segments }] };
        let colored: Shape<ColoredContour> = shape.edge_coloring_simple(0.03, 0);
        prepare(&colored)
    }

    fn shadow(prepared: &Prepared) -> Vec<f64> {
        let segs: StorageBuffer<'_, Seg> = StorageBuffer::new(&prepared.segs);
        let width: usize = u32_to_usize(SIZE);
        (0..width * width)
            .flat_map(|i| {
                let at: F64Vec2 = F64Vec2::new(usize_to_f64(i % width) + 0.5, usize_to_f64(i / width) + 0.5);
                let t: Texel = texel(segs, prepared.bounds, prepared.end, at);
                [t.red, t.green, t.blue, t.true_all]
            })
            .collect()
    }

    #[test]
    fn seg_bytes_follow_std430() {
        let seg: Seg = Seg {
            a: F64Vec2::new(1.0, 2.0),
            b: F64Vec2::new(3.0, 4.0),
            c: F64Vec2::new(5.0, 6.0),
            d: F64Vec2::new(7.0, 8.0),
            kind: 2,
        };
        let bytes: [u8; 80] = seg_bytes(&seg);
        let (words, _) = bytes[..64].as_chunks::<8>();
        let lanes: Vec<f64> = words.iter().map(|w| f64::from_le_bytes(*w)).collect();
        assert_eq!(lanes, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(bytes[64..68], 2u32.to_le_bytes());
        assert!(bytes[68..].iter().all(|b| *b == 0), "padding is zero");
    }

    #[test]
    fn gpu_kernel_tracks_the_cpu_shadow() -> Result<()> {
        let Some(gpu) = Gpu::new().context("Vulkan device")? else { return Ok(()) };
        let prepared: Prepared = mixed_shape()?;
        let Some(ours) = generate_gpu(&gpu, &prepared, SIZE)? else { return Ok(()) };
        let expected: Vec<f64> = shadow(&prepared);
        assert_eq!(ours.len(), u32_to_usize(SIZE * SIZE) * LANES);
        let worst: f64 = ours.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let exact: usize = ours.iter().zip(&expected).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        eprintln!("gpu vs shadow: worst {worst:e}, {exact}/{} lanes bit-equal", ours.len());
        assert!(worst < GPU_ABS, "GPU strays {worst:e} texels from the shadow");
        // A zeroed readback can pass a loose check. Real distances have both signs.
        assert!(ours.iter().any(|d| *d > 1.0) && ours.iter().any(|d| *d < -1.0), "output is not a distance field");
        Ok(())
    }
}

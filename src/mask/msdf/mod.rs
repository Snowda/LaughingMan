//! MTSDF generation forked from fdsm 0.8.0 (MIT, Kyarei), with no nalgebra dependency.
//! The per-texel distance runs as an Aspire compute shader or as its CPU shadow.

pub mod color;
mod correct;
pub mod gpu;
pub mod kernel;
pub mod prepare;
mod resident;
pub mod scanline;
pub mod segment;
pub mod shape;
mod sign;

use aspire::std::{F64Vec2, StorageBuffer};
use image::RgbaImage;
use rayon::prelude::*;

pub use self::correct::{correct_error, correct_error_gpu};
pub use self::gpu::Kernels;
pub use self::sign::{Mtsdf, correct_sign, correct_sign_inside, inside_mask};
use self::kernel::mtsdf::{Seg, Texel, texel};
use self::prepare::Prepared;
use self::scanline::FillRule;
use self::shape::{ColoredContour, Shape};
use crate::error::{Context as _, Result};
use core_utils::num::{f64_to_f32, u32_to_usize, usize_to_f64};

/// Where the MTSDF kernel runs.
#[derive(Clone, Copy)]
pub enum Generator<'g> {
    /// The kernel's CPU shadow, parallel over rows: bit-equal to fdsm.
    Cpu,
    /// The compute shaders, on a device with `shaderFloat64`.
    Gpu(&'g Kernels<'g>),
}

/// The encoded MTSDF of `prepared` on `generator`.
pub fn generate(generator: Generator<'_>, prepared: &Prepared, range: f64, size: u32) -> Result<Vec<f32>> {
    match generator {
        Generator::Cpu => Ok(generate_cpu(prepared, range, size)),
        Generator::Gpu(kernels) => gpu::generate_gpu_encoded(kernels, prepared, range, size),
    }
}

/// The CPU bake of one path (generate, `correct_sign`, `correct_error`, RGBA8) on the device, with
/// the field resident throughout: the `size` by `size` atlas.
pub fn bake_gpu(kernels: &Kernels<'_>, shape: &Shape<ColoredContour>, prepared: &Prepared, range: f64, size: u32, fill: FillRule) -> Result<RgbaImage> {
    let params: kernel::mtsdf::CorrectParams = correct::kernel_params(prepared, range, size, size);
    let inside: Vec<u32> = inside_mask(&prepared.segs, size, size, fill);
    let corners: Vec<u32> = correct::corner_flags(shape, size, size);
    let atlas: Vec<u8> = resident::bake_rgba8(kernels, prepared, range, &inside, &corners, &params)?;
    RgbaImage::from_raw(size, size, atlas).context("atlas size")
}

/// Maps a signed distance to `[0, 1]`: 0.5 on the edge, `range` texels across.
#[must_use]
pub fn encode(sd: f64, range: f64) -> f32 {
    f64_to_f32((sd / range + 0.5).clamp(0.0, 1.0))
}

/// The raw MTSDF of `prepared` (RGB pseudo-distances, A true distance), on the CPU shadow of the
/// kernel, parallel over rows.
#[must_use]
pub fn generate_cpu(prepared: &Prepared, range: f64, size: u32) -> Vec<f32> {
    let width: usize = u32_to_usize(size);
    let mut data: Vec<f32> = vec![0.0; width * width * 4];
    let segs: StorageBuffer<'_, Seg> = StorageBuffer::new(&prepared.segs);
    data.par_chunks_mut(width * 4).enumerate().for_each(|(y, row)| {
        row.as_chunks_mut::<4>().0.iter_mut().enumerate().for_each(|(x, out)| {
            let p: F64Vec2 = F64Vec2::new(usize_to_f64(x) + 0.5, usize_to_f64(y) + 0.5);
            let t: Texel = texel(segs, prepared.bounds, prepared.end, p);
            *out = [t.red, t.green, t.blue, t.true_all].map(|sd| encode(sd, range));
        });
    });
    data
}

// Goldens: FNV-1a hashes of fdsm 0.8.0's output on the same input, taken when the fork matched it at
// every stage (and the gitignored logo layers too). They replace fdsm as the oracle.
#[cfg(test)]
mod tests {
    use aspire::std::{F64Vec2, StorageBuffer};
    use image::ImageBuffer;

    use super::kernel::mtsdf::{Seg, Texel, texel};
    use super::prepare::{Prepared, prepare};
    use super::scanline::FillRule;
    use super::segment::Affine;
    use super::shape::{ColoredContour, Contour, Shape};
    use super::{Generator, Kernels, Mtsdf, correct_error, correct_sign, correct_sign_inside, generate};
    use crate::error::{Context as _, Result};
    use runtime::Gpu;
    use crate::mask::bake::{fit_params, to_rgba8};
    use crate::mask::{Fill, shape_from_svg, svg_fill_rule};
    use core_utils::num::{u32_to_usize, usize_to_f64};

    const SIN_ALPHA: f64 = 0.03;
    const SEED: u64 = 0;

    const CIRCLE: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="40" fill="#000"/></svg>"##;
    const DONUT: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M10 10 H90 V90 H10 Z M35 35 V65 H65 V35 Z" fill="#000"/></svg>"##;
    const BLOB: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M20 50 C20 20 80 20 80 50 C80 80 20 80 20 50 Z" fill="#000"/></svg>"##;
    const TWO_SQUARES: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M10 10 H60 V60 H10 Z" fill="#000"/><path d="M40 40 H90 V90 H40 Z" fill="#000"/></svg>"##;
    // One corner and two quadratics: the teardrop split, quadratic distance and `cbrt`.
    const QUAD_TEARDROP: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M50 10 Q90 90 50 90 Q10 90 50 10 Z" fill="#000"/></svg>"##;
    // One corner and four cubics: the 3+ segment teardrop.
    const CUBIC_TEARDROP: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M50 8 C70 30 85 45 85 62 C85 80 70 92 50 92 C30 92 15 80 15 62 C15 45 30 30 50 8 Z" fill="#000"/></svg>"##;
    // Quadratics with corners: the multi-corner spline colors over quadratics.
    const QUAD_STAR: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M50 5 Q60 40 95 50 Q60 60 50 95 Q40 60 5 50 Q40 40 50 5 Z" fill="#000"/></svg>"##;
    // An even-odd hole: sign correction under the odd fill rule.
    const EVENODD_DONUT: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M10 10 H90 V90 H10 Z M35 35 H65 V65 H35 Z" fill="#000" fill-rule="evenodd"/></svg>"##;

    /// fdsm's hashes for one shape: the f32 field after each bake stage at 64 texels, range 6, the
    /// RGBA8 atlas, and the f64 distances at 48 texels (`None` where `cbrt` differs, see below).
    struct Golden {
        name: &'static str,
        svg: &'static [u8],
        generated: u64,
        signed: u64,
        corrected: u64,
        atlas: u64,
        distances: Option<u64>,
    }

    const GOLDENS: [Golden; 8] = [
        Golden { name: "circle", svg: CIRCLE, generated: 0xfeff_db95_8fe9_942d, signed: 0x7324_882c_9210_4a2d, corrected: 0x7324_882c_9210_4a2d, atlas: 0x248e_e48d_53b4_d1f5, distances: Some(0x4791_2aae_c37c_49a9) },
        Golden { name: "donut", svg: DONUT, generated: 0x885d_40e0_b770_b2dd, signed: 0x2b85_ec03_f5b0_e755, corrected: 0x2b85_ec03_f5b0_e755, atlas: 0xce40_c2ef_1c25_04a5, distances: Some(0x1f71_e6be_94c9_872c) },
        Golden { name: "blob", svg: BLOB, generated: 0x51c2_cd4a_da4f_63a5, signed: 0x229d_1789_81b9_6d65, corrected: 0x229d_1789_81b9_6d65, atlas: 0x6866_98e8_7d49_8705, distances: Some(0x95d7_b891_6278_0a04) },
        Golden { name: "two squares", svg: TWO_SQUARES, generated: 0xcaea_9c5b_8562_3a0d, signed: 0x61b2_9101_92f3_a985, corrected: 0xe852_a777_c57d_ea99, atlas: 0xff04_cde1_0ca3_d221, distances: Some(0xd714_a7e5_bd78_c14c) },
        Golden { name: "quad teardrop", svg: QUAD_TEARDROP, generated: 0x60a1_48fd_17bf_d06d, signed: 0x023c_0c8a_67c1_6ab5, corrected: 0x023c_0c8a_67c1_6ab5, atlas: 0xeea6_6b17_950a_e38b, distances: None },
        Golden { name: "cubic teardrop", svg: CUBIC_TEARDROP, generated: 0x7fd7_a730_cbb9_d159, signed: 0xc0ae_3b2a_26f1_f389, corrected: 0xc0ae_3b2a_26f1_f389, atlas: 0x58c1_b8b4_7667_38db, distances: Some(0x5d89_86f8_3eed_2289) },
        Golden { name: "quad star", svg: QUAD_STAR, generated: 0x59de_32af_cf2d_fabd, signed: 0x0ff0_60bc_3064_359d, corrected: 0x8979_253c_3cd9_6f6d, atlas: 0x1f41_000a_826c_0129, distances: None },
        Golden { name: "evenodd donut", svg: EVENODD_DONUT, generated: 0x1f59_3aec_e448_efa5, signed: 0x5e6f_aaff_8145_934d, corrected: 0x5e6f_aaff_8145_934d, atlas: 0x5fb8_3439_f51f_1e7d, distances: Some(0xf3ea_628e_5f99_b4d4) },
    ];

    fn fnv(bytes: impl Iterator<Item = u8>) -> u64 {
        bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
    }

    fn hash_f32(data: &[f32]) -> u64 {
        fnv(data.iter().flat_map(|v| v.to_bits().to_le_bytes()))
    }

    fn canonical(v: f64) -> u64 {
        if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() }
    }

    fn colored(svg: &[u8], size: u32, range: f64) -> Result<(Shape<ColoredContour>, Prepared)> {
        let mut shape: Shape<Contour> = shape_from_svg(svg).context("parse")?;
        let (scale, tx, ty) = fit_params(&shape, size, range).context("fit")?;
        shape.transform(&Affine::scale_translate(scale, tx, ty));
        let colored: Shape<ColoredContour> = shape.edge_coloring_simple(SIN_ALPHA, SEED);
        let prepared: Prepared = prepare(&colored)?;
        Ok((colored, prepared))
    }

    /// Stage hashes `[generated, signed, corrected, atlas]` and the lanes sign and error correction changed.
    fn bake_stages(svg: &[u8], generator: Generator<'_>) -> Result<([u64; 4], usize, usize)> {
        const SIZE: u32 = 64;
        const RANGE: f64 = 6.0;
        let (shape, prepared) = colored(svg, SIZE, RANGE)?;
        let rule: FillRule = match svg_fill_rule(svg) {
            Fill::Nonzero => FillRule::Nonzero,
            Fill::EvenOdd => FillRule::Odd,
        };
        let mut sdf: Mtsdf = ImageBuffer::from_raw(SIZE, SIZE, generate(generator, &prepared, RANGE, SIZE)?).context("buffer size")?;
        let raw: Mtsdf = sdf.clone();
        correct_sign(&mut sdf, &prepared.segs, rule);
        let signed: Mtsdf = sdf.clone();
        correct_error(&mut sdf, &shape, &prepared, RANGE);
        let changed = |a: &Mtsdf, b: &Mtsdf| a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let hashes: [u64; 4] = [hash_f32(&raw), hash_f32(&signed), hash_f32(&sdf), fnv(to_rgba8(&sdf).as_raw().iter().copied())];
        Ok((hashes, changed(&raw, &signed), changed(&signed, &sdf)))
    }

    // The full bake, every stage, every lane: equal to fdsm's on every shape.
    #[test]
    fn bake_stages_equal_the_fdsm_goldens() -> Result<()> {
        let (mut sign_changed, mut error_changed): (usize, usize) = (0, 0);
        let failed: Vec<&str> = GOLDENS
            .iter()
            .map(|g| -> Result<Option<&str>> {
                let (hashes, signed, corrected) = bake_stages(g.svg, Generator::Cpu).with_context(|| g.name)?;
                sign_changed += signed;
                error_changed += corrected;
                let want: [u64; 4] = [g.generated, g.signed, g.corrected, g.atlas];
                Ok((hashes != want).then(|| {
                    eprintln!("{}: got {hashes:x?}, fdsm {want:x?}", g.name);
                    g.name
                }))
            })
            .collect::<Result<Vec<Option<&str>>>>()?
            .into_iter()
            .flatten()
            .collect();
        assert!(failed.is_empty(), "differ from fdsm: {failed:?}");
        // Equal hashes prove nothing if a stage did nothing.
        assert!(sign_changed > 0, "sign correction changed no lane on any shape");
        assert!(error_changed > 0, "error correction changed no lane on any shape");
        Ok(())
    }

    // A Vulkan device with f64 shaders, or `None` to skip a GPU test.
    fn f64_gpu() -> Result<Option<Gpu>> {
        let gpu: Option<Gpu> = Gpu::new().context("Vulkan device")?.filter(|g| g.features().has_shader_float64);
        if gpu.is_none() {
            eprintln!("skipped: no Vulkan device with shaderFloat64");
        }
        Ok(gpu)
    }

    // The GPU bake, f32 field encoded on the device, equals fdsm at every stage on every shape.
    #[test]
    fn gpu_bake_stages_equal_the_fdsm_goldens() -> Result<()> {
        let Some(gpu) = f64_gpu()? else { return Ok(()) };
        let kernels: Kernels<'_> = Kernels::new(&gpu)?.context("f64 kernels")?;
        let failed: Vec<&str> = GOLDENS
            .iter()
            .map(|g| -> Result<Option<&str>> {
                let (hashes, _, _) = bake_stages(g.svg, Generator::Gpu(&kernels)).with_context(|| g.name)?;
                let want: [u64; 4] = [g.generated, g.signed, g.corrected, g.atlas];
                let stages: usize = hashes.iter().zip(want).filter(|(a, b)| **a == *b).count();
                eprintln!("{}: {stages}/4 stage hashes equal fdsm", g.name);
                Ok((hashes != want).then_some(g.name))
            })
            .collect::<Result<Vec<Option<&str>>>>()?
            .into_iter()
            .flatten()
            .collect();
        assert!(failed.is_empty(), "GPU bake differs from fdsm: {failed:?}");
        Ok(())
    }

    // The shader's encode, run as its CPU shadow, is the CPU encode: same clamp, same f32 rounding.
    #[test]
    fn kernel_encode_equals_the_cpu_encode() {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let random = std::iter::repeat_with(|| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            f64::from_bits(state)
        });
        let specials: [f64; 9] = [0.0, -0.0, 4.0, -4.0, 1e-300, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 3.000_000_1];
        let checked: usize = specials
            .into_iter()
            .chain(random.take(100_000))
            .flat_map(|sd| [6.0, 8.0].map(|range| (sd, range)))
            .map(|(sd, range)| {
                let (cpu, kernel) = (super::encode(sd, range), super::kernel::mtsdf::encode(sd, range));
                assert_eq!(cpu.to_bits(), kernel.to_bits(), "encode({sd:e}, {range}): {cpu} vs {kernel}");
            })
            .count();
        assert_eq!(checked, 200_018, "every sample is checked");
    }

    const CORRECT_SIZE: u32 = 64;
    const CORRECT_RANGE: f64 = 6.0;

    // A golden shape's sign-corrected field (the corrector's input), with its shape and segments.
    fn signed_field(svg: &[u8]) -> Result<(Mtsdf, Shape<ColoredContour>, Prepared)> {
        let (shape, prepared) = colored(svg, CORRECT_SIZE, CORRECT_RANGE)?;
        let data: Vec<f32> = generate(Generator::Cpu, &prepared, CORRECT_RANGE, CORRECT_SIZE)?;
        let mut sdf: Mtsdf = ImageBuffer::from_raw(CORRECT_SIZE, CORRECT_SIZE, data).context("buffer size")?;
        let rule: FillRule = if svg_fill_rule(svg) == Fill::EvenOdd { FillRule::Odd } else { FillRule::Nonzero };
        correct_sign(&mut sdf, &prepared.segs, rule);
        Ok((sdf, shape, prepared))
    }

    // The oracle: `correct_error` then `to_rgba8`, as the CPU bake does.
    fn cpu_corrected(sdf: &Mtsdf, shape: &Shape<ColoredContour>, prepared: &Prepared) -> Vec<u8> {
        let mut fixed: Mtsdf = sdf.clone();
        correct_error(&mut fixed, shape, prepared, CORRECT_RANGE);
        to_rgba8(&fixed).into_raw()
    }

    // Compares a corrector against the oracle on every golden shape. Returns the texels correction changed.
    fn check_corrector(corrector: impl Fn(&Mtsdf, &Shape<ColoredContour>, &Prepared) -> Result<Vec<u8>>) -> Result<usize> {
        GOLDENS.iter().try_fold(0, |changed, g| {
            let (sdf, shape, prepared) = signed_field(g.svg).with_context(|| g.name)?;
            let want: Vec<u8> = cpu_corrected(&sdf, &shape, &prepared);
            let got: Vec<u8> = corrector(&sdf, &shape, &prepared).with_context(|| g.name)?;
            let differ: usize = want.as_chunks::<4>().0.iter().zip(got.as_chunks::<4>().0).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "{}: {differ} texels differ from correct_error", g.name);
            assert_eq!(fnv(got.iter().copied()), g.atlas, "{}: atlas differs from fdsm", g.name);
            let raw: Vec<u8> = to_rgba8(&sdf).into_raw();
            Ok(changed + raw.as_chunks::<4>().0.iter().zip(got.as_chunks::<4>().0).filter(|(a, b)| a != b).count())
        })
    }

    // The port on the device: equal to `correct_error` and fdsm on every shape.
    #[test]
    fn gpu_corrector_equals_correct_error() -> Result<()> {
        let Some(gpu) = f64_gpu()? else { return Ok(()) };
        let kernels: Kernels<'_> = Kernels::new(&gpu)?.context("f64 kernels")?;
        let changed: usize = check_corrector(|sdf, shape, prepared| {
            Ok(super::correct_error_gpu(&kernels, sdf, shape, prepared, CORRECT_RANGE)?.into_raw())
        })?;
        assert!(changed > 0, "correction changed no texel, so equality proves nothing");
        Ok(())
    }

    fn bits(lanes: &[f32]) -> Vec<u32> {
        lanes.iter().map(|v| v.to_bits()).collect()
    }

    // A median on 0.5 follows its four neighbors: all outside but above 0.5, so it flips.
    #[test]
    fn sign_on_the_edge_follows_its_neighbors() -> Result<()> {
        let mut data: Vec<f32> = [0.9f32, 0.8, 0.7, 0.4].repeat(9);
        data[16..20].copy_from_slice(&[0.2, 0.5, 0.9, 0.4]);
        let raw: Mtsdf = ImageBuffer::from_raw(3, 3, data).context("buffer size")?;
        let inside: [u32; 9] = [1, 0, 1, 0, 0, 0, 1, 0, 1];
        let mut got: Mtsdf = raw;
        correct_sign_inside(&mut got, &inside);
        assert_eq!(bits(&got.as_raw()[16..20]), bits(&[1.0 - 0.2, 0.5, 1.0 - 0.9, 0.4]), "the center flips its RGB, not alpha");
        Ok(())
    }

    // The resident GPU bake equals the CPU bake and fdsm's atlas on every shape.
    #[test]
    fn gpu_bake_equals_the_cpu_bake() -> Result<()> {
        let Some(gpu) = f64_gpu()? else { return Ok(()) };
        let kernels: Kernels<'_> = Kernels::new(&gpu)?.context("f64 kernels")?;
        GOLDENS.iter().try_for_each(|g| -> Result<()> {
            let (sdf, shape, prepared) = signed_field(g.svg)?;
            let rule: FillRule = if svg_fill_rule(g.svg) == Fill::EvenOdd { FillRule::Odd } else { FillRule::Nonzero };
            let got: Vec<u8> = super::bake_gpu(&kernels, &shape, &prepared, CORRECT_RANGE, CORRECT_SIZE, rule)?.into_raw();
            assert_eq!(got, cpu_corrected(&sdf, &shape, &prepared), "{}: GPU bake differs from the CPU", g.name);
            assert_eq!(fnv(got.iter().copied()), g.atlas, "{}: atlas differs from fdsm", g.name);
            Ok(())
        })
    }

    #[test]
    fn kernel_improve_ratio_is_ten_ninths() {
        assert_eq!(super::kernel::mtsdf::MIN_IMPROVE_RATIO.to_bits(), (10.0f64 / 9.0).to_bits(), "10/9 as the CPU computes it");
    }

    // The device's f64 → f32 rounding, isolated: encoded on the GPU vs the GPU's f64 lanes encoded here.
    #[test]
    fn gpu_encoding_equals_cpu_encoding_of_the_gpu_distances() -> Result<()> {
        const SIZE: u32 = 64;
        const RANGE: f64 = 6.0;
        let Some(gpu) = f64_gpu()? else { return Ok(()) };
        let (_, prepared) = colored(BLOB, SIZE, RANGE)?;
        let raw: Vec<f64> = super::gpu::generate_gpu(&gpu, &prepared, SIZE)?.context("f64 lanes")?;
        let kernels: Kernels<'_> = Kernels::new(&gpu)?.context("f64 kernels")?;
        let encoded: Vec<f32> = super::gpu::generate_gpu_encoded(&kernels, &prepared, RANGE, SIZE)?;
        assert_eq!(encoded.len(), raw.len(), "one f32 per f64 lane");
        let differ: usize = raw.iter().zip(&encoded).filter(|(d, e)| super::encode(**d, RANGE).to_bits() != e.to_bits()).count();
        eprintln!("device encode: {differ}/{} lanes differ from the CPU encode", raw.len());
        assert_eq!(differ, 0, "the device rounds or clamps differently");
        // Both sides of the edge, and a clamped lane, so the check is not over a constant field.
        assert!(encoded.iter().any(|e| *e > 0.5) && encoded.iter().any(|e| *e < 0.5), "field crosses the edge");
        let clamped: [u32; 2] = [0.0f32.to_bits(), 1.0f32.to_bits()];
        assert!(encoded.iter().any(|e| clamped.contains(&e.to_bits())), "some lane clamps");
        Ok(())
    }

    // The shadow's f64 distances (RGB, all pseudo, all true) at texel centers and off-grid points.
    fn distance_hash(svg: &[u8]) -> Result<u64> {
        const SIZE: u32 = 48;
        let (_, prepared) = colored(svg, SIZE, 6.0)?;
        let segs: StorageBuffer<'_, Seg> = StorageBuffer::new(&prepared.segs);
        let width: usize = u32_to_usize(SIZE);
        let lanes = (0..width * width).flat_map(|i| {
            let (x, y) = (usize_to_f64(i % width), usize_to_f64(i / width));
            [(0.5, 0.5), (0.25, 0.75)].into_iter().flat_map(move |(dx, dy)| {
                let t: Texel = texel(segs, prepared.bounds, prepared.end, F64Vec2::new(x + dx, y + dy));
                [t.red, t.green, t.blue, t.all, t.true_all].map(canonical)
            })
        });
        Ok(fnv(lanes.flat_map(u64::to_le_bytes)))
    }

    // Lines and cubics never reach `cbrt`, so the shadow equals fdsm in f64 too. Quadratics reach it,
    // where Aspire's musl `cbrt` and the platform's differ (measured: <= 1.1e-14 texels).
    #[test]
    fn shadow_distances_equal_the_fdsm_goldens_without_quadratics() -> Result<()> {
        let checked: usize = GOLDENS
            .iter()
            .filter_map(|g| g.distances.map(|want| (g, want)))
            .map(|(g, want)| {
                let got: u64 = distance_hash(g.svg)?;
                assert_eq!(got, want, "{}: shadow distances differ from fdsm", g.name);
                Ok(())
            })
            .collect::<Result<Vec<()>>>()?
            .len();
        assert_eq!(checked, 6, "every shape without quadratics is checked");
        Ok(())
    }

    // Analytic invariant: the true distance to a circle is `±(R - |p - c|)`, one sign for the whole
    // image (the contour direction sets it). The SVG circle is four cubics within ~0.03% of R.
    #[test]
    fn true_distance_of_a_circle_matches_the_analytic_value() -> Result<()> {
        circle_true_distance(Generator::Cpu)
    }

    #[test]
    fn gpu_true_distance_of_a_circle_matches_the_analytic_value() -> Result<()> {
        let Some(gpu) = f64_gpu()? else { return Ok(()) };
        circle_true_distance(Generator::Gpu(&Kernels::new(&gpu)?.context("f64 kernels")?))
    }

    fn circle_true_distance(generator: Generator<'_>) -> Result<()> {
        const SIZE: u32 = 64;
        const RANGE: f64 = 6.0;
        let (_, prepared) = colored(CIRCLE, SIZE, RANGE)?;
        let (scale, tx, ty) = fit_params(&shape_from_svg(CIRCLE)?, SIZE, RANGE)?;
        let (cx, cy, r) = (50.0 * scale + tx, 50.0 * scale + ty, 40.0 * scale);
        let width: usize = u32_to_usize(SIZE);
        let mut sign: Option<f64> = None;
        let data: Vec<f32> = generate(generator, &prepared, RANGE, SIZE)?;
        let checked: usize = data
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, texel)| {
                let (x, y) = (usize_to_f64(i % width) + 0.5, usize_to_f64(i / width) + 0.5);
                let analytic: f64 = r - (x - cx).hypot(y - cy);
                (analytic.abs() > 0.5 && analytic.abs() < RANGE / 2.0 - 0.5).then(|| {
                    let decoded: f64 = (f64::from(texel[3]) - 0.5) * RANGE;
                    let s: f64 = *sign.get_or_insert(decoded.signum() * analytic.signum());
                    assert!((decoded - s * analytic).abs() < 0.02, "texel ({x}, {y}): alpha {decoded} vs ±{analytic}");
                })
            })
            .count();
        assert!(checked > 100, "only {checked} texels near the edge");
        Ok(())
    }

}

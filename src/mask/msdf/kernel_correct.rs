// Error correction (fdsm `correct_error`), one texel per invocation, spliced into `kernel::mtsdf`
// by `include!`. Every pass reads the unchanged field and sets only the flags of its own texel, so one
// invocation runs them all: edge protection as a gather over the pairs the texel is in, the
// field test, the exact-distance test, then the median. f32 `/` goes through f64: the device need
// not round an f32 quotient correctly, but the f64 quotient rounds to the correct f32.

/// The corrector's inputs. The spans and radius come from the CPU, so they are the CPU's bits.
pub struct CorrectParams {
    pub inv_range: f64,
    pub straight: f64,
    pub diagonal: f64,
    pub radius: f32,
    pub width: u32,
    pub height: u32,
    pub white: u32,
    pub yellow: u32,
    pub cyan: u32,
    pub magenta: u32,
    pub end: u32,
}

/// One artifact test: its span and protection, and for the exact test (`exact` 1) the probe.
pub struct Judge {
    pub span: f64,
    pub protected: u32,
    pub exact: u32,
    pub dir: F64Vec2,
    pub at: F64Vec2,
    pub msd: F32Vec3,
}

/// One artifact probe of a texel: the range-test flags at `t` along `dir`. Zero flags: no artifact.
pub struct Probe {
    pub flags: u32,
    pub t: f64,
    pub dir: F64Vec2,
}

// The 4 straight neighbors take 3 probes each, one per channel. The 4 diagonal ones take 6.
pub const STRAIGHT_PROBES: u32 = 12u32;
pub const PROBES: u32 = 36u32;

pub const CANDIDATE: u32 = 1u32;
pub const ARTIFACT: u32 = 2u32;
pub const ARTIFACT_T_EPSILON: f32 = 0.01f32;
pub const MIN_IMPROVE_RATIO: f64 = 1.1111111111111112f64;

pub fn min32(x: f32, y: f32) -> f32 {
    if x < y {
        return x;
    }
    return y;
}

pub fn max32(x: f32, y: f32) -> f32 {
    if x > y {
        return x;
    }
    return y;
}

// The median of three in fdsm's comparison order: `max(min(r, g), min(max(r, g), b))`.
pub fn median32(c: F32Vec3) -> f32 {
    return max32(min32(c.x, c.y), min32(max32(c.x, c.y), c.z));
}

pub fn median64(r: f64, g: f64, b: f64) -> f64 {
    let mut lo: f64 = g;
    if r < g {
        lo = r;
    }
    let mut hi: f64 = g;
    if r > g {
        hi = r;
    }
    let mut upper: f64 = b;
    if hi < b {
        upper = hi;
    }
    if lo > upper {
        return lo;
    }
    return upper;
}

// The correctly rounded f32 quotient: f64 has more than 2 × 24 + 2 bits, so one more rounding is exact.
pub fn div32(a: f32, b: f32) -> f32 {
    return ((a as f64) / (b as f64)) as f32;
}

pub fn mix32(a: f32, b: f32, t: f32) -> f32 {
    return a * (1.0f32 - t) + b * t;
}

pub fn mix3(a: F32Vec3, b: F32Vec3, t: f32) -> F32Vec3 {
    return F32Vec3::new(mix32(a.x, b.x, t), mix32(a.y, b.y, t), mix32(a.z, b.z, t));
}

pub fn mix64(a: f64, b: f64, t: f64) -> f64 {
    return a * (1.0f64 - t) + b * t;
}

pub fn rgb_at(field: &[f32], width: u32, x: u32, y: u32) -> F32Vec3 {
    let i: u32 = (y * width + x) * 4u32;
    return F32Vec3::new(field[i], field[i + 1u32], field[i + 2u32]);
}

// `float_to_int::<u32>(v).min(size - 1)` for an integral `v`: negative and NaN give 0.
pub fn clamp_index(v: f64, size: u32) -> u32 {
    let mut i: u32 = 0u32;
    if v > 0.0f64 {
        i = v as u32;
    }
    if i > size - 1u32 {
        i = size - 1u32;
    }
    return i;
}

// Bilinear sample of the field (fdsm's checker), RGB only.
pub fn sample_bilinear(field: &[f32], width: u32, height: u32, p: F64Vec2) -> F32Vec3 {
    let x1: f64 = (p.x - 0.5f64).floor();
    let y1: f64 = (p.y - 0.5f64).floor();
    let wx: f64 = p.x - x1 - 0.5f64;
    let wy: f64 = p.y - y1 - 0.5f64;
    let xa: u32 = clamp_index(x1, width);
    let ya: u32 = clamp_index(y1, height);
    let xb: u32 = clamp_index(x1 + 1.0f64, width);
    let yb: u32 = clamp_index(y1 + 1.0f64, height);
    let ll: F32Vec3 = rgb_at(field, width, xa, ya);
    let ul: F32Vec3 = rgb_at(field, width, xb, ya);
    let lu: F32Vec3 = rgb_at(field, width, xa, yb);
    let uu: F32Vec3 = rgb_at(field, width, xb, yb);
    return F32Vec3::new(
        mix64(mix64(ll.x as f64, ul.x as f64, wx), mix64(lu.x as f64, uu.x as f64, wx), wy) as f32,
        mix64(mix64(ll.y as f64, ul.y as f64, wx), mix64(lu.y as f64, uu.y as f64, wx), wy) as f32,
        mix64(mix64(ll.z as f64, ul.z as f64, wx), mix64(lu.z as f64, uu.z as f64, wx), wy) as f32,
    );
}

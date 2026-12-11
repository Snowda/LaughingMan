// Probe `n` of [`is_texel_artifact`]: 12 straight, then 24 diagonal.
pub fn probe(field: &[f32], k: CorrectParams, j: Judge, x: u32, y: u32, n: u32) -> Probe {
    if n < STRAIGHT_PROBES {
        return straight_probe(field, k, j, x, y, n);
    }
    return diagonal_probe_at(field, k, j, x, y, n);
}

// msdfgen `findErrors` for one texel, field test (pass 0) then exact test (pass 1), in one loop. The
// driver inlines each call site of `texel`, and 72 of them took minutes to compile.
pub fn is_texel_artifact(segs: &[Seg], field: &[f32], k: CorrectParams, by_field: Judge, x: u32, y: u32) -> bool {
    let mut hit: bool = false;
    for i in 0u32..(2u32 * PROBES) {
        if !hit {
            let pass: u32 = i / PROBES;
            let j: Judge = Judge { span: 0.0f64, protected: by_field.protected | pass, exact: pass, dir: by_field.dir, at: by_field.at, msd: by_field.msd };
            hit = is_probe_artifact(segs, field, k, j, probe(field, k, j, x, y, i % PROBES));
        }
    }
    return hit;
}

// [`edge_between`], one channel: `ach`, `bch` are that channel of `a` and `b`.
pub fn edge_channel(a: F32Vec3, b: F32Vec3, ach: f32, bch: f32, which: u32) -> u32 {
    let t: f32 = div32(ach - 0.5f32, ach - bch);
    if !(t > 0.0f32 && t < 1.0f32) {
        return 0u32;
    }
    let c: F32Vec3 = mix3(a, b, t);
    let mut cch: f32 = c.z;
    if which == 1u32 {
        cch = c.x;
    }
    if which == 2u32 {
        cch = c.y;
    }
    if median32(c) == cch {
        return which;
    }
    return 0u32;
}

// msdfgen `edgeBetweenTexels`: the color bits (red 1, green 2, blue 4) of the edge between `a` and `b`.
pub fn edge_between(a: F32Vec3, b: F32Vec3) -> u32 {
    return edge_channel(a, b, a.x, b.x, 1u32) | edge_channel(a, b, a.y, b.y, 2u32) | edge_channel(a, b, a.z, b.z, 4u32);
}

// msdfgen `protectExtremeChannels` of one pair, for the texel at `a` (`own_is_a`) or at `b` of the ordered pair.
pub fn does_pair_protect(field: &[f32], k: CorrectParams, ax: u32, ay: u32, bx: u32, by: u32, own_is_a: bool) -> bool {
    let ca: F32Vec3 = rgb_at(field, k.width, ax, ay);
    let cb: F32Vec3 = rgb_at(field, k.width, bx, by);
    let ma: f32 = median32(ca);
    let mb: f32 = median32(cb);
    if !((ma - 0.5f32).abs() + (mb - 0.5f32).abs() < k.radius) {
        return false;
    }
    let mask: u32 = edge_between(ca, cb);
    let mut msd: F32Vec3 = cb;
    let mut m: f32 = mb;
    if own_is_a {
        msd = ca;
        m = ma;
    }
    return ((mask & 1u32) != 0u32 && !(msd.x == m)) || ((mask & 2u32) != 0u32 && !(msd.y == m)) || ((mask & 4u32) != 0u32 && !(msd.z == m));
}

// The coordinate `d` steps from `v` (0: -1, 1: 0, 2: +1), or `size` when that is off the field.
pub fn step(v: u32, d: u32, size: u32) -> u32 {
    if d == 0u32 && v == 0u32 {
        return size;
    }
    if d == 2u32 && v + 1u32 >= size {
        return size;
    }
    return v + d - 1u32;
}

// msdfgen `protectEdges` gathered: whether any of the 8 pairs the texel is in protects it.
// Pairs `2p` hold the texel as `a`, its neighbor at offset `p` as `b`. Pairs `2p + 1` are mirrored.
pub fn is_edge_protected(field: &[f32], k: CorrectParams, x: u32, y: u32) -> bool {
    let mut hit: bool = false;
    for n in 0u32..8u32 {
        // Offset `p` in steps: right, up, up-right, up-left.
        let p: u32 = n / 2u32;
        let own_is_a: bool = n % 2u32 == 0u32;
        let mut dx: u32 = 2u32;
        if p == 1u32 {
            dx = 1u32;
        }
        if p == 3u32 {
            dx = 0u32;
        }
        let mut dy: u32 = 2u32;
        if p == 0u32 {
            dy = 1u32;
        }
        if !own_is_a {
            dx = 2u32 - dx;
            dy = 2u32 - dy;
        }
        let nx: u32 = step(x, dx, k.width);
        let ny: u32 = step(y, dy, k.height);
        if !hit && nx < k.width && ny < k.height {
            if own_is_a {
                hit = does_pair_protect(field, k, x, y, nx, ny, true);
            } else {
                hit = does_pair_protect(field, k, nx, ny, x, y, false);
            }
        }
    }
    return hit;
}

// `f32::round` (half away from zero) of `clamp(v, 0, 1) * 255`, as `bake::to_rgba8` quantizes. NaN gives 0.
pub fn to_u8(v: f32) -> u32 {
    let mut c: f32 = v;
    if c < 0.0f32 {
        c = 0.0f32;
    }
    if c > 1.0f32 {
        c = 1.0f32;
    }
    let s: f32 = c * 255.0f32;
    if !(s >= 0.0f32) {
        return 0u32;
    }
    let f: f32 = s.floor();
    if s - f >= 0.5f32 {
        return (f as u32) + 1u32;
    }
    return f as u32;
}

pub fn pack_rgba8(r: f32, g: f32, b: f32, a: f32) -> u32 {
    return to_u8(r) | (to_u8(g) << 8u32) | (to_u8(b) << 16u32) | (to_u8(a) << 24u32);
}

/// Whether error correction sets texel (x, y) to its median. `corners` holds 1 per corner-protected texel.
pub fn has_texel_error(segs: &[Seg], field: &[f32], corners: &[u32], k: CorrectParams, x: u32, y: u32) -> bool {
    let mut protected: u32 = corners[y * k.width + x];
    if is_edge_protected(field, k, x, y) {
        protected = 1u32;
    }
    let at: F64Vec2 = F64Vec2::new(f64::from(x) + 0.5f64, f64::from(y) + 0.5f64);
    let none: F64Vec2 = F64Vec2::new(0.0f64, 0.0f64);
    let by_field: Judge = Judge { span: 0.0f64, protected: protected, exact: 0u32, dir: none, at: at, msd: rgb_at(field, k.width, x, y) };
    return is_texel_artifact(segs, field, k, by_field, x, y);
}

/// The corrected texel (x, y) as packed RGBA8.
pub fn corrected_texel(segs: &[Seg], field: &[f32], corners: &[u32], k: CorrectParams, x: u32, y: u32) -> u32 {
    let msd: F32Vec3 = rgb_at(field, k.width, x, y);
    let alpha: f32 = field[(y * k.width + x) * 4u32 + 3u32];
    if has_texel_error(segs, field, corners, k, x, y) {
        let m: f32 = median32(msd);
        return pack_rgba8(m, m, m, alpha);
    }
    return pack_rgba8(msd.x, msd.y, msd.z, alpha);
}

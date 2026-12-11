// `scanline::roots::solve_quadratic`, NaN-padded.
pub fn solve_quadratic(a: f64, b: f64, c: f64) -> F64Vec2 {
    if a == 0.0f64 || b.abs() > 1000000000000.0f64 * a.abs() {
        return F64Vec2::new(-c / b, f64::NAN);
    }
    let bhalf: f64 = 0.5f64 * b;
    let d: f64 = bhalf * bhalf - a * c;
    if d == 0.0f64 {
        return F64Vec2::new(-bhalf / a, f64::NAN);
    }
    return F64Vec2::new((-bhalf - d.sqrt()) / a, (-bhalf + d.sqrt()) / a);
}

// The bilinear patch's interpolated median: of `a + l t + q t²` per channel.
pub fn patch_median(a: F32Vec3, l: F32Vec3, q: F32Vec3, t: f32) -> f32 {
    return median32(F32Vec3::new(t * (t * q.x + l.x) + a.x, t * (t * q.y + l.y) + a.y, t * (t * q.z + l.z) + a.z));
}

// The range test against one patch extreme `e` (the fold step of msdfgen `hasDiagonalArtifactInner`).
pub fn extreme_test(j: Judge, a: F32Vec3, l: F32Vec3, q: F32Vec3, am: f32, dm: f32, t: f32, xm: f32, e: f32) -> u32 {
    if !(e > 0.0f32 && e < 1.0f32) {
        return 0u32;
    }
    let em: f32 = patch_median(a, l, q, e);
    if e > t {
        return range_test(j, 0.0f64, e as f64, t as f64, am as f64, em as f64, xm as f64);
    }
    return range_test(j, e as f64, 1.0f64, t as f64, em as f64, dm as f64, xm as f64);
}

// msdfgen `hasDiagonalArtifact` from `a` to its diagonal neighbor `d`, through `b` and `c`:
// the `hasDiagonalArtifactInner` root `n % 2` of channel pair `n / 2` only.
pub fn diagonal_probe(j: Judge, am: f32, a: F32Vec3, b: F32Vec3, c: F32Vec3, d: F32Vec3, n: u32) -> Probe {
    let dm: f32 = median32(d);
    if !((am - 0.5f32).abs() >= (dm - 0.5f32).abs()) {
        return no_probe();
    }
    let abc: F32Vec3 = F32Vec3::new(a.x - b.x - c.x, a.y - b.y - c.y, a.z - b.z - c.z);
    let l: F32Vec3 = F32Vec3::new(-a.x - abc.x, -a.y - abc.y, -a.z - abc.z);
    let q: F32Vec3 = F32Vec3::new(d.x + abc.x, d.y + abc.y, d.z + abc.z);
    let ex: F32Vec3 = F32Vec3::new(div32(-0.5f32 * l.x, q.x), div32(-0.5f32 * l.y, q.y), div32(-0.5f32 * l.z, q.z));
    let pair: u32 = n / 2u32;
    let da: f32 = lane_step(a, pair);
    let dbc_minus_da: f32 = lane(abc, pair) - lane(abc, (pair + 1u32) % 3u32);
    let roots: F64Vec2 = solve_quadratic((lane_step(d, pair) - dbc_minus_da) as f64, (dbc_minus_da - da) as f64, da as f64);
    let mut root: f64 = roots.x;
    if n % 2u32 == 1u32 {
        root = roots.y;
    }
    let t: f32 = root as f32;
    if !is_in_range(t) {
        return no_probe();
    }
    let xm: f32 = patch_median(a, l, q, t);
    let base: u32 = range_test(j, 0.0f64, 1.0f64, t as f64, am as f64, dm as f64, xm as f64);
    let e0: f32 = lane(ex, pair);
    let e1: f32 = lane(ex, (pair + 1u32) % 3u32);
    let flags: u32 = base | extreme_test(j, a, l, q, am, dm, t, xm, e0) | extreme_test(j, a, l, q, am, dm, t, xm, e1);
    return Probe { flags: flags, t: t as f64, dir: j.dir };
}

// Probe `n` (from `STRAIGHT_PROBES`) towards the diagonal neighbor left-below, left-above,
// right-below or right-above, through the side and vertical neighbors.
pub fn diagonal_probe_at(field: &[f32], k: CorrectParams, j: Judge, x: u32, y: u32, n: u32) -> Probe {
    let m: u32 = n - STRAIGHT_PROBES;
    let right: bool = m >= 12u32;
    let up: bool = (m / 6u32) % 2u32 == 1u32;
    let mut nx: u32 = x;
    let mut ny: u32 = y;
    if !right && x > 0u32 {
        nx = x - 1u32;
    }
    if right && x < k.width - 1u32 {
        nx = x + 1u32;
    }
    if !up && y > 0u32 {
        ny = y - 1u32;
    }
    if up && y < k.height - 1u32 {
        ny = y + 1u32;
    }
    if nx == x || ny == y {
        return no_probe();
    }
    let dir: F64Vec2 = F64Vec2::new(f64::from(nx) - f64::from(x), f64::from(ny) - f64::from(y));
    let side: F32Vec3 = rgb_at(field, k.width, nx, y);
    let vert: F32Vec3 = rgb_at(field, k.width, x, ny);
    let far: F32Vec3 = rgb_at(field, k.width, nx, ny);
    return diagonal_probe(aimed(j, dir.x, dir.y, k.diagonal), median32(j.msd), j.msd, side, vert, far, m % 6u32);
}

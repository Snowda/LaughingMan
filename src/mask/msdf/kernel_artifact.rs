// msdfgen `BaseArtifactClassifier::rangeTest`.
pub fn range_test(j: Judge, at: f64, bt: f64, xt: f64, am: f64, bm: f64, xm: f64) -> u32 {
    let crosses: bool = (am > 0.5f64 && bm > 0.5f64 && xm <= 0.5f64) || (am < 0.5f64 && bm < 0.5f64 && xm >= 0.5f64);
    let extreme: bool = j.protected == 0u32 && !(median64(am, bm, xm) == xm);
    if !(crosses || extreme) {
        return 0u32;
    }
    let ax_span: f64 = (xt - at) * j.span;
    let bx_span: f64 = (bt - xt) * j.span;
    if (xm - am).abs() <= ax_span && (xm - bm).abs() <= bx_span {
        return CANDIDATE;
    }
    return CANDIDATE | ARTIFACT;
}

// `o + f32(a_weight * f64(a_psd - m))`, the shape checker's distance shift.
pub fn shift(o: f32, a_weight: f64, a_psd: f32, m: f32) -> f32 {
    return o + (a_weight * ((a_psd - m) as f64)) as f32;
}

// msdfgen `BaseArtifactClassifier::evaluate`, or with `exact` 1, `ShapeDistanceChecker::ArtifactClassifier::evaluate`.
pub fn is_probe_artifact(segs: &[Seg], field: &[f32], k: CorrectParams, j: Judge, pr: Probe) -> bool {
    if j.exact == 0u32 {
        return (pr.flags & ARTIFACT) != 0u32;
    }
    if (pr.flags & CANDIDATE) == 0u32 {
        return false;
    }
    if (pr.flags & ARTIFACT) != 0u32 {
        return true;
    }
    let step: F64Vec2 = F64Vec2::new(pr.t * pr.dir.x, pr.t * pr.dir.y);
    let p: F64Vec2 = j.at + step;
    let old: F32Vec3 = sample_bilinear(field, k.width, k.height, p);
    let a_weight: f64 = (1.0f64 - step.x.abs()) * (1.0f64 - step.y.abs());
    let a_psd: f32 = median32(j.msd);
    let moved: F32Vec3 = F32Vec3::new(
        shift(old.x, a_weight, a_psd, j.msd.x),
        shift(old.y, a_weight, a_psd, j.msd.y),
        shift(old.z, a_weight, a_psd, j.msd.z),
    );
    let bounds: UVec4 = UVec4::new(k.white, k.yellow, k.cyan, k.magenta);
    let ref_psd: f64 = k.inv_range * texel(segs, bounds, k.end, p).all + 0.5f64;
    return MIN_IMPROVE_RATIO * ((median32(moved) as f64) - ref_psd).abs() < ((median32(old) as f64) - ref_psd).abs();
}

pub fn is_in_range(t: f32) -> bool {
    return t > ARTIFACT_T_EPSILON && t < (1.0f32 - ARTIFACT_T_EPSILON);
}

pub fn no_probe() -> Probe {
    return Probe { flags: 0u32, t: 0.0f64, dir: F64Vec2::new(0.0f64, 0.0f64) };
}

// Lane `c` of `v`: 0 red, 1 green, 2 blue.
pub fn lane(v: F32Vec3, c: u32) -> f32 {
    if c == 0u32 {
        return v.x;
    }
    if c == 1u32 {
        return v.y;
    }
    return v.z;
}

// `v[c + 1] - v[c]`, the channel pair the artifact tests visit: green-red, blue-green, red-blue.
pub fn lane_step(v: F32Vec3, c: u32) -> f32 {
    return lane(v, (c + 1u32) % 3u32) - lane(v, c);
}

// msdfgen `hasLinearArtifact` from `a` to `b`, the `hasLinearArtifactInner` of channel pair `c` only.
pub fn linear_probe(j: Judge, am: f32, a: F32Vec3, b: F32Vec3, c: u32) -> Probe {
    let bm: f32 = median32(b);
    if !((am - 0.5f32).abs() > (bm - 0.5f32).abs()) {
        return no_probe();
    }
    let da: f32 = lane_step(a, c);
    let t: f32 = div32(da, da - lane_step(b, c));
    if !is_in_range(t) {
        return no_probe();
    }
    let xm: f32 = median32(mix3(a, b, t));
    let flags: u32 = range_test(j, 0.0f64, 1.0f64, t as f64, am as f64, bm as f64, xm as f64);
    return Probe { flags: flags, t: t as f64, dir: j.dir };
}

pub fn aimed(j: Judge, dx: f64, dy: f64, span: f64) -> Judge {
    return Judge { span: span, protected: j.protected, exact: j.exact, dir: F64Vec2::new(dx, dy), at: j.at, msd: j.msd };
}

// Probe `n` (below `STRAIGHT_PROBES`) towards the straight neighbor left, below, right or above.
pub fn straight_probe(field: &[f32], k: CorrectParams, j: Judge, x: u32, y: u32, n: u32) -> Probe {
    let side: u32 = n / 3u32;
    let mut nx: u32 = x;
    let mut ny: u32 = y;
    if side == 0u32 && x > 0u32 {
        nx = x - 1u32;
    }
    if side == 1u32 && y > 0u32 {
        ny = y - 1u32;
    }
    if side == 2u32 && x < k.width - 1u32 {
        nx = x + 1u32;
    }
    if side == 3u32 && y < k.height - 1u32 {
        ny = y + 1u32;
    }
    if nx == x && ny == y {
        return no_probe();
    }
    let dir: F64Vec2 = F64Vec2::new(f64::from(nx) - f64::from(x), f64::from(ny) - f64::from(y));
    let b: F32Vec3 = rgb_at(field, k.width, nx, ny);
    return linear_probe(aimed(j, dir.x, dir.y, k.straight), median32(j.msd), j.msd, b, n % 3u32);
}

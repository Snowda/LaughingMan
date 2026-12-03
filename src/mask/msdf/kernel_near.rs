// Real roots of `x³ + a x² + b x + c`, NaN-padded. Aspire's `cbrt` is musl's on the CPU and GPU.
pub fn solve_cubic_normed(a_in: f64, b: f64, c: f64) -> F64Vec3 {
    let nan: f64 = f64::NAN;
    let a2: f64 = a_in * a_in;
    let mut q: f64 = (1.0f64 / 9.0f64) * (a2 - 3.0f64 * b);
    let r: f64 = (1.0f64 / 54.0f64) * (a_in * (2.0f64 * a2 - 9.0f64 * b) + 27.0f64 * c);
    let r2: f64 = r * r;
    let q3: f64 = q * q * q;
    let a: f64 = a_in * (1.0f64 / 3.0f64);
    if r2 < q3 {
        let mut t: f64 = r / q3.sqrt();
        t = clamp(t, -1.0f64, 1.0f64);
        t = t.acos();
        q = -2.0f64 * q.sqrt();
        let third: f64 = t * (1.0f64 / 3.0f64);
        let sin_t: f64 = third.sin();
        let cos_t: f64 = third.cos();
        return F64Vec3::new(
            q * cos_t - a,
            q * (-0.5f64 * cos_t - SQRT_3_OVER_2 * sin_t) - a,
            q * (-0.5f64 * cos_t + SQRT_3_OVER_2 * sin_t) - a,
        );
    }
    let mut sign: f64 = -1.0f64;
    if r < 0.0f64 {
        sign = 1.0f64;
    }
    let u: f64 = sign * (r.abs() + (r2 - q3).sqrt()).cbrt();
    let mut v: f64 = 0.0f64;
    if u < 0.0f64 || u > 0.0f64 || u.is_nan() {
        v = q / u;
    }
    let x0: f64 = (u + v) - a;
    if (u <= v && u >= v) || (u - v).abs() < 0.000000000001f64 * (u + v).abs() {
        return F64Vec3::new(x0, -0.5f64 * (u + v) - a, nan);
    }
    return F64Vec3::new(x0, nan, nan);
}

pub fn near_result(d2: f64, t: f64, q: F64Vec2) -> Near {
    return Near { d2: d2, t: t, q: q };
}

pub fn linear_near(p0: F64Vec2, off: F64Vec2, p: F64Vec2) -> Near {
    let t: f64 = dot2(p - p0, off) / dot2(off, off);
    let q: F64Vec2 = p0 + off * clamp(t, 0.0f64, 1.0f64);
    let pq: F64Vec2 = p - q;
    return near_result(dot2(pq, pq), t, q);
}

pub fn quad_point(p0: F64Vec2, p1: F64Vec2, p2: F64Vec2, t: f64) -> F64Vec2 {
    return p0 + (p1 - p0) * (2.0f64 * t) + (p2 - p1 * 2.0f64 + p0) * (t * t);
}

pub fn quad_root(d: Near, p0: F64Vec2, pv1: F64Vec2, pv2: F64Vec2, p: F64Vec2, t: f64) -> Near {
    if t >= 0.0f64 && t <= 1.0f64 {
        let q: F64Vec2 = p0 + pv1 * (2.0f64 * t) + pv2 * (t * t);
        let qp: F64Vec2 = q - p;
        return near_min(d, near_result(dot2(qp, qp), t, q));
    }
    return d;
}

pub fn quad_near(p0: F64Vec2, p1: F64Vec2, p2: F64Vec2, p: F64Vec2) -> Near {
    let pv: F64Vec2 = p - p0;
    let pv1: F64Vec2 = p1 - p0;
    let pv2: F64Vec2 = p2 - p1 * 2.0f64 + p0;
    let ainv: f64 = 1.0f64 / dot2(pv2, pv2);
    let ts: F64Vec3 = solve_cubic_normed(
        3.0f64 * dot2(pv1, pv2) * ainv,
        (2.0f64 * dot2(pv1, pv1) - dot2(pv2, pv)) * ainv,
        -dot2(pv1, pv) * ainv,
    );
    let mut min_d2: f64 = dot2(pv, pv);
    let mut t: f64 = dot2(pv, pv1) / dot2(pv1, pv1);
    let end_dir: F64Vec2 = p2 - p1;
    let p2mo: F64Vec2 = p2 - p;
    let end_d2: f64 = dot2(p2mo, p2mo);
    if end_d2 < min_d2 {
        min_d2 = end_d2;
        t = dot2(p - p1, end_dir) / dot2(end_dir, end_dir);
    }
    let mut d: Near = near_result(min_d2, t, quad_point(p0, p1, p2, clamp(t, 0.0f64, 1.0f64)));
    d = quad_root(d, p0, pv1, pv2, p, ts.x);
    d = quad_root(d, p0, pv1, pv2, p, ts.y);
    d = quad_root(d, p0, pv1, pv2, p, ts.z);
    return d;
}

pub fn cubic_point(p0: F64Vec2, p1: F64Vec2, p2: F64Vec2, p3: F64Vec2, t: f64) -> F64Vec2 {
    return p0
        + (p1 - p0) * (3.0f64 * t)
        + (p2 - p1 * 2.0f64 + p0) * (3.0f64 * t * t)
        + ((p3 - p2 * 3.0f64) + (p1 * 3.0f64 - p0)) * (t * t * t);
}

// The cubic at `t` relative to the query point, in fdsm's evaluation order.
pub fn cubic_offset(pv: F64Vec2, pv1_x3: F64Vec2, pv2_x3: F64Vec2, pv3: F64Vec2, t: f64) -> F64Vec2 {
    return pv + pv1_x3 * t + (pv2_x3 * t) * t + (pv3 * (t * t)) * t;
}

// Four Newton steps from `start` towards a local minimum of the distance to a cubic.
pub fn cubic_newton(d_in: Near, pv: F64Vec2, pv1_x3: F64Vec2, pv2_x3: F64Vec2, pv3: F64Vec2, p: F64Vec2, start: f64) -> Near {
    let mut d: Near = d_in;
    let mut t: f64 = start;
    let mut qe: F64Vec2 = cubic_offset(pv, pv1_x3, pv2_x3, pv3, t);
    for _step in 0u32..4u32 {
        let d1: F64Vec2 = pv1_x3 + (pv2_x3 * t) * 2.0f64 + (pv3 * (t * t)) * 3.0f64;
        let d2: F64Vec2 = pv2_x3 * 2.0f64 + pv3 * (6.0f64 * t);
        t = t - dot2(qe, d1) / (dot2(d1, d1) + dot2(qe, d2));
        if t <= 0.0f64 || t >= 1.0f64 {
            break;
        }
        qe = cubic_offset(pv, pv1_x3, pv2_x3, pv3, t);
        d = near_min(d, near_result(dot2(qe, qe), t, p + qe));
    }
    return d;
}

pub fn cubic_near(p0: F64Vec2, p1: F64Vec2, p2: F64Vec2, p3: F64Vec2, p: F64Vec2) -> Near {
    let pv: F64Vec2 = p0 - p;
    let pv1: F64Vec2 = p1 - p0;
    let pv2: F64Vec2 = p2 - p1 * 2.0f64 + p0;
    let pv3: F64Vec2 = (p3 - p2 * 3.0f64) + (p1 * 3.0f64 - p0);
    let mut min_d2: f64 = dot2(pv, pv);
    let mut t: f64 = -dot2(pv, pv1) / dot2(pv1, pv1);
    let end_dir: F64Vec2 = p3 - p2;
    let p3mo: F64Vec2 = p3 - p;
    let end_d2: f64 = dot2(p3mo, p3mo);
    if end_d2 < min_d2 {
        min_d2 = end_d2;
        t = dot2(p - p2, end_dir) / dot2(end_dir, end_dir);
    }
    let mut d: Near = near_result(min_d2, t, cubic_point(p0, p1, p2, p3, clamp(t, 0.0f64, 1.0f64)));
    let pv1_x3: F64Vec2 = pv1 * 3.0f64;
    let pv2_x3: F64Vec2 = pv2 * 3.0f64;
    for i in 0u32..5u32 {
        d = cubic_newton(d, pv, pv1_x3, pv2_x3, pv3, p, f64::from(i) / 4.0f64);
    }
    return d;
}

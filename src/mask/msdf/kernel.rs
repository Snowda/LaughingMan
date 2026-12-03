//! The per-texel MTSDF distance kernel in Aspire's DSL, ported from fdsm 0.8.0 (MIT, Kyarei).
//!
//! One source gives the SPIR-V compute shader (`MTSDF`) and a callable CPU shadow (`mtsdf::*`). The
//! arithmetic keeps fdsm's (and nalgebra's) operation order, so the shadow matches fdsm bit for bit.

use macros::spirv_shader;

#[spirv_shader(cpu_shadow, no_contraction)]
pub mod mtsdf {
    /// A prepared segment. `kind` 0: line `a + b*t`. 1: quadratic `a b c`. 2: cubic `a b c d`.
    pub struct Seg {
        pub a: F64Vec2,
        pub b: F64Vec2,
        pub c: F64Vec2,
        pub d: F64Vec2,
        pub kind: u32,
    }

    /// The atlas size and the segment ranges of the four edge colors (white, yellow, cyan, magenta).
    pub struct Params {
        pub width: u32,
        pub height: u32,
        pub white: u32,
        pub yellow: u32,
        pub cyan: u32,
        pub magenta: u32,
        pub end: u32,
    }

    /// `Params` and the distance range, for the kernel that writes encoded f32 lanes.
    pub struct EncodeParams {
        pub range: f64,
        pub width: u32,
        pub height: u32,
        pub white: u32,
        pub yellow: u32,
        pub cyan: u32,
        pub magenta: u32,
        pub end: u32,
    }

    /// The nearest point on one segment: squared distance, curve parameter, point.
    pub struct Near {
        pub d2: f64,
        pub t: f64,
        pub q: F64Vec2,
    }

    /// The best signed distance so far, its orthogonality, and the index of its segment.
    pub struct Tracked {
        pub d2: f64,
        pub t: f64,
        pub orth: f64,
        pub seg: u32,
    }

    /// The four channel pseudo-distances, and the true distance of the nearest segment.
    pub struct Texel {
        pub red: f64,
        pub green: f64,
        pub blue: f64,
        pub all: f64,
        pub true_all: f64,
    }

    const LINEAR: u32 = 0u32;
    const QUADRATIC: u32 = 1u32;
    const NO_SEGMENT: u32 = 4294967295u32;
    const SQRT_3_OVER_2: f64 = 0.8660254037844386f64;

    pub fn dot2(a: F64Vec2, b: F64Vec2) -> f64 {
        return a.x * b.x + a.y * b.y;
    }

    pub fn unit(v: F64Vec2) -> F64Vec2 {
        let n: f64 = dot2(v, v).sqrt();
        return F64Vec2::new(v.x / n, v.y / n);
    }

    pub fn clamp(t: f64, lo: f64, hi: f64) -> f64 {
        let mut c: f64 = t;
        if c < lo {
            c = lo;
        }
        if c > hi {
            c = hi;
        }
        return c;
    }

    // `f64::total_cmp` for values that are >= 0 or NaN: NaN orders last.
    pub fn order(x: f64, y: f64) -> i32 {
        if x.is_nan() {
            if y.is_nan() {
                return 0i32;
            }
            return 1i32;
        }
        if y.is_nan() || x < y {
            return -1i32;
        }
        if x > y {
            return 1i32;
        }
        return 0i32;
    }

    // fdsm's `Ord` for distances: nearer first, then more orthogonal first.
    pub fn compare(a: Tracked, b: Tracked) -> i32 {
        let by_distance: i32 = order(a.d2.abs(), b.d2.abs());
        if by_distance == 0i32 {
            return order(b.orth, a.orth);
        }
        return by_distance;
    }

    // `Ord::min`: the first argument wins a tie.
    pub fn nearer(a: Tracked, b: Tracked) -> Tracked {
        if compare(a, b) <= 0i32 {
            return a;
        }
        return b;
    }

    // fdsm's `DistanceResult::min`.
    pub fn near_min(a: Near, b: Near) -> Near {
        if a.d2 <= b.d2 || order(a.d2, b.d2) < 0i32 {
            return a;
        }
        return b;
    }

    include!("kernel_near.rs");

    pub fn direction(s: Seg, t: f64) -> F64Vec2 {
        if s.kind == LINEAR {
            return s.b;
        }
        if s.kind == QUADRATIC {
            return (s.b - s.a) * 2.0f64 + (s.c - s.b * 2.0f64 + s.a) * (2.0f64 * t);
        }
        return (s.b - s.a) * 3.0f64
            + (s.c - s.b * 2.0f64 + s.a) * (6.0f64 * t)
            + ((s.d - s.c * 3.0f64) + (s.b * 3.0f64 - s.a)) * (3.0f64 * t * t);
    }

    pub fn nearest(s: Seg, p: F64Vec2) -> Near {
        if s.kind == LINEAR {
            return linear_near(s.a, s.b, p);
        }
        if s.kind == QUADRATIC {
            return quad_near(s.a, s.b, s.c, p);
        }
        return cubic_near(s.a, s.b, s.c, s.d, p);
    }

    // fdsm's `PreparedSegment::signed_distance`, tagged with the segment index.
    pub fn signed(s: Seg, index: u32, p: F64Vec2) -> Tracked {
        let near: Near = nearest(s, p);
        let db: F64Vec2 = unit(direction(s, clamp(near.t, 0.0f64, 1.0f64)));
        let pmb: F64Vec2 = unit(near.q - p);
        let cross: f64 = db.perp_dot(pmb);
        let mut flip: f64 = 1.0f64;
        if cross < 0.0f64 {
            flip = -1.0f64;
        }
        return Tracked { d2: near.d2 * flip, t: near.t, orth: cross.abs(), seg: index };
    }

    pub fn no_distance() -> Tracked {
        return Tracked { d2: f64::INFINITY, t: f64::NAN, orth: 0.0f64, seg: NO_SEGMENT };
    }

    // The nearest segment of one edge color: a strict-less scan in fdsm's visiting order.
    pub fn component(segs: &[Seg], start: u32, end: u32, p: F64Vec2) -> Tracked {
        let mut best: Tracked = no_distance();
        for i in start..end {
            let cand: Tracked = signed(segs[i], i, p);
            if compare(cand, best) < 0i32 {
                best = cand;
            }
        }
        return best;
    }

    // `DistanceAndOrthogonality::distance`: the signed square root.
    pub fn signed_root(d2: f64) -> f64 {
        if d2 >= 0.0f64 {
            return d2.sqrt();
        }
        return -(-d2).sqrt();
    }

    // The unprepared segment's start, end and end directions, as fdsm rebuilds them.
    pub fn start_point(s: Seg) -> F64Vec2 {
        return s.a;
    }

    pub fn end_point(s: Seg) -> F64Vec2 {
        if s.kind == LINEAR {
            return s.a + s.b;
        }
        if s.kind == QUADRATIC {
            return s.c;
        }
        return s.d;
    }

    pub fn start_direction(s: Seg) -> F64Vec2 {
        if s.kind == LINEAR {
            return (s.a + s.b) - s.a;
        }
        return s.b - s.a;
    }

    pub fn end_direction(s: Seg) -> F64Vec2 {
        if s.kind == LINEAR {
            return start_direction(s);
        }
        if s.kind == QUADRATIC {
            return s.c - s.b;
        }
        return s.d - s.c;
    }

    // fdsm's `Segment::distance_to_pseudodistance`.
    pub fn pseudo(segs: &[Seg], tr: Tracked, p: F64Vec2) -> f64 {
        if tr.seg == NO_SEGMENT {
            return f64::INFINITY;
        }
        let s: Seg = segs[tr.seg];
        if tr.t < 0.0f64 {
            let dir: F64Vec2 = unit(start_direction(s));
            let aq: F64Vec2 = p - start_point(s);
            if dot2(aq, dir) < 0.0f64 {
                let pd: f64 = aq.perp_dot(dir);
                if pd * pd <= tr.d2.abs() {
                    return pd;
                }
            }
        } else if tr.t > 1.0f64 {
            let dir: F64Vec2 = unit(end_direction(s));
            let bq: F64Vec2 = p - end_point(s);
            if dot2(bq, dir) > 0.0f64 {
                let pd: f64 = bq.perp_dot(dir);
                if pd * pd <= tr.d2.abs() {
                    return pd;
                }
            }
        }
        return signed_root(tr.d2);
    }

    // fdsm's `PreparedColoredShape::distance4`, resolved to distances.
    pub fn texel(segs: &[Seg], bounds: UVec4, end: u32, p: F64Vec2) -> Texel {
        let d_white: Tracked = component(segs, bounds.x, bounds.y, p);
        let d_yellow: Tracked = component(segs, bounds.y, bounds.z, p);
        let d_cyan: Tracked = component(segs, bounds.z, bounds.w, p);
        let d_magenta: Tracked = component(segs, bounds.w, end, p);
        let d1: Tracked = nearer(d_white, d_yellow);
        let d_red: Tracked = nearer(d1, d_magenta);
        let d_green: Tracked = nearer(d1, d_cyan);
        let d_blue: Tracked = nearer(nearer(d_white, d_cyan), d_magenta);
        let d_all: Tracked = nearer(d_red, d_cyan);
        return Texel {
            red: pseudo(segs, d_red, p),
            green: pseudo(segs, d_green, p),
            blue: pseudo(segs, d_blue, p),
            all: pseudo(segs, d_all, p),
            true_all: signed_root(d_all.d2),
        };
    }

    // One invocation per texel: RGB pseudo-distances and the true distance, 4 f64 per texel.
    #[compute(local_size(8, 8, 1))]
    fn cs_main(
        #[global_invocation_id] gid: UVec3,
        #[push_constant] k: Params,
        #[storage(set = 0, binding = 0)] segs: &[Seg],
        #[storage(set = 0, binding = 1)] out: &mut [f64],
    ) {
        if gid.x < k.width && gid.y < k.height {
            let p: F64Vec2 = F64Vec2::new(f64::from(gid.x) + 0.5f64, f64::from(gid.y) + 0.5f64);
            let bounds: UVec4 = UVec4::new(k.white, k.yellow, k.cyan, k.magenta);
            let t: Texel = texel(segs, bounds, k.end, p);
            let base: u32 = (gid.y * k.width + gid.x) * 4u32;
            out[base] = t.red;
            out[base + 1u32] = t.green;
            out[base + 2u32] = t.blue;
            out[base + 3u32] = t.true_all;
        }
    }

    // `msdf::encode`: 0.5 on the edge, `range` texels across, rounded to nearest f32.
    pub fn encode(sd: f64, range: f64) -> f32 {
        return clamp(sd / range + 0.5f64, 0.0f64, 1.0f64) as f32;
    }

    // `cs_main`, encoded on the device: 4 f32 per texel, half the readback of the raw f64 lanes. Its
    // own binding: entry points share one variable per (set, binding), so binding 1 is f64 here too.
    #[compute(local_size(8, 8, 1))]
    fn cs_encoded(
        #[global_invocation_id] gid: UVec3,
        #[push_constant] k: EncodeParams,
        #[storage(set = 0, binding = 0)] segs: &[Seg],
        #[storage(set = 0, binding = 2)] out: &mut [f32],
    ) {
        if gid.x < k.width && gid.y < k.height {
            let p: F64Vec2 = F64Vec2::new(f64::from(gid.x) + 0.5f64, f64::from(gid.y) + 0.5f64);
            let bounds: UVec4 = UVec4::new(k.white, k.yellow, k.cyan, k.magenta);
            let t: Texel = texel(segs, bounds, k.end, p);
            let base: u32 = (gid.y * k.width + gid.x) * 4u32;
            out[base] = encode(t.red, k.range);
            out[base + 1u32] = encode(t.green, k.range);
            out[base + 2u32] = encode(t.blue, k.range);
            out[base + 3u32] = encode(t.true_all, k.range);
        }
    }

    include!("kernel_correct.rs");
    include!("kernel_artifact.rs");
    include!("kernel_diagonal.rs");
    include!("kernel_protect.rs");
    include!("kernel_sign.rs");

    // Sign correction: the raw encoded field and the CPU's inside mask in, the signed field out.
    #[compute(local_size(8, 8, 1))]
    fn cs_sign(
        #[global_invocation_id] gid: UVec3,
        #[push_constant] k: SignParams,
        #[storage(set = 0, binding = 6)] raw: &[f32],
        #[storage(set = 0, binding = 7)] inside: &[u32],
        #[storage(set = 0, binding = 8)] out: &mut [f32],
    ) {
        if gid.x < k.width && gid.y < k.height {
            let base: u32 = (gid.y * k.width + gid.x) * 4u32;
            for c in 0u32..4u32 {
                out[base + c] = signed_lane(raw, inside, k.width, k.height, gid.x, gid.y, c);
            }
        }
    }

    // Error correction and RGBA8 quantization: the sign-corrected field in, the atlas out.
    #[compute(local_size(8, 8, 1))]
    fn cs_correct(
        #[global_invocation_id] gid: UVec3,
        #[push_constant] k: CorrectParams,
        #[storage(set = 0, binding = 0)] segs: &[Seg],
        #[storage(set = 0, binding = 3)] field: &[f32],
        #[storage(set = 0, binding = 4)] corners: &[u32],
        #[storage(set = 0, binding = 5)] atlas: &mut [u32],
    ) {
        if gid.x < k.width && gid.y < k.height {
            // A push block passes only by field, so copy it into a value.
            let p: CorrectParams = CorrectParams {
                inv_range: k.inv_range,
                straight: k.straight,
                diagonal: k.diagonal,
                radius: k.radius,
                width: k.width,
                height: k.height,
                white: k.white,
                yellow: k.yellow,
                cyan: k.cyan,
                magenta: k.magenta,
                end: k.end,
            };
            atlas[gid.y * k.width + gid.x] = corrected_texel(segs, field, corners, p, gid.x, gid.y);
        }
    }
}

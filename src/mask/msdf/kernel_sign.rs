// Sign correction (fdsm `correct_sign_mtsdf`), one texel per invocation, spliced into
// `kernel::mtsdf` by `include!`. fdsm's second pass is a gather here: each texel recomputes the
// first-pass verdicts of its four neighbors from the unchanged field.

pub struct SignParams {
    pub width: u32,
    pub height: u32,
}

pub fn is_inside(inside: &[u32], width: u32, x: u32, y: u32) -> bool {
    return inside[y * width + x] != 0u32;
}

// fdsm's first pass for one texel: -1 flipped, +1 kept, 0 when the median sits on 0.5.
pub fn sign_match(raw: &[f32], inside: &[u32], width: u32, x: u32, y: u32) -> i32 {
    let sd: f32 = median32(rgb_at(raw, width, x, y));
    if sd == 0.5f32 {
        return 0i32;
    }
    let above: bool = sd > 0.5f32;
    let is_in: bool = is_inside(inside, width, x, y);
    if (above && !is_in) || (!above && is_in) {
        return -1i32;
    }
    return 1i32;
}

// Whether the RGB of (x, y) flips: its own verdict, or on 0.5 the sum of its neighbors' verdicts.
pub fn does_rgb_flip(raw: &[f32], inside: &[u32], width: u32, height: u32, x: u32, y: u32) -> bool {
    let own: i32 = sign_match(raw, inside, width, x, y);
    if own != 0i32 {
        return own < 0i32;
    }
    let mut sum: i32 = 0i32;
    if x > 0u32 {
        sum = sum + sign_match(raw, inside, width, x - 1u32, y);
    }
    if x < width - 1u32 {
        sum = sum + sign_match(raw, inside, width, x + 1u32, y);
    }
    if y > 0u32 {
        sum = sum + sign_match(raw, inside, width, x, y - 1u32);
    }
    if y < height - 1u32 {
        sum = sum + sign_match(raw, inside, width, x, y + 1u32);
    }
    return sum < 0i32;
}

/// Lane `c` (0..4) of the sign-corrected texel (x, y): RGB by [`does_rgb_flip`], alpha by its own sign.
pub fn signed_lane(raw: &[f32], inside: &[u32], width: u32, height: u32, x: u32, y: u32, c: u32) -> f32 {
    let v: f32 = raw[(y * width + x) * 4u32 + c];
    let mut flip: bool = false;
    if c < 3u32 {
        flip = does_rgb_flip(raw, inside, width, height, x, y);
    } else {
        let above: bool = v > 0.5f32;
        let is_in: bool = is_inside(inside, width, x, y);
        flip = (above && !is_in) || (!above && is_in);
    }
    if flip {
        return 1.0f32 - v;
    }
    return v;
}

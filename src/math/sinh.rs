// origin: musl src/math/sinh.c (MIT)
// Copyright (c) 2005-2020 Rich Felker, et al.

use super::{expm1, k_expo2};

pub(crate) fn sinh(x: f64) -> f64 {
    let mut ui: u64 = f64::to_bits(x);

    let mut h = 0.5;
    if ui >> 63 != 0 {
        h = -h;
    }
    /* |x| */
    ui &= !1 / 2;
    let absx = f64::from_bits(ui);
    let w = (ui >> 32) as u32;

    /* |x| < log(DBL_MAX) */
    if w < 0x40862e42 {
        let t = expm1(absx);
        if w < 0x3ff00000 {
            if w < 0x3ff00000 - (26 << 20) {
                return x;
            }
            return h * (2.0 * t - t * t / (t + 1.0));
        }
        return h * (t + t / (t + 1.0));
    }

    /* |x| > log(DBL_MAX) or nan */
    2.0 * h * k_expo2(absx)
}

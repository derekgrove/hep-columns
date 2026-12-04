//! Vendored pure-safe IEEE-754 `f64` transcendental kernels from `libm 0.2.16`.
//!
//! Keeping these kernels in-tree gives `hep-columns` zero default dependencies,
//! bit-for-bit identical results across operating systems and libm releases,
//! and no crates.io exact-pinning conflicts for downstream crates.
//!
//! # License and Attribution
//!
//! Derived from `rust-lang/libm` v0.2.16 (MIT license), which ports routines from
//! musl libc and FreeBSD `msun` / SunPro `fdlibm`:
//!
//! - `rust-lang/libm`: Copyright (c) 2018 Jorge Aparicio (MIT)
//! - musl libc: Copyright (c) 2005-2020 Rich Felker, et al. (MIT)
//! - FreeBSD `msun` / SunPro `fdlibm`: Copyright (C) 1993, 2004 by Sun Microsystems, Inc.
//!   (permission to use, copy, modify, and distribute freely granted provided notice is preserved)
//! - Argument reduction optimizations by Bruce D. Evans.
//!
//! Adapted to pure safe Rust (`#![forbid(unsafe_code)]`) for `f64` only.

#![allow(
    dead_code,
    unused_imports,
    clippy::approx_constant,
    clippy::assign_op_pattern,
    clippy::eq_op,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::mixed_case_hex_literals,
    clippy::needless_late_init,
    clippy::unreadable_literal,
    clippy::zero_divided_by_zero
)]

macro_rules! force_eval {
    ($e:expr) => {
        core::hint::black_box($e)
    };
}

mod acos;
mod asinh;
mod atan;
mod atan2;
mod cos;
mod cosh;
mod exp;
mod expm1;
mod k_cos;
mod k_expo2;
mod k_sin;
mod log;
mod log1p;
mod rem_pio2;
mod rem_pio2_large;
mod sin;
mod sincos;
mod sinh;

use self::atan::atan;
use self::expm1::expm1;
use self::k_cos::k_cos;
use self::k_expo2::k_expo2;
use self::k_sin::k_sin;
use self::log1p::log1p;
use self::rem_pio2::rem_pio2;
use self::rem_pio2_large::rem_pio2_large;

pub(crate) use self::acos::acos;
pub(crate) use self::asinh::asinh;
pub(crate) use self::atan2::atan2;
pub(crate) use self::cos::cos;
pub(crate) use self::cosh::cosh;
pub(crate) use self::exp::exp;
pub(crate) use self::log::log;
pub(crate) use self::sin::sin;
pub(crate) use self::sincos::sincos;
pub(crate) use self::sinh::sinh;

#[inline]
fn get_high_word(x: f64) -> u32 {
    (x.to_bits() >> 32) as u32
}

#[inline]
fn fabs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline]
fn sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// Pure-safe IEEE-754 `f64` floor (ported from `libm 0.2.16` `generic::floor`).
#[inline]
fn floor(x: f64) -> f64 {
    let mut ix = x.to_bits();
    let e = (((ix >> 52) & 0x7ff) as i32) - 1023;

    if e >= 52 {
        return x;
    }

    if e >= 0 {
        let m = 0x000f_ffff_ffff_ffff_u64 >> (e as u32);
        if ix & m == 0 {
            return x;
        }
        if x.is_sign_negative() {
            ix += m;
        }
        ix &= !m;
        f64::from_bits(ix)
    } else if x.is_sign_positive() {
        0.0
    } else if ix << 1 != 0 {
        -1.0
    } else {
        x
    }
}

/// Pure-safe IEEE-754 `f64` `scalbn` (ported from `libm 0.2.16` `generic::scalbn`).
#[inline]
fn scalbn(mut x: f64, mut n: i32) -> f64 {
    const EXP_MAX: i32 = 1023;
    const EXP_MIN: i32 = -1022;
    const EXP_BIAS: i32 = 1023;
    const F_EXP_MAX: f64 = f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
    const F_MUL_DOWN: f64 = f64::from_bits(0x0360_0000_0000_0000); // 2^-969
    const ADD_DOWN: i32 = 969;

    if n > EXP_MAX {
        x *= F_EXP_MAX;
        n -= EXP_MAX;
        if n > EXP_MAX {
            x *= F_EXP_MAX;
            n -= EXP_MAX;
            if n > EXP_MAX {
                n = EXP_MAX;
            }
        }
    } else if n < EXP_MIN {
        x *= F_MUL_DOWN;
        n += ADD_DOWN;
        if n < EXP_MIN {
            x *= F_MUL_DOWN;
            n += ADD_DOWN;
            if n < EXP_MIN {
                n = EXP_MIN;
            }
        }
    }

    let scale = f64::from_bits(((EXP_BIAS + n) as u64) << 52);
    x * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_values_and_identities() {
        assert_eq!(sin(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sin(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(cos(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(sincos(0.0), (0.0, 1.0));
        assert_eq!(cosh(0.0), 1.0);
        assert_eq!(sinh(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sinh(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(log(1.0), 0.0);
        assert_eq!(log(0.0), f64::NEG_INFINITY);
        assert_eq!(asinh(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(atan2(0.0, 1.0), 0.0);
        assert_eq!(atan2(0.0, -1.0), core::f64::consts::PI);
        assert_eq!(acos(1.0), 0.0);
        assert_eq!(acos(-1.0), core::f64::consts::PI);
        assert!(acos(2.0).is_nan());
        assert!(sin(f64::INFINITY).is_nan());
        assert!(cos(f64::NEG_INFINITY).is_nan());
    }
}

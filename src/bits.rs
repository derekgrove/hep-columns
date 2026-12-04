//! Bit operations on whole numbers, for unpacking the flags and bitfields that NanoAOD packs
//! into integers (`Jet_jetId`, `GenPart_statusFlags`, `TrigObj_filterBits`,
//! `Electron_vidNestedWPBitmap`).
//!
//! Generic scalar and slice helpers accept any [`BitInt`] (`u8`, `u16`, `u32`, `u64`, `i8`,
//! `i16`, `i32`, `i64`) so narrow NanoAOD branches run at their native memory width without
//! widening to `i64`.

use crate::BitInt;

/// The bits of `value` that are also set in `mask`: `value & mask`.
///
/// Preserved from v0.1.4 for `i64` scalar callers; see [`bit_and_slice`] for generic
/// [`BitInt`] columns.
///
/// Reproduces `numpy.bitwise_and`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.bitwise_and.html>
#[inline]
pub fn bit_and(value: i64, mask: i64) -> i64 {
    value & mask
}

/// `value` shifted right by `places` bits. A signed number keeps its sign, as NumPy's
/// arithmetic shift does; an unsigned number, held here by its bits, is shifted as the
/// unsigned number it is.
///
/// Preserved from v0.1.4 for `i64` scalar callers; see [`shift_right_typed`] and
/// [`shift_right_slice`] for type-safe generic [`BitInt`] shifts whose signedness follows
/// the Rust integer type.
///
/// Reproduces `numpy.right_shift`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.right_shift.html>
#[inline]
pub fn shift_right(value: i64, places: u32, unsigned: bool) -> i64 {
    if places >= 64 {
        // NumPy leaves a shift this large undefined; nothing of the value survives it.
        return if unsigned || value >= 0 { 0 } else { -1 };
    }
    if unsigned {
        ((value as u64) >> places) as i64
    } else {
        value >> places
    }
}

/// Bitwise OR: `value | mask`.
///
/// Reproduces `numpy.bitwise_or`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.bitwise_or.html>
#[inline]
pub fn bit_or<T: BitInt>(value: T, mask: T) -> T {
    value.bit_or(mask)
}

/// Bitwise XOR: `value ^ mask`.
///
/// Reproduces `numpy.bitwise_xor`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.bitwise_xor.html>
#[inline]
pub fn bit_xor<T: BitInt>(value: T, mask: T) -> T {
    value.bit_xor(mask)
}

/// Bitwise NOT (one's complement): `!value`.
///
/// Reproduces `numpy.bitwise_invert` / `numpy.invert`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.invert.html>
#[inline]
pub fn bit_not<T: BitInt>(value: T) -> T {
    value.bit_not()
}

/// Logical left shift of `value` by `places` bits, returning `0` when `places >= T::BITS`.
///
/// Reproduces `numpy.left_shift` for `places < T::BITS`, clamping overshifts deterministically
/// to `0` instead of relying on C/NumPy undefined shift behavior.
/// <https://numpy.org/doc/stable/reference/generated/numpy.left_shift.html>
#[inline]
pub fn shift_left<T: BitInt>(value: T, places: u32) -> T {
    value.shl_clamped(places)
}

/// Right shift of `value` by `places` bits: arithmetic (sign-extending) for signed types
/// (`i8`..`i64`) and logical (zero-filling) for unsigned types (`u8`..`u64`).
///
/// When `places >= T::BITS`, clamps deterministically to `0` (for unsigned or non-negative
/// signed inputs) or `-1` (for negative signed inputs), matching [`shift_right`] without a
/// runtime `unsigned` flag.
///
/// Reproduces `numpy.right_shift`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.right_shift.html>
#[inline]
pub fn shift_right_typed<T: BitInt>(value: T, places: u32) -> T {
    value.shr_clamped(places)
}

/// Returns `true` if bit `bit` (0-indexed from least significant bit) is set in `value`.
///
/// Returns `false` without panicking when `bit >= T::BITS`.
///
/// Reproduces `((value >> bit) & 1) != 0` and `(value & (1 << bit)) != 0` on NanoAOD flag
/// branches such as `Jet_jetId` (e.g. tight ID is bit `1`).
#[inline]
pub fn has_bit<T: BitInt>(value: T, bit: u32) -> bool {
    bit < T::BITS && !value.bit_and(T::one().shl_clamped(bit)).is_zero()
}

/// Returns `true` if every bit set in `mask` is also set in `value`: `(value & mask) == mask`.
///
/// When `mask == 0`, returns `true`.
///
/// Reproduces coffea's `GenPart.hasFlags([...])` (conjunction of required status flags).
#[inline]
pub fn has_all_bits<T: BitInt>(value: T, mask: T) -> bool {
    value.bit_and(mask) == mask
}

/// Returns `true` if at least one bit set in `mask` is also set in `value`:
/// `(value & mask) != 0`.
///
/// When `mask == 0`, returns `false`.
///
/// Reproduces `(value & mask) != 0` for testing any-of trigger or quality bitmasks.
#[inline]
pub fn has_any_bits<T: BitInt>(value: T, mask: T) -> bool {
    !value.bit_and(mask).is_zero()
}

/// Extracts an unsigned `width`-bit field starting at bit `shift` from the zero-extended
/// `T::BITS`-wide two's-complement bit representation of `value`.
///
/// Operating on raw zero-extended bits prevents sign-extension pollution when unpacking
/// signed NanoAOD bitfields (such as `i32` `Electron_vidNestedWPBitmap` or `i16`
/// `GenPart_statusFlags` whose high bit may be set). Returns `0` when `width == 0` or
/// `shift >= T::BITS`, and clamps `width >= 64` cleanly without shift overflow.
///
/// Reproduces `((uint_bits(value) >> shift) & ((1 << width) - 1))`.
#[inline]
pub fn extract_bits<T: BitInt>(value: T, shift: u32, width: u32) -> u64 {
    if width == 0 || shift >= T::BITS {
        return 0;
    }
    let shifted = value.to_u64_bits() >> shift;
    if width >= 64 {
        shifted
    } else {
        shifted & ((1u64 << width) - 1)
    }
}

/// Counts the number of set (`1`) bits in `value` (population count / Hamming weight).
///
/// Takes `u64` explicitly to avoid the signed-integer trap in NumPy 2.5's
/// `numpy.bitwise_count`: NumPy counts the 1-bits of `abs(x)` so
/// `np.bitwise_count(np.int64(-1)) == 1`, whereas two's-complement bit counting gives `64`
/// (or `T::BITS` on narrower signed integers). Callers holding a signed [`BitInt`] can pass
/// `value.to_u64_bits()` for width-preserving two's-complement popcount, `value as u64` for
/// 64-bit sign-extended popcount, or `value.unsigned_abs() as u64` to match NumPy's `abs(x)`
/// convention.
///
/// Reproduces `numpy.bitwise_count` on non-negative / unsigned integers.
/// <https://numpy.org/doc/stable/reference/generated/numpy.bitwise_count.html>
#[inline]
pub fn popcount(value: u64) -> u32 {
    value.count_ones()
}

/// Elementwise bitwise AND (`v & mask`) across a slice of any [`BitInt`] width.
///
/// Operates directly on narrow NanoAOD slices (`u8`, `u16`, `i16`, `i32`, etc.) at native
/// memory bandwidth. Reproduces `numpy.bitwise_and(values, mask)`.
pub fn bit_and_slice<T: BitInt>(values: &[T], mask: T) -> Vec<T> {
    values.iter().map(|&v| v.bit_and(mask)).collect()
}

/// Elementwise bitwise OR (`v | mask`) across a slice of any [`BitInt`] width.
///
/// Reproduces `numpy.bitwise_or(values, mask)`.
pub fn bit_or_slice<T: BitInt>(values: &[T], mask: T) -> Vec<T> {
    values.iter().map(|&v| v.bit_or(mask)).collect()
}

/// Elementwise bitwise XOR (`v ^ mask`) across a slice of any [`BitInt`] width.
///
/// Reproduces `numpy.bitwise_xor(values, mask)`.
pub fn bit_xor_slice<T: BitInt>(values: &[T], mask: T) -> Vec<T> {
    values.iter().map(|&v| v.bit_xor(mask)).collect()
}

/// Elementwise bitwise NOT (`!v`) across a slice of any [`BitInt`] width.
///
/// Reproduces `numpy.invert(values)`.
pub fn bit_not_slice<T: BitInt>(values: &[T]) -> Vec<T> {
    values.iter().map(|&v| v.bit_not()).collect()
}

/// Elementwise logical left shift ([`shift_left`]) across a slice of any [`BitInt`] width.
///
/// Returns all zeros when `places >= T::BITS`. Reproduces `numpy.left_shift(values, places)`.
pub fn shift_left_slice<T: BitInt>(values: &[T], places: u32) -> Vec<T> {
    if places >= T::BITS {
        let zero = T::one().bit_xor(T::one());
        return vec![zero; values.len()];
    }
    values.iter().map(|&v| v.shl_clamped(places)).collect()
}

/// Elementwise typed right shift ([`shift_right_typed`]) across a slice of any [`BitInt`]
/// width: arithmetic for signed slices, logical for unsigned slices, clamped for
/// `places >= T::BITS`.
///
/// Reproduces `numpy.right_shift(values, places)`.
pub fn shift_right_slice<T: BitInt>(values: &[T], places: u32) -> Vec<T> {
    values.iter().map(|&v| v.shr_clamped(places)).collect()
}

/// Elementwise [`has_bit`] across a slice of any [`BitInt`] width.
///
/// Returns all `false` without panicking when `bit >= T::BITS`.
/// Reproduces `((values >> bit) & 1) != 0` at native integer width.
pub fn has_bit_slice<T: BitInt>(values: &[T], bit: u32) -> Vec<bool> {
    if bit >= T::BITS {
        return vec![false; values.len()];
    }
    let mask = T::one().shl_clamped(bit);
    values.iter().map(|&v| !v.bit_and(mask).is_zero()).collect()
}

/// Elementwise [`has_all_bits`] (`(v & mask) == mask`) across a slice of any [`BitInt`] width.
///
/// Reproduces coffea's `GenPart.hasFlags([...])` at native `i16`/`u16`/`i32` width.
pub fn has_all_bits_slice<T: BitInt>(values: &[T], mask: T) -> Vec<bool> {
    values.iter().map(|&v| v.bit_and(mask) == mask).collect()
}

/// Elementwise [`has_any_bits`] (`(v & mask) != 0`) across a slice of any [`BitInt`] width.
///
/// Reproduces `(values & mask) != 0` at native integer width.
pub fn has_any_bits_slice<T: BitInt>(values: &[T], mask: T) -> Vec<bool> {
    values.iter().map(|&v| !v.bit_and(mask).is_zero()).collect()
}

/// Elementwise [`extract_bits`] across a slice of any [`BitInt`] width.
///
/// Returns all zeros when `width == 0` or `shift >= T::BITS`. Operates on each element's
/// zero-extended `T::BITS`-wide representation so signed NanoAOD bitmaps unpack cleanly.
pub fn extract_bits_slice<T: BitInt>(values: &[T], shift: u32, width: u32) -> Vec<u64> {
    if width == 0 || shift >= T::BITS {
        return vec![0; values.len()];
    }
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    values
        .iter()
        .map(|&v| (v.to_u64_bits() >> shift) & mask)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packed_working_point_is_read_from_its_three_bits() {
        // Three working points packed three bits apart, as `vidNestedWPBitmap` is.
        let packed = (0b111 << 6) | (0b010 << 3) | 0b100;
        assert_eq!(bit_and(shift_right(packed, 0, false), 0b111), 0b100);
        assert_eq!(bit_and(shift_right(packed, 3, false), 0b111), 0b010);
        assert_eq!(bit_and(shift_right(packed, 6, false), 0b111), 0b111);
    }

    #[test]
    fn the_sign_is_kept_for_signed_and_not_for_unsigned() {
        assert_eq!(shift_right(-8, 1, false), -4);
        assert_eq!(shift_right(-1, 63, true), 1);
        assert_eq!(shift_right(-1, 70, false), -1);
        assert_eq!(shift_right(-1, 70, true), 0);
    }

    #[test]
    fn generic_scalar_bitwise_and_shift_ops_across_widths() {
        assert_eq!(bit_or(0b1010_u8, 0b0101_u8), 0b1111_u8);
        assert_eq!(bit_xor(0b1010_u16, 0b1100_u16), 0b0110_u16);
        assert_eq!(bit_not(0_u8), 0xff_u8);
        assert_eq!(bit_not(0_i32), -1_i32);

        // Left shift clamping at and above T::BITS.
        assert_eq!(shift_left(1_u8, 7), 0x80_u8);
        assert_eq!(shift_left(1_u8, 8), 0_u8);
        assert_eq!(shift_left(1_u8, 100), 0_u8);
        assert_eq!(shift_left(1_i8, 7), i8::MIN);
        assert_eq!(shift_left(-1_i16, 16), 0_i16);

        // Typed right shift: logical for unsigned, arithmetic for signed.
        assert_eq!(shift_right_typed(0x80_u8, 7), 1_u8);
        assert_eq!(shift_right_typed(0xff_u8, 8), 0_u8);
        assert_eq!(shift_right_typed(-8_i8, 1), -4_i8);
        assert_eq!(shift_right_typed(-1_i8, 8), -1_i8);
        assert_eq!(shift_right_typed(7_i8, 8), 0_i8);
        assert_eq!(shift_right_typed(i64::MIN, 63), -1_i64);
        assert_eq!(shift_right_typed(u64::MAX, 63), 1_u64);
        assert_eq!(shift_right_typed(u64::MAX, 64), 0_u64);
    }

    #[test]
    fn flag_testing_extract_bits_and_popcount() {
        // NanoAOD Jet_jetId (u8/i32): bit 1 = tight, bit 2 = tightLepVeto.
        assert!(!has_bit(0b0001_u8, 1));
        assert!(has_bit(0b0010_u8, 1));
        assert!(has_bit(i8::MIN, 7));
        assert!(!has_bit(-1_i8, 8));
        assert!(!has_bit(u64::MAX, 64));

        // GenPart_statusFlags (i16): bit 8 = isHardProcess, bit 13 = isLastCopy.
        let mask: i16 = (1 << 8) | (1 << 13);
        let both: i16 = mask | (1 << 0);
        let one: i16 = 1 << 8;
        assert!(has_all_bits(both, mask));
        assert!(!has_all_bits(one, mask));
        assert!(has_all_bits(0_i16, 0_i16));

        assert!(has_any_bits(one, mask));
        assert!(!has_any_bits(1_i16, mask));
        assert!(!has_any_bits(-1_i16, 0_i16));

        // extract_bits handles signed high-bit values without sign extension.
        assert_eq!(extract_bits(-1_i16, 12, 8), 0x0f);
        assert_eq!(extract_bits(i16::MIN, 12, 4), 0x08);
        assert_eq!(extract_bits(-1_i32, 0, 0), 0);
        assert_eq!(extract_bits(-1_i32, 32, 3), 0);
        assert_eq!(extract_bits(u64::MAX, 0, 64), u64::MAX);
        assert_eq!(extract_bits(u64::MAX, 0, 100), u64::MAX);
        assert_eq!(extract_bits(u64::MAX, 60, 10), 0x0f);

        // Electron_vidNestedWPBitmap: 10 x 3-bit cuts packed into i32.
        let vid: i32 = (0b100 << 27) | (0b011 << 21) | (0b010 << 3) | 0b101;
        assert_eq!(extract_bits(vid, 0, 3), 0b101);
        assert_eq!(extract_bits(vid, 3, 3), 0b010);
        assert_eq!(extract_bits(vid, 21, 3), 0b011);
        assert_eq!(extract_bits(vid, 27, 3), 0b100);

        // popcount on u64 (unambiguous two's-complement vs NumPy abs(x)).
        assert_eq!(popcount(0), 0);
        assert_eq!(popcount(0b1011_0100), 4);
        assert_eq!(popcount(u64::MAX), 64);
        assert_eq!(popcount((-1_i16).to_u64_bits()), 16);
    }

    #[test]
    fn narrow_slice_ops_match_scalars_across_bit_int_types() {
        let jet_id: [u8; 5] = [0, 1, 2, 6, 7];
        assert_eq!(bit_and_slice(&jet_id, 2), [0, 0, 2, 2, 2]);
        assert_eq!(bit_or_slice(&jet_id, 1), [1, 1, 3, 7, 7]);
        assert_eq!(bit_xor_slice(&jet_id, 0b111), [7, 6, 5, 1, 0]);
        assert_eq!(bit_not_slice(&[0_u8, 0xff]), [0xff_u8, 0]);
        assert_eq!(shift_left_slice(&jet_id, 1), [0, 2, 4, 12, 14]);
        assert_eq!(shift_left_slice(&jet_id, 8), [0, 0, 0, 0, 0]);
        assert_eq!(shift_right_slice(&jet_id, 1), [0, 0, 1, 3, 3]);
        assert_eq!(shift_right_slice(&[-8_i16, 8, -1], 2), [-2, 2, -1]);
        assert_eq!(shift_right_slice(&[-8_i16, 8, -1], 16), [-1, 0, -1]);

        assert_eq!(has_bit_slice(&jet_id, 1), [false, false, true, true, true]);
        assert_eq!(has_bit_slice(&jet_id, 8), [false; 5]);

        let gp_flags: [i16; 4] = [0, 1 << 8, (1 << 8) | (1 << 13), -1];
        let req = (1_i16 << 8) | (1_i16 << 13);
        assert_eq!(
            has_all_bits_slice(&gp_flags, req),
            [false, false, true, true]
        );
        assert_eq!(
            has_any_bits_slice(&gp_flags, req),
            [false, true, true, true]
        );

        let vids: [i32; 3] = [0b100_011_010, -1, 0];
        assert_eq!(extract_bits_slice(&vids, 3, 3), [0b011, 0b111, 0]);
        assert_eq!(extract_bits_slice(&vids, 30, 4), [0, 0b11, 0]);
        assert_eq!(extract_bits_slice(&vids, 32, 3), [0, 0, 0]);
        assert_eq!(extract_bits_slice(&vids, 0, 0), [0, 0, 0]);
    }
}

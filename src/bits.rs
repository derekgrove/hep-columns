//! Bit operations on whole numbers, for unpacking the flags that NanoAOD packs into one
//! integer.

/// The bits of `value` that are also set in `mask`: `value & mask`.
///
/// Reproduces `numpy.bitwise_and`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.bitwise_and.html>
pub fn bit_and(value: i64, mask: i64) -> i64 {
    value & mask
}

/// `value` shifted right by `places` bits. A signed number keeps its sign, as NumPy's
/// arithmetic shift does; an unsigned number, held here by its bits, is shifted as the
/// unsigned number it is.
///
/// Reproduces `numpy.right_shift`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.right_shift.html>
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
}

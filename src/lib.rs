#![doc = include_str!("../README.md")]
//!
//! ## Notes on the implementation
//!
//! The functions know nothing of `.rvr` files, expressions or any program: they take slices of
//! numbers and give back numbers, so that a formula can be checked without reading anything
//! else. Where a column is stored in 32 bits, the caller rounds a result once at the
//! end; a chain of 32-bit operations in NumPy can differ from that in the last digit. No
//! operation between two lists allocates a table of pairs: it walks them and keeps only its
//! answer. No loop here is a loop over the analysis: each one is the "for every event" or "for
//! every member" that a columnar call hides, written out once.

pub mod angles;
pub mod bits;
pub mod lists;
pub mod tables;
pub mod vectors;

/// A list-per-event result: `offsets` with one more entry than events, and the values of
/// every list laid end to end.
#[derive(Clone, Debug, PartialEq)]
pub struct Jagged<T> {
    pub offsets: Vec<usize>,
    pub values: Vec<T>,
}

/// The number of events a jagged array's offsets describe.
pub fn events(offsets: &[usize]) -> usize {
    offsets.len().saturating_sub(1)
}

/// The members of one event's list, as positions into the values.
pub fn members(offsets: &[usize], event: usize) -> std::ops::Range<usize> {
    offsets[event]..offsets[event + 1]
}

#[cfg(test)]
mod tests {
    /// Every public function and method of the crate is named in the README, its documentation.
    #[test]
    fn the_readme_names_every_public_function() {
        let readme = include_str!("../README.md");
        let sources = [
            include_str!("lib.rs"),
            include_str!("angles.rs"),
            include_str!("bits.rs"),
            include_str!("lists.rs"),
            include_str!("tables.rs"),
            include_str!("vectors.rs"),
        ];
        let mut named = 0;
        for source in sources {
            for line in source.lines() {
                let Some(rest) = line.trim_start().strip_prefix("pub fn ") else {
                    continue;
                };
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                let forms = [
                    format!("`{name}"),
                    format!(".{name}("),
                    format!("::{name}("),
                ];
                assert!(
                    forms.iter().any(|form| readme.contains(form.as_str())),
                    "the README does not name {name}"
                );
                named += 1;
            }
        }
        assert!(named >= 24, "only {named} public functions found");
    }
}

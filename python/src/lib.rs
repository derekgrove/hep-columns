#![forbid(unsafe_code)]
#![allow(clippy::type_complexity)]
//! Native PyO3 extension module `_hep_columns` for the Python `hep-columns` package.
//!
//! All computational kernels release the Python GIL (`py.detach(...)`) so `hep-columns`
//! SIMD and `rayon` parallelism run unblocked. `f32` and `f64` NumPy buffers are borrowed
//! zero-copy when C-contiguous, and narrow integer dtypes (`i8`/`u8`/`i16`/`u16`/`i32`/`u32`/
//! `i64`/`u64`) operate at their native memory width.

mod analysis;
mod angles;
mod bits;
mod convert;
mod hist;
mod lists;
mod reduce;
mod tables;
mod vectors;

use pyo3::prelude::*;

#[pymodule]
fn _hep_columns(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    angles::register(m)?;
    vectors::register(m)?;
    lists::register(m)?;
    reduce::register(m)?;
    tables::register(m)?;
    bits::register(m)?;
    analysis::register(m)?;
    hist::register(m)?;
    Ok(())
}

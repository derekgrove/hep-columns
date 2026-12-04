use hep_columns::hist;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadwriteArray1, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::convert::{check_same_len, usize_vec_to_i64, FloatInput};

fn validate_regular_py(bins: usize, lower: f64, upper: f64, fn_name: &str) -> PyResult<()> {
    if bins == 0 {
        return Err(PyValueError::new_err(format!(
            "{fn_name}: regular axis must have at least 1 bin"
        )));
    }
    if !(lower.is_finite() && upper.is_finite() && lower < upper) {
        return Err(PyValueError::new_err(format!(
            "{fn_name}: regular axis requires finite bounds with lower < upper (got [{lower}, {upper}))"
        )));
    }
    Ok(())
}

fn validate_edges_py(edges: &[f64], fn_name: &str) -> PyResult<()> {
    if edges.len() < 2 {
        return Err(PyValueError::new_err(format!(
            "{fn_name}: variable axis requires at least 2 edges (got {})",
            edges.len()
        )));
    }
    for (i, &e) in edges.iter().enumerate() {
        if !e.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{fn_name}: edge {i} is not finite ({e})"
            )));
        }
    }
    for (i, pair) in edges.windows(2).enumerate() {
        if pair[0] >= pair[1] {
            return Err(PyValueError::new_err(format!(
                "{fn_name}: edges must be strictly increasing (edge {i} = {} >= edge {} = {})",
                pair[0],
                i + 1,
                pair[1]
            )));
        }
    }
    Ok(())
}

#[pyfunction]
pub fn searchsorted_left<'py>(
    py: Python<'py>,
    edges: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let fe = FloatInput::extract(edges, "edges")?;
    let fv = FloatInput::extract(values, "values")?;
    let ce = fe.to_f64_cow();
    let es = ce.as_ref();
    let out = match &fv {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::searchsorted_left(es, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::searchsorted_left(es, sl))
        }
    };
    usize_vec_to_i64(py, out)
}

#[pyfunction]
pub fn searchsorted_right<'py>(
    py: Python<'py>,
    edges: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let fe = FloatInput::extract(edges, "edges")?;
    let fv = FloatInput::extract(values, "values")?;
    let ce = fe.to_f64_cow();
    let es = ce.as_ref();
    let out = match &fv {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::searchsorted_right(es, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::searchsorted_right(es, sl))
        }
    };
    usize_vec_to_i64(py, out)
}

#[pyfunction]
#[pyo3(signature = (bins, lower, upper, values, counts = None))]
pub fn fill_1d_regular<'py>(
    py: Python<'py>,
    bins: usize,
    lower: f64,
    upper: f64,
    values: &Bound<'py, PyAny>,
    counts: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    validate_regular_py(bins, lower, upper, "fill_1d_regular")?;
    let cells = bins
        .checked_add(2)
        .ok_or_else(|| PyValueError::new_err("fill_1d_regular: bin count overflow"))?;
    let fv = FloatInput::extract(values, "values")?;
    if let Some(buf_obj) = counts {
        let mut rw = buf_obj
            .extract::<PyReadwriteArray1<'py, i64>>()
            .map_err(|e| {
                PyTypeError::new_err(format!(
                    "fill_1d_regular: counts must be a writable 1D int64 NumPy array ({e})"
                ))
            })?;
        let buf = rw.as_slice_mut().map_err(|e| {
            PyValueError::new_err(format!(
                "fill_1d_regular: counts must be C-contiguous ({e})"
            ))
        })?;
        if buf.len() != cells {
            return Err(PyValueError::new_err(format!(
                "fill_1d_regular: counts length ({}) must equal bins + 2 ({cells})",
                buf.len()
            )));
        }
        match &fv {
            FloatInput::F64(s) => {
                let sl = s.as_slice();
                py.detach(|| hist::fill_1d_regular(bins, lower, upper, sl, buf));
            }
            FloatInput::F32(s) => {
                let sl = s.as_slice();
                py.detach(|| hist::fill_1d_regular(bins, lower, upper, sl, buf));
            }
        }
        drop(rw);
        return Ok(buf_obj.cast::<PyArray1<i64>>()?.clone());
    }
    let mut out = vec![0_i64; cells];
    match &fv {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::fill_1d_regular(bins, lower, upper, sl, &mut out));
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::fill_1d_regular(bins, lower, upper, sl, &mut out));
        }
    }
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (edges, values, counts = None))]
pub fn fill_1d_variable<'py>(
    py: Python<'py>,
    edges: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    counts: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let fe = FloatInput::extract(edges, "edges")?;
    let ce = fe.to_f64_cow();
    let es = ce.as_ref();
    validate_edges_py(es, "fill_1d_variable")?;
    let cells = es.len() + 1;
    let fv = FloatInput::extract(values, "values")?;
    if let Some(buf_obj) = counts {
        let mut rw = buf_obj
            .extract::<PyReadwriteArray1<'py, i64>>()
            .map_err(|e| {
                PyTypeError::new_err(format!(
                    "fill_1d_variable: counts must be a writable 1D int64 NumPy array ({e})"
                ))
            })?;
        let buf = rw.as_slice_mut().map_err(|e| {
            PyValueError::new_err(format!(
                "fill_1d_variable: counts must be C-contiguous ({e})"
            ))
        })?;
        if buf.len() != cells {
            return Err(PyValueError::new_err(format!(
                "fill_1d_variable: counts length ({}) must equal len(edges) + 1 ({cells})",
                buf.len()
            )));
        }
        match &fv {
            FloatInput::F64(s) => {
                let sl = s.as_slice();
                py.detach(|| hist::fill_1d_variable(es, sl, buf));
            }
            FloatInput::F32(s) => {
                let sl = s.as_slice();
                py.detach(|| hist::fill_1d_variable(es, sl, buf));
            }
        }
        drop(rw);
        return Ok(buf_obj.cast::<PyArray1<i64>>()?.clone());
    }
    let mut out = vec![0_i64; cells];
    match &fv {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::fill_1d_variable(es, sl, &mut out));
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::fill_1d_variable(es, sl, &mut out));
        }
    }
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (bins, lower, upper, values, weights, sumw = None, sumw2 = None))]
pub fn fill_weighted_1d_regular<'py>(
    py: Python<'py>,
    bins: usize,
    lower: f64,
    upper: f64,
    values: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    sumw: Option<&Bound<'py, PyAny>>,
    sumw2: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    validate_regular_py(bins, lower, upper, "fill_weighted_1d_regular")?;
    let cells = bins
        .checked_add(2)
        .ok_or_else(|| PyValueError::new_err("fill_weighted_1d_regular: bin count overflow"))?;
    let fv = FloatInput::extract(values, "values")?;
    let fw = FloatInput::extract(weights, "weights")?;
    check_same_len(
        fv.len(),
        fw.len(),
        "fill_weighted_1d_regular",
        "values",
        "weights",
    )?;
    let wc = fw.to_f64_cow();
    let ws = wc.as_ref();
    match (sumw, sumw2) {
        (Some(sw_obj), Some(sw2_obj)) => {
            let mut rw1 = sw_obj
                .extract::<PyReadwriteArray1<'py, f64>>()
                .map_err(|e| {
                    PyTypeError::new_err(format!(
                        "fill_weighted_1d_regular: sumw must be a writable 1D float64 NumPy array ({e})"
                    ))
                })?;
            let mut rw2 = sw2_obj
                .extract::<PyReadwriteArray1<'py, f64>>()
                .map_err(|e| {
                    PyTypeError::new_err(format!(
                        "fill_weighted_1d_regular: sumw2 must be a writable 1D float64 NumPy array ({e})"
                    ))
                })?;
            let b1 = rw1.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!(
                    "fill_weighted_1d_regular: sumw must be C-contiguous ({e})"
                ))
            })?;
            let b2 = rw2.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!(
                    "fill_weighted_1d_regular: sumw2 must be C-contiguous ({e})"
                ))
            })?;
            if b1.len() != cells || b2.len() != cells {
                return Err(PyValueError::new_err(format!(
                    "fill_weighted_1d_regular: sumw ({}) and sumw2 ({}) lengths must equal bins + 2 ({cells})",
                    b1.len(),
                    b2.len()
                )));
            }
            match &fv {
                FloatInput::F64(s) => {
                    let sl = s.as_slice();
                    py.detach(|| {
                        hist::fill_weighted_1d_regular(bins, lower, upper, sl, ws, b1, b2)
                    });
                }
                FloatInput::F32(s) => {
                    let sl = s.as_slice();
                    py.detach(|| {
                        hist::fill_weighted_1d_regular(bins, lower, upper, sl, ws, b1, b2)
                    });
                }
            }
            drop(rw1);
            drop(rw2);
            Ok((
                sw_obj.cast::<PyArray1<f64>>()?.clone(),
                sw2_obj.cast::<PyArray1<f64>>()?.clone(),
            ))
        }
        (None, None) => {
            let mut sw = vec![0.0_f64; cells];
            let mut sw2 = vec![0.0_f64; cells];
            match &fv {
                FloatInput::F64(s) => {
                    let sl = s.as_slice();
                    py.detach(|| {
                        hist::fill_weighted_1d_regular(
                            bins, lower, upper, sl, ws, &mut sw, &mut sw2,
                        )
                    });
                }
                FloatInput::F32(s) => {
                    let sl = s.as_slice();
                    py.detach(|| {
                        hist::fill_weighted_1d_regular(
                            bins, lower, upper, sl, ws, &mut sw, &mut sw2,
                        )
                    });
                }
            }
            Ok((sw.into_pyarray(py), sw2.into_pyarray(py)))
        }
        _ => Err(PyValueError::new_err(
            "fill_weighted_1d_regular: sumw and sumw2 must either both be provided or both be None",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (edges, values, weights, sumw = None, sumw2 = None))]
pub fn fill_weighted_1d_variable<'py>(
    py: Python<'py>,
    edges: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    sumw: Option<&Bound<'py, PyAny>>,
    sumw2: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let fe = FloatInput::extract(edges, "edges")?;
    let ce = fe.to_f64_cow();
    let es = ce.as_ref();
    validate_edges_py(es, "fill_weighted_1d_variable")?;
    let cells = es.len() + 1;
    let fv = FloatInput::extract(values, "values")?;
    let fw = FloatInput::extract(weights, "weights")?;
    check_same_len(
        fv.len(),
        fw.len(),
        "fill_weighted_1d_variable",
        "values",
        "weights",
    )?;
    let wc = fw.to_f64_cow();
    let ws = wc.as_ref();
    match (sumw, sumw2) {
        (Some(sw_obj), Some(sw2_obj)) => {
            let mut rw1 = sw_obj
                .extract::<PyReadwriteArray1<'py, f64>>()
                .map_err(|e| {
                    PyTypeError::new_err(format!(
                        "fill_weighted_1d_variable: sumw must be a writable 1D float64 NumPy array ({e})"
                    ))
                })?;
            let mut rw2 = sw2_obj
                .extract::<PyReadwriteArray1<'py, f64>>()
                .map_err(|e| {
                    PyTypeError::new_err(format!(
                        "fill_weighted_1d_variable: sumw2 must be a writable 1D float64 NumPy array ({e})"
                    ))
                })?;
            let b1 = rw1.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!(
                    "fill_weighted_1d_variable: sumw must be C-contiguous ({e})"
                ))
            })?;
            let b2 = rw2.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!(
                    "fill_weighted_1d_variable: sumw2 must be C-contiguous ({e})"
                ))
            })?;
            if b1.len() != cells || b2.len() != cells {
                return Err(PyValueError::new_err(format!(
                    "fill_weighted_1d_variable: sumw ({}) and sumw2 ({}) lengths must equal len(edges) + 1 ({cells})",
                    b1.len(),
                    b2.len()
                )));
            }
            match &fv {
                FloatInput::F64(s) => {
                    let sl = s.as_slice();
                    py.detach(|| hist::fill_weighted_1d_variable(es, sl, ws, b1, b2));
                }
                FloatInput::F32(s) => {
                    let sl = s.as_slice();
                    py.detach(|| hist::fill_weighted_1d_variable(es, sl, ws, b1, b2));
                }
            }
            drop(rw1);
            drop(rw2);
            Ok((
                sw_obj.cast::<PyArray1<f64>>()?.clone(),
                sw2_obj.cast::<PyArray1<f64>>()?.clone(),
            ))
        }
        (None, None) => {
            let mut sw = vec![0.0_f64; cells];
            let mut sw2 = vec![0.0_f64; cells];
            match &fv {
                FloatInput::F64(s) => {
                    let sl = s.as_slice();
                    py.detach(|| {
                        hist::fill_weighted_1d_variable(es, sl, ws, &mut sw, &mut sw2)
                    });
                }
                FloatInput::F32(s) => {
                    let sl = s.as_slice();
                    py.detach(|| {
                        hist::fill_weighted_1d_variable(es, sl, ws, &mut sw, &mut sw2)
                    });
                }
            }
            Ok((sw.into_pyarray(py), sw2.into_pyarray(py)))
        }
        _ => Err(PyValueError::new_err(
            "fill_weighted_1d_variable: sumw and sumw2 must either both be provided or both be None",
        )),
    }
}

#[pyfunction]
pub fn fill_multi_weight_1d_regular<'py>(
    py: Python<'py>,
    bins: usize,
    lower: f64,
    upper: f64,
    values: &Bound<'py, PyAny>,
    weights_list: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    validate_regular_py(bins, lower, upper, "fill_multi_weight_1d_regular")?;
    let cells = bins
        .checked_add(2)
        .ok_or_else(|| PyValueError::new_err("fill_multi_weight_1d_regular: bin count overflow"))?;
    let fv = FloatInput::extract(values, "values")?;
    let mut parsed_w = Vec::with_capacity(weights_list.len());
    for (k, obj) in weights_list.iter().enumerate() {
        let fw = FloatInput::extract(obj, &format!("weights[{k}]"))?;
        if fw.len() != fv.len() {
            return Err(PyValueError::new_err(format!(
                "fill_multi_weight_1d_regular: weights[{k}] length ({}) != values length ({})",
                fw.len(),
                fv.len()
            )));
        }
        parsed_w.push(fw);
    }
    let w_cows: Vec<_> = parsed_w.iter().map(FloatInput::to_f64_cow).collect();
    let w_slices: Vec<&[f64]> = w_cows.iter().map(|c| c.as_ref()).collect();
    let n_sys = w_slices.len();
    let mut sw = vec![vec![0.0_f64; cells]; n_sys];
    let mut sw2 = vec![vec![0.0_f64; cells]; n_sys];
    match &fv {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| {
                hist::fill_multi_weight_1d_regular(
                    bins, lower, upper, sl, &w_slices, &mut sw, &mut sw2,
                )
            });
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| {
                hist::fill_multi_weight_1d_regular(
                    bins, lower, upper, sl, &w_slices, &mut sw, &mut sw2,
                )
            });
        }
    }
    let out1 = PyArray2::from_vec2(py, &sw)
        .map_err(|e| PyValueError::new_err(format!("fill_multi_weight_1d_regular: {e}")))?;
    let out2 = PyArray2::from_vec2(py, &sw2)
        .map_err(|e| PyValueError::new_err(format!("fill_multi_weight_1d_regular: {e}")))?;
    Ok((out1, out2))
}

#[pyfunction]
pub fn fill_multi_weight_1d_variable<'py>(
    py: Python<'py>,
    edges: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    weights_list: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let fe = FloatInput::extract(edges, "edges")?;
    let ce = fe.to_f64_cow();
    let es = ce.as_ref();
    validate_edges_py(es, "fill_multi_weight_1d_variable")?;
    let cells = es.len() + 1;
    let fv = FloatInput::extract(values, "values")?;
    let mut parsed_w = Vec::with_capacity(weights_list.len());
    for (k, obj) in weights_list.iter().enumerate() {
        let fw = FloatInput::extract(obj, &format!("weights[{k}]"))?;
        if fw.len() != fv.len() {
            return Err(PyValueError::new_err(format!(
                "fill_multi_weight_1d_variable: weights[{k}] length ({}) != values length ({})",
                fw.len(),
                fv.len()
            )));
        }
        parsed_w.push(fw);
    }
    let w_cows: Vec<_> = parsed_w.iter().map(FloatInput::to_f64_cow).collect();
    let w_slices: Vec<&[f64]> = w_cows.iter().map(|c| c.as_ref()).collect();
    let n_sys = w_slices.len();
    let mut sw = vec![vec![0.0_f64; cells]; n_sys];
    let mut sw2 = vec![vec![0.0_f64; cells]; n_sys];
    match &fv {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::fill_multi_weight_1d_variable(es, sl, &w_slices, &mut sw, &mut sw2));
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| hist::fill_multi_weight_1d_variable(es, sl, &w_slices, &mut sw, &mut sw2));
        }
    }
    let out1 = PyArray2::from_vec2(py, &sw)
        .map_err(|e| PyValueError::new_err(format!("fill_multi_weight_1d_variable: {e}")))?;
    let out2 = PyArray2::from_vec2(py, &sw2)
        .map_err(|e| PyValueError::new_err(format!("fill_multi_weight_1d_variable: {e}")))?;
    Ok((out1, out2))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x_bins, x_low, x_up, y_bins, y_low, y_up, x, y, weights = None, sumw = None, sumw2 = None))]
pub fn fill_weighted_2d_regular<'py>(
    py: Python<'py>,
    x_bins: usize,
    x_low: f64,
    x_up: f64,
    y_bins: usize,
    y_low: f64,
    y_up: f64,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    sumw: Option<&Bound<'py, PyAny>>,
    sumw2: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    validate_regular_py(x_bins, x_low, x_up, "fill_weighted_2d_regular (x)")?;
    validate_regular_py(y_bins, y_low, y_up, "fill_weighted_2d_regular (y)")?;
    let nx_ext = x_bins
        .checked_add(2)
        .ok_or_else(|| PyValueError::new_err("fill_weighted_2d_regular: x_bins overflow"))?;
    let ny_ext = y_bins
        .checked_add(2)
        .ok_or_else(|| PyValueError::new_err("fill_weighted_2d_regular: y_bins overflow"))?;
    let cells = nx_ext
        .checked_mul(ny_ext)
        .ok_or_else(|| PyValueError::new_err("fill_weighted_2d_regular: cell count overflow"))?;
    let fx = FloatInput::extract(x, "x")?;
    let fy = FloatInput::extract(y, "y")?;
    check_same_len(fx.len(), fy.len(), "fill_weighted_2d_regular", "x", "y")?;
    let fw = weights
        .map(|w| FloatInput::extract(w, "weights"))
        .transpose()?;
    if let Some(ref w) = fw {
        check_same_len(
            fx.len(),
            w.len(),
            "fill_weighted_2d_regular",
            "x",
            "weights",
        )?;
    }
    let wc = fw.as_ref().map(FloatInput::to_f64_cow);
    let ws = wc.as_deref();
    match (sumw, sumw2) {
        (Some(sw_obj), Some(sw2_obj)) => {
            let mut rw1 = sw_obj
                .extract::<numpy::PyReadwriteArray2<'py, f64>>()
                .map_err(|e| {
                    PyTypeError::new_err(format!(
                        "fill_weighted_2d_regular: sumw must be a writable 2D float64 NumPy array ({e})"
                    ))
                })?;
            let mut rw2 = sw2_obj
                .extract::<numpy::PyReadwriteArray2<'py, f64>>()
                .map_err(|e| {
                    PyTypeError::new_err(format!(
                        "fill_weighted_2d_regular: sumw2 must be a writable 2D float64 NumPy array ({e})"
                    ))
                })?;
            if rw1.shape() != [nx_ext, ny_ext] || rw2.shape() != [nx_ext, ny_ext] {
                return Err(PyValueError::new_err(format!(
                    "fill_weighted_2d_regular: sumw ({:?}) and sumw2 ({:?}) shapes must equal ({nx_ext}, {ny_ext})",
                    rw1.shape(),
                    rw2.shape()
                )));
            }
            let b1 = rw1.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!(
                    "fill_weighted_2d_regular: sumw must be C-contiguous ({e})"
                ))
            })?;
            let b2 = rw2.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!(
                    "fill_weighted_2d_regular: sumw2 must be C-contiguous ({e})"
                ))
            })?;
            match (&fx, &fy) {
                (FloatInput::F64(sx), FloatInput::F64(sy)) => {
                    let (xs, ys) = (sx.as_slice(), sy.as_slice());
                    py.detach(|| {
                        hist::fill_weighted_2d_regular(
                            x_bins, x_low, x_up, y_bins, y_low, y_up, xs, ys, ws, b1, b2,
                        )
                    });
                }
                (FloatInput::F32(sx), FloatInput::F32(sy)) => {
                    let (xs, ys) = (sx.as_slice(), sy.as_slice());
                    py.detach(|| {
                        hist::fill_weighted_2d_regular(
                            x_bins, x_low, x_up, y_bins, y_low, y_up, xs, ys, ws, b1, b2,
                        )
                    });
                }
                _ => {
                    let (cx, cy) = (fx.to_f64_cow(), fy.to_f64_cow());
                    py.detach(|| {
                        hist::fill_weighted_2d_regular(
                            x_bins,
                            x_low,
                            x_up,
                            y_bins,
                            y_low,
                            y_up,
                            cx.as_ref(),
                            cy.as_ref(),
                            ws,
                            b1,
                            b2,
                        )
                    });
                }
            }
            drop(rw1);
            drop(rw2);
            Ok((
                sw_obj.cast::<PyArray2<f64>>()?.clone(),
                sw2_obj.cast::<PyArray2<f64>>()?.clone(),
            ))
        }
        (None, None) => {
            let mut sw = vec![0.0_f64; cells];
            let mut sw2 = vec![0.0_f64; cells];
            match (&fx, &fy) {
                (FloatInput::F64(sx), FloatInput::F64(sy)) => {
                    let (xs, ys) = (sx.as_slice(), sy.as_slice());
                    py.detach(|| {
                        hist::fill_weighted_2d_regular(
                            x_bins, x_low, x_up, y_bins, y_low, y_up, xs, ys, ws, &mut sw, &mut sw2,
                        )
                    });
                }
                (FloatInput::F32(sx), FloatInput::F32(sy)) => {
                    let (xs, ys) = (sx.as_slice(), sy.as_slice());
                    py.detach(|| {
                        hist::fill_weighted_2d_regular(
                            x_bins, x_low, x_up, y_bins, y_low, y_up, xs, ys, ws, &mut sw, &mut sw2,
                        )
                    });
                }
                _ => {
                    let (cx, cy) = (fx.to_f64_cow(), fy.to_f64_cow());
                    py.detach(|| {
                        hist::fill_weighted_2d_regular(
                            x_bins,
                            x_low,
                            x_up,
                            y_bins,
                            y_low,
                            y_up,
                            cx.as_ref(),
                            cy.as_ref(),
                            ws,
                            &mut sw,
                            &mut sw2,
                        )
                    });
                }
            }
            let a1 = sw
                .into_pyarray(py)
                .reshape([nx_ext, ny_ext])
                .map_err(|e| PyValueError::new_err(format!("fill_weighted_2d_regular: {e}")))?;
            let a2 = sw2
                .into_pyarray(py)
                .reshape([nx_ext, ny_ext])
                .map_err(|e| PyValueError::new_err(format!("fill_weighted_2d_regular: {e}")))?;
            Ok((a1, a2))
        }
        _ => Err(PyValueError::new_err(
            "fill_weighted_2d_regular: sumw and sumw2 must either both be provided or both be None",
        )),
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x_edges, y_edges, x, y, weights = None, sumw = None, sumw2 = None))]
pub fn fill_weighted_2d_variable<'py>(
    py: Python<'py>,
    x_edges: &Bound<'py, PyAny>,
    y_edges: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    sumw: Option<&Bound<'py, PyAny>>,
    sumw2: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let fxe = FloatInput::extract(x_edges, "x_edges")?;
    let fye = FloatInput::extract(y_edges, "y_edges")?;
    let (cxe, cye) = (fxe.to_f64_cow(), fye.to_f64_cow());
    let (xes, yes) = (cxe.as_ref(), cye.as_ref());
    validate_edges_py(xes, "fill_weighted_2d_variable (x)")?;
    validate_edges_py(yes, "fill_weighted_2d_variable (y)")?;
    let nx_ext = xes.len() + 1;
    let ny_ext = yes.len() + 1;
    let cells = nx_ext
        .checked_mul(ny_ext)
        .ok_or_else(|| PyValueError::new_err("fill_weighted_2d_variable: cell count overflow"))?;
    let fx = FloatInput::extract(x, "x")?;
    let fy = FloatInput::extract(y, "y")?;
    check_same_len(fx.len(), fy.len(), "fill_weighted_2d_variable", "x", "y")?;
    let fw = weights
        .map(|w| FloatInput::extract(w, "weights"))
        .transpose()?;
    if let Some(ref w) = fw {
        check_same_len(
            fx.len(),
            w.len(),
            "fill_weighted_2d_variable",
            "x",
            "weights",
        )?;
    }
    let wc = fw.as_ref().map(FloatInput::to_f64_cow);
    let ws = wc.as_deref();
    match (sumw, sumw2) {
        (Some(sw_obj), Some(sw2_obj)) => {
            let mut rw1 = sw_obj
                .extract::<numpy::PyReadwriteArray2<'py, f64>>()
                .map_err(|e| {
                    PyTypeError::new_err(format!(
                        "fill_weighted_2d_variable: sumw must be a writable 2D float64 NumPy array ({e})"
                    ))
                })?;
            let mut rw2 = sw2_obj
                .extract::<numpy::PyReadwriteArray2<'py, f64>>()
                .map_err(|e| {
                    PyTypeError::new_err(format!(
                        "fill_weighted_2d_variable: sumw2 must be a writable 2D float64 NumPy array ({e})"
                    ))
                })?;
            if rw1.shape() != [nx_ext, ny_ext] || rw2.shape() != [nx_ext, ny_ext] {
                return Err(PyValueError::new_err(format!(
                    "fill_weighted_2d_variable: sumw ({:?}) and sumw2 ({:?}) shapes must equal ({nx_ext}, {ny_ext})",
                    rw1.shape(),
                    rw2.shape()
                )));
            }
            let b1 = rw1.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!(
                    "fill_weighted_2d_variable: sumw must be C-contiguous ({e})"
                ))
            })?;
            let b2 = rw2.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!(
                    "fill_weighted_2d_variable: sumw2 must be C-contiguous ({e})"
                ))
            })?;
            match (&fx, &fy) {
                (FloatInput::F64(sx), FloatInput::F64(sy)) => {
                    let (xs, ys) = (sx.as_slice(), sy.as_slice());
                    py.detach(|| hist::fill_weighted_2d_variable(xes, yes, xs, ys, ws, b1, b2));
                }
                (FloatInput::F32(sx), FloatInput::F32(sy)) => {
                    let (xs, ys) = (sx.as_slice(), sy.as_slice());
                    py.detach(|| hist::fill_weighted_2d_variable(xes, yes, xs, ys, ws, b1, b2));
                }
                _ => {
                    let (cx, cy) = (fx.to_f64_cow(), fy.to_f64_cow());
                    py.detach(|| {
                        hist::fill_weighted_2d_variable(
                            xes,
                            yes,
                            cx.as_ref(),
                            cy.as_ref(),
                            ws,
                            b1,
                            b2,
                        )
                    });
                }
            }
            drop(rw1);
            drop(rw2);
            Ok((
                sw_obj.cast::<PyArray2<f64>>()?.clone(),
                sw2_obj.cast::<PyArray2<f64>>()?.clone(),
            ))
        }
        (None, None) => {
            let mut sw = vec![0.0_f64; cells];
            let mut sw2 = vec![0.0_f64; cells];
            match (&fx, &fy) {
                (FloatInput::F64(sx), FloatInput::F64(sy)) => {
                    let (xs, ys) = (sx.as_slice(), sy.as_slice());
                    py.detach(|| {
                        hist::fill_weighted_2d_variable(xes, yes, xs, ys, ws, &mut sw, &mut sw2)
                    });
                }
                (FloatInput::F32(sx), FloatInput::F32(sy)) => {
                    let (xs, ys) = (sx.as_slice(), sy.as_slice());
                    py.detach(|| {
                        hist::fill_weighted_2d_variable(xes, yes, xs, ys, ws, &mut sw, &mut sw2)
                    });
                }
                _ => {
                    let (cx, cy) = (fx.to_f64_cow(), fy.to_f64_cow());
                    py.detach(|| {
                        hist::fill_weighted_2d_variable(
                            xes,
                            yes,
                            cx.as_ref(),
                            cy.as_ref(),
                            ws,
                            &mut sw,
                            &mut sw2,
                        )
                    });
                }
            }
            let a1 = sw
                .into_pyarray(py)
                .reshape([nx_ext, ny_ext])
                .map_err(|e| PyValueError::new_err(format!("fill_weighted_2d_variable: {e}")))?;
            let a2 = sw2
                .into_pyarray(py)
                .reshape([nx_ext, ny_ext])
                .map_err(|e| PyValueError::new_err(format!("fill_weighted_2d_variable: {e}")))?;
            Ok((a1, a2))
        }
        _ => Err(PyValueError::new_err(
            "fill_weighted_2d_variable: sumw and sumw2 must either both be provided or both be None",
        )),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(searchsorted_left, m)?)?;
    m.add_function(wrap_pyfunction!(searchsorted_right, m)?)?;
    m.add_function(wrap_pyfunction!(fill_1d_regular, m)?)?;
    m.add_function(wrap_pyfunction!(fill_1d_variable, m)?)?;
    m.add_function(wrap_pyfunction!(fill_weighted_1d_regular, m)?)?;
    m.add_function(wrap_pyfunction!(fill_weighted_1d_variable, m)?)?;
    m.add_function(wrap_pyfunction!(fill_multi_weight_1d_regular, m)?)?;
    m.add_function(wrap_pyfunction!(fill_multi_weight_1d_variable, m)?)?;
    m.add_function(wrap_pyfunction!(fill_weighted_2d_regular, m)?)?;
    m.add_function(wrap_pyfunction!(fill_weighted_2d_variable, m)?)?;
    Ok(())
}

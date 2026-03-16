use pyo3::prelude::*;

#[pyfunction]
fn vecadd_raw(a: Vec<f32>, b: Vec<f32>) -> PyResult<Vec<f32>> {
    if a.len() != b.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input vectors must have the same length",
        ));
    }
    Ok(torcho3_kernels::vecadd(&a, &b))
}

#[pymodule]
fn _torcho3(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vecadd_raw, m)?)?;
    Ok(())
}

//! Python extension: a thin, GIL-free bridge from NumPy buffers to the rankwise core.
//!
//! The Python package (`python/rankwise/__init__.py`) owns NumPy's semantics (argument
//! parsing, dtype rules, output allocation, warnings) and passes the arrays themselves here,
//! with byte offsets and strides into them. Nothing is taken on trust: every frame, output and
//! rejection-map layout is checked against the memory its array really spans (read from
//! NumPy's own `ndarray` descriptors), outputs must be writeable, and written regions may not
//! overlap anything else (see [`Regions`]).

use core::ffi::{c_char, c_int, c_void};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyDict, PyList, PyRange, PyRangeMethods};
use rankwise::{
    presets, reduce_raw, reduce_rolling_raw, ArgRank, Center, Clip, Combine, DType, Error, Isa, NanPolicy, Normalize,
    Op, Options, OutRounding, Precision, QForm, QuantileMethod, QuantileSpec, RawMask, RawOut, RawStack, Rejection,
    Rolling, Spread, Staging,
};

fn err(e: Error) -> PyErr {
    match e {
        Error::DType(_) => PyTypeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn dtype(s: &str) -> PyResult<DType> {
    DType::from_name(s).ok_or_else(|| PyTypeError::new_err(format!("unsupported dtype {s}")))
}

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Option<T>> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<T>().map_err(Into::into)?)),
        _ => Ok(None),
    }
}

fn req<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<T> {
    get(d, k)?.ok_or_else(|| PyValueError::new_err(format!("missing op field {k:?}")))
}

fn parse_clip(d: &Bound<'_, PyDict>) -> PyResult<Clip> {
    let method: String = req(d, "method")?;
    let low: f64 = get(d, "low")?.unwrap_or(3.0);
    let high: f64 = get(d, "high")?.unwrap_or(3.0);
    let maxiters: Option<u32> = get(d, "maxiters")?;
    let preset: Option<String> = get(d, "preset")?;
    let mut c = match (preset.as_deref(), method.as_str()) {
        (Some("pixinsight"), "winsorized") => presets::pixinsight_winsorized(low, high).max_iters(maxiters),
        (Some("pixinsight"), m) => {
            return Err(PyValueError::new_err(format!("the pixinsight preset covers 'winsorized', not {m:?}")))
        }
        (Some("siril"), "sigma") => presets::siril_sigma(low, high),
        (Some("siril"), "mad") => {
            return Err(PyValueError::new_err(
                "Siril's k-MAD clipping is not reproduced yet (see docs/presets.md); use method='mad' for astropy's mad_std",
            ))
        }
        (_, "sigma") => Clip::sigma(low, high).max_iters(maxiters),
        (_, "mad") => Clip::mad(low, high).max_iters(maxiters),
        (_, "median_sigma") => Clip::median_sigma(low, high),
        (_, "winsorized") => Clip::winsorized(low, high).max_iters(maxiters),
        (_, "percentile") => Clip::percentile(low, high),
        (_, "none") => Clip::none(),
        (_, m) => return Err(PyValueError::new_err(format!("unknown rejection method {m:?}"))),
    };
    if let Some(s) = get::<String>(d, "cenfunc")? {
        // Only sigma and MAD clipping take a center; the others are defined around the median.
        if s != "median" && method != "sigma" && method != "mad" {
            return Err(PyValueError::new_err(format!("cenfunc applies to method='sigma' or 'mad', not {method:?}")));
        }
        c = c.center(match s.as_str() {
            "median" => Center::Median,
            "mean" => Center::Mean,
            _ => return Err(PyValueError::new_err(format!("{s} is an invalid cenfunc."))),
        });
    }
    if let Some(s) = get::<String>(d, "stdfunc")? {
        // method="mad" fixes the spread; letting a default stdfunc through silently turned it
        // back into std clipping.
        if method == "mad" && s != "mad_std" {
            return Err(PyValueError::new_err(format!(
                "method='mad' clips with mad_std; use method='sigma', stdfunc={s:?} for that spread"
            )));
        }
        if method != "sigma" && method != "mad" {
            return Err(PyValueError::new_err(format!("stdfunc applies to method='sigma', not {method:?}")));
        }
        c = c.spread(match s.as_str() {
            "std" => Spread::Std,
            "mad_std" => Spread::MadStd,
            _ => return Err(PyValueError::new_err(format!("{s} is an invalid stdfunc."))),
        });
    }
    if let Some(s) = get::<String>(d, "combine")? {
        c = c.combine(match s.as_str() {
            "mean" => Combine::Mean,
            "median" => Combine::Median,
            "sum" => Combine::Sum,
            _ => return Err(PyValueError::new_err(format!("unknown combine {s:?}"))),
        });
    }
    if let Some(s) = get::<String>(d, "precision")? {
        c = c.precision(match s.as_str() {
            "f64" | "float64" => Precision::F64,
            "f32" | "float32" => Precision::F32,
            _ => return Err(PyValueError::new_err(format!("unknown precision {s:?}"))),
        });
    }
    if let Some(b) = get::<bool>(d, "mask_infinite")? {
        c.mask_infinite = b;
    }
    if let (Some(cut), Rejection::Winsorized { cutoff, .. }) = (get::<f64>(d, "cutoff")?, &mut c.rejection) {
        *cutoff = cut;
    }
    Ok(c)
}

fn parse_op(d: &Bound<'_, PyDict>) -> PyResult<Op> {
    let kind: String = req(d, "kind")?;
    Ok(match kind.as_str() {
        "select" => Op::SelectRanks(req(d, "ranks")?),
        "median" => Op::Median,
        "quantile" => {
            let form = match req::<String>(d, "form")?.as_str() {
                "weak" => QForm::Weak,
                "weak_int" => QForm::WeakInt,
                "f32" => QForm::F32,
                _ => QForm::F64,
            };
            let out_dtype = match get::<String>(d, "out_dtype")? {
                Some(s) => Some(dtype(&s)?),
                None => None,
            };
            let out_rounding = match get::<String>(d, "out_rounding")?.as_deref() {
                Some("cast_once") => OutRounding::CastOnce,
                _ => OutRounding::NumpyQuantile,
            };
            Op::Quantile(QuantileSpec {
                q: req(d, "q")?,
                method: QuantileMethod::from_name(&req::<String>(d, "method")?).map_err(err)?,
                form,
                out_dtype,
                out_rounding,
            })
        }
        "min" => Op::Min,
        "max" => Op::Max,
        "range" => Op::Range,
        "argmin" => Op::ArgMin,
        "argmax" => Op::ArgMax,
        "argmedian" => Op::ArgRank(ArgRank::Median),
        "argrank" => Op::ArgRank(ArgRank::Fixed(req(d, "rank")?)),
        "trim_mean" => Op::TrimMean(req(d, "proportion")?),
        "iqr" => Op::Iqr { lo: req(d, "lo")?, hi: req(d, "hi")?, scale: req(d, "scale")? },
        "mad" => Op::Mad { scale: req(d, "scale")? },
        "clip" => Op::Clip(parse_clip(d)?),
        k => return Err(PyValueError::new_err(format!("unknown op {k:?}"))),
    })
}

fn parse_opts(d: &Bound<'_, PyDict>) -> PyResult<Options> {
    let isa = match get::<String>(d, "isa")? {
        Some(s) if s != "auto" => {
            Some(Isa::from_name(&s).ok_or_else(|| PyValueError::new_err(format!("unknown ISA {s:?}")))?)
        }
        _ => None,
    };
    let scale: Option<Vec<f64>> = get(d, "scale")?;
    let offset: Option<Vec<f64>> = get(d, "offset")?;
    Ok(Options {
        nan: if get::<bool>(d, "omit")?.unwrap_or(false) { NanPolicy::Omit } else { NanPolicy::Propagate },
        nodata: get(d, "nodata")?,
        normalize: if scale.is_some() || offset.is_some() { Some(Normalize { scale, offset }) } else { None },
        weights: get(d, "weights")?,
        isa,
        threads: get::<usize>(d, "threads")?.unwrap_or(1),
        staging: match get::<String>(d, "staging")?.as_deref() {
            Some("always") => Staging::Always,
            Some("never") => Staging::Never,
            Some("skew") => Staging::Skew,
            _ => Staging::Auto,
        },
    })
}

/// One NumPy array as NumPy describes it: the bytes it spans (`[lo, hi)` around element 0 at
/// `base`), whether it may be written, and its element kind and size.
struct Span {
    base: usize,
    lo: i128,
    hi: i128,
    writeable: bool,
    /// NumPy's kind character (`f`, `u`, `i`, `b`, ...)
    kind: u8,
    item: usize,
}

/// `numpy.ndarray` and its `__array_struct__` descriptor, looked up once per interpreter.
static NDARRAY: pyo3::sync::PyOnceLock<(Py<PyAny>, Py<PyAny>)> = pyo3::sync::PyOnceLock::new();

/// NumPy's C-level array interface (`numpy/ndarraytypes.h`), what `__array_struct__` holds.
#[repr(C)]
struct PyArrayInterface {
    two: c_int,
    nd: c_int,
    typekind: c_char,
    itemsize: c_int,
    flags: c_int,
    shape: *const isize,
    strides: *const isize,
    data: *mut c_void,
    descr: *mut c_void,
}
const NPY_ARRAY_NOTSWAPPED: c_int = 0x0200;
const NPY_ARRAY_WRITEABLE: c_int = 0x0400;

/// Address, extent, element kind and size and writeability of `a`, read through
/// `numpy.ndarray`'s own `__array_struct__` descriptor (a subclass cannot override it), so they
/// describe memory NumPy owns. (Its dict twin, `__array_interface__`, costs 8 times as much: a
/// frame list pays it per frame.) Runs no Python code of the caller's.
fn span(a: &Bound<'_, PyAny>) -> PyResult<Span> {
    let py = a.py();
    let (nd, get) = NDARRAY.get_or_try_init(py, || -> PyResult<_> {
        let nd = py.import("numpy")?.getattr("ndarray")?;
        let get = nd.getattr("__array_struct__")?.getattr("__get__")?;
        Ok((nd.unbind(), get.unbind()))
    })?;
    if !a.is_instance(nd.bind(py))? {
        return Err(PyTypeError::new_err("expected a numpy.ndarray"));
    }
    let caps = get.bind(py).call1((a,))?.cast_into::<PyCapsule>().map_err(PyErr::from)?;
    let p = caps.pointer_checked(None)?.cast::<PyArrayInterface>();
    // SAFETY: `ndarray.__array_struct__` (NumPy's own descriptor, not an override) returns a
    // capsule holding a `PyArrayInterface` that lives as long as the capsule, which `caps`
    // holds; NumPy fills `shape` and `strides` with `nd` entries each (checked non-null).
    let (two, kind, item, flags, base, shape, strides) = unsafe {
        let s = p.as_ref();
        let n = usize::try_from(s.nd).unwrap_or(0);
        let dims =
            |q: *const isize| if q.is_null() || n == 0 { vec![] } else { core::slice::from_raw_parts(q, n).to_vec() };
        (s.two, s.typekind as u8, s.itemsize, s.flags, s.data.addr(), dims(s.shape), dims(s.strides))
    };
    let item = usize::try_from(item).unwrap_or(0);
    if two != 2 || shape.len() != strides.len() || item == 0 {
        return Err(PyTypeError::new_err("unexpected NumPy array interface"));
    }
    // numbers in native byte order only: no object pointers, strings or swapped bytes
    if !matches!(kind, b'f' | b'u' | b'i' | b'b') || flags & NPY_ARRAY_NOTSWAPPED == 0 {
        return Err(PyTypeError::new_err("arrays must hold numbers in native byte order"));
    }
    let shape: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
    let (lo, hi) = extent(base as i128, &shape, &strides, item)?.unwrap_or((base as i128, base as i128));
    Ok(Span { base, lo, hi, writeable: flags & NPY_ARRAY_WRITEABLE != 0, kind, item })
}

/// NumPy's kind character for `d`.
fn kind_of(d: DType) -> u8 {
    match d {
        DType::F32 | DType::F64 => b'f',
        DType::U16 | DType::U8 => b'u',
        DType::I32 | DType::I64 => b'i',
        DType::Bool => b'b',
    }
}

/// Bytes `[lo, hi)` that elements of `item` bytes at `start + sum(i_d * strides[d])` reach, for
/// every index below `shape`; `None` when the shape is empty. Fails rather than wrap.
fn extent(start: i128, shape: &[usize], strides: &[isize], item: usize) -> PyResult<Option<(i128, i128)>> {
    if shape.contains(&0) {
        return Ok(None);
    }
    let big = || PyValueError::new_err("a layout reaches outside the address space");
    let (mut lo, mut hi) = (start, start.checked_add(item as i128).ok_or_else(big)?);
    for (&n, &s) in shape.iter().zip(strides) {
        let reach = (n as i128 - 1).checked_mul(s as i128).ok_or_else(big)?;
        if reach < 0 {
            lo = lo.checked_add(reach).ok_or_else(big)?;
        } else {
            hi = hi.checked_add(reach).ok_or_else(big)?;
        }
    }
    Ok(Some((lo, hi)))
}

/// Whether two positions of the layout can share a byte. Sufficient, not necessary: walking
/// dimensions from the smallest stride, each must step past everything the smaller ones span.
fn self_overlaps(shape: &[usize], strides: &[isize], item: usize) -> bool {
    let mut dims: Vec<(usize, usize)> =
        shape.iter().zip(strides).filter(|(&n, _)| n > 1).map(|(&n, &s)| (s.unsigned_abs(), n)).collect();
    dims.sort_unstable();
    let mut reach = item as u128;
    for (s, n) in dims {
        if (s as u128) < reach {
            return true;
        }
        reach += s as u128 * (n as u128 - 1);
    }
    false
}

/// Every region one call reads or writes, checked before any pointer is made.
struct Regions {
    /// `(lo, hi, group)`: group 0 for reads, else the write it belongs to (all frames of one
    /// rejection map share a group: they may interleave; `check_map` checks them).
    all: Vec<(i128, i128, usize)>,
}

impl Regions {
    /// A layout of `src` from byte `off` holding `dtype`: its address and extent, after checking
    /// that it stays inside the array, that the array holds that dtype, and that it is
    /// writeable, for a write.
    fn add(
        &mut self,
        src: &Span,
        off: isize,
        shape: &[usize],
        strides: &[isize],
        dtype: DType,
        group: usize,
    ) -> PyResult<(usize, Option<(i128, i128)>)> {
        if shape.len() != strides.len() {
            return Err(PyValueError::new_err("strides do not match the shape"));
        }
        if src.kind != kind_of(dtype) || src.item != dtype.size() {
            return Err(PyTypeError::new_err(format!("an array does not hold {}", dtype.name())));
        }
        if group > 0 && !src.writeable {
            return Err(PyValueError::new_err("output arrays must be writeable"));
        }
        let start = src.base as i128 + off as i128;
        let ext = extent(start, shape, strides, dtype.size())?;
        // an empty layout reads nothing, but its address must still be inside the array
        let (lo, hi) = ext.unwrap_or((start, start));
        if lo < src.lo || hi > src.hi {
            return Err(PyValueError::new_err("a frame or output reaches outside its array"));
        }
        if let Some(e) = ext {
            self.all.push((e.0, e.1, group));
        }
        Ok((src.base.wrapping_add_signed(off), ext))
    }

    /// Fails if a write overlaps a read or a write of another group. Each group's regions are
    /// merged into their union; the unions of different groups must then be apart, which in
    /// sorted order is a check of neighbours. O(n log n).
    fn check(mut self) -> PyResult<()> {
        self.all.sort_unstable_by_key(|r| (r.2, r.0));
        let mut unions: Vec<(i128, i128, usize)> = Vec::with_capacity(self.all.len());
        for r in self.all {
            match unions.last_mut() {
                Some(u) if u.2 == r.2 && r.0 < u.1 => u.1 = u.1.max(r.1),
                _ => unions.push(r),
            }
        }
        unions.sort_unstable_by_key(|r| r.0);
        if unions.windows(2).any(|w| w[1].0 < w[0].1) {
            return Err(PyValueError::new_err("an output shares memory with the input or another output"));
        }
        Ok(())
    }
}

/// Spans of `arrays`, which the caller holds for the call.
fn spans(arrays: &[Bound<'_, PyAny>]) -> PyResult<Vec<Span>> {
    arrays.iter().map(span).collect()
}

/// The array `i` of `spans`.
fn pick(spans: &[Span], i: usize) -> PyResult<&Span> {
    spans.get(i).ok_or_else(|| PyValueError::new_err("array index out of range"))
}

/// One output: its array (`None` if not requested), dtype name and byte strides.
type OutSpec<'py> = (Option<Bound<'py, PyAny>>, String, Vec<isize>);
/// The rejection map: its arrays, where its frames start (`frame_src`/`frame_off` as for the
/// input), dtype name and strides.
type MaskSpec<'py> = (Vec<Bound<'py, PyAny>>, Bound<'py, PyAny>, Bound<'py, PyAny>, String, Vec<isize>);

/// Where frames start: array index and byte offset of each.
enum Refs {
    /// `n` frames of array `src`, at `start + k * step` (a stack sliced along an axis).
    Uniform { src: usize, start: isize, step: isize, n: usize },
    /// Any arrays and offsets (a frame list).
    List(Vec<(usize, isize)>),
}

impl Refs {
    /// From Python's `frame_src` (an int, every frame in that array, or a list of ints) and
    /// `frame_off` (a `range` or a list of ints). An int with a `range` is read in O(1). Between
    /// 1 and `max` frames, checked before anything is collected.
    fn parse(src: &Bound<'_, PyAny>, off: &Bound<'_, PyAny>, max: usize) -> PyResult<Refs> {
        let n = off.len()?;
        if n == 0 || n > max {
            return Err(PyValueError::new_err(format!("1 to {max} frames, got {n}")));
        }
        if let (Ok(r), Ok(i)) = (off.cast::<PyRange>(), src.extract::<usize>()) {
            return Ok(Refs::Uniform { src: i, start: r.start()?, step: r.step()?, n });
        }
        let offs: Vec<isize> = match off.cast::<PyRange>() {
            Ok(r) => {
                let (a, s) = (r.start()?, r.step()?);
                (0..n).map(|k| a + k as isize * s).collect()
            }
            Err(_) => off.extract()?,
        };
        let srcs: Vec<usize> = match src.extract::<usize>() {
            Ok(i) => vec![i; offs.len()],
            Err(_) => src.extract()?,
        };
        if srcs.len() != offs.len() {
            return Err(PyValueError::new_err("frame arrays and offsets differ in length"));
        }
        Ok(Refs::List(srcs.into_iter().zip(offs).collect()))
    }

    fn len(&self) -> usize {
        match self {
            Refs::Uniform { n, .. } => *n,
            Refs::List(v) => v.len(),
        }
    }

    /// Check every frame's layout against its array (`Regions::add`) and return the frames'
    /// addresses. Uniform frames are one layout with one more dimension, checked once.
    fn place(
        &self,
        reg: &mut Regions,
        spans: &[Span],
        shape: &[usize],
        strides: &[isize],
        dtype: DType,
        group: usize,
    ) -> PyResult<Vec<usize>> {
        match *self {
            Refs::Uniform { src, start, step, n } => {
                let (mut sh, mut st) = (shape.to_vec(), strides.to_vec());
                sh.push(n);
                st.push(step);
                let (a0, _) = reg.add(pick(spans, src)?, start, &sh, &st, dtype, group)?;
                Ok((0..n).map(|k| a0.wrapping_add_signed(k as isize * step)).collect())
            }
            Refs::List(ref v) => {
                v.iter().map(|&(i, off)| Ok(reg.add(pick(spans, i)?, off, shape, strides, dtype, group)?.0)).collect()
            }
        }
    }
}

/// Whether rejection-map frames at `addrs` (each laid out as `shape`/`strides`) never share a
/// byte. Frames at a uniform step, in any order (a strided map, or a list of views of one),
/// are one layout with one more dimension; otherwise their extents must be apart.
fn map_frames_disjoint(addrs: &[usize], shape: &[usize], strides: &[isize], item: usize) -> PyResult<bool> {
    let mut sorted = addrs.to_vec();
    sorted.sort_unstable();
    if sorted.len() < 2 {
        return Ok(true);
    }
    let step = sorted[1] as i128 - sorted[0] as i128;
    if sorted.windows(2).all(|w| w[1] as i128 - w[0] as i128 == step) {
        let (mut sh, mut st) = (shape.to_vec(), strides.to_vec());
        sh.push(sorted.len());
        st.push(isize::try_from(step).map_err(|_| PyValueError::new_err("rejection map too far apart"))?);
        return Ok(!self_overlaps(&sh, &st, item));
    }
    let mut ext = Vec::with_capacity(sorted.len());
    for &a in &sorted {
        ext.extend(extent(a as i128, shape, strides, item)?);
    }
    ext.sort_unstable();
    Ok(ext.windows(2).all(|w| w[0].1 <= w[1].0))
}

/// Run one reduction over frames `k`: element 0 at byte `frame_off[k]` of array
/// `src[frame_src[k]]`, each laid out as `shape`/`strides`. Every layout is checked against its
/// array first (see the module docs); the GIL is released while the kernels run, with every
/// array held by this call.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (op, in_dtype, src, frame_src, frame_off, shape, strides, outs, mask, opts))]
fn reduce(
    py: Python<'_>,
    op: &Bound<'_, PyDict>,
    in_dtype: &str,
    src: Vec<Bound<'_, PyAny>>,
    frame_src: &Bound<'_, PyAny>,
    frame_off: &Bound<'_, PyAny>,
    shape: Vec<usize>,
    strides: Vec<isize>,
    outs: Vec<OutSpec<'_>>,
    mask: Option<MaskSpec<'_>>,
    opts: &Bound<'_, PyDict>,
) -> PyResult<()> {
    // Everything that can run the caller's Python code (`__index__`, `__len__`, dict lookups)
    // happens first. From the first `span` on, nothing does until the kernels have finished,
    // so the memory the checks saw is the memory the kernels touch.
    let op = parse_op(op)?;
    let opts = parse_opts(opts)?;
    let dt = dtype(in_dtype)?;
    let frames = Refs::parse(frame_src, frame_off, rankwise::MAX_FRAMES)?;
    let out_dts: Vec<DType> = outs.iter().map(|o| dtype(&o.1)).collect::<PyResult<_>>()?;
    let mask_parsed = match &mask {
        Some((arrs, m_src, m_off, name, st)) => {
            Some((arrs, Refs::parse(m_src, m_off, rankwise::MAX_FRAMES)?, dtype(name)?, st))
        }
        None => None,
    };
    // At least one array is written, and each written layout has distinct elements inside its
    // array: that bounds the element count by real memory.
    if outs.iter().all(|o| o.0.is_none()) && mask.is_none() {
        return Err(PyValueError::new_err("no output"));
    }

    let mut reg = Regions { all: vec![] };
    let faddr = frames.place(&mut reg, &spans(&src)?, &shape, &strides, dt, 0)?;
    let mut outs_raw: Vec<(usize, DType, Vec<isize>)> = Vec::with_capacity(outs.len());
    for (j, ((arr, _, st), &d)) in outs.iter().zip(&out_dts).enumerate() {
        let addr = match arr {
            None => 0,
            Some(a) => {
                if self_overlaps(&shape, st, d.size()) {
                    return Err(PyValueError::new_err("an output overlaps itself"));
                }
                reg.add(&span(a)?, 0, &shape, st, d, 1 + j)?.0
            }
        };
        outs_raw.push((addr, d, st.clone()));
    }
    let mask_raw: Option<(Vec<usize>, DType, Vec<isize>)> = match mask_parsed {
        Some((arrs, refs, d, st)) => {
            if refs.len() != faddr.len() {
                return Err(PyValueError::new_err("the rejection map needs one frame per input frame"));
            }
            if !matches!(d, DType::Bool | DType::U8) {
                return Err(PyTypeError::new_err("the rejection map holds bool or uint8"));
            }
            if self_overlaps(&shape, st, d.size()) {
                return Err(PyValueError::new_err("a rejection-map frame overlaps itself"));
            }
            let addrs = refs.place(&mut reg, &spans(arrs)?, &shape, st, d, 1 + outs.len())?;
            // `Regions` compares the map with everything else, not its frames with each other
            if !map_frames_disjoint(&addrs, &shape, st, d.size())? {
                return Err(PyValueError::new_err("rejection-map frames overlap each other"));
            }
            Some((addrs, d, st.clone()))
        }
        None => None,
    };
    reg.check()?;
    // Addresses cross `detach` as integers (raw pointers are not `Send`).
    py.detach(move || {
        let ptr = core::ptr::with_exposed_provenance_mut::<u8>;
        let fptrs: Vec<*const u8> = faddr.iter().map(|&a| ptr(a) as *const u8).collect();
        let stack = RawStack { dtype: dt, frames: &fptrs, shape: &shape, strides: &strides };
        let raw_outs: Vec<RawOut> =
            outs_raw.iter().map(|(a, dtype, st)| RawOut { ptr: ptr(*a), dtype: *dtype, strides: st }).collect();
        let mptrs: Vec<*mut u8> = mask_raw.as_ref().map_or(vec![], |m| m.0.iter().map(|&a| ptr(a)).collect());
        let rm = mask_raw.as_ref().map(|m| RawMask { frames: &mptrs, dtype: m.1, strides: &m.2 });
        // SAFETY: every frame layout lies inside an array of the input dtype that this call
        // references, and every output and rejection-map layout inside a writeable array of its
        // dtype; no written region overlaps a read, another written region or itself (checked
        // above, with no Python code run since the arrays were read). NumPy keeps a referenced
        // array's memory alive and initialized, except when another thread, while the GIL is
        // released, frees it (`resize(refcheck=False)`, `__setstate__`) or writes it: that
        // breaks NumPy's own GIL-free loops (`np.sort`) the same way, and is the caller's race.
        unsafe { reduce_raw(&stack, &op, &raw_outs, rm.as_ref(), &opts) }
    })
    .map_err(err)
}

/// Moving-window reduction over frames given as for `reduce`, any number of them. Output `j`
/// is the array holding every window's result: window 0 laid out as `strides` over `shape`
/// from its element 0, window `t` `t * tstrides[j]` bytes after it. Every window of every
/// output is checked against that array, as `reduce` checks its outputs.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (op, in_dtype, src, frame_src, frame_off, shape, strides, outs, tstrides, opts, window, start, step,
                    count, min_count))]
fn rolling(
    py: Python<'_>,
    op: &Bound<'_, PyDict>,
    in_dtype: &str,
    src: Vec<Bound<'_, PyAny>>,
    frame_src: &Bound<'_, PyAny>,
    frame_off: &Bound<'_, PyAny>,
    shape: Vec<usize>,
    strides: Vec<isize>,
    outs: Vec<OutSpec<'_>>,
    tstrides: Vec<isize>,
    opts: &Bound<'_, PyDict>,
    window: usize,
    start: isize,
    step: usize,
    count: usize,
    min_count: usize,
) -> PyResult<()> {
    // As in `reduce`: the caller's Python code can run only before the first `span`.
    let op = parse_op(op)?;
    let opts = parse_opts(opts)?;
    let dt = dtype(in_dtype)?;
    let frames = Refs::parse(frame_src, frame_off, usize::MAX)?;
    let out_dts: Vec<DType> = outs.iter().map(|o| dtype(&o.1)).collect::<PyResult<_>>()?;
    if tstrides.len() != outs.len() {
        return Err(PyValueError::new_err("one window stride per output"));
    }
    if outs.iter().all(|o| o.0.is_none()) {
        return Err(PyValueError::new_err("no output"));
    }
    let roll = Rolling { window, start, step, count, min_count };

    let mut reg = Regions { all: vec![] };
    let faddr = frames.place(&mut reg, &spans(&src)?, &shape, &strides, dt, 0)?;
    let mut outs_raw: Vec<(usize, DType, Vec<isize>)> = Vec::with_capacity(outs.len());
    for (j, (((arr, _, st), &d), &ts)) in outs.iter().zip(&out_dts).zip(&tstrides).enumerate() {
        let addr = match arr {
            None => 0,
            Some(a) => {
                // every window: one more dimension
                let (mut sh, mut stw) = (shape.clone(), st.clone());
                sh.push(count);
                stw.push(ts);
                if self_overlaps(&sh, &stw, d.size()) {
                    return Err(PyValueError::new_err("an output overlaps itself"));
                }
                reg.add(&span(a)?, 0, &sh, &stw, d, 1 + j)?.0
            }
        };
        outs_raw.push((addr, d, st.clone()));
    }
    reg.check()?;
    py.detach(move || {
        let ptr = core::ptr::with_exposed_provenance_mut::<u8>;
        let fptrs: Vec<*const u8> = faddr.iter().map(|&a| ptr(a) as *const u8).collect();
        let stack = RawStack { dtype: dt, frames: &fptrs, shape: &shape, strides: &strides };
        let raw_outs: Vec<RawOut> =
            outs_raw.iter().map(|(a, dtype, st)| RawOut { ptr: ptr(*a), dtype: *dtype, strides: st }).collect();
        // SAFETY: as in `reduce`; every output's layout was checked with all `count` windows
        // (the extra dimension `tstrides`), which is how the kernels walk it.
        unsafe { reduce_rolling_raw(&stack, &roll, &op, &raw_outs, &tstrides, &opts) }
    })
    .map_err(err)
}

#[pyfunction]
fn available_isas() -> Vec<&'static str> {
    Isa::available().into_iter().map(|i| i.name()).collect()
}

#[pyfunction]
#[pyo3(signature = (name=None))]
fn set_isa(name: Option<&str>) -> PyResult<()> {
    let isa = match name {
        None | Some("auto") => None,
        Some(s) => Some(Isa::from_name(s).ok_or_else(|| PyValueError::new_err(format!("unknown ISA {s:?}")))?),
    };
    rankwise::set_isa_override(isa).map_err(err)
}

#[pyfunction]
fn current_isa() -> PyResult<&'static str> {
    rankwise::resolve_isa(None).map(|i| i.name()).map_err(err)
}

/// The ISA forced with `set_isa`, or `None` (detection or `RANKWISE_ISA`).
#[pyfunction]
fn isa_override() -> Option<&'static str> {
    rankwise::isa_override().map(|i| i.name())
}

#[pyfunction]
#[pyo3(signature = (n, ranks=None))]
fn network_size(n: usize, ranks: Option<Vec<usize>>) -> usize {
    rankwise::network_size(n, ranks.as_deref())
}

/// How `reduce` would run these frames (same arguments; nothing is read).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn describe(
    op: &Bound<'_, PyDict>,
    in_dtype: &str,
    src: Vec<Bound<'_, PyAny>>,
    frame_src: &Bound<'_, PyAny>,
    frame_off: &Bound<'_, PyAny>,
    shape: Vec<usize>,
    strides: Vec<isize>,
    opts: &Bound<'_, PyDict>,
) -> PyResult<String> {
    let op = parse_op(op)?;
    let opts = parse_opts(opts)?;
    let dt = dtype(in_dtype)?;
    let frames = Refs::parse(frame_src, frame_off, rankwise::MAX_FRAMES)?;
    // checked like `reduce`'s, though only the addresses' alignment and cache-set bits matter
    let addrs = frames.place(&mut Regions { all: vec![] }, &spans(&src)?, &shape, &strides, dt, 0)?;
    let fptrs: Vec<*const u8> = addrs.iter().map(|&a| core::ptr::without_provenance::<u8>(a)).collect();
    let stack = RawStack { dtype: dt, frames: &fptrs, shape: &shape, strides: &strides };
    rankwise::describe(&stack, &op, &opts).map_err(err)
}

#[pymodule]
fn _rankwise(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reduce, m)?)?;
    m.add_function(wrap_pyfunction!(rolling, m)?)?;
    m.add_function(wrap_pyfunction!(available_isas, m)?)?;
    m.add_function(wrap_pyfunction!(set_isa, m)?)?;
    m.add_function(wrap_pyfunction!(current_isa, m)?)?;
    m.add_function(wrap_pyfunction!(isa_override, m)?)?;
    m.add_function(wrap_pyfunction!(network_size, m)?)?;
    m.add_function(wrap_pyfunction!(describe, m)?)?;
    m.add("__version__", rankwise::VERSION)?;
    m.add("MAX_FRAMES", rankwise::MAX_FRAMES)?;
    let _ = PyList::empty(m.py());
    Ok(())
}

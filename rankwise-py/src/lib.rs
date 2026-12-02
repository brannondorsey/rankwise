//! Python extension: a thin, GIL-free bridge from NumPy buffers to the rankwise core.
//!
//! The Python package (`python/rankwise/__init__.py`) owns NumPy's semantics (argument
//! parsing, dtype rules, output allocation, warnings) and passes the arrays themselves here,
//! with byte offsets and strides into them. Nothing is taken on trust: every frame, output and
//! rejection-map layout is checked against the memory its array really spans (read from
//! NumPy's own `ndarray` descriptors), outputs must be writeable, and written regions may not
//! overlap anything else (see [`Regions`]).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use core::ffi::{c_char, c_int, c_void};
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyDict, PyList, PyRange, PyRangeMethods};
use rankwise::{
    presets, reduce_raw, ArgRank, Center, Clip, Combine, DType, Error, Isa, NanPolicy, Normalize, Op, Options,
    OutRounding, Precision, QForm, QuantileMethod, QuantileSpec, RawMask, RawOut, RawStack, Rejection, Spread, Staging,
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

/// The bytes one NumPy array spans: `[lo, hi)` around element 0 at `base`.
struct Span {
    base: usize,
    lo: i128,
    hi: i128,
    writeable: bool,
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
const NPY_ARRAY_WRITEABLE: c_int = 0x0400;

/// Address, shape, strides, item size and writeability of `a`, read through `numpy.ndarray`'s
/// own `__array_struct__` descriptor (a subclass cannot override it), so they describe memory
/// NumPy owns. (Its dict twin, `__array_interface__`, costs 8 times as much: a frame list
/// pays it per frame.)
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
    let (two, item, flags, base, shape, strides) = unsafe {
        let s = p.as_ref();
        let n = usize::try_from(s.nd).unwrap_or(0);
        let dims = |q: *const isize| if q.is_null() || n == 0 { vec![] } else { core::slice::from_raw_parts(q, n).to_vec() };
        (s.two, s.itemsize, s.flags, s.data.addr(), dims(s.shape), dims(s.strides))
    };
    let item = usize::try_from(item).unwrap_or(0);
    if two != 2 || shape.len() != strides.len() || item == 0 {
        return Err(PyTypeError::new_err("unexpected NumPy array interface"));
    }
    let shape: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
    let (lo, hi) = extent(base as i128, &shape, &strides, item).unwrap_or((base as i128, base as i128));
    Ok(Span { base, lo, hi, writeable: flags & NPY_ARRAY_WRITEABLE != 0 })
}

/// Bytes `[lo, hi)` that elements of `item` bytes at `start + sum(i_d * strides[d])` reach, for
/// every index below `shape`; `None` when the shape is empty. (i128: no overflow.)
fn extent(start: i128, shape: &[usize], strides: &[isize], item: usize) -> Option<(i128, i128)> {
    if shape.contains(&0) {
        return None;
    }
    let (mut lo, mut hi) = (start, start + item as i128);
    for (&n, &s) in shape.iter().zip(strides) {
        let reach = (n as i128 - 1) * s as i128;
        if reach < 0 {
            lo += reach;
        } else {
            hi += reach;
        }
    }
    Some((lo, hi))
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
    /// rejection map share a group: they interleave, and each is written by the unit that owns
    /// its pixel).
    all: Vec<(i128, i128, usize)>,
}

impl Regions {
    /// A layout of `src` from byte `off`: its address and extent, after checking it stays
    /// inside the array (and that the array is writeable, for a write).
    fn add(
        &mut self,
        src: &Span,
        off: isize,
        shape: &[usize],
        strides: &[isize],
        item: usize,
        group: usize,
    ) -> PyResult<(usize, Option<(i128, i128)>)> {
        if shape.len() != strides.len() {
            return Err(PyValueError::new_err("strides do not match the shape"));
        }
        if group > 0 && !src.writeable {
            return Err(PyValueError::new_err("output arrays must be writeable"));
        }
        let start = src.base as i128 + off as i128;
        let ext = extent(start, shape, strides, item);
        if let Some((lo, hi)) = ext {
            if lo < src.lo || hi > src.hi {
                return Err(PyValueError::new_err("a frame or output reaches outside its array"));
            }
            self.all.push((lo, hi, group));
        }
        Ok((src.base.wrapping_add_signed(off), ext))
    }

    /// Fails if a write overlaps a read or another write.
    fn check(mut self) -> PyResult<()> {
        self.all.sort_unstable_by_key(|r| r.0);
        for (i, a) in self.all.iter().enumerate() {
            for b in self.all[i + 1..].iter().take_while(|b| b.0 < a.1) {
                if (a.2 > 0 || b.2 > 0) && a.2 != b.2 {
                    return Err(PyValueError::new_err("an output shares memory with the input or another output"));
                }
            }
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
    /// `frame_off` (a `range` or a list of ints). An int with a `range` is read in O(1), however
    /// deep the stack.
    fn parse(src: &Bound<'_, PyAny>, off: &Bound<'_, PyAny>) -> PyResult<Refs> {
        if let (Ok(r), Ok(i)) = (off.cast::<PyRange>(), src.extract::<usize>()) {
            return Ok(Refs::Uniform { src: i, start: r.start()?, step: r.step()?, n: off.len()? });
        }
        let offs: Vec<isize> = match off.cast::<PyRange>() {
            Ok(r) => (0..off.len()?).map(|k| r.start().map(|a| a + k as isize * r.step().unwrap_or(0))).collect::<PyResult<_>>()?,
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
        item: usize,
        group: usize,
    ) -> PyResult<Vec<usize>> {
        match *self {
            Refs::Uniform { src, start, step, n } => {
                let (mut sh, mut st) = (shape.to_vec(), strides.to_vec());
                sh.push(n);
                st.push(step);
                let (a0, _) = reg.add(pick(spans, src)?, start, &sh, &st, item, group)?;
                Ok((0..n).map(|k| a0.wrapping_add_signed(k as isize * step)).collect())
            }
            Refs::List(ref v) => {
                v.iter().map(|&(i, off)| Ok(reg.add(pick(spans, i)?, off, shape, strides, item, group)?.0)).collect()
            }
        }
    }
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
    let op = parse_op(op)?;
    let opts = parse_opts(opts)?;
    let dt = dtype(in_dtype)?;
    let mut reg = Regions { all: vec![] };
    let src_spans = spans(&src)?;
    let faddr = Refs::parse(frame_src, frame_off)?.place(&mut reg, &src_spans, &shape, &strides, dt.size(), 0)?;
    let mut outs_raw: Vec<(usize, DType, Vec<isize>)> = Vec::with_capacity(outs.len());
    for (j, (arr, name, st)) in outs.iter().enumerate() {
        let d = dtype(name)?;
        let addr = match arr {
            None => 0,
            Some(a) => {
                if self_overlaps(&shape, st, d.size()) {
                    return Err(PyValueError::new_err("an output overlaps itself"));
                }
                reg.add(&span(a)?, 0, &shape, st, d.size(), 1 + j)?.0
            }
        };
        outs_raw.push((addr, d, st.clone()));
    }
    let mask_raw: Option<(Vec<usize>, DType, Vec<isize>)> = match &mask {
        Some((arrs, m_src, m_off, name, st)) => {
            let refs = Refs::parse(m_src, m_off)?;
            if refs.len() != faddr.len() {
                return Err(PyValueError::new_err("the rejection map needs one frame per input frame"));
            }
            let d = dtype(name)?;
            if self_overlaps(&shape, st, d.size()) {
                return Err(PyValueError::new_err("a rejection-map frame overlaps itself"));
            }
            // all frames of the map are one write group: `Regions` does not compare them with
            // each other, so check here that no two share a byte
            let disjoint = match &refs {
                Refs::Uniform { step, n, .. } => {
                    let (mut sh, mut s2) = (shape.clone(), st.clone());
                    sh.push(*n);
                    s2.push(*step);
                    !self_overlaps(&sh, &s2, d.size())
                }
                Refs::List(_) => true, // compared by extent below
            };
            let ms = spans(arrs)?;
            let group = 1 + outs.len();
            let mut sub = Regions { all: vec![] };
            let addrs = refs.place(&mut sub, &ms, &shape, st, d.size(), group)?;
            sub.all.sort_unstable();
            if !disjoint || (matches!(refs, Refs::List(_)) && sub.all.windows(2).any(|w| w[0].1 > w[1].0)) {
                return Err(PyValueError::new_err("rejection-map frames overlap each other"));
            }
            reg.all.extend(sub.all);
            Some((addrs, d, st.clone()))
        }
        None => None,
    };
    reg.check()?;
    // Addresses cross `detach` as integers (raw pointers are not `Send`); every array stays
    // referenced by this call's arguments until it returns.
    py.detach(move || {
        let ptr = core::ptr::with_exposed_provenance_mut::<u8>;
        let fptrs: Vec<*const u8> = faddr.iter().map(|&a| ptr(a) as *const u8).collect();
        let stack = RawStack { dtype: dt, frames: &fptrs, shape: &shape, strides: &strides };
        let raw_outs: Vec<RawOut> =
            outs_raw.iter().map(|(a, dtype, st)| RawOut { ptr: ptr(*a), dtype: *dtype, strides: st }).collect();
        let mptrs: Vec<*mut u8> = mask_raw.as_ref().map_or(vec![], |m| m.0.iter().map(|&a| ptr(a)).collect());
        let rm = mask_raw.as_ref().map(|m| RawMask { frames: &mptrs, dtype: m.1, strides: &m.2 });
        // SAFETY: every frame layout lies inside an array this call holds (NumPy keeps its
        // memory alive and initialized), and so does every output and rejection-map layout,
        // in writeable arrays; no written region overlaps a read or another written region,
        // and none overlaps itself (checked above). Concurrent mutation of these arrays by
        // other Python threads while the GIL is released is the caller's race, as with
        // NumPy's own GIL-free loops.
        unsafe { reduce_raw(&stack, &op, &raw_outs, rm.as_ref(), &opts) }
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
    let src_spans = spans(&src)?;
    // checked like `reduce`'s, though only the addresses' alignment and cache-set bits matter
    let addrs = Refs::parse(frame_src, frame_off)?.place(
        &mut Regions { all: vec![] },
        &src_spans,
        &shape,
        &strides,
        dtype(in_dtype)?.size(),
        0,
    )?;
    let fptrs: Vec<*const u8> = addrs.iter().map(|&a| core::ptr::without_provenance::<u8>(a)).collect();
    let stack = RawStack { dtype: dtype(in_dtype)?, frames: &fptrs, shape: &shape, strides: &strides };
    rankwise::describe(&stack, &op, &opts).map_err(err)
}

#[pymodule]
fn _rankwise(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reduce, m)?)?;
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

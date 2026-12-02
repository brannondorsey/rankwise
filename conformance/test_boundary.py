"""The private extension checks every layout it is handed against the array it names, so a
bad call raises instead of reading or writing outside an array (rankwise-py/src/lib.rs)."""
import numpy as np
import pytest

from rankwise import _rankwise as _rw

MEDIAN = {"kind": "median"}
OPTS = {"omit": False, "threads": 1}


def call(src, frames, shape, strides, outs, mask=None, dtype="float32"):
    """`frames` and the mask's frames as (array index, byte offset) pairs."""
    if mask is not None:
        arrs, refs, mdt, mst = mask
        mask = (arrs, [i for i, _ in refs], [o for _, o in refs], mdt, mst)
    _rw.reduce(MEDIAN if mask is None else {"kind": "clip", "method": "sigma"},
               dtype, src, [i for i, _ in frames], [o for _, o in frames], shape, strides, outs, mask, OPTS)


def stack(n=3, npix=8):
    return np.arange(n * npix, dtype=np.float32).reshape(n, npix)


def frames(n=3, npix=8):
    return [(0, k * npix * 4) for k in range(n)]


def test_valid_call():
    a, out = stack(), np.empty(8, np.float32)
    call([a], frames(), [8], [4], [(out, "float32", [4])])
    np.testing.assert_array_equal(out, np.median(a, axis=0))


@pytest.mark.parametrize("frame, shape, strides", [
    ((0, 3 * 8 * 4), [8], [4]),       # a fourth frame past the end
    ((0, -4), [8], [4]),              # starts before the array
    ((0, 0), [9], [4]),               # one pixel too many
    ((0, 0), [8], [16]),              # strides walk off the end
    ((0, 4 * 8 * 4), [1], [4]),       # far past the end
    ((1, 0), [8], [4]),               # no array 1
])
def test_frames_outside_their_array(frame, shape, strides):
    with pytest.raises(ValueError):
        call([stack()], frames()[:2] + [frame], shape, strides, [(np.empty(8, np.float32), "float32", [4])])


def test_outputs_are_checked():
    a = stack()
    with pytest.raises(ValueError, match="outside"):
        call([a], frames(), [8], [4], [(np.empty(7, np.float32), "float32", [4])])
    ro = np.empty(8, np.float32)
    ro.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        call([a], frames(), [8], [4], [(ro, "float32", [4])])
    with pytest.raises(ValueError, match="overlaps itself"):
        call([a], frames(), [8], [4], [(np.empty(8, np.float32), "float32", [0])])
    with pytest.raises(ValueError, match="shares memory"):
        call([a], frames(), [8], [4], [(a[1], "float32", [4])])
    out = np.empty(16, np.float32)
    with pytest.raises(ValueError, match="shares memory"):
        call([a], frames(), [8], [4], [(out[:8], "float32", [4]), (out[4:12], "float32", [4])])


def test_rejection_map_is_checked():
    a, out = stack(), np.empty(8, np.float32)
    outs = [(out, "float32", [4]), (None, "uint16", [0]), (None, "uint16", [0])]
    m = np.zeros((3, 8), np.bool_)
    call([a], frames(), [8], [4], outs, ([m], [(0, k * 8) for k in range(3)], "bool", [1]))
    with pytest.raises(ValueError, match="overlap each other"):
        call([a], frames(), [8], [4], outs, ([m], [(0, 0)] * 3, "bool", [1]))
    with pytest.raises(ValueError, match="outside"):
        call([a], frames(), [8], [4], outs, ([m], [(0, k * 9) for k in range(3)], "bool", [1]))
    with pytest.raises(ValueError, match="overlap each other"):
        # one array passed twice as two frame-list entries
        call([a], frames(), [8], [4], outs, ([m[0], m[0], m[1]], [(0, 0), (1, 0), (2, 0)], "bool", [1]))


def test_only_numpy_arrays():
    with pytest.raises(TypeError):
        call([b"\0" * 96], frames(), [8], [4], [(np.empty(8, np.float32), "float32", [4])])
    with pytest.raises(TypeError):
        call([12345], frames(), [8], [4], [(np.empty(8, np.float32), "float32", [4])])


class Liar(np.ndarray):
    """Claims to be 1000 times larger than it is."""

    @property
    def __array_interface__(self):
        d = super().__array_interface__
        d["shape"] = (d["shape"][0] * 1000,) + tuple(d["shape"][1:])
        return d


def test_subclasses_cannot_lie_about_their_memory():
    a = stack().view(Liar)
    assert a.__array_interface__["shape"][0] == 3000
    with pytest.raises(ValueError, match="outside"):
        call([a], frames()[:2] + [(0, 2000 * 8 * 4)], [8], [4], [(np.empty(8, np.float32), "float32", [4])])


def test_uniform_frames_as_a_range():
    a, out = stack(), np.empty(8, np.float32)
    args = lambda off: ("float32", [a], 0, off, [8], [4], [(out, "float32", [4])], None, OPTS)
    _rw.reduce(MEDIAN, *args(range(0, 3 * 32, 32)))
    np.testing.assert_array_equal(out, np.median(a, axis=0))
    for off in (range(0, 4 * 32, 32), range(32, 4 * 32, 32), range(64, -32, -32 * 4 // 3)):
        with pytest.raises(ValueError, match="outside"):
            _rw.reduce(MEDIAN, *args(off))


def test_layouts_that_overflow_the_address_arithmetic():
    """Two dimensions whose reaches add past 2**127 must not wrap back inside the array."""
    a, S = np.zeros(64, np.float32), 3 << 61
    with pytest.raises(ValueError):
        _rw.reduce(MEDIAN, "float32", [a], 0, range(0, 12, 4), [(1 << 64) - 1, (1 << 64) - 7], [S, S],
                   [(np.empty(8, np.float32), "float32", [0, 0])], None, OPTS)


@pytest.mark.parametrize("dtype", [object, "U4", np.dtype(">f8"), np.float32])
def test_outputs_must_hold_the_declared_numbers(dtype):
    a = np.arange(24, dtype=np.float64).reshape(3, 8)
    o = np.empty(8, dtype)
    with pytest.raises(TypeError):
        _rw.reduce(MEDIAN, "float64", [a], 0, range(0, 192, 64), [8], [8], [(o, "float64", [8])], None, OPTS)


def test_inputs_must_hold_the_declared_numbers():
    out = np.empty(8, np.float32)
    for a in (np.zeros((3, 8), np.float64), np.zeros((3, 8), np.dtype(">f4")), np.empty((3, 8), object)):
        with pytest.raises(TypeError):
            _rw.reduce(MEDIAN, "float32", [a], 0, range(0, 3 * a.strides[0], a.strides[0]), [8], [a.strides[1]],
                       [(out, "float32", [4])], None, OPTS)


@pytest.mark.parametrize("off", [range(0, 1 << 40), range(0, 0), list(range(_rw.MAX_FRAMES + 1))])
def test_frame_counts_are_bounded_before_anything_is_collected(off):
    with pytest.raises(ValueError):
        _rw.reduce(MEDIAN, "float32", [stack()], 0, off, [0], [4], [(np.empty(0, np.float32), "float32", [4])], None, OPTS)


def test_a_call_must_write_something():
    with pytest.raises(ValueError, match="no output"):
        _rw.reduce(MEDIAN, "float32", [stack()], 0, range(0, 96, 32), [8], [4], [(None, "float32", [4])], None, OPTS)


def test_mask_as_a_list_of_interleaved_views():
    import rankwise as rw
    rng = np.random.default_rng(1)
    x = rng.normal(size=(31, 16, 16)).astype(np.float32)
    x[3, 2, 2] = 50
    frames = [x[k] for k in range(31)]
    m = np.zeros((16, 31, 16), bool)
    views = [m[:, k] for k in range(31)]
    plain = np.zeros((31, 16, 16), bool)
    np.testing.assert_array_equal(rw.clip_combine(frames, mask=views), rw.clip_combine(x, mask=plain))
    np.testing.assert_array_equal(np.moveaxis(m, 1, 0), plain)
    assert plain[3, 2, 2]

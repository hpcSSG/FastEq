"""Opt-in FastEq A0/A1 for a fixed, frozen MACE-XL standard FP32 session.

Call load_bridge() before loading Symmetrix in a fresh process. Rebind on changes
to model, graph size, species counts, device, or stream. Use as a context manager.
"""
import ctypes as C
import os
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parent
DEFAULT_LIB_DIR = ROOT.parents[2] / "cuda"
lib = None
PHASES = ("A0_fwd", "A1_fwd", "A1_dx", "A0_dx")
BASE = (0, 0, 0, 0)
A1_DX = (0, 0, 2, 0)
A1_BOTH = (0, 2, 2, 0)
TF32X3_SPLIT = (6, 2, 2, 6)
FP32 = (1, 1, 1, 1)
TF32X3 = (2, 2, 2, 2)
TF32X3_WIDE = (2, 4, 4, 2)
FP32_WIDE = (1, 3, 3, 1)
_local = threading.local()
_dsos = []


def load_bridge():
    """Expose the optional SGEMM adapter before XL loads its CUDA backend."""
    global lib
    if lib is None:
        path = Path(os.environ.get("FASTEQ_XL_BRIDGE", ROOT / "bridge.so")).resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run bash {ROOT / 'build_bridge.sh'} or set FASTEQ_XL_BRIDGE."
            )
        dll = C.CDLL(str(path), mode=C.RTLD_GLOBAL)
        dll.xl_init.argtypes = (C.c_void_p, C.c_void_p)
        dll.xl_clear.restype = None
        lib = dll


def _check(rc, op):
    if rc == -1 and op == "SGEMM dispatch" and not lib.xl_count():
        raise RuntimeError(
            "No SGEMM calls observed. Start a fresh process and load the bridge before XL."
        )
    if rc:
        raise RuntimeError(
            f"EquiLinear {op} failed ({rc}). Check that the graph, model and CUDA stream match the bound session."
        )


def load_backends(directory):
    if _dsos:
        return
    apis = []
    libs = []
    for precision in ("fp32", "tf32"):
        dll = C.CDLL(str(Path(directory) / f"libfasteq_eqlinear_{precision}.so"))
        entry = getattr(dll, f"fasteq_eqlinear_{precision}_api")
        entry.restype = C.c_void_p
        apis.append(entry())
        libs.append(dll)
    _check(lib.xl_init(*apis), "load ABI 2")
    _dsos.extend(libs)


class MaceEquiLinear:
    def __init__(self, session, atoms, library_dir=None):
        self.library_dir = Path(library_dir or os.getenv("EQLINEAR_LIB_DIR", DEFAULT_LIB_DIR))
        self.session = session
        self.atoms = atoms
        self.n = len(atoms)
        self.types = len(set(atoms.numbers.tolist()))
        self.prepared = set()
        self.closed = True

    def __enter__(self):
        if getattr(_local, "owner", None) is not None:
            raise RuntimeError("Only one active session per thread")
        load_bridge()
        _local.owner = self
        self.closed = False
        try:
            self._step(BASE, 1)
            _check(lib.xl_bind(self.n, self.types), "check XL stage layout")
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self.closed:
            self._owner()
            lib.xl_clear()
            self.prepared.clear()
            self.closed = True
            _local.owner = None

    def __exit__(self, *exc):
        self.close()

    def _owner(self):
        if self.closed or getattr(_local, "owner", None) is not self:
            raise RuntimeError("Use the active context on its binding thread")

    def describe(self):
        self._owner()
        rows = []
        for i in range(lib.xl_count()):
            values = (C.c_int * 13)()
            alpha = C.c_double()
            _check(lib.xl_describe(i, values, C.byref(alpha)), "describe")
            tr, m, n, k, phase, twin, *impl = values
            rows.append(
                dict(
                    phase=(*PHASES, "other")[phase],
                    transpose=tr,
                    K=k,
                    N=m,
                    rows=n,
                    alpha=alpha.value,
                    twin=twin,
                    plans=impl,
                )
            )
        return rows

    def prepare(self, strategy):
        self._owner()
        strategy = tuple(strategy)
        if len(strategy) != 4:
            raise ValueError("Select a backend for each of A0f, A1f, A1b and A0b")
        for i, kind in enumerate(strategy):
            if (
                not isinstance(kind, int)
                or not 0 <= kind <= 7
                or (kind == 5 and i != 3)
                or (kind >= 6 and i not in (0, 3))
            ):
                raise ValueError(f"Invalid EquiLinear route {strategy} for {PHASES[i]}")
        if any(strategy):
            load_backends(self.library_dir)
        for phase, kind in enumerate(strategy):
            if kind:
                _check(lib.xl_prepare(kind, phase), "create plan")
        self.prepared.add(strategy)

    def _step(self, strategy, mode):
        self._owner()
        _check(lib.xl_begin(mode, *strategy), "begin")
        try:
            out = self.session.evaluate(self.atoms)
        finally:
            rc = lib.xl_stop()
        _check(rc, "SGEMM dispatch")
        return out

    def evaluate(self, strategy=A1_DX, *, timing=False):
        self._owner()
        strategy = tuple(strategy)
        if strategy not in self.prepared:
            self.prepare(strategy)
        return self._step(strategy, 3 if timing else 2)

    def metrics(self, timing=False):
        self._owner()
        hits = (C.c_int * 4)()
        errors = (C.c_double * 8)()
        times = (C.c_float * 4)() if timing else None
        _check(lib.xl_get(hits, errors, times), "read CUDA events")
        return dict(
            hits=list(hits),
            diffs=[dict(max_abs=errors[2 * i], rel_l2=errors[2 * i + 1]) for i in range(4)],
            ms=list(times) if timing else None,
        )

    def check_operators(self, strategy):
        """Shadow each selected operation with cuBLAS on exactly its input."""
        self.prepare(strategy)
        _check(lib.xl_scratch(1), "allocate reference")
        try:
            self._step(strategy, 4)
            return self.metrics()
        finally:
            _check(lib.xl_scratch(0), "release reference")

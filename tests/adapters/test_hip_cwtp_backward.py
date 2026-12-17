"""Structural policy and reference gradients for the HIP Wave64 candidate."""
from types import SimpleNamespace
import pytest
import torch
from fasteq.ops import uniform1d_jit as jit
from fasteq.ops.auto_schedule.hip_cwtp_backward import eligible, emit


PATHS = [
    (0, 0, 1, 2, 0.5),
    (0, 0, 1, 0, -0.25),
    (2, 1, 0, 2, 0.125),
    (2, 1, 0, 2, 0.5),
    (2, 0, 0, 0, -1.0),
]
COLS = tuple(zip(*PATHS))
DIMS = (3, 2, 3, 3)


@pytest.mark.parametrize(
    "u,paths,dims",
    [
        (64, 5, DIMS),
        (128, 16, (4, 1, 16, 16)),
        (128, 86, (10, 4, 16, 40)),
        (192, 7, DIMS),
        (256, 23, DIMS),
    ],
)
def test_layout_policy(u, paths, dims):
    opts = dict(
        mode="u,u,,u",
        dtype="float",
        wave=64,
        u=u,
        dims=dims,
        paths=paths,
        grad_w=True,
        grad_y=True,
        x_src=True,
        y_src=False,
        scatter=True,
    )
    assert eligible(**opts)
    for k, v in dict(
        mode="u,u,u,u",
        dtype="double",
        wave=32,
        u=129,
        paths=257,
        dims=(None, 2, 3, 3),
        grad_w=False,
        grad_y=False,
        x_src=False,
        y_src=True,
        scatter=False,
    ).items():
        assert not eligible(**{**opts, k: v})


@pytest.mark.parametrize("gx", [False, True])
def test_wave_writers(gx):
    source = emit(COLS, DIMS, 128, gx)
    assert source.count("const float q =") == 3
    assert source.count("atomicAdd(") == (2 if gx else 0)
    assert source.count("if (lane==0) DY[") == 3
    assert source.count("DW[wo+") == 3
    assert ("torch::zeros_like(x)" in source) == gx
    assert "dim3 block(128);" in jit._make_multiwarp_cuda_source(source, 2, warp_size=64)


@pytest.mark.parametrize(
    "shared,enabled,expect", [(False, True, True), (True, True, False), (False, False, False)]
)
def test_runtime_gate(monkeypatch, shared, enabled, expect):
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(jit, "ENABLE_JIT_CANDIDATES", True)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(warp_size=64)
    )
    monkeypatch.setenv("FASTEQ_CODEGEN_BACKEND", "native")
    monkeypatch.setenv("FASTEQ_HIP_CWTP_BWD", str(int(enabled)))
    monkeypatch.setenv("FASTEQ_UNIFORM1D_BWD_TUNE", "1")

    class Checked(Exception):
        pass

    def inspect(**options):
        assert options["wave_edge"] is expect
        raise Checked

    monkeypatch.setattr(jit, "_build_bwd_jit_candidates", inspect)
    with pytest.raises(Checked):
        jit._run_bwd(
            w=torch.empty(1 if shared else 5, 3, 128),
            x=torch.empty(2, 2, 128),
            y=torch.empty(5, 3, 1),
            grad_out=torch.empty(2, 3, 128),
            i_list=COLS[0],
            j_list=COLS[1],
            k_list=COLS[2],
            v_list=COLS[3],
            coeff_list=COLS[4],
            input_indices={1: torch.zeros(5)},
            output_indices={0: torch.zeros(5)},
            out_seg_num=3,
            u_dim=128,
            iw_dim=3,
            ix_dim=2,
            ky_dim=3,
            v_dim=3,
            mode="u,u,,u",
            grad_w=True,
            grad_x=False,
            grad_y=True,
        )


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available() or jit._runtime_warp_size() != 64,
    reason="requires HIP Wave64",
)
@pytest.mark.parametrize("u,gx", [(64, False), (128, True), (192, True), (256, False)])
def test_wave_gradients(u, gx):
    torch.manual_seed(42)
    src, dst = torch.tensor([[1, 1, 0, 0, 1], [0, 2, 2, 0, 2]], device="cuda", dtype=torch.int32)
    w, x, y = [
        torch.randn(*shape, device="cuda", requires_grad=True)
        for shape in [(5, 3, u), (2, 2, u), (5, 3, 1)]
    ]
    g = torch.randn(3, 3, u, device="cuda")
    loss = sum((w[:, i] * x[src, j] * y[:, k] * g[dst, v] * c).sum() for i, j, k, v, c in PATHS)
    expected = torch.autograd.grad(loss, (w, x, y) if gx else (w, y))
    code = jit._make_multiwarp_cuda_source(emit(COLS, DIMS, u, gx), 2, warp_size=64)
    mod = jit._build_jit_module_common(
        module_name="wave_test_" + jit._sha1_text(code),
        cache={},
        kind="test",
        codegen_fn=lambda: code,
    )
    got = mod.run(w, x, y, g, src, dst, 3)
    torch.testing.assert_close(tuple(got), expected, rtol=3e-5, atol=3e-5)


def test_candidates_preserve_original_and_separate_cache(monkeypatch):
    monkeypatch.setattr(jit, "ENABLE_JIT_CANDIDATES", True)
    monkeypatch.setattr(jit, "_BWD_TUNE_KEY_FAST_CACHE", {})
    monkeypatch.setattr(jit, "_BWD_BEST_CANDIDATE_CACHE", {})
    monkeypatch.setattr(jit, "_load_persistent_best_candidate", lambda **kw: None)
    monkeypatch.setattr(jit, "_discover_prebuilt_jit_candidates", lambda **kw: [])
    monkeypatch.setattr(
        jit, "generate_code_uniform1d_bwd_with_scheduler", lambda **kw: [("legacy", "source")]
    )
    monkeypatch.setattr(
        jit, "_build_jit_candidates_from_sources", lambda **kw: kw["raw_candidates"]
    )
    opts = dict(
        i_list=COLS[0],
        j_list=COLS[1],
        k_list=COLS[2],
        v_list=COLS[3],
        coeff_list=COLS[4],
        input_indices={1: object()},
        output_indices={0: object()},
        u_dim=128,
        iw_dim=3,
        ix_dim=2,
        ky_dim=3,
        v_dim=3,
        mode="u,u,,u",
        dtype_str="float",
        grad_w=True,
        grad_x=False,
        grad_y=True,
    )
    off, base = jit._build_bwd_jit_candidates(**opts)
    on, full = jit._build_bwd_jit_candidates(**opts, wave_edge=True)
    assert on != off
    assert base == [("legacy", "source")]
    assert full == base + [("wave_edge", emit(COLS, DIMS, 128, False))]
    jit._BWD_BEST_CANDIDATE_CACHE[on] = ("wave_edge_w1", object(), 1.0)
    assert jit._build_bwd_jit_candidates(**opts)[1] == base
    assert jit._build_bwd_jit_candidates(**opts, wave_edge=True)[1][0][0] == "wave_edge_w1"

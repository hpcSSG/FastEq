// One FP32 projection with a channel-scaled residual, for frozen MatRIS 4M.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>

namespace {
using Row = cutlass::layout::RowMajor;
using Base = cutlass::epilogue::thread::LinearCombination<float, 1, float, float>;
template <class Op>
using Project = cutlass::gemm::device::Gemm<
    float, Row, float, Row, float, Row, float, cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<128,128,8>,
    cutlass::gemm::GemmShape<64,64,8>, cutlass::gemm::GemmShape<1,1,1>, Op>;
using Map = Project<Base>::GemmKernel::Epilogue::OutputTileIterator::ThreadMap;

// The block spans all 128 channels. CUTLASS visits columns fastest within
// every output fragment. Source is the incoming gradient, one scale per column.
struct Residual : Base {
    struct Params { const float *scale; };
    float scale[Map::Iterations::kColumn];
    mutable int col = 0;

    CUTLASS_DEVICE
    Residual(Params const &p) : Base(Base::Params(1.f, 1.f)) {
        int start = Map::initial_offset(threadIdx.x).column();
        #pragma unroll
        for (int j=0; j<Map::Iterations::kColumn; ++j)
            scale[j] = p.scale[start + j * Map::Delta::kColumn];
    }
    using Base::operator();
    CUTLASS_DEVICE
    FragmentOutput operator()(FragmentAccumulator const &acc, FragmentOutput const &src) const {
        FragmentOutput result;
        result[0] = fmaf(scale[col], src[0], acc[0]);
        col = (col + 1) % Map::Iterations::kColumn;
        return result;
    }
};

void project(at::Tensor a, at::Tensor b, at::Tensor dn, at::Tensor scale, at::Tensor out) {
    for (auto &x : {a,b,dn,scale,out}) {
        TORCH_CHECK(x.is_cuda() && x.device()==a.device() && x.is_contiguous()
                    && x.scalar_type()==at::kFloat, "Expected contiguous CUDA FP32");
    }
    TORCH_CHECK(a.dim()==2 && a.size(1)==512 && a.size(0)<=INT_MAX/512 &&
                b.dim()==2 && b.size(0)==512 && b.size(1)==128 &&
                dn.dim()==2 && dn.size(0)==a.size(0) && dn.size(1)==128 &&
                dn.sizes()==out.sizes() && scale.numel()==128, "Invalid angle projection");
    if (!a.size(0)) return;
    c10::cuda::CUDAGuard guard(a.device());
    using Gemm = Project<Residual>;
    Gemm::Arguments args({int(a.size(0)),128,512},
        {a.data_ptr<float>(),512}, {b.data_ptr<float>(),128},
        {dn.data_ptr<float>(),128}, {out.data_ptr<float>(),128},
        Residual::Params{scale.data_ptr<float>()});
    Gemm gemm;
    TORCH_CHECK(gemm.can_implement(args)==cutlass::Status::kSuccess, "Unsupported layout");
    auto status = gemm(args, nullptr, c10::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(status==cutlass::Status::kSuccess, cutlassGetStatusString(status));
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("project", &project); }

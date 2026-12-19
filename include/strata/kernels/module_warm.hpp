// include/strata/kernels/module_warm.hpp - the kernel files' modules loaded ahead of their first launch.
//
// A dense pack runs with CUDA's lazy module loading (generate.cpp: the eager load of every kernel takes ~350 MB of
// VRAM on an sm_120 build).  Lazily, a file's module loads at the first launch of any of its kernels: the first prompt
// paid ~125 ms of cuLibraryLoadData (the own GEMM, the prompt attention, then the token path's kernels at its last
// token) - Muse-Glimmer's cold 2K prompt 604 ms against 479 warm.  warm_module() loads one file's module now (one
// cudaFuncGetAttributes): the same code in VRAM as the first prompt would load, a model's load earlier.
#pragma once

namespace strata::kernels::glmf { void warm_module(); }
namespace strata::kernels::q35 { void warm_module(); }
namespace strata::kernels::glmb { void warm_module(); }
namespace strata::kernels::lag { void warm_module(); }
namespace strata::kernels::fpa { void warm_module(); }
namespace strata::kernels::ink { void warm_module(); }
namespace strata::kernels::muse { void warm_module(); }
namespace strata::prefill::own { void warm_module(); }
namespace strata::prefill::mmq { void warm_module(); }

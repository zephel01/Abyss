"""Vision encoder loan and process lifecycle tests with synthetic processes only."""
from __future__ import annotations

import base64
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, Vision  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

FAKE_VISION = r"""#!/usr/bin/env python3
import os
from pathlib import Path
import sys
import time

mode = os.environ.get("FAKE_VISION_MODE", "ok")
log = os.environ.get("FAKE_VISION_LOG")

def record(event):
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {event}\n")

record("start " + mode)
if mode == "launch-crash":
    sys.exit(7)
if mode == "launch-timeout":
    time.sleep(30)
    sys.exit(0)
print("READY", flush=True)
record("ready")
for line in sys.stdin:
    command = line.split()[0] if line.split() else "empty"
    record(command)
    if line.startswith("QUIT"):
        sys.exit(0)
    if not line.startswith("ENC"):
        continue
    if mode == "encode-crash":
        sys.exit(8)
    if mode == "encode-timeout":
        time.sleep(30)
        continue
    _, image, out = line.split()
    Path(out).write_bytes(b"synthetic embeddings")
    print("OK 3", flush=True)
"""


class _BrokenStdin:
    def write(self, text):
        raise BrokenPipeError("synthetic broken pipe")

    def flush(self):
        pass

    def close(self):
        pass


class _BrokenProcess:
    def __init__(self):
        self.stdin = _BrokenStdin()
        self.killed = False
        self.waited = False

    def poll(self):
        return None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waited = True
        return -9


def image(tag: int = 0) -> str:
    data = b"BM" + bytes([tag]) + bytes(59)
    return "data:image/bmp;base64," + base64.b64encode(data).decode()


class Controls:
    def __init__(self):
        self.calls = []
        self.lend_error = None
        self.fail_reclaim = False

    def lend(self):
        self.calls.append("VLEND")
        if self.lend_error:
            raise ValueError(self.lend_error)

    def reclaim(self):
        self.calls.append("VRECLAIM")
        if self.fail_reclaim:
            raise ValueError("synthetic reclaim refusal")


@unittest.skipIf(os.name == "nt", "the fake encoder is a #! script")
class VisionLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="vision-lifecycle-"))
        self.exe = self.tmp / "fake-vision"
        self.exe.write_text(FAKE_VISION, encoding="utf-8")
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IXUSR)
        self.log = self.tmp / "processes.log"
        self.visions = []
        self.procs = []
        self.launch_args = []
        self.real_popen = S.subprocess.Popen
        self.popen_patch = mock.patch.object(S.subprocess, "Popen", side_effect=self._popen)
        self.popen_patch.start()
        self.print_patch = mock.patch("builtins.print")
        self.print_patch.start()

    def tearDown(self):
        self.popen_patch.stop()
        for vision in self.visions:
            try:
                vision.close()
            except Exception:
                pass
            shutil.rmtree(vision.dir, ignore_errors=True)
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        self.print_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _popen(self, *args, **kwargs):
        self.launch_args.append(args[0])
        proc = self.real_popen(*args, **kwargs)
        self.procs.append(proc)
        return proc

    def vision(self, controls=None, mode="ok", on_demand=True, start=False):
        env = dict(os.environ, FAKE_VISION_MODE=mode, FAKE_VISION_LOG=str(self.log))
        vision = Vision({"exe": str(self.exe), "mmproj": "synthetic-mmproj", "model": "synthetic-model",
                         "gpu": True}, env=env, start=start)
        self.visions.append(vision)
        if on_demand:
            controls = controls or Controls()
            vision.lend = controls.lend
            vision.reclaim = controls.reclaim
        return vision

    def assert_all_stopped(self):
        for proc in self.procs:
            self.assertIsNotNone(proc.poll(), "a fake encoder is still running")

    def test_vlend_refusal_has_no_process_or_cpu_retry(self):
        controls = Controls()
        controls.lend_error = "synthetic VLEND refusal"
        vision = self.vision(controls)
        with self.assertRaisesRegex(ValueError, "VLEND refusal"):
            vision.encode(image())
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(self.procs, [])
        self.assertEqual(controls.calls, ["VLEND"])

        controls.lend_error = None
        with vision.active():
            _, rows = vision.encode(image(1))
        self.assertEqual(rows, 3)
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(controls.calls, ["VLEND", "VLEND", "VRECLAIM"])
        self.assertEqual(len(self.launch_args), 1)
        self.assertIn("--gpu", self.launch_args[0])
        self.assertIn("--no-warmup", self.launch_args[0])

    def check_launch_failure_retry(self, mode):
        controls = Controls()
        vision = self.vision(controls, mode=mode)
        with mock.patch.dict(os.environ, {"STRATA_VISION_START_S": "0.1"}):
            with self.assertRaises((RuntimeError, TimeoutError)):
                vision.encode(image())
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(controls.calls, ["VLEND", "VRECLAIM"])
        self.assert_all_stopped()

        vision.env["FAKE_VISION_MODE"] = "ok"
        with vision.active():
            _, rows = vision.encode(image(1))
        self.assertEqual(rows, 3)
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(len(self.procs), 2)
        self.assert_all_stopped()

    def test_encoder_launch_crash_cleans_up_and_retries(self):
        self.check_launch_failure_retry("launch-crash")

    def test_encoder_launch_timeout_cleans_up_and_retries(self):
        self.check_launch_failure_retry("launch-timeout")

    def test_encode_timeout_cleans_up_and_retries(self):
        controls = Controls()
        vision = self.vision(controls, mode="encode-timeout")
        with mock.patch.dict(os.environ, {"STRATA_VISION_ENCODE_S": "0.1"}):
            with self.assertRaisesRegex(ValueError, "did not answer"):
                vision.encode(image())
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(controls.calls, ["VLEND", "VRECLAIM"])
        self.assert_all_stopped()

        vision.env["FAKE_VISION_MODE"] = "ok"
        with vision.active():
            _, rows = vision.encode(image(1))
        self.assertEqual(rows, 3)
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(len(self.procs), 2)
        self.assert_all_stopped()

    def test_encode_crash_cleans_up_and_retries(self):
        controls = Controls()
        vision = self.vision(controls, mode="encode-crash")
        with self.assertRaisesRegex(ValueError, "vision encoder stopped"):
            vision.encode(image())
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(controls.calls, ["VLEND", "VRECLAIM"])
        self.assert_all_stopped()

        vision.env["FAKE_VISION_MODE"] = "ok"
        with vision.active():
            _, rows = vision.encode(image(1))
        self.assertEqual(rows, 3)
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(len(self.procs), 2)
        self.assert_all_stopped()

    def test_broken_pipe_cleans_up_and_retries(self):
        controls = Controls()
        vision = self.vision(controls)
        controls.lend()
        broken = _BrokenProcess()
        vision.proc = broken
        with self.assertRaisesRegex(ValueError, "vision encoder stopped"):
            vision.encode(image(7))
        self.assertIsNone(vision.proc)
        self.assertTrue(broken.killed)
        self.assertTrue(broken.waited)
        self.assertFalse(vision.owed)
        self.assertEqual(controls.calls, ["VLEND", "VRECLAIM"])

        vision.env["FAKE_VISION_MODE"] = "ok"
        with vision.active():
            _, rows = vision.encode(image(8))
        self.assertEqual(rows, 3)
        self.assertIsNone(vision.proc)
        self.assertFalse(vision.owed)
        self.assertEqual(controls.calls, ["VLEND", "VRECLAIM", "VLEND", "VRECLAIM"])
        self.assertEqual(len(self.procs), 1)
        self.assert_all_stopped()

    def test_failed_reclaim_blocks_another_loan_until_retry(self):
        controls = Controls()
        controls.fail_reclaim = True
        vision = self.vision(controls)
        with mock.patch.object(S.time, "sleep", return_value=None):
            with vision.active():
                vision.encode(image(1))
        self.assertTrue(vision.owed)
        self.assertIsNone(vision.proc)
        launches = len(self.procs)

        controls.calls.clear()
        with mock.patch.object(S.time, "sleep", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "GPU memory is not back"):
                vision.encode(image(2))
        self.assertTrue(vision.owed)
        self.assertEqual(len(self.procs), launches)
        self.assertEqual(controls.calls, ["VRECLAIM"])

        controls.fail_reclaim = False
        controls.calls.clear()
        with vision.active():
            _, rows = vision.encode(image(3))
        self.assertEqual(rows, 3)
        self.assertFalse(vision.owed)
        self.assertIsNone(vision.proc)
        self.assertEqual(controls.calls, ["VRECLAIM", "VLEND", "VRECLAIM"])

    def test_cancellation_then_text_requests_retry_reclaim(self):
        controls = Controls()
        controls.fail_reclaim = True
        vision = self.vision(controls)
        tok = ByteTokenizer()
        engine = MockEngine(tok, ["cancel this answer", "</think>\n\ntext answer"], max_context=4096)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        messages = [{"role": "user", "content": [{"type": "image", "source": image(1)},
                                                  {"type": "text", "text": "describe"}]}]
        with mock.patch.object(S.time, "sleep", return_value=None):
            ids, thinking, max_new = svc.prepare(messages, None, {}, 32)
        self.assertTrue(vision.owed)
        self.assertIsNone(vision.proc)

        cancel = threading.Event()
        done = []
        for kind, value in svc.run(ids, thinking, None, max_new, {}, cancel):
            if kind == "event" and not cancel.is_set():
                cancel.set()
            elif kind == "done":
                done.append(value)
        self.assertEqual(done[-1]["finish"], "cancel")
        self.assertTrue(vision.owed)
        self.assertIsNone(vision.proc)

        def text_request():
            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "plain text"}], None, {}, 64)
            finished = []
            for kind, value in svc.run(ids, thinking, None, max_new, {}, threading.Event()):
                if kind == "done":
                    finished.append(value)
            return finished[-1]

        first = text_request()
        self.assertEqual(first["finish"], "stop")
        self.assertTrue(vision.owed)
        self.assertIsNone(engine.last_embeddings)

        controls.fail_reclaim = False
        second = text_request()
        self.assertEqual(second["finish"], "stop")
        self.assertFalse(vision.owed)
        self.assertIsNone(vision.proc)
        self.assertIsNone(engine.last_embeddings)

    def test_resident_encoder_stays_up_between_requests(self):
        controls = Controls()
        vision = self.vision(controls, on_demand=False, start=True)
        proc = vision.proc
        self.assertIsNotNone(proc)
        with vision.active():
            vision.encode(image(1))
        with vision.active():
            vision.encode(image(2))
        self.assertIs(vision.proc, proc)
        self.assertIsNone(proc.poll())
        self.assertEqual(controls.calls, [])
        self.assertNotIn("--no-warmup", self.launch_args[0])
        vision.close()
        self.assertEqual(proc.wait(timeout=2), 0)

    def test_abyss_vision_has_no_impossible_cpu_fallback(self):
        self.assertIsNotNone(S.vision_off({"exe": "/synthetic/abyss-vision", "gpu": False}))
        self.assertIsNone(S.vision_off({"exe": "/synthetic/abyss-vision", "gpu": False, "resident": True}))
        self.assertIsNone(S.vision_off({"exe": "/synthetic/strata-vision", "gpu": False}))


CUDA_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorNotReady = 1;
constexpr cudaError_t cudaErrorUnknown = 2;
using cudaStream_t = void*;
constexpr unsigned int cudaStreamNonBlocking = 1;
constexpr unsigned int cudaHostAllocPortable = 1;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };

struct FakeCudaState {
    int device_count = 2;
    int current_device = 0;
    size_t free_bytes = (size_t) 1 << 30;
    size_t total_bytes = (size_t) 2 << 30;
    bool fail_get_count = false;
    bool fail_set_device = false;
    bool fail_mem_info = false;
    bool fail_alloc = false;
    bool fail_host_alloc = false;
    bool fail_memset = false;
    bool fail_memcpy = false;
    bool fail_sync = false;
    cudaError_t launch_error = cudaSuccess;
    cudaError_t last_error = cudaSuccess;
    int allocations = 0;
    int host_allocations = 0;
    int streams = 0;
    int syncs = 0;
    int memcpys = 0;
    std::map<void*, bool> pointers;
};
inline FakeCudaState fake_cuda;

inline const char* cudaGetErrorString(cudaError_t status) {
    return status == cudaSuccess ? "success" : "synthetic CUDA failure";
}
inline cudaError_t cudaGetDevice(int* device) {
    *device = fake_cuda.current_device;
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int device) {
    if (fake_cuda.fail_set_device || device < 0 || device >= fake_cuda.device_count) return cudaErrorUnknown;
    fake_cuda.current_device = device;
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceCount(int* count) {
    if (fake_cuda.fail_get_count) return cudaErrorUnknown;
    *count = fake_cuda.device_count;
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free, size_t* total) {
    if (fake_cuda.fail_mem_info) return cudaErrorUnknown;
    *free = fake_cuda.free_bytes;
    *total = fake_cuda.total_bytes;
    return cudaSuccess;
}
inline cudaError_t fake_alloc(void** ptr, size_t bytes, bool host) {
    if (host ? fake_cuda.fail_host_alloc : fake_cuda.fail_alloc) return cudaErrorUnknown;
    *ptr = std::calloc(1, bytes ? bytes : 1);
    if (!*ptr) return cudaErrorUnknown;
    fake_cuda.pointers[*ptr] = host;
    if (host) ++fake_cuda.host_allocations;
    else ++fake_cuda.allocations;
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** ptr, size_t bytes) { return fake_alloc(ptr, bytes, false); }
inline cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned int) { return fake_alloc(ptr, bytes, true); }
inline cudaError_t fake_free(void* ptr) {
    if (!ptr) return cudaSuccess;
    auto it = fake_cuda.pointers.find(ptr);
    if (it != fake_cuda.pointers.end()) {
        if (it->second) --fake_cuda.host_allocations;
        else --fake_cuda.allocations;
        fake_cuda.pointers.erase(it);
    }
    std::free(ptr);
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* ptr) { return fake_free(ptr); }
inline cudaError_t cudaFreeHost(void* ptr) { return fake_free(ptr); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int) {
    *stream = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000 + fake_cuda.streams));
    ++fake_cuda.streams;
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t) {
    --fake_cuda.streams;
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
    ++fake_cuda.syncs;
    return fake_cuda.fail_sync ? cudaErrorUnknown : cudaSuccess;
}
inline cudaError_t cudaStreamQuery(cudaStream_t) {
    return fake_cuda.fail_sync ? cudaErrorUnknown : cudaSuccess;
}
inline cudaError_t fake_memset(void* ptr, int value, size_t bytes) {
    if (fake_cuda.fail_memset) return cudaErrorUnknown;
    std::memset(ptr, value, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* ptr, int value, size_t bytes) { return fake_memset(ptr, value, bytes); }
inline cudaError_t cudaMemsetAsync(void* ptr, int value, size_t bytes, cudaStream_t) {
    return fake_memset(ptr, value, bytes);
}
inline cudaError_t fake_memcpy(void* dst, const void* src, size_t bytes) {
    if (fake_cuda.fail_memcpy) return cudaErrorUnknown;
    ++fake_cuda.memcpys;
    std::memmove(dst, src, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
    return fake_memcpy(dst, src, bytes);
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind, cudaStream_t) {
    return fake_memcpy(dst, src, bytes);
}
inline cudaError_t cudaGetLastError() {
    const cudaError_t status = fake_cuda.last_error;
    fake_cuda.last_error = cudaSuccess;
    return status;
}
"""

KERNEL_STUB = r"""#pragma once
#include <cuda_runtime.h>
namespace strata::kernels::glmf {
constexpr int kMaxK = 4;
struct MoeDev {
    unsigned long long* plan_ptr = nullptr;
    float* plan_w = nullptr;
    int* cpu_flag = nullptr;
    float* cpu_part = nullptr;
};
inline void helper_launch_begin() {}
inline cudaError_t helper_launch_end() { return fake_cuda.launch_error; }
template <typename... Args> inline void quantize_q8_1(Args...) {}
template <typename... Args> inline void moe_gate_up(Args...) {}
template <typename... Args> inline void moe_down(Args...) {}
}
"""

HARNESS = r"""#include "core/glm_expert_helper.hpp"
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

namespace strata::core {
struct HelperGroups {
    bool v41 = true;
    int n_layers = 1;
};
class Glm5Model {
public:
    struct FastState;
    FastState* fast_;
    HelperGroups g_;
    int n_parts_ = 1;
    int l0_ = 0;
    int l1_ = 1;
    int dev_ = 0;
    bool exl3_ = false;
    int drains = 0;
    int end_guards = 0;
    bool drain_result = true;
    explicit Glm5Model(FastState* state) : fast_(state) {}
    bool fast_boundary(std::string&) { ++drains; return drain_result; }
    void end_guard(std::nullptr_t, int) { ++end_guards; }
    void configure_helper();
    void expert_helper_decode_begin_guard();
    void expert_helper_decode_end();
};
struct Glm5Model::FastState {
    std::unique_ptr<GlmExpertHelper> expert_helper;
    bool ht_declined = false;
    bool ht_decoding = false;
    bool resync_due = false;
    int cpu_pool = 1;
    int cpu_plan = 1;
    bool igpu_experts = false;
};
int expert_helper_resync_budget() { return 0; }

void Glm5Model::configure_helper() {
    auto* F = fast_;
    auto& g = g_;
@CONFIG_BLOCK@
}

void Glm5Model::expert_helper_decode_begin_guard() {
@BEGIN_GUARD@
}

@DECODE_END@
}

void run_helper_scope(strata::core::Glm5Model& model) {
@HELPER_SCOPE@
}

using strata::core::Glm5Model;
using strata::core::GlmExpertHelper;
static const uint8_t blob[1024] = {};

void reset_fake() { fake_cuda = FakeCudaState{}; }
void clear_env() {
    unsetenv("STRATA_GLM_EXPERT_HELPER");
    unsetenv("STRATA_GLM_EXPERT_HELPER_GIB");
    unsetenv("STRATA_GLM_EXPERT_HELPER_SAME_GPU");
}
void expect_clean(const char* where) {
    expect(fake_cuda.allocations == 0, where);
    expect(fake_cuda.host_allocations == 0, where);
    expect(fake_cuda.streams == 0, where);
    expect(fake_cuda.pointers.empty(), where);
}

std::unique_ptr<GlmExpertHelper> open_helper() {
    auto helper = std::make_unique<GlmExpertHelper>(1, (size_t) 1 << 20);
    std::string err;
    if (!helper->open(0, 32, 64, 1, 4, err)) {
        expect(false, err.c_str());
        return nullptr;
    }
    const std::vector<std::vector<int>> ranked{{0, 1, 2, 3}};
    const std::vector<size_t> blobs{sizeof(blob)};
    const auto source = [](int) -> const uint8_t* { return blob; };
    if (!helper->prepare(ranked, blobs, source, err)) {
        expect(false, err.c_str());
        return nullptr;
    }
    return helper;
}

bool begin_route(GlmExpertHelper& helper) {
    std::string err;
    const int ids[2] = {0, 1};
    const float weights[2] = {1.0f, 1.0f};
    const float x[32] = {};
    return helper.begin(0, 2, ids, weights, x, 0, 0, 0, 1.0f, err);
}
bool finish_route(GlmExpertHelper& helper) {
    std::string err;
    float sum[32] = {};
    return helper.finish(sum, err);
}

void configuration_checks() {
    reset_fake();
    clear_env();
    {
        Glm5Model::FastState state;
        Glm5Model model(&state);
        model.configure_helper();
        expect(!state.expert_helper, "unset helper stays disabled");
        setenv("STRATA_GLM_EXPERT_HELPER", "0", 1);
        model.configure_helper();
        expect(!state.expert_helper, "zero helper stays disabled");
        setenv("STRATA_GLM_EXPERT_HELPER", "invalid", 1);
        model.configure_helper();
        expect(!state.expert_helper, "invalid helper falls back");
        setenv("STRATA_GLM_EXPERT_HELPER", "1", 1);
        setenv("STRATA_GLM_EXPERT_HELPER_GIB", "0.25", 1);
        model.g_.v41 = false;
        model.configure_helper();
        expect(!state.expert_helper, "incompatible model falls back");
        model.g_.v41 = true;
        model.configure_helper();
        expect(state.expert_helper != nullptr, "valid helper is constructed");
        if (state.expert_helper) expect(state.expert_helper->device == 1, "configured helper device");
    }
    expect_clean("configuration destruction");
    clear_env();
}

void request_checks() {
    reset_fake();
    clear_env();
    {
        Glm5Model::FastState state;
        Glm5Model model(&state);
        state.expert_helper = open_helper();
        if (!state.expert_helper) return;
        auto* helper = state.expert_helper.get();
        const int allocated = fake_cuda.allocations;
        helper->active = true;
        model.expert_helper_decode_end();
        expect(model.drains == 1, "normal request drains routes");
        expect(!helper->active, "normal request clears active ownership");
        expect(state.expert_helper != nullptr, "healthy helper remains resident");
        expect(fake_cuda.allocations == allocated, "healthy helper retains its pool");

        helper->active = true;
        expect(begin_route(*helper), "next request begins on helper");
        expect(finish_route(*helper), "next request finishes on helper");
        expect(helper->calls == 1, "next request makes progress");
        model.expert_helper_decode_end();
        const int drained = model.drains;
        run_helper_scope(model);
        expect(model.drains == drained, "normal scope cleanup is idempotent");
        expect(model.end_guards == 1, "normal scope closes the end guard");

        helper->active = true;
        run_helper_scope(model);
        expect(model.drains == drained + 1, "cancelled request drains routes");
        expect(model.end_guards == 2, "cancelled request closes the end guard");
        expect(!helper->active, "cancelled request clears active ownership");
        expect(state.expert_helper != nullptr, "cancelled healthy helper remains resident");
    }
    expect_clean("normal request destruction");
}

void failure_checks() {
    for (int mode = 0; mode < 2; ++mode) {
        reset_fake();
        clear_env();
        {
            Glm5Model::FastState state;
            Glm5Model model(&state);
            state.expert_helper = open_helper();
            if (!state.expert_helper) return;
            auto* helper = state.expert_helper.get();
            helper->active = true;
            if (mode == 0) {
                fake_cuda.launch_error = cudaErrorUnknown;
                expect(!begin_route(*helper), "injected launch failure is returned");
            } else {
                expect(begin_route(*helper), "completion fault setup begins");
                fake_cuda.fail_sync = true;
                expect(!finish_route(*helper), "injected completion failure is returned");
            }
            expect(helper->failed, "runtime failure disables helper");
            run_helper_scope(model);
            expect(state.expert_helper == nullptr, "failed helper is released after drain");
            expect(model.end_guards == 1, "failed request closes the end guard");
            expect_clean("failed request cleanup");

            fake_cuda.launch_error = cudaSuccess;
            fake_cuda.fail_sync = false;
            const int copies = fake_cuda.memcpys;
            model.expert_helper_decode_begin_guard();
            expect(fake_cuda.memcpys == copies, "next request does not touch the failed helper");
            expect(state.expert_helper == nullptr, "next request stays on the existing lane");
            run_helper_scope(model);
            expect(model.end_guards == 2, "next request completes its scope");
        }
        expect_clean("failed request destruction");
    }
}

void unavailable_checks() {
    reset_fake();
    clear_env();
    {
        Glm5Model::FastState state;
        Glm5Model model(&state);
        state.expert_helper = std::make_unique<GlmExpertHelper>(1, (size_t) 1 << 20);
        fake_cuda.device_count = 1;
        std::string err;
        expect(!state.expert_helper->open(0, 32, 64, 1, 4, err), "unavailable device refuses open");
        expect(!err.empty(), "unavailable device reports fallback reason");
        state.expert_helper->disable();
        state.expert_helper.reset();
        expect_clean("unavailable helper cleanup");
        model.expert_helper_decode_begin_guard();
        expect(state.expert_helper == nullptr, "unavailable helper leaves existing lane in charge");
    }
    expect_clean("unavailable helper destruction");
}

int main() {
    configuration_checks();
    request_checks();
    failure_checks();
    unavailable_checks();
    if (failures) std::fprintf(stderr, "expert helper host lifecycle: %d failures\n", failures);
    else std::puts("expert helper host lifecycle: ok");
    return failures ? 1 : 0;
}
"""


def extract_function(source: str, signature: str) -> str:
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 0
    for pos in range(opening, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[start:pos + 1]
    raise AssertionError(f"unterminated native function: {signature}")


def native_harness() -> str:
    fast = (ROOT / "src/core/glm_fast_path.cu").read_text(encoding="utf-8")
    generate = (ROOT / "src/program/generate.cpp").read_text(encoding="utf-8")
    config_start = fast.index("    // Lazily allocate the opt-in tier after Prefill")
    config_end = fast.index("    return true;\n}", config_start)
    config = fast[config_start:config_end]
    begin = fast.index("void Glm5Model::expert_helper_decode_begin(bool speculative) {")
    body = fast.index("{", begin) + 1
    begin_end = fast.index("    F->resync_due = false;", body)
    begin_guard = fast[body:begin_end]
    decode_end = extract_function(fast, "void Glm5Model::expert_helper_decode_end() {")
    scope_start = generate.index("struct HelperScope {")
    scope_end = generate.index("helper_scope{model};", scope_start) + len("helper_scope{model};")
    scope = generate[scope_start:scope_end]
    return (HARNESS.replace("@CONFIG_BLOCK@", config)
            .replace("@BEGIN_GUARD@", begin_guard)
            .replace("@DECODE_END@", decode_end)
            .replace("@HELPER_SCOPE@", scope))


@unittest.skipIf(os.name == "nt", "the native host harness uses POSIX setenv")
class ExpertHelperHostLifecycle(unittest.TestCase):
    def test_disabled_fallback_cleanup_and_progress_after_failure(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("no C++ compiler")
        with tempfile.TemporaryDirectory(prefix="expert-helper-host-") as directory:
            work = Path(directory)
            kernels = work / "strata/kernels"
            kernels.mkdir(parents=True)
            (work / "cuda_runtime.h").write_text(CUDA_STUB, encoding="utf-8")
            (kernels / "glm_fast.hpp").write_text(KERNEL_STUB, encoding="utf-8")
            source = work / "lifecycle.cpp"
            source.write_text(native_harness(), encoding="utf-8")
            executable = work / "lifecycle"
            built = subprocess.run([compiler, "-std=c++17", "-O0", "-I", str(work), "-I", str(ROOT / "src"),
                                    str(source), "-o", str(executable)], capture_output=True, text=True, timeout=45)
            self.assertEqual(built.returncode, 0, built.stderr[-4000:])
            ran = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
            self.assertEqual(ran.returncode, 0, (ran.stdout + ran.stderr)[-4000:])


if __name__ == "__main__":
    unittest.main()

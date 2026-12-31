#!/usr/bin/env python3
"""Check a configured build's CTest inventory against explicit expectations.

Run after CMake configure:

    python3 tools/ctest_inventory.py BUILD_DIR [--check-pins]
    python3 tools/ctest_inventory.py BUILD_DIR --require TEST
    python3 tools/ctest_inventory.py BUILD_DIR --require-feature cuda-oracle

TEST_SPECS describes registrations, not executable targets.  In particular,
manual-only binaries such as peer_probe and hit_cpu_order_parity deliberately
have no entry.  "when" conditions control automatic expectations; "needs" are
runtime prerequisites.  Missing needs are notes in automatic mode, but explicit
--require/--require-feature requests turn them into actionable errors.

The public source snapshot omits tests/CMakeLists.txt, bench/micro and external
packs.  Their absence is therefore not itself a failure.  CTest is discovered
with --show-only=json-v1; no test executable is run by this tool.

--check-pins checks consistency of the declared llama.cpp pin at its declared
sites: setup.py LLAMA_CPP_COMMIT / LLAMA_CPP_ZIP, CMake FetchContent_Declare,
third_party/ggml/VERSION.txt, and GitHub workflow/action checkout refs and
LLAMA_CPP_COMMIT env values.  Unsupported declaration forms at those sites fail
closed.  It is a consistency check, not a security boundary: arbitrary scripts
or obfuscated code paths are outside its scope.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


class InventoryError(RuntimeError):
    pass


@dataclass(frozen=True)
class TestSpec:
    name: str
    when: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    features: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeatureSpec:
    when: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class BuildContext:
    repo: Path
    build: Path
    cache: dict[str, str]
    system_name: str
    processor: str


@dataclass(frozen=True)
class DiscoveredTest:
    name: str
    source: str | None = None
    line: int | None = None


@dataclass(frozen=True)
class Discovery:
    tests: tuple[DiscoveredTest, ...]


@dataclass
class Report:
    discovered: tuple[str, ...]
    expected: tuple[str, ...]
    missing: tuple[str, ...]
    unlisted: tuple[str, ...]
    notes: tuple[str, ...]
    errors: tuple[str, ...]
    strict: bool = False

    @property
    def ok(self) -> bool:
        return not self.missing and not self.errors and not (self.strict and self.unlisted)


@dataclass(frozen=True)
class PinReport:
    commit: str
    checked: tuple[str, ...]
    issues: tuple[str, ...]


def S(name: str, *when: str, needs: Iterable[str] = (), features: Iterable[str] = ()) -> TestSpec:
    return TestSpec(name, tuple(when), tuple(needs), tuple(features))


ORACLE_PARITY = (
    "native_mmvq_parity",
    "native_bf16_parity",
    "native_shared_parity",
    "native_gr_norm_parity",
    "native_moe_parity",
    "native_gdn_parity",
    "native_gr_postops_parity",
    "native_router_parity",
    "native_gdn_preprocess_parity",
    "native_gdn_pipeline_parity",
    "native_qsa_parity",
    "native_rope_parity",
    "native_ple_postops_parity",
    "native_flash_attn_parity",
    "native_qsa_indexer_parity",
    "native_qsa_score_parity",
)


# Keep these conditions aligned with the add_test calls in CMakeLists.txt.  A
# registration intentionally independent of STRATA_BUILD_TESTS must not gain a
# "tests" condition merely to make a tests-off build look empty.
TEST_SPECS = [
    # Host tests registered near the start of the top-level build.
    S("logpos_writer_test", "tests"),
    S("spec_sampling_test", "tests"),
    S("expert_helper_price_test", "tests"),
    S("request_seed_test", "tests"),
    S("page_file_growth_test", "tests"),
    S("gguf_reader_test", "tests"),
    # GPU-block registrations.  Several are intentional with tests OFF.
    S("expert_arena_load", "gpu", "pack", needs=("pack",)),
    S("glm_layer_graph_test", "tests", "cuda"),
    S("glm_uma_direct_test", "tests", "cuda"),
    S("lane_exact_test", "tests", "cuda"),
    S("exl3_test", "tests", "cuda"),
    S("mv_q8f_test", "tests", "cuda"),
    S("glm_lat8_test", "tests", "gpu"),
    *[S(name, "cuda", "oracle", needs=("oracle-dirs", "oracle-source"),
         features=("cuda-oracle",)) for name in ORACLE_PARITY],
    S("file_expert_source_test", "gpu", "source:tests/core/file_expert_source_test.cpp"),
    S("hip_expert_kernel_parity", "hip"),
    S("hip_mvn_rows", "hip"),
    S("hip_route_topk", "hip"),
    S("hip_norm_long", "hip"),
    S("hip_expert_helper", "hip"),
    S("hip_expert_cache_staging", "hip"),
    S("hip_intrinsics", "hip", "source:tests/hip/intrinsics.cpp"),
    S("hip_handoff", "hip", "source:tests/hip/handoff.cpp"),
    S("hip_glm_handoff", "hip", "source:tests/hip/handoff.cpp"),
    S("hip_glm_prefill_attention", "hip", "source:tests/hip/glm_prefill_attention.cpp"),
    S("hip_prompt_attn_amd", "hip", "source:tests/hip/prompt_attn_amd.cpp"),
    S("hip_q35_attn_window", "hip", "source:tests/hip/q35_attn_window.cpp"),
    S("hip_native_qsa_score", "hip", "source:tests/hip/native_qsa_score.cpp"),
    S("hip_qsa_block_scores", "hip", "source:tests/hip/qsa_block_scores.cpp"),
    S("hip_hc4_gate_mix", "hip", "source:tests/hip/hc4_gate_mix.cpp"),
    S("hip_route_wave", "hip", "source:tests/hip/route_wave.cpp"),
    S("hip_prefill_native_batch", "hip", "source:tests/hip/prefill_native_batch.cpp"),
    S("hip_own_gemm_test", "hip"),
    S("hip_prefill_hipblaslt_gemm", "hip", "hipblaslt",
      "source:tests/hip/prefill_hipblaslt_gemm.cpp", needs=("hipblaslt-tuning",)),
    S("dequant_s2_parity", "gpu"),
    S("s2_gemv_parity", "gpu"),
    S("iq1_s_parity", "gpu"),
    S("shared_expert_parity", "gpu"),
    S("gr_parity", "gpu"),
    S("glm_hc_parity", "gpu"),
    S("router_sigmoid_parity", "gpu"),
    S("glm_kda_parity", "gpu"),
    S("glm_ffn_parity", "gpu"),
    S("glm_dsa_parity", "gpu"),
    S("glm_layer_parity", "gpu"),
    S("glm_model_test", "gpu"),
    S("glm_memory_test", "gpu"),
    S("glm_model_big_gen", "gpu", "python", needs=("numpy",)),
    S("glm_model_big_test", "gpu", "python", needs=("numpy",)),
    S("gdn_parity", "gpu"),
    S("s2_gemv_q8_parity", "gpu"),
    S("sampler_parity", "gpu"),
    S("rope_parity", "gpu"),
    S("quantize_act_parity", "gpu"),
    S("router_top10_parity", "gpu"),
    S("s_gemv_parity", "gpu"),
    S("elementwise_parity", "gpu"),
    S("bf16_gemv_parity", "gpu"),
    S("s_gemv_q8k_parity", "gpu"),
    S("qsa_parity", "gpu"),
    S("embed_rows_parity", "gpu", "native", "ggml"),
    S("ple_rows_test", "gpu"),
    S("ple_parity", "gpu", needs=("ple-fixtures", "ple-gguf", "ple-dense-pack")),
    S("kv_q8_parity", "gpu"),
    S("kv_stream_parity", "gpu"),
    S("kv_hybrid_parity", "gpu"),
    S("kv_q4_parity", "gpu"),
    S("cvec_parity", "gpu"),
    S("native_mmvq_multi", "tests", "gpu", "source:bench/micro/native_mmvq_multi.cpp",
      features=("micro",)),
    S("platform_memory_test", "gpu"),
    S("ple_reader_selftest", "gpu"),
    S("cuda_device_selftest", "cuda"),
    S("hip_device_selftest", "hip"),
    S("graph_registry_test", "tests", "gpu", "source:bench/micro/graph_registry_test.cu",
      features=("micro",)),
    S("pinned_capture", "tests", "cuda", "source:bench/micro/pinned_capture.cu",
      features=("micro",)),
    # Host-only specification and CPU registrations.
    S("suffix_drafter_test", "tests"),
    S("controller_test", "tests"),
    S("draft_policy_test", "tests"),
    S("conv_cache_test", "tests"),
    S("conv_slots_test", "tests"),
    S("native_split_test", "tests", "native", "ggml", features=("ggml-oracle",)),
    S("native_rows_exact_test", "tests", "native", "ggml", features=("ggml-oracle",)),
    S("lane_q81_test", "tests", "native", "ggml", features=("ggml-oracle",)),
    S("nc_lane_test", "tests", "native", "ggml", features=("ggml-oracle",)),
    S("moe_own_test", "tests", "cuda", "native", "no-mmq"),
    S("moe_own_test", "tests", "cuda", "native", "mmq"),
    S("fp4_sparse_down_test", "tests", "cuda", "native", "mmq"),
    S("nemochonk_gdp_tc_test", "tests", "cuda", "native", "mmq"),
    S("nemochonk_hc_step_test", "tests", "cuda", "native", "mmq"),
    S("moe_own_relu2_test", "tests", "cuda", "native", "mmq"),
    S("glm_mmq_glu_test", "tests", "cuda", "native", "mmq", "ggml"),
    S("moe_own_test", "tests", "hip", "native", "prefill-mmq"),
    S("hip_prefill_mmq_parity", "hip", "native", "prefill-mmq"),
    S("expert_multi_test", "tests", "x86"),
    S("expert_synthetic_test", "tests", "native",
      "source:src/kernels/cpu/expert_synthetic_test.cpp"),
    S("own_dot_test", "tests"),
    S("own_dot_test_portable", "tests"),
    S("expert_parity", "tests", needs=("pack",), features=("pack-fixtures",)),
    S("pool_test", "tests", needs=("pack",), features=("pack-fixtures",)),
    S("pool_stress", "tests"),
    S("direct_file_async_test", "tests", "unix"),
]


FEATURES = {
    "pack-fixtures": FeatureSpec(("tests",), ("pack",)),
    "ggml-oracle": FeatureSpec(("tests", "native", "ggml")),
    "cuda-oracle": FeatureSpec(("cuda",), ("oracle-dirs", "micro")),
    "micro": FeatureSpec(("tests", "gpu"), ("micro",)),
    "tests-cmake": FeatureSpec(("tests",), ("tests-cmake",)),
}

SPECS_BY_NAME: dict[str, list[TestSpec]] = {}
for _spec in TEST_SPECS:
    SPECS_BY_NAME.setdefault(_spec.name, []).append(_spec)


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def _brief(items: Sequence[str], limit: int = 6) -> str:
    items = _unique(items)
    shown = ", ".join(items[:limit])
    if len(items) > limit:
        shown += f", ... ({len(items) - limit} more)"
    return shown


def _cmake_true(value: str) -> bool:
    """CMake if(value) semantics: exact false constants and the case-sensitive NOTFOUND suffix."""
    if value == "":
        return False
    if value.lower() in {"0", "off", "no", "false", "n", "ignore"}:
        return False
    if value == "NOTFOUND" or value.endswith("-NOTFOUND"):
        return False
    return True


def _on(ctx: BuildContext, key: str) -> bool:
    return _cmake_true(ctx.cache.get(key, ""))


def load_cache(build: Path) -> dict[str, str]:
    path = build / "CMakeCache.txt"
    if not path.is_file():
        raise InventoryError(f"{path} is missing; configure the build with CMake first")
    cache: dict[str, str] = {}
    try:
        cache_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise InventoryError(f"cannot read {path.name}: {exc.__class__.__name__}") from None
    for line in cache_text.splitlines():
        match = re.match(r"^([^:]+):[^=]+=(.*)$", line)
        if match:
            cache[match.group(1)] = match.group(2)
    return cache


def load_context(build: Path, repo: Path | None = None) -> BuildContext:
    build = build.resolve()
    cache = load_cache(build)
    if repo is None:
        home = cache.get("CMAKE_HOME_DIRECTORY", "")
        if not home:
            raise InventoryError("CMakeCache.txt has no CMAKE_HOME_DIRECTORY; pass --repo SOURCE_DIR")
        repo = Path(home)
    repo = repo.resolve()
    system_name = ""
    processor = ""
    system_files = sorted(build.glob("CMakeFiles/*/CMakeSystem.cmake"))
    if system_files:
        try:
            text = system_files[0].read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise InventoryError(
                f"cannot read {system_files[0].name}: {exc.__class__.__name__}") from None
        for key, pattern in (("system_name", r"CMAKE_SYSTEM_NAME"), ("processor", r"CMAKE_SYSTEM_PROCESSOR")):
            match = re.search(r"^set\(" + pattern + r" \"([^\"]*)\"\)", text, re.MULTILINE)
            if match:
                if key == "system_name":
                    system_name = match.group(1)
                else:
                    processor = match.group(1)
    return BuildContext(repo, build, cache, system_name, processor.lower())


def parse_discovery(text: str) -> Discovery:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InventoryError(f"ctest returned invalid JSON: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("tests"), list):
        raise InventoryError("ctest JSON has no tests array")
    graph = raw.get("backtraceGraph", {})
    if not isinstance(graph, dict):
        raise InventoryError("ctest JSON backtraceGraph must be an object")
    files = graph.get("files", [])
    nodes = graph.get("nodes", [])
    if not isinstance(files, list) or any(not isinstance(item, str) for item in files):
        raise InventoryError("ctest JSON backtraceGraph.files must be a list of strings")
    if not isinstance(nodes, list) or any(not isinstance(item, dict) for item in nodes):
        raise InventoryError("ctest JSON backtraceGraph.nodes must be a list of objects")
    tests: list[DiscoveredTest] = []
    seen: set[str] = set()
    for item in raw["tests"]:
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            raise InventoryError("ctest JSON contains a test without a name")
        if name in seen:
            raise InventoryError(f"ctest JSON contains duplicate test name {name}")
        seen.add(name)
        source = None
        line = None
        backtrace = item.get("backtrace")
        if "backtrace" in item:
            if (isinstance(backtrace, bool) or not isinstance(backtrace, int)
                    or not (0 <= backtrace < len(nodes))):
                raise InventoryError(f"ctest JSON test {name!r} has an invalid backtrace index")
            node = nodes[backtrace]
            file_index = node.get("file")
            if (isinstance(file_index, bool) or not isinstance(file_index, int)
                    or not (0 <= file_index < len(files))):
                raise InventoryError(f"ctest JSON test {name!r} backtrace has an invalid file index")
            source = files[file_index]
            node_line = node.get("line")
            if (isinstance(node_line, bool) or not isinstance(node_line, int) or node_line <= 0):
                raise InventoryError(f"ctest JSON test {name!r} backtrace has an invalid line")
            line = node_line
        tests.append(DiscoveredTest(name, source, line))
    return Discovery(tuple(tests))


def discover_tests(build: Path) -> Discovery:
    try:
        result = subprocess.run(
            ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
            text=True, capture_output=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InventoryError(f"could not run ctest --show-only=json-v1: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-2000:]
        raise InventoryError(f"ctest --show-only=json-v1 failed ({result.returncode}): {detail}")
    return parse_discovery(result.stdout)


def fixture_python(ctx: BuildContext) -> Path | None:
    # This mirrors the top-level CMake choice: an existing project venv wins
    # over find_program's STRATA_PYTHON3 result.
    for candidate in (ctx.repo / ".venv/bin/python3", ctx.repo / ".venv/Scripts/python.exe"):
        if candidate.is_file():
            return candidate
    value = ctx.cache.get("STRATA_PYTHON3", "")
    if value and not value.endswith("-NOTFOUND"):
        candidate = Path(value)
        if candidate.is_file():
            return candidate
    return None


def testing_enabled(ctx: BuildContext) -> bool:
    oracle_requested = (_cmake_true(ctx.cache.get("STRATA_ORACLE_SOURCE_DIR", "")) and
                        _cmake_true(ctx.cache.get("STRATA_ORACLE_BUILD_DIR", "")))
    return (_on(ctx, "STRATA_BUILD_TESTS") or _on(ctx, "STRATA_ENABLE_HIP") or
            (_on(ctx, "STRATA_ENABLE_CUDA") and oracle_requested) or
            ((_on(ctx, "STRATA_ENABLE_CUDA") or _on(ctx, "STRATA_ENABLE_HIP")) and
             (ctx.repo / "tests/core/file_expert_source_test.cpp").is_file()))


def runtime_missing(ctx: BuildContext, need: str, spec: TestSpec | None = None) -> str | None:
    if need == "pack":
        path = ctx.repo / "pack/full/experts.bin"
        if not path.is_file():
            return "pack/full/experts.bin is absent; supply the external expert pack or exclude this runtime test"
    elif need == "ple-fixtures":
        if "STRATA_PLE_FIXTURE_DIR" in ctx.cache:
            value = ctx.cache["STRATA_PLE_FIXTURE_DIR"]
            if not value:
                return "STRATA_PLE_FIXTURE_DIR is empty; set it to the directory containing ple_in.bin and ple_out.bin"
            directory = Path(value)
            if not directory.is_absolute():
                directory = ctx.repo / directory
        else:
            directory = ctx.repo / "bench/micro"
        missing = [name for name in ("ple_in.bin", "ple_out.bin") if not (directory / name).is_file()]
        if missing:
            return f"{directory} lacks {', '.join(missing)}; the test will skip with exit 77 until the fixtures are supplied"
    elif need == "ple-gguf":
        if "STRATA_PLE_GGUF" in os.environ:
            configured = os.environ["STRATA_PLE_GGUF"]
            path = Path(configured)
            if not path.is_absolute():
                path = ctx.repo / path
            label = configured if configured else "empty STRATA_PLE_GGUF"
        else:
            path = ctx.repo / "../../Q2_0/Qwen3.8-Flash-Next-Q2_0-00002-of-00002.gguf"
            label = "../../Q2_0/Qwen3.8-Flash-Next-Q2_0-00002-of-00002.gguf"
        path = path.resolve()
        if not path.is_file():
            return (f"the required PLE GGUF is absent ({label}); set STRATA_PLE_GGUF or supply the "
                    "Qwen3.8 Q2_0 model")
    elif need == "ple-dense-pack":
        if not (ctx.repo / "pack/full/dense.bin").is_file():
            return "pack/full/dense.bin is absent; supply the external dense pack or exclude this runtime test"
    elif need == "hipblaslt-tuning":
        raw = os.environ.get("STRATA_HIPBLASLT_TUNING")
        if raw is None:
            return ("STRATA_HIPBLASLT_TUNING is unset; set it to a calibrated hipBLASLt tuning table "
                    "or exclude this runtime test")
        if not raw:
            return "STRATA_HIPBLASLT_TUNING is empty; set it to a calibrated hipBLASLt tuning table"
        path = Path(raw)
        if not path.is_absolute():
            path = ctx.build / path
        path = path.resolve()
        if not path.is_file():
            if ":" in raw and not re.match(r"^[A-Za-z]:[\\/]", raw):
                return ("STRATA_HIPBLASLT_TUNING must name a single tuning file for this test; "
                        "colon-separated lists are not accepted")
            return f"STRATA_HIPBLASLT_TUNING path does not exist relative to {ctx.build}: {raw}"
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            return f"STRATA_HIPBLASLT_TUNING cannot read {raw}: {exc.__class__.__name__}"
        content = []
        for source_line, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            content.append((source_line, stripped))
        if not content:
            return f"STRATA_HIPBLASLT_TUNING table is empty: {raw}"
        header_line, header_text = content[0]
        header = header_text.split()
        if len(header) != 3 or header[0] != "STRATA_HIPBLASLT_TUNING_V1":
            return f"STRATA_HIPBLASLT_TUNING has an invalid header: {raw}:{header_line}"
        if not re.fullmatch(r"[+-]?[0-9]+", header[2]):
            return f"STRATA_HIPBLASLT_TUNING has an invalid header version: {raw}:{header_line}"
        if len(header[2].lstrip("+-")) > 10:
            return f"STRATA_HIPBLASLT_TUNING has an out-of-range header version: {raw}:{header_line}"
        try:
            version = int(header[2])
        except ValueError:
            return f"STRATA_HIPBLASLT_TUNING has an invalid header version: {raw}:{header_line}"
        if not (-2**31 <= version < 2**31):
            return f"STRATA_HIPBLASLT_TUNING has an out-of-range header version: {raw}:{header_line}"
        seen = set()
        rows = []
        for number, line in content[1:]:
            fields = line.split()
            if len(fields) != 6 or fields[0] not in ("f16", "bf16"):
                return f"STRATA_HIPBLASLT_TUNING has an invalid row: {raw}:{number}"
            if not all(re.fullmatch(r"[+-]?[0-9]+", field) for field in fields[1:]):
                return f"STRATA_HIPBLASLT_TUNING has a non-integer row: {raw}:{number}"
            if any(len(field.lstrip("+-")) > 10 for field in fields[1:]):
                return f"STRATA_HIPBLASLT_TUNING has an out-of-range row integer: {raw}:{number}"
            try:
                values = tuple(int(v) for v in fields[1:])
            except ValueError:
                return f"STRATA_HIPBLASLT_TUNING has an out-of-range row integer: {raw}:{number}"
            if any(not (-2**31 <= value < 2**31) for value in values):
                return f"STRATA_HIPBLASLT_TUNING has an out-of-range row integer: {raw}:{number}"
            n, k, ldy, t_bucket, solution = values
            if n <= 0 or k <= 0 or ldy < n or t_bucket <= 0 or solution < 0:
                return f"STRATA_HIPBLASLT_TUNING has an invalid row value: {raw}:{number}"
            key = (fields[0], n, k, ldy, t_bucket)
            if key in seen:
                return f"STRATA_HIPBLASLT_TUNING has a duplicate row key: {raw}:{number}"
            seen.add(key)
            rows.append((fields[0], n, k, ldy))
        if ("bf16", 48, 2560, 96) not in rows or ("f16", 512, 2560, 512) not in rows:
            return ("STRATA_HIPBLASLT_TUNING table lacks the focused BF16/F16 rows required by "
                    "hip_prefill_hipblaslt_gemm")
    elif need == "numpy":
        python = fixture_python(ctx)
        if python is None:
            return "no fixture Python was found; set STRATA_PYTHON3 or create the project venv"
        try:
            result = subprocess.run([str(python), "-c", "import numpy"], capture_output=True,
                                    timeout=15, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"could not check numpy with {python}: {exc}"
        if result.returncode:
            return f"{python} cannot import numpy; install numpy or the fixture test will skip with exit 77"
    elif need == "oracle-dirs":
        source = ctx.cache.get("STRATA_ORACLE_SOURCE_DIR", "")
        build = ctx.cache.get("STRATA_ORACLE_BUILD_DIR", "")
        if not source or not build:
            return ("set both STRATA_ORACLE_SOURCE_DIR=<pinned llama.cpp checkout> and "
                    "STRATA_ORACLE_BUILD_DIR=<matching shared llama.cpp build>")
        if not (Path(source) / "ggml/include").is_dir():
            return f"STRATA_ORACLE_SOURCE_DIR={source} has no ggml/include; use the pinned llama.cpp checkout"
        if not Path(build).is_dir():
            return f"STRATA_ORACLE_BUILD_DIR={build} does not exist; use a matching shared llama.cpp build"
    elif need == "oracle-source":
        if spec is None:
            return "oracle-source requires a test spec"
        path = ctx.repo / "bench/micro" / f"{spec.name}.cpp"
        if not path.is_file():
            return f"{path.relative_to(ctx.repo)} is absent; use a full source checkout (public snapshots omit bench/micro)"
    elif need == "micro":
        if not (ctx.repo / "bench/micro").is_dir():
            return "bench/micro is absent; use a full source checkout (public snapshots omit it)"
    elif need == "tests-cmake":
        if not (ctx.repo / "tests/CMakeLists.txt").is_file():
            return "tests/CMakeLists.txt is absent; use a full source checkout (public snapshots omit it)"
    else:
        return f"unknown inventory prerequisite {need}; update tools/ctest_inventory.py"
    return None


def condition_missing(ctx: BuildContext, condition: str) -> str | None:
    if condition == "tests" and not _on(ctx, "STRATA_BUILD_TESTS"):
        return "STRATA_BUILD_TESTS=OFF; reconfigure with -DSTRATA_BUILD_TESTS=ON"
    if condition == "cuda" and not _on(ctx, "STRATA_ENABLE_CUDA"):
        return "STRATA_ENABLE_CUDA=OFF; this suite needs -DSTRATA_ENABLE_CUDA=ON and a CUDA toolkit"
    if condition == "hip" and not _on(ctx, "STRATA_ENABLE_HIP"):
        return "STRATA_ENABLE_HIP=OFF; this suite needs a HIP configure"
    if condition == "gpu" and not (_on(ctx, "STRATA_ENABLE_CUDA") or _on(ctx, "STRATA_ENABLE_HIP")):
        return "neither STRATA_ENABLE_CUDA nor STRATA_ENABLE_HIP is ON"
    if condition == "native" and not _on(ctx, "STRATA_NATIVE_EXPERTS"):
        return "STRATA_NATIVE_EXPERTS=OFF; reconfigure with -DSTRATA_NATIVE_EXPERTS=ON"
    if condition == "ggml" and not _on(ctx, "STRATA_GGML"):
        return "STRATA_GGML=OFF; reconfigure with -DSTRATA_GGML=ON and the pinned llama.cpp source"
    if condition == "mmq" and not _on(ctx, "STRATA_MMQ"):
        return "STRATA_MMQ=OFF; this registration needs -DSTRATA_MMQ=ON"
    if condition == "no-mmq" and _on(ctx, "STRATA_MMQ"):
        return "STRATA_MMQ=ON; this registration is for -DSTRATA_MMQ=OFF"
    if condition == "prefill-mmq" and not _on(ctx, "STRATA_PREFILL_MMQ"):
        return "STRATA_PREFILL_MMQ=OFF; this registration needs the HIP MMQ prompt path"
    if condition == "oracle" and not (_cmake_true(ctx.cache.get("STRATA_ORACLE_SOURCE_DIR", "")) and
                                      _cmake_true(ctx.cache.get("STRATA_ORACLE_BUILD_DIR", ""))):
        return "the oracle suite needs both STRATA_ORACLE_SOURCE_DIR and STRATA_ORACLE_BUILD_DIR"
    if condition == "hipblaslt" and not _on(ctx, "STRATA_HIPBLASLT_AVAILABLE"):
        return "roc::hipblaslt target was not found (STRATA_HIPBLASLT_AVAILABLE=OFF); install hipBLASLt and reconfigure"
    if condition == "python" and fixture_python(ctx) is None:
        return "no fixture Python was found; set STRATA_PYTHON3 or create the project venv"
    if condition == "pack":
        return runtime_missing(ctx, "pack")
    if condition == "x86":
        processor = (ctx.cache.get("CMAKE_GENERATOR_PLATFORM") or ctx.processor or "").lower()
        if not re.match(r"^(x86_64|amd64|x64|i[3-6]86|x86|win32)$", processor):
            return f"target processor {processor or '<unknown>'} is not x86; expert_multi_test is not registered"
    if condition == "unix" and (not ctx.system_name or ctx.system_name in {"Windows", "Darwin"}):
        return f"target system {ctx.system_name or '<unknown>'} is not UNIX-and-not-Apple"
    if condition.startswith("source:"):
        relative = condition[len("source:"):]
        if not (ctx.repo / relative).is_file():
            return f"{relative} is absent; this source-conditional registration is not expected in a public snapshot"
    if condition.startswith("cache:"):
        key = condition[len("cache:"):]
        if not _on(ctx, key):
            return f"{key} is not ON in CMakeCache.txt"
    known = {"tests", "cuda", "hip", "gpu", "native", "ggml", "mmq", "no-mmq",
             "prefill-mmq", "oracle", "hipblaslt", "python", "pack", "x86", "unix"}
    if condition not in known and not condition.startswith(("source:", "cache:")):
        return f"unknown inventory condition {condition}; update tools/ctest_inventory.py"
    return None


def automatic_specs(ctx: BuildContext) -> list[TestSpec]:
    if not testing_enabled(ctx):
        return []
    return [spec for spec in TEST_SPECS
            if all(condition_missing(ctx, condition) is None for condition in spec.when)]


def _spec_reasons(ctx: BuildContext, spec: TestSpec) -> list[str]:
    reasons = [condition_missing(ctx, condition) for condition in spec.when]
    reasons += [runtime_missing(ctx, need, spec) for need in spec.needs]
    return _unique(reason for reason in reasons if reason is not None)


KNOWN_CONDITIONS = {"tests", "cuda", "hip", "gpu", "native", "ggml", "mmq", "no-mmq", "prefill-mmq",
                    "oracle", "hipblaslt", "python", "pack", "x86", "unix"}


KNOWN_NEEDS = {"pack", "ple-fixtures", "ple-gguf", "ple-dense-pack", "hipblaslt-tuning",
               "numpy", "oracle-dirs", "oracle-source", "micro", "tests-cmake"}


def _definition_errors() -> list[str]:
    errors = []
    for spec in TEST_SPECS:
        for condition in spec.when:
            if condition in KNOWN_CONDITIONS or condition.startswith(("source:", "cache:")):
                continue
            errors.append(f"unknown inventory condition {condition} for {spec.name}; update tools/ctest_inventory.py")
        for need in spec.needs:
            if need not in KNOWN_NEEDS:
                errors.append(f"unknown inventory prerequisite {need} for {spec.name}; update tools/ctest_inventory.py")
        for feature in spec.features:
            if feature not in FEATURES:
                errors.append(f"unknown inventory feature {feature} for {spec.name}; update tools/ctest_inventory.py")
    for feature_name, feature_spec in FEATURES.items():
        for condition in feature_spec.when:
            if condition in KNOWN_CONDITIONS or condition.startswith(("source:", "cache:")):
                continue
            errors.append(f"unknown inventory condition {condition} for feature {feature_name}; "
                          "update tools/ctest_inventory.py")
        for need in feature_spec.needs:
            if need not in KNOWN_NEEDS:
                errors.append(f"unknown inventory prerequisite {need} for feature {feature_name}; "
                              "update tools/ctest_inventory.py")
    return errors


def evaluate(ctx: BuildContext, discovery: Discovery, required_tests: Sequence[str] = (),
             required_features: Sequence[str] = (), strict: bool = False) -> Report:
    discovered = {test.name for test in discovery.tests}
    active = automatic_specs(ctx)
    expected = {spec.name for spec in active}
    notes: list[str] = []
    errors: list[str] = _definition_errors()

    if not _on(ctx, "STRATA_BUILD_TESTS"):
        notes.append("STRATA_BUILD_TESTS=OFF; only registrations independent of that option are automatic expectations")
    if not testing_enabled(ctx):
        notes.append("CTest is not enabled by this configure; no automatic registrations are expected")
    if not (ctx.repo / "tests/CMakeLists.txt").is_file():
        notes.append("optional tests/CMakeLists.txt is absent; its model-level registrations are not expected")
    if not (ctx.repo / "bench/micro").is_dir():
        notes.append("optional bench/micro is absent; source-conditional micro registrations are not expected")
    if not (ctx.repo / "pack/full/experts.bin").is_file():
        notes.append("optional pack/full/experts.bin is absent; expert_arena_load is not expected and pack-backed tests cannot run")
    if _on(ctx, "STRATA_BUILD_TESTS") and not _on(ctx, "STRATA_GGML"):
        notes.append("STRATA_GGML=OFF; ggml-oracle registrations are not expected")

    for spec in active:
        for need in spec.needs:
            reason = runtime_missing(ctx, need, spec)
            if reason:
                notes.append(f"{spec.name}: {reason}")

    for name in sorted(set(required_tests)):
        specs = SPECS_BY_NAME.get(name, [])
        if name not in discovered:
            spec_reasons = [(spec, _spec_reasons(ctx, spec)) for spec in specs]
            if any(not reasons for _, reasons in spec_reasons):
                reasons: list[str] = []
            elif spec_reasons:
                fewest = min(len(reasons) for _, reasons in spec_reasons)
                reasons = _unique(reason for _, spec_rs in spec_reasons if len(spec_rs) == fewest
                                  for reason in spec_rs)
            else:
                reasons = []
            if not testing_enabled(ctx) and not any("STRATA_BUILD_TESTS=ON" in reason for reason in reasons):
                reasons.insert(0, "CTest is not enabled; reconfigure with -DSTRATA_BUILD_TESTS=ON")
            detail = f"required test {name} is not registered"
            if reasons:
                detail += ": " + _brief(reasons)
            else:
                detail += "; check its add_test registration and configure options"
            errors.append(detail)
        else:
            if not specs:
                errors.append(f"required test {name} has no TestSpec; add an explicit TestSpec")
            for spec in specs:
                for need in spec.needs:
                    reason = runtime_missing(ctx, need, spec)
                    if reason:
                        errors.append(f"required test {name} is registered but unavailable: {reason}")

    for feature in sorted(set(required_features)):
        if feature not in FEATURES:
            errors.append(f"unknown feature {feature}; choose from {', '.join(sorted(FEATURES))}")
            continue
        feature_spec = FEATURES[feature]
        all_specs = [spec for spec in TEST_SPECS if feature in spec.features]
        configured_specs = []
        for spec in all_specs:
            other_when = [condition_missing(ctx, condition)
                          for condition in spec.when if not condition.startswith("source:")]
            if all(reason is None for reason in other_when):
                configured_specs.append(spec)
        specs = []
        source_reasons = []
        for spec in configured_specs:
            missing_sources = [condition_missing(ctx, condition) for condition in spec.when
                               if condition.startswith("source:")]
            missing_sources = [reason for reason in missing_sources if reason is not None]
            if missing_sources:
                source_reasons.extend(missing_sources)
            else:
                specs.append(spec)
        names = {spec.name for spec in specs}
        feature_reasons = [condition_missing(ctx, condition) for condition in feature_spec.when]
        feature_reasons += [runtime_missing(ctx, need) for need in feature_spec.needs]
        feature_reasons += source_reasons
        feature_reasons = _unique(reason for reason in feature_reasons if reason is not None)
        reasons = list(feature_reasons)
        missing_names = sorted(names - discovered)
        if not feature_reasons:
            for spec in specs:
                reasons += [runtime_missing(ctx, need, spec) for need in spec.needs]
            reasons = _unique(reason for reason in reasons if reason is not None)
        if feature == "tests-cmake" and not reasons:
            prefix = "tests/CMakeLists.txt"
            if not any(test.source and Path(test.source).as_posix().endswith("/" + prefix)
                       for test in discovery.tests):
                reasons.append(f"no discovered test backtraces to {prefix}; check its add_test registrations")
        if reasons or missing_names:
            detail = f"required feature {feature} is unavailable"
            if reasons:
                detail += ": " + _brief(reasons)
            if missing_names and feature_reasons:
                detail += f"; {len(missing_names)} expected registrations are absent"
            elif missing_names:
                detail += "; missing CTest registrations: " + _brief(sorted(missing_names), 10)
            detail += "; restore the add_test registrations or reconfigure with the listed prerequisites"
            errors.append(detail)

    unlisted = discovered - expected
    return Report(
        discovered=tuple(sorted(discovered)),
        expected=tuple(sorted(expected)),
        missing=tuple(sorted(expected - discovered)),
        unlisted=tuple(sorted(unlisted)),
        notes=tuple(_unique(notes)),
        errors=tuple(_unique(errors)),
        strict=strict,
    )



LLAMA_PIN_RE = re.compile(r"^[0-9a-fA-F]{40}$")
LLAMA_ARCHIVE_PREFIX = "https://github.com/ggml-org/llama.cpp/archive/"
LLAMA_REPOSITORY = "ggml-org/llama.cpp"
def _is_full_hash(value: object) -> bool:
    return isinstance(value, str) and bool(LLAMA_PIN_RE.fullmatch(value))


def _static_setup_expr(node: ast.AST, commit: str | None) -> str | None:
    """Fold the small expression subset accepted for the declared setup.py URL."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id == "LLAMA_CPP_COMMIT":
        return commit
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                if value.conversion != -1 or value.format_spec is not None:
                    return None
                folded = _static_setup_expr(value.value, commit)
                if folded is None:
                    return None
                parts.append(folded)
            else:
                return None
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _static_setup_expr(node.left, commit)
        right = _static_setup_expr(node.right, commit)
        if left is not None and right is not None:
            return left + right
    return None


def _setup_pins(path: Path, rel: str) -> tuple[str | None, list[str]]:
    """Read the declared setup.py pins without executing the file."""
    issues: list[str] = []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    except (OSError, SyntaxError, UnicodeError, ValueError, RecursionError) as exc:
        return None, [f"{rel}: cannot parse declared llama.cpp pin ({exc.__class__.__name__})"]

    names = ("LLAMA_CPP_COMMIT", "LLAMA_CPP_ZIP")
    top_declarations: dict[str, list[tuple[ast.AST, int, ast.Name, int]]] = {name: [] for name in names}
    for order, stmt in enumerate(tree.body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id in names:
                top_declarations[stmt.targets[0].id].append(
                    (stmt.value, stmt.lineno, stmt.targets[0], order))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            if stmt.target.id in names:
                top_declarations[stmt.target.id].append(
                    (stmt.value, stmt.lineno, stmt.target, order))
    allowed_target_ids = {
        id(target) for declarations in top_declarations.values() for _, _, target, _ in declarations
    }
    unsupported: dict[str, list[int]] = {name: [] for name in names}
    def delete_names(target):
        if isinstance(target, ast.Name):
            yield target
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                yield from delete_names(item)
        elif isinstance(target, ast.Starred):
            yield from delete_names(target.value)

    def walk_module_level(root):
        stack = [root]
        while stack:
            node = stack.pop()
            yield node
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            stack.extend(ast.iter_child_nodes(node))

    dangerous_builtins = {"globals", "locals", "vars", "exec", "eval", "compile",
                          "setattr", "delattr", "__import__", "getattr", "import_module",
                          "__getattribute__", "__builtins__"}
    dangerous_bare = {"exec", "eval", "compile", "setattr", "delattr", "__import__"}
    module_aliases: dict[str, str] = {"__builtins__": "builtins"}
    sys_modules_aliases: set[str] = set()
    namespace_aliases: set[str] = set()
    callable_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_name = alias.name.split(".")[0]
                if root_name in {"builtins", "importlib", "sys", "__main__"}:
                    module_aliases[alias.asname or root_name] = root_name
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            for alias in node.names:
                if alias.name == "modules":
                    bound = alias.asname or "modules"
                    sys_modules_aliases.add(bound)
                    namespace_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom) and node.module in {"builtins", "importlib"}:
            for alias in node.names:
                if alias.name == "*":
                    continue
                module_aliases[alias.asname or alias.name] = node.module
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"builtins", "importlib"}:
            for alias in node.names:
                if alias.name in dangerous_builtins and alias.name != "*":
                    callable_aliases[alias.asname or alias.name] = alias.name
    def assignment_pairs(target, value):
        if isinstance(target, ast.Name):
            yield target, value
        elif (isinstance(target, (ast.Tuple, ast.List))
              and isinstance(value, (ast.Tuple, ast.List))
              and len(target.elts) == len(value.elts)):
            for sub_t, sub_v in zip(target.elts, value.elts):
                yield from assignment_pairs(sub_t, sub_v)

    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and node.targets:
                pairs = [pair for t in node.targets for pair in assignment_pairs(t, node.value)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                pairs = [(node.target, node.value)]
            elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                pairs = [(node.target, node.value)]
            else:
                continue
            for target_node, value in pairs:
                target = target_node.id
                if isinstance(value, ast.Name):
                    if value.id in sys_modules_aliases or value.id in namespace_aliases:
                        if target not in namespace_aliases:
                            namespace_aliases.add(target)
                            changed = True
                elif isinstance(value, ast.Subscript):
                    def _sub_root(expr):
                        while isinstance(expr, ast.Subscript):
                            expr = expr.value
                        if isinstance(expr, ast.Name):
                            return expr.id
                        if (isinstance(expr, ast.Attribute) and expr.attr == "modules"
                                and isinstance(expr.value, ast.Name)
                                and (module_aliases.get(expr.value.id) == "sys"
                                     or expr.value.id == "sys")):
                            return "__sys_modules__"
                        return None
                    root = _sub_root(value)
                    if root == "__sys_modules__" or root in namespace_aliases or root in sys_modules_aliases:
                        if target not in namespace_aliases:
                            namespace_aliases.add(target)
                            changed = True
                if isinstance(value, ast.Name):
                    if value.id in module_aliases:
                        module = module_aliases[value.id]
                        if module_aliases.get(target) != module:
                            module_aliases[target] = module
                            changed = True
                    if value.id in dangerous_builtins:
                        if callable_aliases.get(target) != value.id:
                            callable_aliases[target] = value.id
                            changed = True
                    elif value.id in callable_aliases:
                        mapped = callable_aliases[value.id]
                        if callable_aliases.get(target) != mapped:
                            callable_aliases[target] = mapped
                            changed = True
                elif isinstance(value, ast.Attribute):
                    if (isinstance(value.value, ast.Name)
                            and value.value.id in module_aliases
                            and value.attr in dangerous_builtins):
                        mapped = value.attr
                        if callable_aliases.get(target) != mapped:
                            callable_aliases[target] = mapped
                            changed = True

    def namespace_source(expr) -> bool:
        if isinstance(expr, ast.Name):
            return (expr.id in module_aliases or expr.id in sys_modules_aliases
                    or expr.id in namespace_aliases or expr.id == "sys")
        if isinstance(expr, ast.Attribute):
            if expr.attr in {"modules", "__dict__", "__builtins__"}:
                return True
            return namespace_source(expr.value)
        if isinstance(expr, ast.Subscript):
            return namespace_source(expr.value)
        return False

    direct_getattr_funcs = {
        id(node.func) for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
    }
    attribute_base_ids = {
        id(node.value) for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
    }
    # Dynamic/navigational checks apply across the whole AST (including helper
    # functions) so an ordinary wrapper cannot hide a pin rebinding.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and \
                (node.func.id in dangerous_bare or node.func.id in callable_aliases):
            call_name = callable_aliases.get(node.func.id, node.func.id)
            if call_name == "getattr":
                dangerous_args = (
                    (len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                     and isinstance(node.args[1].value, str)
                     and node.args[1].value in dangerous_builtins | {"modules", "__dict__", "__builtins__", "__setattr__", "__delattr__", "__getattribute__"})
                    or (node.args and (
                        (isinstance(node.args[0], ast.Name)
                         and (node.args[0].id in module_aliases
                              or node.args[0].id in {"sys", "__main__", "builtins", "importlib", "__builtins__"}))
                        or namespace_source(node.args[0]))))
                if dangerous_args:
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported dynamic getattr() access in setup.py; "
                        "it can reach namespace mutation helpers")
            else:
                issues.append(
                    f"{rel}:{node.lineno}: unsupported dynamic call {node.func.id}() in setup.py; "
                    "it can rebind declared llama.cpp pins")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                if node.args[1].value in dangerous_builtins | {"modules", "__dict__", "__builtins__", "__setattr__", "__delattr__", "__getattribute__"}:
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported dynamic getattr() access in setup.py; "
                        "it can reach namespace mutation helpers")
            elif node.args and ((isinstance(node.args[0], ast.Name)
                    and (node.args[0].id in module_aliases
                         or node.args[0].id in {"sys", "__main__", "builtins", "importlib", "__builtins__"}))
                    or namespace_source(node.args[0])):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported dynamic getattr() access in setup.py; "
                    "it can reach namespace mutation helpers")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported wildcard import in setup.py; "
                        "it can rebind declared llama.cpp pins")
                    continue
                if node.module in {"builtins", "importlib"} and (
                        alias.name in dangerous_builtins or alias.name == "import_module"):
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported dynamic builtins/importlib import in setup.py; "
                        f"{alias.name} cannot be verified for pin consistency")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            base = node.func.value
            if isinstance(base, ast.Name) and (base.id in namespace_aliases
                                                or base.id in sys_modules_aliases):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported namespace alias method call "
                    f"{base.id}.{node.func.attr}() in setup.py; it can reach dynamic builtins")
            if node.func.attr in {"__setattr__", "__delattr__", "__getattribute__"}:
                issues.append(
                    f"{rel}:{node.lineno}: unsupported dunder attribute mutation {node.func.attr}() in setup.py; "
                    "it can rebind declared llama.cpp pins")
            if isinstance(base, ast.Name) and base.id in module_aliases:
                module = module_aliases[base.id]
                if module in {"builtins", "__main__"} and node.func.attr in dangerous_builtins:
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported qualified builtins/namespace call "
                        f"{node.func.attr}() in setup.py; it can rebind declared llama.cpp pins")
                elif module == "importlib" and node.func.attr == "import_module":
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported importlib.import_module() call in setup.py; "
                        "it can rebind declared llama.cpp pins")
            elif (not (isinstance(base, ast.Name) and base.id in module_aliases)
                    and namespace_source(base) and node.func.attr in dangerous_builtins):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported qualified namespace call "
                    f"{node.func.attr}() in setup.py; it can rebind declared llama.cpp pins")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript) and \
                namespace_source(node.func.value):
            issues.append(
                f"{rel}:{node.lineno}: unsupported namespace subscript call in setup.py; "
                "it can invoke dynamic builtins or namespace mutation helpers")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and \
                node.id in dangerous_bare | {"globals", "locals", "vars"}:
            issues.append(
                f"{rel}:{node.lineno}: unsupported dynamic namespace reference {node.id} in setup.py")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and \
                node.id == "getattr" and id(node) not in direct_getattr_funcs:
            issues.append(
                f"{rel}:{node.lineno}: unsupported bare getattr reference in setup.py; "
                "it can reach namespace mutation helpers")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and \
                (node.id in module_aliases or node.id in namespace_aliases
                 or node.id in sys_modules_aliases) and id(node) not in attribute_base_ids:
            issues.append(
                f"{rel}:{node.lineno}: unsupported module namespace escape {node.id} in setup.py; "
                "it can reach namespace mutation helpers")
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name) and \
                node.target.id in names:
            issues.append(
                f"{rel}:{node.lineno}: unsupported walrus rebinding of {node.target.id} in setup.py; "
                "it can change a declared llama.cpp pin")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and (node.value.id in namespace_aliases
                                                     or node.value.id in sys_modules_aliases):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported namespace alias attribute reference "
                    f"{node.value.id}.{node.attr} in setup.py; it can reach dynamic builtins")
            if node.attr in {"__setattr__", "__delattr__", "__getattribute__"}:
                issues.append(
                    f"{rel}:{node.lineno}: unsupported dunder attribute reference {node.attr} in setup.py; "
                    "it can rebind declared llama.cpp pins")
            if node.attr in {"modules", "__dict__", "__builtins__", "__globals__", "f_globals",
                             "f_locals", "gi_frame", "cr_frame", "tb_frame", "_getframe",
                             "_current_frames"}:
                issues.append(
                    f"{rel}:{node.lineno}: unsupported namespace/reflection access in setup.py; "
                    f"{node.attr} cannot be verified for pin consistency")
            if node.attr in names and isinstance(node.ctx, (ast.Store, ast.Del)):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported attribute rebinding/deletion of {node.attr} in setup.py")
            base = node.value
            if isinstance(base, ast.Name) and base.id in module_aliases:
                module = module_aliases[base.id]
                if module in {"builtins", "__main__"} and node.attr in dangerous_builtins:
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported qualified builtins/namespace reference "
                        f"{node.attr} in setup.py; it can rebind declared llama.cpp pins")
                elif module == "importlib" and node.attr == "import_module":
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported importlib.import_module reference in setup.py; "
                        "it can rebind declared llama.cpp pins")
            elif (not (isinstance(base, ast.Name) and base.id in module_aliases)
                    and namespace_source(base) and node.attr in dangerous_builtins):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported qualified namespace reference "
                    f"{node.attr} in setup.py; it can rebind declared llama.cpp pins")
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            target = node.value
            if isinstance(target, ast.Call) and isinstance(target.func, ast.Name) and \
                    target.func.id in {"globals", "locals", "vars"}:
                issues.append(
                    f"{rel}:{node.lineno}: unsupported module namespace mutation in setup.py; "
                    "it can rebind declared llama.cpp pins")
            elif namespace_source(target):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported namespace subscript mutation in setup.py; "
                    "it can rebind declared llama.cpp pins")
        elif isinstance(node, ast.Subscript) and namespace_source(node.value):
            issues.append(
                f"{rel}:{node.lineno}: unsupported namespace subscript reference in setup.py; "
                "it can reach dynamic builtins or namespace mutation helpers")
        elif isinstance(node, ast.Assign) and any(
                any(isinstance(sub, ast.Starred) for sub in ast.walk(t)) for t in node.targets):
            tracked = set(module_aliases) | set(callable_aliases)
            if any(isinstance(sub, ast.Name) and sub.id in tracked | dangerous_builtins
                   for sub in ast.walk(node.value)):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported alias unpacking in setup.py; "
                    "it can rebind declared llama.cpp pins")
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            tracked = set(module_aliases) | set(callable_aliases) | dangerous_builtins
            if any(isinstance(sub, ast.Name) and sub.id in tracked for sub in ast.walk(node.iter)):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported alias binding through loop in setup.py; "
                    "it can rebind declared llama.cpp pins")
        elif isinstance(node, ast.With):
            tracked = set(module_aliases) | set(callable_aliases) | dangerous_builtins
            if any(isinstance(sub, ast.Name) and sub.id in tracked
                   for item in node.items for sub in ast.walk(item.context_expr)):
                issues.append(
                    f"{rel}:{node.lineno}: unsupported alias binding through context manager in setup.py; "
                    "it can rebind declared llama.cpp pins")
        elif isinstance(node, ast.Global) and any(name in names for name in node.names):
            for name in node.names:
                if name in names:
                    unsupported[name].append(node.lineno)

    for node in walk_module_level(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in unsupported:
            if id(node) not in allowed_target_ids:
                unsupported[node.id].append(node.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names:
            unsupported[node.name].append(node.lineno)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound in names:
                    unsupported[bound].append(node.lineno)
                if bound in {"globals", "locals", "vars"} or alias.name in {"globals", "locals", "vars"}:
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported module namespace access in setup.py; "
                        "globals/locals/vars cannot be verified for pin consistency")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported wildcard import in setup.py; "
                        "it can rebind declared llama.cpp pins")
                    continue
                bound = alias.asname or alias.name
                if bound in names:
                    unsupported[bound].append(node.lineno)
                if node.module in {"builtins", "importlib"} and (
                        alias.name in dangerous_builtins | {"globals", "locals", "vars", "import_module"}
                        or bound in dangerous_builtins | {"globals", "locals", "vars"}):
                    issues.append(
                        f"{rel}:{node.lineno}: unsupported dynamic builtins/importlib import in setup.py; "
                        f"{alias.name}/{bound} cannot be verified for pin consistency")
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                for name_node in delete_names(target):
                    if name_node.id in names:
                        unsupported[name_node.id].append(node.lineno)
        elif isinstance(node, ast.ExceptHandler) and node.name in names:
            unsupported[node.name].append(node.lineno)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and getattr(node, "name", None) in names:
            unsupported[node.name].append(node.lineno)
        elif isinstance(node, ast.MatchMapping) and getattr(node, "rest", None) in names:
            unsupported[node.rest].append(node.lineno)
    declarations: dict[str, tuple[ast.AST, int, int]] = {}
    for name in names:
        found = top_declarations[name]
        if len(found) > 1:
            issues.append(f"{rel}: expected exactly one declared {name} assignment, found {len(found)}")
        if found:
            declarations[name] = (found[0][0], found[0][1], found[0][3])
        elif unsupported[name]:
            issues.append(
                f"{rel}:{unsupported[name][0]}: unsupported {name} assignment form; "
                f"use one simple module-level {name} = ... declaration")
        else:
            issues.append(f"{rel}: missing module-level {name} declaration")
        for line_no in sorted(set(unsupported[name])):
            issues.append(
                f"{rel}:{line_no}: unsupported {name} assignment form; "
                f"use one simple module-level {name} = ... declaration")

    commit: str | None = None
    commit_decl = declarations.get("LLAMA_CPP_COMMIT")
    if commit_decl is not None:
        value, line_no, _ = commit_decl
        if isinstance(value, ast.Constant) and _is_full_hash(value.value):
            commit = value.value.lower()
        else:
            issues.append(f"{rel}:{line_no}: LLAMA_CPP_COMMIT must be a single 40-hex string literal")

    zip_decl = declarations.get("LLAMA_CPP_ZIP")
    if zip_decl is not None and commit is not None:
        value, line_no, zip_order = zip_decl
        commit_line = declarations["LLAMA_CPP_COMMIT"][1]
        commit_order = declarations["LLAMA_CPP_COMMIT"][2]
        uses_commit = any(isinstance(node, ast.Name) and node.id == "LLAMA_CPP_COMMIT" and
                          isinstance(node.ctx, ast.Load) for node in ast.walk(value))
        if zip_order < commit_order and uses_commit:
            issues.append(
                f"{rel}:{line_no}: LLAMA_CPP_ZIP references LLAMA_CPP_COMMIT before its "
                f"declaration on line {commit_line}")
        else:
            try:
                folded = _static_setup_expr(value, commit)
            except RecursionError:
                issues.append(
                    f"{rel}:{line_no}: LLAMA_CPP_ZIP expression is too deeply nested to verify")
                return commit, issues
            expected = f"{LLAMA_ARCHIVE_PREFIX}{commit}.zip"
            if folded != expected:
                detail = folded if folded is not None else "an unsupported expression"
                issues.append(
                    f"{rel}:{line_no}: LLAMA_CPP_ZIP resolves to {detail!r}, not {expected!r} "
                    f"(setup.py LLAMA_CPP_COMMIT {commit})")
    return commit, issues


def _cmake_tokens(text: str) -> list[tuple[str, str, int]]:
    tokens: list[tuple[str, str, int]] = []
    i = 0
    line = 1
    while i < len(text):
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if ch == "#":
            bracket = re.match(r"#\[(=*)\[", text[i:])
            if bracket:
                closing = "]" + bracket.group(1) + "]"
                end = text.find(closing, i + len(bracket.group(0)))
                if end == -1:
                    raise ValueError(f"line {line}: unterminated bracket comment")
                line += text[i:end + len(closing)].count("\n")
                i = end + len(closing)
            else:
                while i < len(text) and text[i] != "\n":
                    i += 1
            continue
        if ch == '"':
            start_line = line
            j = i + 1
            buf: list[str] = []
            closed = False
            while j < len(text):
                if text[j] == "\\" and j + 1 < len(text):
                    buf.append(text[j + 1])
                    j += 2
                    continue
                if text[j] == '"':
                    closed = True
                    break
                if text[j] == "\n":
                    line += 1
                buf.append(text[j])
                j += 1
            if not closed:
                raise ValueError(f"line {start_line}: unterminated quoted argument")
            tokens.append(("quoted", "".join(buf), start_line))
            i = j + 1
            continue
        if ch == "[":
            bracket = re.match(r"\[(=*)\[", text[i:])
            if bracket:
                start_line = line
                closing = "]" + bracket.group(1) + "]"
                end = text.find(closing, i + len(bracket.group(0)))
                if end == -1:
                    raise ValueError(f"line {start_line}: unterminated bracket argument")
                content = text[i + len(bracket.group(0)):end]
                line += text[i:end + len(closing)].count("\n")
                tokens.append(("bracket", content, start_line))
                i = end + len(closing)
                continue
        if ch in "()":
            tokens.append((ch, ch, line))
            i += 1
            continue
        j = i
        while j < len(text) and not text[j].isspace() and text[j] not in '()#"':
            j += 1
        if j == i:
            j += 1
        tokens.append(("word", text[i:j], line))
        i = j
    return tokens


def _cmake_invocations(text: str):
    tokens = _cmake_tokens(text)
    i = 0
    while i < len(tokens):
        kind, value, line_no = tokens[i]
        if kind == "word" and i + 1 < len(tokens) and tokens[i + 1][0] == "(":
            args: list[tuple[str, str, int]] = []
            depth = 1
            j = i + 2
            while j < len(tokens) and depth:
                k, v, ln = tokens[j]
                if k == "(":
                    depth += 1
                    if depth > 1:
                        args.append((k, v, ln))
                elif k == ")":
                    depth -= 1
                    if depth:
                        args.append((k, v, ln))
                else:
                    args.append((k, v, ln))
                j += 1
            if depth:
                raise ValueError(f"line {line_no}: unterminated {value}(")
            yield value.lower(), args, line_no
            i = j
        elif kind == ")":
            raise ValueError(f"line {line_no}: unmatched ')'")
        elif kind == "(":
            raise ValueError(f"line {line_no}: unexpected '('")
        else:
            i += 1


_FETCHCONTENT_KEYWORDS = {
    "git_repository", "git_tag", "git_remote_name", "git_shallow", "git_remote_update_strategy",
    "git_submodules", "git_submodules_recurse", "git_progress", "git_config", "source_dir",
    "binary_dir", "subbuild_dir", "download_name", "url", "url_hash", "url_md5",
    "download_no_extract", "timeout", "inactive_timeout", "tls_verify", "tls_cainfo",
    "http_username", "http_password", "http_headers", "source_subdir", "find_package_args",
    "download_command", "update_command", "patch_command", "update_disconnected",
    "download_extract_timestamp",
}
_FETCHCONTENT_FLAGS = {"exclude_from_all", "system", "override_find_package"}


def _parse_fetch_content(name_args: list[tuple[str, str, int]]) -> tuple[dict[str, list[tuple[str, int]]], list[tuple[str, int]]]:
    keywords: dict[str, list[tuple[str, int]]] = {}
    orphans: list[tuple[str, int]] = []
    args = name_args[1:]
    idx = 0
    while idx < len(args):
        kind, value, line_no = args[idx]
        if kind not in ("word", "quoted", "bracket"):
            orphans.append((value, line_no))
            idx += 1
            continue
        low = value.lower()
        if low in _FETCHCONTENT_FLAGS:
            keywords.setdefault(low, [])
            idx += 1
            continue
        if low not in _FETCHCONTENT_KEYWORDS:
            orphans.append((value, line_no))
            idx += 1
            continue
        if idx + 1 >= len(args) or args[idx + 1][0] not in ("word", "quoted", "bracket"):
            orphans.append((value, line_no))
            idx += 1
            continue
        keywords.setdefault(low, []).append((args[idx + 1][1], args[idx + 1][2]))
        idx += 2
    return keywords, orphans


def _llama_repository_kind(value: str) -> str:
    """Return canonical, unsupported (names llama.cpp but unknown form), or other."""
    normalized = value.strip().lower().rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[:-4]
    host = ""
    path = normalized
    scp = re.match(r"^git@([^:]+):(.+)$", normalized)
    if scp:
        host, path = scp.group(1), scp.group(2)
    else:
        url = re.match(r"^[a-z][a-z0-9+.-]*://(?:git@)?([^/]+)/(.+)$", normalized)
        if url:
            host, path = url.group(1), url.group(2)
        elif normalized.startswith(("github.com/", "www.github.com/")):
            host, _, path = normalized.partition("/")
    if host.startswith("www."):
        host = host[4:]
    if path == LLAMA_REPOSITORY:
        return "canonical" if host in ("", "github.com") else "unsupported"
    if "llama.cpp" in path:
        return "unsupported"
    return "other"


class _ExitMarker:
    __slots__ = ("oid",)

    def __init__(self, oid: int):
        self.oid = oid


def _contains_llama(value: object) -> bool:
    stack: list[object] = [value]
    active: set[int] = set()
    done: set[int] = set()
    budget = 100000
    while stack:
        item = stack.pop()
        if isinstance(item, _ExitMarker):
            active.discard(item.oid)
            done.add(item.oid)
            continue
        if isinstance(item, str):
            if "llama" in item.lower():
                return True
            continue
        if isinstance(item, (bytes, bytearray)):
            if "llama" in bytes(item).decode("utf-8", "replace").lower():
                return True
            continue
        if isinstance(item, (list, tuple, set, frozenset, dict)):
            oid = id(item)
            if oid in done:
                continue
            if oid in active:
                return True          # cyclic container: fail closed
            if budget <= 0:
                return True          # traversal budget exceeded: fail closed
            budget -= 1
            active.add(oid)
            stack.append(_ExitMarker(oid))
            if isinstance(item, dict):
                for k, v in item.items():
                    stack.append(v)
                    stack.append(k)
            else:
                for child in item:
                    stack.append(child)
    return False

def _llama_pin_ref(container: dict) -> bool:
    ref = container.get("ref", _MISSING)
    if ref is _MISSING:
        return False
    if isinstance(ref, str):
        return "llama_cpp_commit" in ref.lower()
    return _contains_llama(ref)


def _normalize_with(with_raw: object, rel: str, scope: str, issues: list[str]) -> dict | None:
    """Return a case-insensitive-key view of an action/workflow `with` mapping."""
    if with_raw is _MISSING or with_raw is None:
        return {}
    if not isinstance(with_raw, dict):
        issues.append(f"{rel}: {scope}.with must be a mapping for pin checks")
        return None
    normalized: dict[str, object] = {}
    for key, value in with_raw.items():
        if not isinstance(key, str):
            issues.append(f"{rel}: {scope}.with keys must be strings for pin checks")
            continue
        low = key.lower()
        if low in normalized:
            issues.append(f"{rel}: {scope}.with has case-colliding keys {key!r}; "
                          "GitHub action inputs are case-insensitive")
            continue
        normalized[low] = value
    return normalized


def _normalized_llama_repo(value: str) -> str | None:
    normalized = value.strip().lower().rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[:-4]
    return LLAMA_REPOSITORY if normalized in {
        "https://github.com/" + LLAMA_REPOSITORY,
        "http://github.com/" + LLAMA_REPOSITORY,
        "git@github.com:" + LLAMA_REPOSITORY,
        "ssh://git@github.com/" + LLAMA_REPOSITORY,
    } else None


_SCAN_IGNORED_DIRS = {
    "pack", "packs", "models", "mtp", "logs", "old-configs", "engine", "dist",
    "node_modules", "third_party", "third-party", "__pycache__", ".pytest_cache",
    ".swe-agent-team", "build-vision", "build-release", "ref",
}


def _has_symlink_component(repo: Path, path: Path) -> bool:
    try:
        rel = path.relative_to(repo)
    except ValueError:
        return True
    current = repo
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _scan_path_ignored(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts[:-1]:
        if part == ".github":
            continue
        if part.startswith("."):
            return True
        if part in _SCAN_IGNORED_DIRS:
            return True
        if part == "build" or part.startswith(("build-", "run-", "strata-", ".abyss-gpu-tune-")):
            return True
    return False


def _cmake_files(repo: Path) -> list[Path]:
    paths: list[Path] = []
    root = repo / "CMakeLists.txt"
    if root.is_file() and not root.is_symlink():
        paths.append(root)
    for candidate in list(repo.rglob("CMakeLists.txt")) + list(repo.rglob("*.cmake")):
        try:
            rel_parts = candidate.relative_to(repo).parts
        except ValueError:
            continue
        if _scan_path_ignored(rel_parts) or _has_symlink_component(repo, candidate):
            continue
        if candidate.is_file() and candidate not in paths:
            paths.append(candidate)
    return paths


def _cmake_pins(repo: Path, canonical: str | None) -> tuple[list[str], bool, list[str]]:
    issues: list[str] = []
    checked: list[str] = []
    safe_module_includes = {"FetchContent"}
    missing_module_path = object()
    TAINT_ALL = "\x00taint-all"
    TAINT_PREFIX = "\x00taint:"

    def taint_var(variables: dict[str, str | None], name: str) -> None:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            variables[TAINT_PREFIX + name] = "1"
        else:
            variables[TAINT_ALL] = "1"

    def taint_all_vars(variables: dict[str, str | None]) -> None:
        # A dynamic PARENT_SCOPE or macro mutation could target any variable;
        # mark the scope tainted so later literal assignments cannot clear it.
        variables[TAINT_ALL] = "1"

    def merge_user_vars(full_vars: dict[str, str | None],
                        variables: dict[str, str | None]) -> None:
        all_tainted = TAINT_ALL in variables
        for name, value in variables.items():
            if name == TAINT_ALL or name.startswith(TAINT_PREFIX):
                continue
            if all_tainted or (TAINT_PREFIX + name) in variables:
                full_vars[name] = None
            else:
                full_vars[name] = value

    def reject_scope_mutation(command: str, words: list[str], rel: str, line_no: int) -> bool:
        if command in {"block", "endblock"}:
            issues.append(f"{rel}:{line_no}: unsupported {command}() in reachable CMake; "
                          "block scope cannot be verified for pin consistency; move pin-related "
                          "assignments and declarations outside block()/endblock()")
            return True
        if command == "return" and words:
            issues.append(f"{rel}:{line_no}: unsupported return() with arguments in reachable CMake; "
                          "return(PROPAGATE ...) scope effects cannot be verified for pin consistency; "
                          "move propagated assignments to file scope or use literal pin declarations")
            return True
        return False

    declarations: list[tuple[str, int, dict[str, list[tuple[str, int]]], list[tuple[str, int]]]] = []
    declaration_contexts: dict[tuple[Path, int], list[dict[str, str | None]]] = {}
    parsed: dict[Path, list[tuple[str, list[tuple[str, str, int]], int]]] = {}
    parse_errors: dict[Path, str] = {}
    read_errors: dict[Path, str] = {}
    attempted: set[Path] = set()

    def load_file(path: Path) -> None:
        if path in attempted:
            return
        attempted.add(path)
        try:
            rel_parts = path.relative_to(repo).parts
        except ValueError:
            return
        if _scan_path_ignored(rel_parts):
            return
        if _has_symlink_component(repo, path):
            issues.append(f"{path.relative_to(repo).as_posix()}: symlink in CMake path; "
                          "refusing to follow it")
            return
        if not path.is_file():
            return
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            read_errors[path] = exc.__class__.__name__
            return
        try:
            parsed[path] = list(_cmake_invocations(text))
        except ValueError as exc:
            parse_errors[path] = str(exc)

    cmake_files = _cmake_files(repo)
    module_shadows = {path.name for path in cmake_files}
    for path in cmake_files:
        load_file(path)

    def safe_module_include(token: str, variables: dict[str, str | None]) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9_]+", token):
            return False
        if token in safe_module_includes:
            return True
        if token != "GoogleTest":
            return False
        if token + ".cmake" in module_shadows:
            return False
        if TAINT_ALL in variables or TAINT_PREFIX + "CMAKE_MODULE_PATH" in variables:
            return False
        module_path = variables.get("CMAKE_MODULE_PATH", missing_module_path)
        return module_path is missing_module_path or module_path == ""

    def substitute_vars(text: str, variables: dict[str, str]) -> str:
        for _ in range(10):
            updated = re.sub(
                r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}",
                lambda m: (variables.get(m.group(1)) or m.group(0)), text)
            if updated == text:
                break
            text = updated
        return text

    def resolve_declaration_text(text: str, variables: dict[str, str | None]) -> str:
        full_vars = {}
        merge_user_vars(full_vars, variables)
        return substitute_vars(text, full_vars)

    def apply_var_command(command: str, words: list[str], depth: int,
                          variables: dict[str, str | None]) -> None:
        if command == "set":
            if len(words) >= 1 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", words[0]):
                name = words[0]
                literal = (len(words) == 2 and "$" not in words[1] and depth == 0)
                variables[name] = words[1] if literal else None
        elif command == "unset":
            if words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", words[0]):
                variables[words[0]] = None
        elif command in {"string", "list", "get_filename_component", "cmake_path",
                         "file", "math", "foreach"}:
            for word in words:
                if (re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", word)
                        and (word in variables or word.isupper())):
                    variables[word] = None

    def apply_included_effects(target: Path, variables: dict[str, str | None],
                               source_dir: Path, project_dir: Path | None,
                               seen: set[Path] | None = None) -> None:
        if seen is None:
            seen = set()
        if target in seen:
            return
        seen.add(target)
        load_file(target)
        depth = 0
        definition_stack: list[str] = []
        list_dir = target.parent
        for command, args, line_no in parsed.get(target, []):
            words = [v for k, v, _ in args if k in ("word", "quoted", "bracket")]
            if reject_scope_mutation(command, words, target.relative_to(repo).as_posix(),
                                     line_no):
                continue
            if command == "cmake_language":
                issues.append(f"{target.relative_to(repo).as_posix()}: unsupported cmake_language() "
                              "command cannot be verified for pin consistency")
                continue
            if command in {"function", "macro"}:
                definition_stack.append(command)
                continue
            if command in {"endfunction", "endmacro"}:
                if definition_stack:
                    definition_stack.pop()
                continue
            if definition_stack:
                if command in {"set", "unset"} and len(words) >= 2 and words[-1] == "PARENT_SCOPE":
                    name = words[0]
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                        variables[name] = None
                        taint_var(variables, name)
                    else:
                        taint_all_vars(variables)
                elif definition_stack[-1] == "macro" and (
                        command == "set" or command in {"unset", "string", "list",
                                                       "get_filename_component", "cmake_path",
                                                       "file", "math"}):
                    if command in {"set", "unset"} and words:
                        taint_var(variables, words[0])
                    else:
                        taint_all_vars(variables)
                    apply_var_command(command, words, 1, variables)
                continue
            if command == "foreach":
                depth += 1
                if words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", words[0]):
                    variables[words[0]] = None
                continue
            if command in {"if", "while"}:
                depth += 1
                continue
            if command in {"endif", "endforeach", "endwhile"}:
                depth = max(0, depth - 1)
                continue
            if command in {"elseif", "else"}:
                continue
            if command in {"set", "unset"} and len(words) >= 2 and words[-1] == "PARENT_SCOPE":
                name = words[0]
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    variables[name] = None
                    taint_var(variables, name)
                else:
                    taint_all_vars(variables)
                continue
            if (command == "set" and depth == 0 and len(words) == 2
                    and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", words[0])
                    and "$" not in words[1]):
                # include() shares variable scope, so an unconditional literal
                # assignment in the included file replaces the caller value.
                variables[words[0]] = words[1]
            else:
                apply_var_command(command, words, depth, variables)
            if command == "include" and words:
                full_vars = {
                    "CMAKE_SOURCE_DIR": str(repo),
                    "PROJECT_SOURCE_DIR": str(project_dir) if project_dir is not None else None,
                    "CMAKE_CURRENT_SOURCE_DIR": str(source_dir),
                    "CMAKE_CURRENT_LIST_DIR": str(list_dir),
                }
                merge_user_vars(full_vars, variables)
                resolved = substitute_vars(words[0], full_vars)
                if "$" in resolved:
                    issues.append(f"{target.relative_to(repo).as_posix()}: include target "
                                  f"{words[0]!r} is unresolved while propagating variables")
                    continue
                child = Path(resolved)
                if not child.is_absolute():
                    child = source_dir / child
                try:
                    child = repo / child.resolve().relative_to(repo.resolve())
                except (ValueError, OSError):
                    issues.append(f"{target.relative_to(repo).as_posix()}: include target "
                                  f"{words[0]!r} resolves outside the repository or cannot be verified")
                    continue
                if child.is_file():
                    apply_included_effects(child, variables, source_dir, project_dir, seen)
                elif not safe_module_include(words[0], variables):
                    issues.append(f"{target.relative_to(repo).as_posix()}: include target "
                                  f"{words[0]!r} is not a file in the repository; module includes "
                                  "cannot be verified")

    def apply_parent_scope_effects(target: Path, variables: dict[str, str | None],
                                   source_dir: Path | None = None,
                                   seen: set[Path] | None = None) -> None:
        """Mark variables a reachable add_subdirectory() may set in our scope ambiguous."""
        if seen is None:
            seen = set()
        if target in seen:
            return
        seen.add(target)
        load_file(target)
        if source_dir is None:
            source_dir = target.parent
        local_vars = dict(variables)
        depth = 0
        definition_stack: list[str] = []
        list_dir = target.parent
        rel = target.relative_to(repo).as_posix()
        for command, args, line_no in parsed.get(target, []):
            words = [v for k, v, _ in args if k in ("word", "quoted", "bracket")]
            if reject_scope_mutation(command, words, rel, line_no):
                continue
            if command == "cmake_language":
                issues.append(f"{rel}:{line_no}: unsupported cmake_language() command cannot be "
                              "verified for pin consistency")
                continue
            if command in {"function", "macro"}:
                definition_stack.append(command)
                continue
            if command in {"endfunction", "endmacro"}:
                if definition_stack:
                    definition_stack.pop()
                continue
            if definition_stack:
                if command in {"set", "unset"} and len(words) >= 2 and words[-1] == "PARENT_SCOPE":
                    name = words[0]
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                        variables[name] = None
                        local_vars[name] = None
                        taint_var(variables, name)
                    else:
                        taint_all_vars(variables)
                        taint_all_vars(local_vars)
                elif definition_stack[-1] == "macro" and (
                        command == "set" or command in {"unset", "string", "list",
                                                       "get_filename_component", "cmake_path",
                                                       "file", "math"}):
                    if command in {"set", "unset"} and words:
                        taint_var(local_vars, words[0])
                    else:
                        taint_all_vars(local_vars)
                    apply_var_command(command, words, 1, local_vars)
                continue
            if command == "foreach":
                depth += 1
                if words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", words[0]):
                    local_vars[words[0]] = None
                continue
            if command in {"if", "while"}:
                depth += 1
                continue
            if command in {"endif", "endforeach", "endwhile"}:
                depth = max(0, depth - 1)
                continue
            if command in {"elseif", "else"}:
                continue
            if command in {"set", "unset"} and len(words) >= 2 and words[-1] == "PARENT_SCOPE":
                name = words[0]
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    variables[name] = None
                    local_vars[name] = None
                    taint_var(variables, name)
                else:
                    taint_all_vars(variables)
                    taint_all_vars(local_vars)
                continue
            if command == "set" or command in {"unset", "string", "list",
                                                "get_filename_component", "cmake_path",
                                                "file", "math"}:
                apply_var_command(command, words, depth, local_vars)
                continue
            if command != "include" or not words:
                continue
            full_vars = {
                "CMAKE_SOURCE_DIR": str(repo),
                "PROJECT_SOURCE_DIR": str(source_dir),
                "CMAKE_CURRENT_SOURCE_DIR": str(source_dir),
                "CMAKE_CURRENT_LIST_DIR": str(list_dir),
            }
            merge_user_vars(full_vars, local_vars)
            resolved = substitute_vars(words[0], full_vars)
            if "$" in resolved:
                issues.append(f"{rel}:{line_no}: unresolved dynamic include target {words[0]!r} "
                              "while checking PARENT_SCOPE effects")
                continue
            child = Path(resolved)
            if not child.is_absolute():
                child = source_dir / child
            try:
                child = repo / child.resolve().relative_to(repo.resolve())
            except (ValueError, OSError):
                issues.append(f"{rel}:{line_no}: include target {words[0]!r} resolves outside the "
                              "repository while checking PARENT_SCOPE effects")
                continue
            if child.is_file():
                apply_parent_scope_effects(child, variables, source_dir, seen)
            elif not safe_module_include(words[0], local_vars):
                issues.append(f"{rel}:{line_no}: include target {words[0]!r} is not a file in the "
                              "repository; module includes cannot be verified")

    def include_targets(path: Path, source_dir: Path, list_dir: Path,
                        inherited_vars: dict[str, str | None],
                        inherited_project_dir: Path | None):
        targets = []
        local_vars = dict(inherited_vars)
        project_dir = inherited_project_dir
        rel = path.relative_to(repo).as_posix()
        control_depth = 0
        definition_stack: list[str] = []
        scope_stack: list[tuple[str, dict[str, str | None]]] = []
        missing = object()
        for invocation_index, (command, args, line_no) in enumerate(parsed.get(path, [])):
            words = [v for k, v, _ in args if k in ("word", "quoted", "bracket")]
            if reject_scope_mutation(command, words, rel, line_no):
                continue
            if command == "fetchcontent_declare":
                declaration_contexts.setdefault((path, invocation_index), []).append(dict(local_vars))
            if command == "cmake_language":
                issues.append(f"{rel}:{line_no}: unsupported cmake_language() command cannot be "
                              "verified for pin consistency")
                continue
            if command == "project":
                project_dir = source_dir if control_depth == 0 else None
                continue
            if command in {"function", "macro"}:
                if command == "function":
                    saved = {}
                    for pname in words[1:]:
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", pname):
                            saved[pname] = local_vars.get(pname, missing)
                            local_vars[pname] = None
                    scope_stack.append((command, saved))
                else:
                    # CMake macros are textual and have no variable scope; do not
                    # restore shadowed parameters or assignments.
                    for pname in words[1:]:
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", pname):
                            local_vars[pname] = None
                            taint_var(local_vars, pname)
                    scope_stack.append((command, {}))
                definition_stack.append(command)
                control_depth += 1
                continue
            if command == "foreach":
                saved = {}
                if words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", words[0]):
                    saved[words[0]] = local_vars.get(words[0], missing)
                    local_vars[words[0]] = None
                scope_stack.append((command, saved))
                control_depth += 1
                continue
            if command in {"if", "while"}:
                control_depth += 1
                continue
            if command in {"endif", "endwhile"}:
                control_depth = max(0, control_depth - 1)
                continue
            if command in {"endforeach", "endfunction", "endmacro"}:
                control_depth = max(0, control_depth - 1)
                if command in {"endfunction", "endmacro"}:
                    if definition_stack:
                        definition_stack.pop()
                if scope_stack:
                    _kind, saved = scope_stack.pop()
                    for name, old_value in saved.items():
                        if old_value is missing:
                            local_vars.pop(name, None)
                        else:
                            local_vars[name] = old_value
                continue
            if command in {"elseif", "else"}:
                continue
            if command == "set" or command in {"unset", "string", "list",
                                                "get_filename_component", "cmake_path",
                                                "file", "math"}:
                if definition_stack:
                    if command in {"set", "unset"} and len(words) >= 2 and words[-1] == "PARENT_SCOPE":
                        name = words[0]
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                            local_vars[name] = None
                            taint_var(local_vars, name)
                        else:
                            taint_all_vars(local_vars)
                    elif definition_stack[-1] == "macro":
                        if command in {"set", "unset"} and words:
                            taint_var(local_vars, words[0])
                        else:
                            taint_all_vars(local_vars)
                        apply_var_command(command, words, 1, local_vars)
                elif command in {"set", "unset"} and len(words) >= 2 and words[-1] == "PARENT_SCOPE":
                    name = words[0]
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                        local_vars[name] = None
                        taint_var(local_vars, name)
                    else:
                        taint_all_vars(local_vars)
                else:
                    apply_var_command(command, words, control_depth, local_vars)
                continue
            if definition_stack and command in {"include", "add_subdirectory"}:
                issues.append(
                    f"{rel}:{line_no}: unsupported {command}() inside {definition_stack[-1]} body; "
                    "any function/macro-local include()/add_subdirectory() is unsupported, "
                    "even in an unused body; move include()/add_subdirectory() to file scope "
                    "or use a literal pin declaration")
                continue
            if command not in {"include", "add_subdirectory"}:
                continue
            if not words:
                continue
            raw = words[0]
            variables = {
                "CMAKE_SOURCE_DIR": str(repo),
                "PROJECT_SOURCE_DIR": str(project_dir) if project_dir is not None else None,
                "CMAKE_CURRENT_SOURCE_DIR": str(source_dir),
                "CMAKE_CURRENT_LIST_DIR": str(list_dir),
            }
            merge_user_vars(variables, local_vars)
            resolved = substitute_vars(raw, variables)
            if "$" in resolved:
                referenced = set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", raw))
                leftover_other = re.sub(r"\$\{[^}]+\}", "", raw)
                if (command == "add_subdirectory" and referenced
                        and referenced <= {"STRATA_GGML_DIR", "strata_llamacpp_SOURCE_DIR"}
                        and "$" not in leftover_other):
                    continue
                issues.append(f"{rel}:{line_no}: unresolved dynamic {command} target {raw!r} "
                              "cannot be verified")
                continue
            candidate = Path(resolved)
            if not candidate.is_absolute():
                candidate = source_dir / candidate
            try:
                lexical = candidate.relative_to(repo)
            except ValueError:
                lexical = None
            if lexical is not None and _has_symlink_component(repo, candidate):
                issues.append(f"{lexical.as_posix()}: symlink in CMake path; refusing to follow it")
                continue
            try:
                candidate = repo / candidate.resolve().relative_to(repo.resolve())
            except (ValueError, OSError):
                issues.append(f"{rel}:{line_no}: CMake {command} target {raw!r} resolves outside the "
                              "repository or cannot be verified")
                continue
            if command == "add_subdirectory" and candidate.is_dir():
                candidate = candidate / "CMakeLists.txt"
            try:
                checked_lexical = candidate.relative_to(repo)
            except ValueError:
                issues.append(f"{rel}:{line_no}: CMake {command} target {raw!r} resolves outside the "
                              "repository or cannot be verified")
                continue
            if _scan_path_ignored(checked_lexical.parts):
                issues.append(f"{checked_lexical.as_posix()}: CMake {command} target is in an excluded "
                              "directory and cannot be verified")
                continue
            if command == "add_subdirectory":
                if candidate.is_file():
                    apply_parent_scope_effects(candidate, local_vars)
                    targets.append((candidate, candidate.parent, candidate.parent,
                                    dict(local_vars), project_dir))
            elif candidate.is_file():
                targets.append((candidate, source_dir, candidate.parent, dict(local_vars), project_dir))
                apply_included_effects(candidate, local_vars, source_dir, project_dir)
            elif command == "include":
                token = words[0]
                if not safe_module_include(token, local_vars):
                    issues.append(f"{rel}:{line_no}: include target {token!r} is not a file in the "
                                  "repository; module includes cannot be verified")
        return targets

    root_path = repo / "CMakeLists.txt"
    reachable: set[Path] = set()
    queue: list[tuple[Path, Path, Path, dict[str, str | None], Path | None]] = [
        (root_path, repo, repo, {}, repo)]
    seen_states: set[tuple] = set()
    while queue:
        current, source_dir, list_dir, inherited_vars, project_dir = queue.pop()
        state_key = (current, source_dir, list_dir, tuple(sorted(inherited_vars.items())), project_dir)
        if state_key in seen_states:
            continue
        seen_states.add(state_key)
        reachable.add(current)
        load_file(current)
        for target, child_source, child_list, child_vars, child_project in include_targets(
                current, source_dir, list_dir, inherited_vars, project_dir):
            queue.append((target, child_source, child_list, child_vars, child_project))

    for path, error in parse_errors.items():
        rel = path.relative_to(repo).as_posix()
        if path == root_path or path in reachable:
            issues.append(f"{rel}: malformed CMake: {error}")
    for path, error in read_errors.items():
        rel = path.relative_to(repo).as_posix()
        if path == root_path or path in reachable:
            issues.append(f"{rel}: cannot read file ({error})")

    for path, invocations in parsed.items():
        if path not in reachable:
            continue
        rel = path.relative_to(repo).as_posix()
        for invocation_index, (command, args, line_no) in enumerate(invocations):
            if command != "fetchcontent_declare":
                continue
            keywords, orphans = _parse_fetch_content(args)
            words = [v for k, v, _ in args if k in ("word", "quoted", "bracket")]
            repos = [value for value, _ in keywords.get("git_repository", [])]
            urls = [value for value, _ in keywords.get("url", [])]
            contexts = declaration_contexts.get((path, invocation_index)) or [{}]
            relevant = False
            for context in contexts:
                declaration_name = (resolve_declaration_text(words[0], context).lower()
                                    if words else "")
                resolved_repos = [resolve_declaration_text(value, context) for value in repos]
                resolved_urls = [resolve_declaration_text(value, context) for value in urls]
                known_repository = any(
                    _llama_repository_kind(value) == "canonical"
                    for value in [*resolved_repos, *resolved_urls])
                known_archive = any(
                    value.strip().lower().startswith(LLAMA_ARCHIVE_PREFIX)
                    for value in resolved_urls)
                if declaration_name == "strata_llamacpp" or known_repository or known_archive:
                    relevant = True
                    break
            if not relevant:
                continue
            declarations.append((rel, line_no, keywords, orphans))
    if not declarations:
        issues.append("CMakeLists.txt: no FetchContent_Declare for llama.cpp found")
        return checked, False, issues
    if canonical is None:
        issues.append("CMakeLists.txt: cannot compare llama.cpp FetchContent pin without a valid setup.py pin")
    for rel, line_no, keywords, orphans in declarations:
        if rel not in checked:
            checked.append(rel)
        if orphans:
            issues.append(f"{rel}:{line_no}: unsupported FetchContent_Declare argument {orphans[0][0]!r}")
        for keyword in ("git_repository", "git_tag", "url"):
            entries = keywords.get(keyword, [])
            if len(entries) > 1:
                issues.append(f"{rel}:{line_no}: duplicate {keyword.upper()} in llama.cpp FetchContent_Declare")
            elif len(entries) == 1 and "$" in entries[0][0]:
                issues.append(f"{rel}:{line_no}: dynamic {keyword.upper()} in llama.cpp FetchContent_Declare is unsupported")
        repos = keywords.get("git_repository", [])
        tags = keywords.get("git_tag", [])
        urls = keywords.get("url", [])
        if urls:
            issues.append(f"{rel}:{line_no}: llama.cpp FetchContent_Declare uses URL download instead of a pinned GIT_TAG")
            continue
        if len(repos) == 0:
            issues.append(f"{rel}:{line_no}: llama.cpp FetchContent_Declare needs one GIT_REPOSITORY")
        elif len(repos) == 1 and _normalized_llama_repo(repos[0][0]) is None:
            issues.append(f"{rel}:{line_no}: GIT_REPOSITORY {repos[0][0]!r} is not {LLAMA_REPOSITORY}")
        if len(tags) == 0:
            issues.append(f"{rel}:{line_no}: llama.cpp FetchContent_Declare needs one GIT_TAG full commit hash")
        elif len(tags) == 1:
            tag, tag_line = tags[0]
            if not _is_full_hash(tag):
                issues.append(f"{rel}:{tag_line}: GIT_TAG {tag!r} is not a full 40-hex commit hash")
            elif canonical is not None and tag.lower() != canonical:
                issues.append(
                    f"{rel}:{tag_line}: GIT_TAG {tag.lower()} does not match setup.py LLAMA_CPP_COMMIT {canonical}")
    if len(declarations) > 1:
        issues.append(f"CMakeLists.txt: found {len(declarations)} llama.cpp FetchContent_Declare blocks; expected exactly one")
    return checked, True, issues

def _version_pin(repo: Path, canonical: str | None) -> tuple[bool, list[str]]:
    path = repo / "third_party/ggml/VERSION.txt"
    rel = "third_party/ggml/VERSION.txt"
    if not path.is_file():
        return False, [f"{rel}: missing"]
    if _has_symlink_component(repo, path):
        return True, [f"{rel}: is a symlink; refusing to read it for pin checks"]
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        return True, [f"{rel}: cannot read file ({exc.__class__.__name__})"]
    lines = text.splitlines()
    if not lines or not lines[0].strip():
        return True, [f"{rel}:1: empty; expected a full 40-hex commit hash"]
    match = re.match(r"^([0-9a-fA-F]{40})(?:\s+.*)?$", lines[0].strip())
    if not match:
        return True, [f"{rel}:1: expected first line to start with a full 40-hex commit hash"]
    value = match.group(1).lower()
    issues: list[str] = []
    if canonical is not None and value != canonical:
        issues.append(f"{rel}:1: VERSION.txt pin {value} does not match setup.py LLAMA_CPP_COMMIT {canonical}")
    return True, issues


def _yaml_files(repo: Path, issues: list[str] | None = None) -> list[Path]:
    files: list[Path] = []
    github_dir = repo / ".github"
    workflows = github_dir / "workflows"
    if github_dir.is_symlink() or workflows.is_symlink():
        if issues is not None:
            issues.append(".github/workflows is a symlink; workflow pin checks refuse to follow it")
    elif workflows.is_dir():
        for candidate in sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")]):
            if _has_symlink_component(repo, candidate):
                if issues is not None:
                    issues.append(f"{candidate.relative_to(repo).as_posix()}: symlink in workflow path; "
                                  "refusing to follow it")
                continue
            if candidate.is_file():
                files.append(candidate)
    def dir_ignored(rel_parts: tuple[str, ...]) -> bool:
        for part in rel_parts:
            if part == ".github":
                continue
            if part.startswith("."):
                return True
            if part in _SCAN_IGNORED_DIRS:
                return True
            if part == "build" or part.startswith(("build-", "run-", "strata-", ".abyss-gpu-tune-")):
                return True
        return False

    for dirpath, dirnames, filenames in os.walk(repo, followlinks=False):
        current = Path(dirpath)
        for dirname in list(dirnames):
            child = current / dirname
            rel_parts = child.relative_to(repo).parts
            if dir_ignored(rel_parts):
                dirnames.remove(dirname)
                continue
            if child.is_symlink():
                if issues is not None:
                    issues.append(f"{child.relative_to(repo).as_posix()}: symlink in action path; "
                                  "refusing to follow it")
                dirnames.remove(dirname)
        for filename in filenames:
            if filename not in {"action.yml", "action.yaml"}:
                continue
            candidate = current / filename
            rel_parts = candidate.relative_to(repo).parts
            if _scan_path_ignored(rel_parts):
                continue
            if _has_symlink_component(repo, candidate):
                if issues is not None:
                    issues.append(f"{candidate.relative_to(repo).as_posix()}: symlink in action path; "
                                  "refusing to follow it")
                continue
            if candidate.is_file() and candidate not in files:
                files.append(candidate)
    return files


_YAML_ERROR = object()


def _load_yaml(path: Path, rel: str, issues: list[str]):
    try:
        import yaml
    except ImportError:
        issues.append(f"{rel}: PyYAML is required for workflow pin checks (install pyyaml)")
        return _YAML_ERROR
    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def validate_node(loader, node, seen: set[int], deep=False):
        oid = id(node)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(node, yaml.MappingNode):
            explicit: set = set()
            merge_count = 0
            for key_node, value_node in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    merge_count += 1
                    if merge_count > 1:
                        raise yaml.constructor.ConstructorError(
                            "while constructing a mapping", node.start_mark,
                            "duplicate merge key", key_node.start_mark)
                    if not isinstance(value_node, yaml.MappingNode):
                        raise yaml.constructor.ConstructorError(
                            "while constructing a mapping", node.start_mark,
                            "merge value must be a single mapping", value_node.start_mark)
                    validate_node(loader, value_node, seen, deep)
                    continue
                key = loader.construct_object(key_node, deep=deep)
                try:
                    duplicate = key in explicit
                except TypeError:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping", node.start_mark,
                        "unhashable mapping key", key_node.start_mark) from None
                if duplicate:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping", node.start_mark,
                        f"duplicate key {key!r}", key_node.start_mark)
                explicit.add(key)
                validate_node(loader, value_node, seen, deep)
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                validate_node(loader, item, seen, deep)

    def construct_mapping(loader, node, deep=False):
        if not isinstance(node, yaml.MappingNode):
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping", node.start_mark,
                f"expected a mapping node, but found {node.id}", node.start_mark)
        loader.flatten_mapping(node)
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    UniqueKeyLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
    try:
        loader = UniqueKeyLoader(path.read_text(encoding="utf-8"))
        try:
            root_node = loader.get_single_node()
            if root_node is None:
                return None
            validate_node(loader, root_node, set())
            return loader.construct_document(root_node)
        finally:
            loader.dispose()
    except (OSError, UnicodeError) as exc:
        issues.append(f"{rel}: cannot read workflow ({exc.__class__.__name__})")
        return _YAML_ERROR
    except Exception as exc:
        mark = getattr(exc, "problem_mark", None)
        line_no = getattr(mark, "line", None)
        location = f":{line_no + 1}" if isinstance(line_no, int) else ""
        issues.append(f"{rel}{location}: invalid or unsupported YAML ({exc.__class__.__name__})")
        return _YAML_ERROR


_MISSING = object()


def _check_env_mapping(mapping: object, rel: str, scope: str, canonical: str | None,
                       issues: list[str]) -> tuple[str | None, bool]:
    """Validate an env mapping's LLAMA_CPP_COMMIT, returning (value, was_declared)."""
    if mapping is _MISSING:
        return None, False
    if not isinstance(mapping, dict):
        issues.append(f"{rel}: {scope} must be a literal mapping for pin checks")
        return None, False
    if "LLAMA_CPP_COMMIT" not in mapping:
        return None, False
    value = mapping["LLAMA_CPP_COMMIT"]
    where = f"{rel}: {scope}.LLAMA_CPP_COMMIT"
    if not isinstance(value, str) or not _is_full_hash(value):
        issues.append(f"{where} must be a 40-hex commit hash, got {value!r}")
        return None, True
    value = value.lower()
    if canonical is not None and value != canonical:
        issues.append(f"{where} {value} does not match setup.py LLAMA_CPP_COMMIT {canonical}")
    return value, True


def _check_steps(steps: object, rel: str, scope: str, inherited_env: str | None,
                 canonical: str | None, issues: list[str],
                 checked_flag: list[bool], env_declared: list[bool]) -> None:
    if steps is _MISSING:
        return
    if not isinstance(steps, list):
        issues.append(f"{rel}: {scope} must be a list for pin checks")
        return
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            issues.append(f"{rel}: {scope}[{index}] must be a mapping for pin checks")
            continue
        step_scope = f"{scope}[{index}]"
        step_env = step.get("env", _MISSING)
        if step_env is _MISSING:
            effective = inherited_env
        elif not isinstance(step_env, dict):
            _check_env_mapping(step_env, rel, f"{step_scope}.env", canonical, issues)
            effective = None
        else:
            value, declared = _check_env_mapping(step_env, rel, f"{step_scope}.env", canonical, issues)
            if declared:
                env_declared[0] = True
            effective = value if declared else inherited_env
        uses = step.get("uses")
        raw_with = step.get("with", _MISSING)
        with_raw = _normalize_with(raw_with, rel, step_scope, issues)
        if with_raw is None:
            with_raw = {}
        elif raw_with is _MISSING:
            with_raw = _MISSING

        def dynamic_repository_relevant(repository: object, container: dict) -> bool:
            if _contains_llama(repository):
                return True
            return _llama_pin_ref(container)

        def report_dynamic_repository(repository: object, container: dict) -> None:
            if dynamic_repository_relevant(repository, container):
                if isinstance(repository, str) and "${{" in repository:
                    issues.append(f"{rel}: {step_scope}.with.repository uses an expression; "
                                  "a llama.cpp declaration needs a literal repository")
                else:
                    issues.append(f"{rel}: {step_scope}.with.repository must be a literal "
                                  "repository string for a llama.cpp declaration")

        is_checkout = (isinstance(uses, str)
                       and uses.strip().lower().split("@", 1)[0] == "actions/checkout")
        if not is_checkout:
            if isinstance(with_raw, dict) and ("repository" in with_raw or _llama_pin_ref(with_raw)):
                declares_llama = _llama_pin_ref(with_raw)
                if "repository" in with_raw:
                    repository = with_raw["repository"]
                    if not isinstance(repository, str) or "${{" in repository:
                        if dynamic_repository_relevant(repository, with_raw):
                            declares_llama = True
                            report_dynamic_repository(repository, with_raw)
                    elif _llama_repository_kind(repository) != "other":
                        declares_llama = True
                if declares_llama:
                    checked_flag[0] = True
                    issues.append(
                        f"{rel}: {step_scope}: llama.cpp declaration is used with unsupported or "
                        f"dynamic action uses {uses!r}; use a literal actions/checkout step")
            continue
        if with_raw is _MISSING:
            with_ = {}
        else:
            with_ = with_raw
        if "repository" in with_:
            repository = with_["repository"]
            if not isinstance(repository, str) or "${{" in repository:
                report_dynamic_repository(repository, with_)
                continue
            repo_kind = _llama_repository_kind(repository)
            if repo_kind == "other":
                continue
            checked_flag[0] = True
            if repo_kind == "unsupported":
                issues.append(f"{rel}: {step_scope}: unsupported llama.cpp repository form {repository!r} for pin check")
                continue
        else:
            if not _llama_pin_ref(with_):
                continue
            checked_flag[0] = True
        if "ref" not in with_:
            issues.append(f"{rel}: {step_scope}: llama.cpp checkout has no ref; expected the pinned commit")
            continue
        ref = with_["ref"]
        if not isinstance(ref, str) or not ref.strip():
            issues.append(f"{rel}: {step_scope}: llama.cpp checkout ref must be a full commit hash or env.LLAMA_CPP_COMMIT")
            continue
        ref_text = ref.strip()
        env_match = re.fullmatch(r"\$\{\{\s*env\.LLAMA_CPP_COMMIT\s*\}\}", ref_text)
        if env_match:
            if effective is None:
                issues.append(f"{rel}: {step_scope}: llama.cpp checkout uses env.LLAMA_CPP_COMMIT without a full-hash definition")
                continue
            ref_value = effective
        elif _is_full_hash(ref_text):
            ref_value = ref_text.lower()
        else:
            issues.append(f"{rel}: {step_scope}: llama.cpp checkout uses unsupported ref {ref_text!r}; "
                          "use a full 40-hex commit or ${{ env.LLAMA_CPP_COMMIT }}")
            continue
        if canonical is not None and ref_value != canonical:
            issues.append(f"{rel}: {step_scope}: llama.cpp checkout ref {ref_value} does not match "
                          f"setup.py LLAMA_CPP_COMMIT {canonical}")


def _workflow_pins(repo: Path, canonical: str | None) -> tuple[list[str], list[str]]:
    issues: list[str] = []
    checked: list[str] = []
    for path in _yaml_files(repo, issues):
        rel = path.relative_to(repo).as_posix()
        data = _load_yaml(path, rel, issues)
        if data is _YAML_ERROR:
            continue
        if not isinstance(data, dict):
            issues.append(f"{rel}: workflow/action document must be a mapping for pin checks")
            continue
        if not data:
            issues.append(f"{rel}: empty workflow/action document for pin checks")
            continue
        is_workflow = rel.startswith(".github/workflows/")
        if is_workflow and (not isinstance(data.get("jobs"), dict) or not data.get("jobs")):
            issues.append(f"{rel}: workflow must declare a non-empty jobs mapping for pin checks")
        if not is_workflow and (not isinstance(data.get("runs"), dict) or not data.get("runs")):
            issues.append(f"{rel}: action must declare a non-empty runs mapping for pin checks")
        checked_flag = [False]
        env_declared = [False]
        top_value, top_declared = _check_env_mapping(
            data.get("env", _MISSING), rel, "env", canonical, issues)
        if top_declared:
            env_declared[0] = True
        top_env = top_value if top_declared else None
        runs_raw = data.get("runs", _MISSING)
        if runs_raw is not _MISSING:
            if not isinstance(runs_raw, dict):
                issues.append(f"{rel}: runs must be a mapping for pin checks")
            else:
                _check_steps(runs_raw.get("steps", _MISSING), rel, "runs.steps", top_env, canonical,
                             issues, checked_flag, env_declared)
        jobs_raw = data.get("jobs", _MISSING)
        if jobs_raw is not _MISSING and not isinstance(jobs_raw, dict):
            issues.append(f"{rel}: jobs must be a mapping for pin checks")
            jobs = {}
        else:
            jobs = jobs_raw if isinstance(jobs_raw, dict) else {}
        if isinstance(jobs, dict):
            for job_name, job in jobs.items():
                if not isinstance(job, dict):
                    issues.append(f"{rel}: jobs.{job_name} must be a mapping for pin checks")
                    continue
                if not job:
                    issues.append(f"{rel}: jobs.{job_name} must not be empty for pin checks")
                    continue
                if not (isinstance(job.get("uses"), str) and job.get("uses")):
                    if not isinstance(job.get("steps"), list) or not job.get("steps"):
                        issues.append(
                            f"{rel}: jobs.{job_name} must declare non-empty steps or uses for pin checks")
                job_scope = f"jobs.{job_name}"
                job_with_raw = job.get("with", _MISSING)
                if job_with_raw is not _MISSING:
                    job_with = _normalize_with(job_with_raw, rel, job_scope, issues)
                    if job_with is not None and (
                            _contains_llama(job_with.get("repository", _MISSING))
                            or _llama_pin_ref({"ref": job_with.get("ref", _MISSING)})
                            or (isinstance(job_with.get("repository"), str)
                                and _llama_repository_kind(job_with["repository"]) != "other")):
                        checked_flag[0] = True
                        issues.append(
                            f"{rel}: {job_scope}.with declares llama.cpp inputs; job-level "
                            "reusable-workflow pins cannot be verified, use literal checkout steps")
                job_env = job.get("env", _MISSING)
                if job_env is _MISSING:
                    effective = top_env
                elif not isinstance(job_env, dict):
                    _check_env_mapping(job_env, rel, f"{job_scope}.env", canonical, issues)
                    effective = None
                else:
                    job_value, job_declared = _check_env_mapping(
                        job_env, rel, f"{job_scope}.env", canonical, issues)
                    if job_declared:
                        env_declared[0] = True
                    effective = job_value if job_declared else top_env
                _check_steps(job.get("steps", _MISSING), rel, f"{job_scope}.steps", effective,
                             canonical, issues, checked_flag, env_declared)
        if checked_flag[0] or env_declared[0]:
            checked.append(rel)
    return checked, issues


def pin_report(repo: Path) -> PinReport:
    """Check consistency of llama.cpp pins at their declared sites."""
    issues: list[str] = []
    checked: list[str] = []
    setup_path = repo / "setup.py"
    canonical: str | None = None
    if setup_path.is_file():
        if _has_symlink_component(repo, setup_path):
            issues.append("setup.py: is a symlink; refusing to read it for pin checks")
        else:
            try:
                canonical, setup_issues = _setup_pins(setup_path, "setup.py")
            except Exception as exc:  # fail closed on unexpected analysis errors
                canonical = None
                setup_issues = [f"setup.py: pin analysis failed ({exc.__class__.__name__})"]
            issues.extend(setup_issues)
            if canonical is not None:
                checked.append("setup.py")
    else:
        issues.append("setup.py: missing; cannot determine the llama.cpp pin")

    try:
        cmake_checked, _, cmake_issues = _cmake_pins(repo, canonical)
    except RecursionError:
        cmake_checked = []
        cmake_issues = ["CMakeLists.txt: CMake pin analysis exceeded the recursion limit"]
    issues.extend(cmake_issues)
    checked.extend(cmake_checked)

    version_checked, version_issues = _version_pin(repo, canonical)
    issues.extend(version_issues)
    if version_checked:
        checked.append("third_party/ggml/VERSION.txt")

    workflow_checked, workflow_issues = _workflow_pins(repo, canonical)
    issues.extend(workflow_issues)
    checked.extend(workflow_checked)

    return PinReport(canonical or "", tuple(_unique(checked)), tuple(_unique(issues)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="configured CMake build directory")
    parser.add_argument("--repo", type=Path, help="source directory (default: CMAKE_HOME_DIRECTORY)")
    parser.add_argument("--require", action="append", default=[], metavar="TEST",
                        help="require a test registration and its runtime prerequisites; repeatable")
    parser.add_argument("--require-feature", action="append", default=[], metavar="FEATURE",
                        help=f"require a feature: {', '.join(sorted(FEATURES))}; repeatable")
    parser.add_argument("--check-pins", action="store_true",
                        help="also check declared llama.cpp pins in setup, CMake, VERSION.txt and workflows")
    parser.add_argument("--strict", action="store_true", help="fail for discovered tests absent from TEST_SPECS")
    args = parser.parse_args(argv)
    try:
        ctx = load_context(args.build, args.repo)
        discovery = discover_tests(args.build)
    except InventoryError as exc:
        print(f"ctest inventory: {exc}", file=sys.stderr)
        return 2
    report = evaluate(ctx, discovery, args.require, args.require_feature, args.strict)
    print(f"ctest inventory: discovered={len(report.discovered)} expected={len(report.expected)} "
          f"missing={len(report.missing)} unlisted={len(report.unlisted)} notes={len(report.notes)}")
    for note in report.notes:
        print(f"note: {note}")
    for name in report.missing:
        print(f"FAIL: missing CTest registration {name}; restore add_test(NAME {name} ...) or deliberately update TEST_SPECS",
              file=sys.stderr)
    if args.strict:
        for name in report.unlisted:
            print(f"FAIL: unlisted CTest registration {name}; add an explicit TestSpec or do not use --strict",
                  file=sys.stderr)
    for error in report.errors:
        print(f"FAIL: {error}", file=sys.stderr)

    pin_ok = True
    if args.check_pins:
        pins = pin_report(ctx.repo)
        if pins.commit:
            print(f"llama.cpp pin: {pins.commit} checked in {len(pins.checked)} files")
        for issue in pins.issues:
            print(f"FAIL: {issue}", file=sys.stderr)
        pin_ok = not pins.issues and bool(pins.commit)
    return 0 if report.ok and pin_ok else 1


if __name__ == "__main__":
    sys.exit(main())

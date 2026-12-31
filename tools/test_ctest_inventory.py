"""Focused tests for tools/ctest_inventory.py; no GPU or network is used.

Run the fast tests:
    python -m unittest tools.test_ctest_inventory -v

Also run real configure regression tests (CMake and a C++ compiler required):
    STRATA_CTEST_INVENTORY_INTEGRATION=1 python -m unittest tools.test_ctest_inventory -v
"""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctest_inventory as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PUBLIC_ROOT_NAMES = {
    ".gitattributes", ".github", ".gitignore", "CHANGELOG.md", "CMakeLists.txt", "CONTRIBUTING.md",
    "LICENSE", "README.ja.md", "README.md", "START-ABYSS.bat", "VERSION", "abyss.py", "abyss.sh",
    "bench", "chat.py", "cmake", "data", "docs", "include", "ops", "ref", "serve", "setup-deepseek.bat",
    "setup-deepseek.sh", "setup.py", "setup.sh", "src", "tests", "third_party", "tools",
}
IGNORED_NAMES = {".git", ".venv", "pack", "models", "packs", "mtp", "logs", "old-configs",
                 "engine", "dist", ".pytest_cache", "__pycache__", ".swe-agent-team",
                 "build-vision", "build-release"}
ROOT_IGNORED_PREFIXES = ("build", "run-", "strata-", ".abyss-gpu-tune-")


def copy_repository(source: Path, destination: Path) -> None:
    source = Path(source)
    destination = Path(destination)

    def ignore(directory: str, names: list[str]) -> set[str]:
        relative_dir = Path(directory).relative_to(source)
        ignored = set()
        for name in names:
            relative = (relative_dir / name).as_posix()
            path = source / relative
            if path.is_symlink():
                ignored.add(name)
            elif relative_dir == Path(".") and name not in PUBLIC_ROOT_NAMES:
                ignored.add(name)
            elif relative_dir == Path(".") and any(name.startswith(prefix) for prefix in ROOT_IGNORED_PREFIXES):
                ignored.add(name)
            elif name.startswith(".") and relative_dir != Path("."):
                ignored.add(name)
            elif name in IGNORED_NAMES or (
                    relative_dir != Path(".") and any(name.startswith(prefix) for prefix in ROOT_IGNORED_PREFIXES)
                    and (name == "build" or name.startswith(("build-", "run-", "strata-", ".abyss-gpu-tune-")))):
                ignored.add(name)
            elif relative_dir == Path("bench") and path.is_file():
                ignored.add(name)
            elif name in {"credentials.json"} or name.startswith("credentials.") or name.startswith("local-private"):
                ignored.add(name)
            elif name.endswith((".pyc", ".log", ".pid", ".server.log", ".nsys-rep", ".sqlite",
                                ".npz", ".occ1", ".done")):
                ignored.add(name)
            elif relative == "third_party/llama.cpp" or relative.startswith("third_party/llama.cpp/"):
                ignored.add(name)
            elif relative == "third_party/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d.zip":
                ignored.add(name)
            elif relative_dir == Path("bench") and (
                name.startswith("tiny-") and name.endswith(".gguf")
                or name.startswith("wide-") and name.endswith(".gguf")
            ):
                ignored.add(name)
            elif relative_dir == Path("third_party") and name.endswith(".zip"):
                ignored.add(name)
            elif relative_dir == Path("bench/micro") and name.endswith((".exe", ".obj", ".bin", ".dll", ".txt")):
                ignored.add(name)
        return ignored

    shutil.copytree(source, destination, ignore=ignore)
NO_LLAMA_WORKFLOW = (
    "jobs:\n"
    "  noop:\n"
    "    runs-on: ubuntu-latest\n"
    "    steps:\n"
    "      - run: echo ok\n"
)
PUBLIC_CPU_TESTS = frozenset({
    "logpos_writer_test",
    "spec_sampling_test",
    "expert_helper_price_test",
    "request_seed_test",
    "page_file_growth_test",
    "gguf_reader_test",
    "suffix_drafter_test",
    "controller_test",
    "draft_policy_test",
    "conv_cache_test",
    "conv_slots_test",
    "expert_multi_test",
    "own_dot_test",
    "own_dot_test_portable",
    "expert_parity",
    "pool_test",
    "pool_stress",
    "direct_file_async_test",
})
MANUAL_TARGETS = frozenset({
    "peer_probe",
    "iq_parity",
    "q8_dense_parity",
    "hit_cpu_order_parity",
    "native_expert_parity",
    "hip_ple_iq4",
})


def discovered(names=()):
    return C.Discovery(tuple(C.DiscoveredTest(name) for name in sorted(names)))


def context(repo, tests="ON"):
    return C.BuildContext(
        repo=repo,
        build=repo / "build",
        cache={
            "STRATA_BUILD_TESTS": tests,
            "STRATA_ENABLE_CUDA": "OFF",
            "STRATA_ENABLE_HIP": "OFF",
            "STRATA_NATIVE_EXPERTS": "ON",
            "STRATA_GGML": "OFF",
            "STRATA_MMQ": "ON",
            "STRATA_PREFILL_MMQ": "OFF",
            "STRATA_ORACLE_SOURCE_DIR": "",
            "STRATA_ORACLE_BUILD_DIR": "",
            "STRATA_PYTHON3": "",
        },
        system_name="Linux",
        processor="x86_64",
    )


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctest-inventory-unit-")
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)

    def test_deleted_public_cpu_registration_is_missing(self):
        ctx = context(self.repo)
        report = C.evaluate(ctx, discovered(PUBLIC_CPU_TESTS - {"pool_stress"}))
        self.assertEqual(report.missing, ("pool_stress",))
        self.assertFalse(report.ok)

        complete = C.evaluate(ctx, discovered(PUBLIC_CPU_TESTS))
        self.assertEqual(set(complete.expected), PUBLIC_CPU_TESTS)
        self.assertEqual(complete.missing, ())
        self.assertTrue(complete.ok, complete.errors)

    def test_hip_prompt_attn_amd_registration_is_listed(self):
        ctx = context(self.repo)
        ctx.cache["STRATA_ENABLE_HIP"] = "ON"
        source = self.repo / "tests/hip/prompt_attn_amd.cpp"
        source.parent.mkdir(parents=True)
        source.write_text("// inventory fixture\n", encoding="utf-8")
        expected = {spec.name for spec in C.automatic_specs(ctx)}
        report = C.evaluate(ctx, discovered(expected | {"hip_prompt_attn_amd"}), strict=True)
        self.assertIn("hip_prompt_attn_amd", report.expected)
        self.assertNotIn("hip_prompt_attn_amd", report.unlisted)
        self.assertTrue(report.ok, report.errors)

    def test_every_literal_cmake_registration_has_a_spec(self):
        cmake = (REPO / "CMakeLists.txt").read_text(encoding="utf-8-sig")
        names = set(re.findall(r"\badd_test\s*\(\s*NAME\s+([A-Za-z0-9_+-]+)", cmake, re.IGNORECASE))
        self.assertEqual(sorted(names - C.SPECS_BY_NAME.keys()), [])

    def test_tests_off_build_has_no_cpu_expectations(self):
        ctx = context(self.repo, tests="OFF")
        report = C.evaluate(ctx, discovered())
        self.assertEqual(report.expected, ())
        self.assertEqual(report.missing, ())
        self.assertTrue(report.ok)
        self.assertIn("STRATA_BUILD_TESTS=OFF", "\n".join(report.notes))

        required = C.evaluate(ctx, discovered(), required_tests=("pool_stress",))
        self.assertFalse(required.ok)
        self.assertIn("-DSTRATA_BUILD_TESTS=ON", "\n".join(required.errors))

    def test_optional_public_source_and_fixture_absences_are_notes(self):
        report = C.evaluate(context(self.repo), discovered(PUBLIC_CPU_TESTS))
        notes = "\n".join(report.notes)
        self.assertTrue(report.ok, report.errors)
        self.assertIn("tests/CMakeLists.txt", notes)
        self.assertIn("bench/micro", notes)
        self.assertIn("pack/full/experts.bin", notes)

    def test_require_expert_arena_load_checks_pack_prerequisite(self):
        ctx = context(self.repo)
        ctx.cache["STRATA_ENABLE_CUDA"] = "ON"
        report = C.evaluate(ctx, discovered({"expert_arena_load"}),
                            required_tests=("expert_arena_load",))
        self.assertFalse(report.ok)
        detail = "\n".join(error for error in report.errors if "expert_arena_load" in error)
        self.assertIn("pack/full/experts.bin is absent", detail)

    def test_explicit_pack_feature_requires_the_external_fixture(self):
        report = C.evaluate(context(self.repo), discovered(PUBLIC_CPU_TESTS),
                            required_features=("pack-fixtures",))
        self.assertFalse(report.ok)
        self.assertIn("pack-fixtures", "\n".join(report.errors))
        self.assertIn("pack/full/experts.bin", "\n".join(report.errors))

    def test_explicit_unavailable_oracle_error_is_actionable(self):
        report = C.evaluate(context(self.repo, tests="OFF"), discovered(),
                            required_features=("cuda-oracle",))
        self.assertFalse(report.ok)
        errors = "\n".join(report.errors)
        for text in ("STRATA_ENABLE_CUDA=ON", "STRATA_ORACLE_SOURCE_DIR",
                     "STRATA_ORACLE_BUILD_DIR", "bench/micro", "full source checkout"):
            self.assertIn(text, errors)

    def test_ggml_oracle_registrations_are_conditional(self):
        ctx = context(self.repo)
        ctx.cache["STRATA_GGML"] = "ON"
        expected = PUBLIC_CPU_TESTS | {
            "native_split_test", "native_rows_exact_test", "lane_q81_test", "nc_lane_test",
        }
        report = C.evaluate(ctx, discovered(expected))
        self.assertEqual(set(report.expected), expected)
        self.assertTrue(report.ok, report.errors)
        required = C.evaluate(ctx, discovered(expected), required_features=("ggml-oracle",))
        self.assertTrue(required.ok, required.errors)

    def test_explicit_full_source_features_are_actionable(self):
        for feature, needle in (("tests-cmake", "tests/CMakeLists.txt"),
                                ("micro", "bench/micro"),
                                ("ggml-oracle", "STRATA_GGML=ON")):
            with self.subTest(feature=feature):
                report = C.evaluate(context(self.repo), discovered(PUBLIC_CPU_TESTS),
                                    required_features=(feature,))
                self.assertFalse(report.ok)
                self.assertIn(needle, "\n".join(report.errors))

    def test_hipblaslt_uses_cmake_target_availability(self):
        ctx = context(self.repo)
        ctx.cache["hipblaslt_DIR"] = "/opt/rocm/lib/cmake/hipblaslt"
        ctx.cache["STRATA_HIPBLASLT_AVAILABLE"] = "OFF"
        self.assertIn("STRATA_HIPBLASLT_AVAILABLE=OFF", C.condition_missing(ctx, "hipblaslt") or "")
        ctx.cache["STRATA_HIPBLASLT_AVAILABLE"] = "ON"
        self.assertIsNone(C.condition_missing(ctx, "hipblaslt"))

    def test_hipblaslt_tuning_prerequisite(self):
        ctx = context(self.repo)
        original = os.environ.pop("STRATA_HIPBLASLT_TUNING", None)
        self.addCleanup(lambda: os.environ.__setitem__("STRATA_HIPBLASLT_TUNING", original)
                        if original is not None else os.environ.pop("STRATA_HIPBLASLT_TUNING", None))
        self.assertIn("STRATA_HIPBLASLT_TUNING is unset", C.runtime_missing(ctx, "hipblaslt-tuning") or "")
        os.environ["STRATA_HIPBLASLT_TUNING"] = ""
        self.assertIn("is empty", C.runtime_missing(ctx, "hipblaslt-tuning") or "")
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-tuning-") as tmp:
            root = Path(tmp)
            missing = root / "missing.txt"
            os.environ["STRATA_HIPBLASLT_TUNING"] = str(missing)
            self.assertIn("path does not exist", C.runtime_missing(ctx, "hipblaslt-tuning") or "")
            valid_text = (
                "# comment\n"
                "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                "bf16 48 2560 96 4096 541\n"
                "f16 512 2560 512 4096 542\n")
            valid = root / "valid.txt"
            valid.write_text(valid_text, encoding="utf-8")
            os.environ["STRATA_HIPBLASLT_TUNING"] = str(valid)
            self.assertIsNone(C.runtime_missing(ctx, "hipblaslt-tuning"))
            relative = ctx.build / "relative-tuning.txt"
            relative.parent.mkdir(parents=True, exist_ok=True)
            relative.write_text(valid_text, encoding="utf-8")
            os.environ["STRATA_HIPBLASLT_TUNING"] = "relative-tuning.txt"
            self.assertIsNone(C.runtime_missing(ctx, "hipblaslt-tuning"))
            os.environ["STRATA_HIPBLASLT_TUNING"] = f"{valid}:{valid}"
            self.assertIn("colon-separated", C.runtime_missing(ctx, "hipblaslt-tuning") or "")
            os.environ["STRATA_HIPBLASLT_TUNING"] = r"C:\missing.txt"
            self.assertIn("path does not exist", C.runtime_missing(ctx, "hipblaslt-tuning") or "")
            cases = {
                "header_only": ("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n", "lacks the focused"),
                "inline_comment": ("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                                   "bf16 48 2560 96 4096 541 # inline\n"
                                   "f16 512 2560 512 4096 542\n", "invalid row"),
                "underscore": ("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                               "bf16 48 2560 96 4_096 541\n"
                               "f16 512 2560 512 4096 542\n", "non-integer row"),
                "bad_type": ("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                             "f32 48 2560 96 4096 541\n", "invalid row"),
                "bad_value": ("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                              "bf16 48 2560 32 4096 541\n", "invalid row value"),
                "duplicate": ("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                              "bf16 48 2560 96 4096 541\n"
                              "bf16 48 2560 96 4096 542\n"
                              "f16 512 2560 512 4096 543\n", "duplicate row key"),
                "bad_header": ("not a tuning header\n", "invalid header"),
                "out_of_range": ("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                                 "bf16 48 2560 96 4096 999999999999999999999999\n"
                                 "f16 512 2560 512 4096 542\n", "out-of-range row integer"),
                "huge_digits": ("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                                f"bf16 48 2560 96 4096 {'9' * 5000}\n"
                                "f16 512 2560 512 4096 542\n", "out-of-range row integer"),
                "huge_header": (f"STRATA_HIPBLASLT_TUNING_V1 gfx1100 {'9' * 5000}\n"
                                "bf16 48 2560 96 4096 541\n"
                                "f16 512 2560 512 4096 542\n", "out-of-range header version"),
                "empty": ("# comment only\n", "table is empty"),
                "line_numbers": ("# comment line 1\n"
                                 "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                                 "# row follows\n"
                                 "f32 48 2560 96 4096 541\n", ":4"),
            }
            for label, (text, needle) in cases.items():
                with self.subTest(label=label):
                    table = root / f"{label}.txt"
                    table.write_text(text, encoding="utf-8")
                    os.environ["STRATA_HIPBLASLT_TUNING"] = str(table)
                    reason = C.runtime_missing(ctx, "hipblaslt-tuning") or ""
                    self.assertIn(needle, reason)

    def test_ple_parity_prerequisites(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-ple-") as tmp:
            repo = Path(tmp)
            micro = repo / "bench/micro"
            micro.mkdir(parents=True)
            (micro / "ple_in.bin").write_bytes(b"in")
            (micro / "ple_out.bin").write_bytes(b"out")
            ctx = context(repo)
            original = os.environ.pop("STRATA_PLE_GGUF", None)
            self.addCleanup(lambda: os.environ.__setitem__("STRATA_PLE_GGUF", original)
                            if original is not None else os.environ.pop("STRATA_PLE_GGUF", None))
            self.assertIsNone(C.runtime_missing(ctx, "ple-fixtures"))
            self.assertIn("PLE GGUF is absent", C.runtime_missing(ctx, "ple-gguf") or "")
            self.assertIn("pack/full/dense.bin is absent", C.runtime_missing(ctx, "ple-dense-pack") or "")
            model = repo / "model.gguf"
            model.write_bytes(b"gguf")
            os.environ["STRATA_PLE_GGUF"] = "model.gguf"
            self.assertIsNone(C.runtime_missing(ctx, "ple-gguf"))
            os.environ["STRATA_PLE_GGUF"] = ""
            self.assertIn("PLE GGUF is absent", C.runtime_missing(ctx, "ple-gguf") or "")
            os.environ["STRATA_PLE_GGUF"] = str(model)
            self.assertIsNone(C.runtime_missing(ctx, "ple-gguf"))
            ctx_empty_dir = context(repo)
            ctx_empty_dir.cache["STRATA_PLE_FIXTURE_DIR"] = ""
            self.assertIn("STRATA_PLE_FIXTURE_DIR is empty",
                          C.runtime_missing(ctx_empty_dir, "ple-fixtures") or "")
            ctx_relative_dir = context(repo)
            ctx_relative_dir.cache["STRATA_PLE_FIXTURE_DIR"] = "bench/micro"
            self.assertIsNone(C.runtime_missing(ctx_relative_dir, "ple-fixtures"))
            pack = repo / "pack/full/dense.bin"
            ctx_gpu = context(repo)
            ctx_gpu.cache["STRATA_ENABLE_CUDA"] = "ON"
            ctx_gpu.cache["STRATA_MMQ"] = "ON"
            os.environ.pop("STRATA_PLE_GGUF", None)
            report = C.evaluate(ctx_gpu, discovered(()), required_tests=("ple_parity",))
            detail = "\n".join(error for error in report.errors if "ple_parity" in error)
            self.assertIn("PLE GGUF is absent", detail)
            self.assertIn("pack/full/dense.bin is absent", detail)
            os.environ["STRATA_PLE_GGUF"] = str(model)
            pack.parent.mkdir(parents=True)
            pack.write_bytes(b"dense")
            self.assertIsNone(C.runtime_missing(ctx, "ple-gguf"))
            self.assertIsNone(C.runtime_missing(ctx, "ple-dense-pack"))
            report = C.evaluate(ctx_gpu, discovered({"ple_parity"}), required_tests=("ple_parity",))
            self.assertNotIn("ple_parity", "\n".join(report.errors))

    def test_micro_feature_filters_inapplicable_backend_specs(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-micro-hip-") as tmp:
            repo = Path(tmp)
            micro = repo / "bench/micro"
            micro.mkdir(parents=True)
            for name in ("native_mmvq_multi.cpp", "graph_registry_test.cu", "pinned_capture.cu"):
                (micro / name).write_text("// synthetic\n", encoding="utf-8")
            ctx = context(repo)
            ctx.cache["STRATA_ENABLE_CUDA"] = "OFF"
            ctx.cache["STRATA_ENABLE_HIP"] = "ON"
            ctx.cache["STRATA_MMQ"] = "ON"
            ctx.cache["STRATA_PREFILL_MMQ"] = "ON"
            expected = {spec.name for spec in C.automatic_specs(ctx)}
            self.assertIn("native_mmvq_multi", expected)
            self.assertIn("graph_registry_test", expected)
            self.assertNotIn("pinned_capture", expected)
            report = C.evaluate(ctx, discovered(expected), required_features=("micro",))
            self.assertNotIn("pinned_capture", "\n".join(report.errors))
            self.assertNotIn("STRATA_ENABLE_CUDA=OFF", "\n".join(report.errors))
            self.assertEqual(report.errors, ())

    def test_manual_binaries_are_not_ctest_expectations(self):
        registered = {spec.name for spec in C.TEST_SPECS}
        self.assertEqual(registered & MANUAL_TARGETS, frozenset())

    def test_expert_synthetic_source_expectation_detects_deletion(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-expert-synth-") as tmp:
            repo = Path(tmp)
            (repo / "CMakeLists.txt").write_text(
                "add_test(NAME expert_synthetic_test COMMAND expert_synthetic_test)\n", encoding="utf-8")
            source = repo / "src/kernels/cpu/expert_synthetic_test.cpp"
            source.parent.mkdir(parents=True)
            source.write_text("int main() { return 0; }\n", encoding="utf-8")
            expected = set(PUBLIC_CPU_TESTS) | {"expert_synthetic_test"}
            report = C.evaluate(context(repo), discovered(expected), strict=True)
            self.assertIn("expert_synthetic_test", report.expected)
            self.assertEqual(report.errors, ())
            self.assertTrue(report.ok, report.errors)
            (repo / "CMakeLists.txt").write_text("", encoding="utf-8")
            report = C.evaluate(context(repo), discovered(PUBLIC_CPU_TESTS), strict=True)
            self.assertIn("expert_synthetic_test", report.expected)
            self.assertIn("expert_synthetic_test", report.missing)
            self.assertFalse(report.ok)

    def test_required_missing_multi_spec_uses_closest_spec_reasons(self):
        ctx = context(self.repo)
        ctx.cache["STRATA_ENABLE_CUDA"] = "ON"
        ctx.cache["STRATA_MMQ"] = "ON"
        report = C.evaluate(ctx, discovered(PUBLIC_CPU_TESTS), required_tests=("moe_own_test",))
        detail = "\n".join(error for error in report.errors if "moe_own_test" in error)
        self.assertNotIn("STRATA_ENABLE_HIP=OFF", detail)
        self.assertNotIn("no-mmq", detail)

    def test_generator_platform_overrides_processor_for_x86_condition(self):
        base = context(self.repo)
        ctx = C.BuildContext(base.repo, base.build, base.cache, base.system_name, "amd64")
        ctx.cache["CMAKE_GENERATOR_PLATFORM"] = "ARM64"
        self.assertIn("not x86", C.condition_missing(ctx, "x86") or "")
        ctx.cache["CMAKE_GENERATOR_PLATFORM"] = "x64"
        self.assertIsNone(C.condition_missing(ctx, "x86"))
        del ctx.cache["CMAKE_GENERATOR_PLATFORM"]
        self.assertIsNone(C.condition_missing(ctx, "x86"))

    def test_micro_feature_empty_and_partial_directories_fail(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-micro-empty-") as tmp:
            repo = Path(tmp)
            (repo / "bench/micro").mkdir(parents=True)
            ctx = context(repo)
            ctx.cache["STRATA_ENABLE_CUDA"] = "ON"
            expected = {spec.name for spec in C.automatic_specs(ctx)}
            report = C.evaluate(ctx, discovered(expected), required_features=("micro",))
            self.assertFalse(report.ok)
            errors = "\n".join(report.errors)
            self.assertIn("native_mmvq_multi.cpp", errors)
            self.assertIn("graph_registry_test.cu", errors)
            self.assertIn("pinned_capture.cu", errors)
            (repo / "bench/micro/native_mmvq_multi.cpp").write_text("//\n")
            report = C.evaluate(ctx, discovered(expected), required_features=("micro",))
            errors = "\n".join(report.errors)
            self.assertIn("graph_registry_test.cu", errors)
            self.assertIn("pinned_capture.cu", errors)

    def test_hermetic_copy_excludes_symlinks_and_local_only_files(self):
        source = Path(tempfile.mkdtemp(prefix="ctest-inventory-copy-local-source-"))
        destination_root = Path(tempfile.mkdtemp(prefix="ctest-inventory-copy-local-destination-"))
        outside = Path(tempfile.mkdtemp(prefix="ctest-inventory-copy-outside-"))
        destination = destination_root / "copy"
        self.addCleanup(shutil.rmtree, source, True)
        self.addCleanup(shutil.rmtree, destination_root, True)
        self.addCleanup(shutil.rmtree, outside, True)
        (source / "CMakeLists.txt").write_text("add_test(NAME pool_stress COMMAND pool_stress)\n", encoding="utf-8")
        (outside / "secret.txt").write_text("synthetic secret\n", encoding="utf-8")
        try:
            (source / "innocent-link").symlink_to(outside, target_is_directory=True)
        except OSError:
            pass
        (source / "strata-private.json").write_text('{"synthetic": true}\n', encoding="utf-8")
        (source / "old-configs").mkdir()
        (source / "old-configs/secret.txt").write_text("synthetic\n", encoding="utf-8")
        (source / ".swe-agent-team").mkdir()
        (source / ".swe-agent-team/board.sqlite3").write_text("synthetic\n", encoding="utf-8")
        (source / ".env").write_text("SYNTHETIC_SECRET=1\n", encoding="utf-8")
        (source / "credentials.json").write_text('{"synthetic": true}\n', encoding="utf-8")
        (source / ".claude").mkdir()
        (source / ".claude/settings.local.json").write_text("{\"synthetic\": true}\n", encoding="utf-8")
        (source / "bench").mkdir()
        (source / "bench/local-private.txt").write_text("synthetic\n", encoding="utf-8")
        copy_repository(source, destination)
        self.assertTrue((destination / "CMakeLists.txt").is_file())
        for ignored in ("innocent-link", "strata-private.json", "old-configs", ".swe-agent-team",
                        ".env", "credentials.json", ".claude", "bench/local-private.txt"):
            self.assertFalse((destination / ignored).exists(), ignored)

    def test_hermetic_copy_excludes_fixtures_and_private_worktrees(self):
        source = Path(tempfile.mkdtemp(prefix="ctest-inventory-copy-source-"))
        destination_root = Path(tempfile.mkdtemp(prefix="ctest-inventory-copy-destination-"))
        destination = destination_root / "copy"
        self.addCleanup(shutil.rmtree, source, True)
        self.addCleanup(shutil.rmtree, destination_root, True)
        (source / "CMakeLists.txt").write_text("add_test(NAME pool_stress COMMAND pool_stress)\n", encoding="utf-8")
        (source / ".git/config").parent.mkdir(parents=True)
        (source / ".git/config").write_text("ignored\n", encoding="utf-8")
        (source / "pack/full/experts.bin").parent.mkdir(parents=True)
        (source / "pack/full/experts.bin").write_bytes(b"ignored")
        (source / "third_party/llama.cpp/ggml/include/ggml.h").parent.mkdir(parents=True)
        (source / "third_party/llama.cpp/ggml/include/ggml.h").write_text("ignored\n", encoding="utf-8")
        (source / "bench/tiny-model.gguf").parent.mkdir(parents=True)
        (source / "bench/tiny-model.gguf").write_bytes(b"ignored")
        (source / "bench/wide-model.gguf").write_bytes(b"ignored")
        (source / "build/cache.txt").parent.mkdir(parents=True)
        (source / "build/cache.txt").write_text("ignored\n", encoding="utf-8")
        copy_repository(source, destination)
        self.assertTrue((destination / "CMakeLists.txt").is_file())
        for ignored in (".git", "pack", "third_party/llama.cpp", "bench/tiny-model.gguf",
                        "bench/wide-model.gguf", "build"):
            self.assertFalse((destination / ignored).exists(), ignored)

    def test_strict_require_does_not_whitelist_unknown_registration(self):
        ctx = context(self.repo)
        report = C.evaluate(ctx, discovered(set(PUBLIC_CPU_TESTS) | {"rogue_test"}),
                            required_tests=("rogue_test",), strict=True)
        self.assertIn("rogue_test", report.unlisted)
        self.assertFalse(report.ok)

    def test_oracle_request_enables_ctest_without_file_expert_source(self):
        ctx = context(self.repo, tests="OFF")
        ctx.cache["STRATA_ENABLE_CUDA"] = "ON"
        ctx.cache["STRATA_ORACLE_SOURCE_DIR"] = "/synthetic/llama"
        ctx.cache["STRATA_ORACLE_BUILD_DIR"] = "/synthetic/build"
        self.assertTrue(C.testing_enabled(ctx))

    def test_unreadable_build_metadata_raises_inventory_error(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cache-read-") as tmp:
            build = Path(tmp)
            cache = build / "CMakeCache.txt"
            cache.write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/tmp\n", encoding="utf-8")
            from unittest import mock
            with mock.patch.object(Path, "read_text", side_effect=PermissionError("synthetic")):
                with self.assertRaises(C.InventoryError):
                    C.load_cache(build)
                system = build / "CMakeFiles/3.24/CMakeSystem.cmake"
                system.parent.mkdir(parents=True)
                with mock.patch.object(Path, "read_text", side_effect=PermissionError("synthetic")):
                    with self.assertRaises(C.InventoryError):
                        C.load_context(build, repo=build)

    def test_malformed_backtrace_raises_inventory_error_and_cli_diagnostic(self):
        bad = ('{"tests":[{"name":"x","backtrace":0}],'
               '"backtraceGraph":{"files":[],"nodes":[null]}}')
        with self.assertRaises(C.InventoryError):
            C.parse_discovery(bad)
        for bad_json in (
            '{"tests":[{"name":"x","backtrace":9}],"backtraceGraph":{"files":["a"],"nodes":[{"file":0,"line":1}]}}',
            '{"tests":[{"name":"x","backtrace":"0"}],"backtraceGraph":{"files":["a"],"nodes":[{"file":0,"line":1}]}}',
            '{"tests":[{"name":"x","backtrace":null}],"backtraceGraph":{"files":[],"nodes":[]}}',
            '{"tests":[{"name":"x","backtrace":0}],"backtraceGraph":{"files":["a"],"nodes":[{"file":0,"line":"x"}]}}',
            '{"tests":[{"name":"x","backtrace":0}],"backtraceGraph":{"files":["a"],"nodes":[{"file":0,"line":0}]}}',
        ):
            with self.assertRaises(C.InventoryError):
                C.parse_discovery(bad_json)
        from types import SimpleNamespace
        from unittest import mock
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-bad-ctest-") as tmp:
            ctx = context(Path(tmp))
            failed = SimpleNamespace(returncode=0, stdout=bad, stderr="")
            with mock.patch.object(C, "load_context", return_value=ctx), \
                    mock.patch.object(C.subprocess, "run", return_value=failed):
                rc = C.main([str(ctx.build), "--repo", str(ctx.repo)])
            self.assertEqual(rc, 2)

    def test_ctest_backtrace_is_parsed(self):
        source = str(self.repo / "tests/CMakeLists.txt")
        raw = {
            "tests": [{"name": "model_test", "backtrace": 0}],
            "backtraceGraph": {
                "files": [source],
                "nodes": [{"file": 0, "line": 42, "command": 0}],
                "commands": ["add_test"],
            },
        }
        parsed = C.parse_discovery(json.dumps(raw))
        self.assertEqual(parsed.tests, (C.DiscoveredTest("model_test", source, 42),))



class PinTests(unittest.TestCase):
    CANONICAL = "a" * 40

    def make_repo(self, root: Path, *, setup_commit: str | None = None,
                  zip_literal: bool = False, cmake_commit: str | None = None,
                  version_text: str | None = None, workflow: str | None = None) -> None:
        commit = setup_commit or self.CANONICAL
        (root / "third_party/ggml").mkdir(parents=True, exist_ok=True)
        (root / ".github/workflows").mkdir(parents=True, exist_ok=True)
        if zip_literal:
            zip_line = f'LLAMA_CPP_ZIP = "https://github.com/ggml-org/llama.cpp/archive/{commit}.zip"\n'
        else:
            zip_line = 'LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"\n'
        (root / "setup.py").write_text(
            f'LLAMA_CPP_COMMIT = "{commit}"\n{zip_line}', encoding="utf-8")
        cmake_pin = cmake_commit or commit
        (root / "CMakeLists.txt").write_text(
            "FetchContent_Declare(strata_llamacpp\n"
            "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
            f"  GIT_TAG {cmake_pin}\n"
            "  GIT_SHALLOW FALSE)\n", encoding="utf-8")
        (root / "third_party/ggml/VERSION.txt").write_text(
            (version_text if version_text is not None else f"{commit} Sun Sep 20 16:08:11 2026 +0800") + "\n",
            encoding="utf-8")
        if workflow is None:
            workflow = (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: ggml-org/llama.cpp\n"
                f"          ref: {commit}\n"
            )
        (root / ".github/workflows/tests.yml").write_text(workflow, encoding="utf-8")

    def test_repository_pins_are_consistent(self):
        report = C.pin_report(REPO)
        self.assertEqual(report.issues, ())
        self.assertRegex(report.commit, r"^[0-9a-f]{40}$")
        self.assertTrue({
            "setup.py", "CMakeLists.txt", "third_party/ggml/VERSION.txt",
            ".github/workflows/tests.yml", ".github/workflows/arm-build.yml",
            ".github/workflows/prebuilt.yml", ".github/workflows/windows-build.yml",
        }.issubset(set(report.checked)))

    def test_pin_mismatch_names_the_file_and_both_commits(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-pins-") as tmp:
            repo = Path(tmp)
            other = "b" * 40
            self.make_repo(repo, cmake_commit=other)
            report = C.pin_report(repo)
            self.assertEqual(len(report.issues), 1)
            self.assertIn("CMakeLists.txt:3", report.issues[0])
            self.assertIn(other, report.issues[0])
            self.assertIn(self.CANONICAL, report.issues[0])

    def test_setup_declaration_forms(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            self.assertEqual(C.pin_report(repo).issues, ())

            literal_zip = Path(tmp + "-literal")
            literal_zip.mkdir()
            try:
                self.make_repo(literal_zip, zip_literal=True)
                self.assertEqual(C.pin_report(literal_zip).issues, ())
            finally:
                shutil.rmtree(literal_zip, ignore_errors=True)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-dupe-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_text(
                (repo / "setup.py").read_text(encoding="utf-8")
                + f'LLAMA_CPP_COMMIT = "{"c" * 40}"\n', encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("exactly one declared LLAMA_CPP_COMMIT" in issue for issue in report.issues))

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-expr-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_text(
                'LLAMA_CPP_COMMIT = "a" * 40\n'
                'LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"\n',
                encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("40-hex string literal" in issue for issue in report.issues))

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-zip-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_text(
                f'LLAMA_CPP_COMMIT = "{self.CANONICAL}"\n'
                'LLAMA_CPP_ZIP = "https://github.com/evil/llama.cpp/archive/main.zip"\n',
                encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("LLAMA_CPP_ZIP resolves to" in issue for issue in report.issues))

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-forward-") as tmp:
            repo = Path(tmp)
            canonical = self.CANONICAL
            (repo / "setup.py").write_text(
                'LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"\n'
                f'LLAMA_CPP_COMMIT = "{canonical}"\n', encoding="utf-8")
            self.make_repo(repo)
            (repo / "setup.py").write_text(
                'LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"\n'
                f'LLAMA_CPP_COMMIT = "{canonical}"\n', encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("before its declaration" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-sameline-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            canonical = self.CANONICAL
            (repo / "setup.py").write_text(
                'LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"; '
                f'LLAMA_CPP_COMMIT = "{canonical}"\n', encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("before its declaration" in issue for issue in report.issues), report.issues)
            (repo / "setup.py").write_text(
                f'LLAMA_CPP_COMMIT = "{canonical}"; '
                'LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"\n',
                encoding="utf-8")
            self.assertEqual(C.pin_report(repo).issues, ())
            (repo / "setup.py").write_text(
                'LLAMA_CPP_ZIP: str = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"; '
                f'LLAMA_CPP_COMMIT: str = "{canonical}"\n', encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("before its declaration" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-deepzip-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_text(
                f'LLAMA_CPP_COMMIT = "{self.CANONICAL}"\n'
                'LLAMA_CPP_ZIP = ' + " + ".join(['"x"'] * 2000) + "\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("too deeply nested" in issue for issue in report.issues), report.issues)

        unsupported_forms = {
            "chained": (
                f'LLAMA_CPP_COMMIT = "{self.CANONICAL}"\n'
                f'LLAMA_CPP_ZIP = LLAMA_CPP_ARCHIVE = '
                f'"https://github.com/ggml-org/llama.cpp/archive/{"b" * 40}.zip"\n'
            ),
            "tuple": (
                f'LLAMA_CPP_COMMIT = "{self.CANONICAL}"\n'
                f'LLAMA_CPP_ZIP, EXTRA = '
                f'("https://github.com/ggml-org/llama.cpp/archive/{"b" * 40}.zip", 1)\n'
            ),
            "conditional": (
                f'LLAMA_CPP_COMMIT = "{self.CANONICAL}"\n'
                f'if True:\n'
                f'    LLAMA_CPP_ZIP = "https://github.com/ggml-org/llama.cpp/archive/{"b" * 40}.zip"\n'
            ),
            "walrus": (
                f'LLAMA_CPP_COMMIT = "{self.CANONICAL}"\n'
                f'(LLAMA_CPP_ZIP := "https://github.com/ggml-org/llama.cpp/archive/{"b" * 40}.zip")\n'
            ),
        }
        for label, setup_text in unsupported_forms.items():
            with self.subTest(form=label), tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-form-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                (repo / "setup.py").write_text(setup_text, encoding="utf-8")
                report = C.pin_report(repo)
                self.assertTrue(any("unsupported LLAMA_CPP_ZIP assignment form" in issue
                                    for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-missing-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_text("X = 1\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("missing module-level LLAMA_CPP_COMMIT" in issue for issue in report.issues))
            self.assertTrue(any("missing module-level LLAMA_CPP_ZIP" in issue for issue in report.issues))

    def test_setup_pin_check_does_not_execute_the_file(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-noexec-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_text(
                (repo / "setup.py").read_text(encoding="utf-8")
                + 'raise RuntimeError("must not be executed by the pin check")\n', encoding="utf-8")
            self.assertEqual(C.pin_report(repo).issues, ())

    def test_cmake_declaration_forms(self):
        bad_blocks = {
            "branch_tag": (
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                "  GIT_TAG main)\n", "not a full 40-hex"),
            "dynamic_tag": (
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                "  GIT_TAG ${LLAMA_TAG})\n", "dynamic GIT_TAG"),
            "extra_arg": (
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL} main)\n", "unsupported FetchContent_Declare argument"),
            "two_tags": (
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL}\n"
                f"  GIT_TAG {'b' * 40})\n", "duplicate GIT_TAG"),
            "fork_repo": (
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/evil/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", "is not ggml-org/llama.cpp"),
            "url_download": (
                "FetchContent_Declare(strata_llamacpp\n"
                f"  URL https://github.com/evil/llama.cpp/archive/main.zip)\n",
                "uses URL download"),
            "two_blocks": (
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n"
                "FetchContent_Declare(strata_llamacpp_again\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", "found 2 llama.cpp"),
            "unterminated_invocation": (
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL}\n", "malformed CMake"),
            "unterminated_comment": (
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL}\n"
                "#[[ never closed\n", "malformed CMake"),
            "standalone_paren": (
                "(\n"
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", "malformed CMake"),
        }
        for label, (cmake_text, needle) in bad_blocks.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                (repo / "CMakeLists.txt").write_text(cmake_text, encoding="utf-8")
                report = C.pin_report(repo)
                self.assertTrue(any(needle in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-other-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("FetchContent_Declare(catch2\n"
                         "  GIT_REPOSITORY https://github.com/catchorg/Catch2.git\n"
                         "  GIT_TAG v3.5.0)\n")
            self.assertEqual(C.pin_report(repo).issues, ())

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-keywords-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "CMakeLists.txt").write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL}\n"
                "  GIT_SHALLOW FALSE\n"
                "  GIT_REMOTE_NAME origin\n"
                "  GIT_SUBMODULES_RECURSE FALSE\n"
                "  TLS_CAINFO /tmp/ca.pem\n"
                "  SYSTEM\n"
                "  EXCLUDE_FROM_ALL\n"
                ")\n", encoding="utf-8")
            self.assertEqual(C.pin_report(repo).issues, ())

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-missing-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("no FetchContent_Declare for llama.cpp" in issue for issue in report.issues))

    def test_cmake_bom_prefixed_commands_are_parsed(self):
        canonical = (
            "FetchContent_Declare(strata_llamacpp\n"
            "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
            f"  GIT_TAG {self.CANONICAL})\n")
        evil = (
            "FetchContent_Declare(strata_llamacpp\n"
            "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
            f"  GIT_TAG {'b' * 40})\n")

        def write_bom(path, text):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))

        with self.subTest(command="include"), tempfile.TemporaryDirectory(
                prefix="ctest-inventory-cmake-bom-include-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "CMakeLists.txt").write_text(
                "include(\"cmake/outer.cmake\")\n" + canonical, encoding="utf-8")
            write_bom(repo / "cmake/outer.cmake", "include(\"cmake/hidden.cmake\")\n")
            (repo / "cmake/hidden.cmake").write_text(evil, encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("hidden.cmake" in issue and "does not match" in issue
                                for issue in report.issues), report.issues)

        with self.subTest(command="add_subdirectory"), tempfile.TemporaryDirectory(
                prefix="ctest-inventory-cmake-bom-subdir-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            write_bom(repo / "CMakeLists.txt", "add_subdirectory(sub)\n" + canonical)
            write_bom(repo / "sub/CMakeLists.txt", evil)
            report = C.pin_report(repo)
            self.assertTrue(any("sub/CMakeLists.txt" in issue and "does not match" in issue
                                for issue in report.issues), report.issues)

        with self.subTest(command="declaration"), tempfile.TemporaryDirectory(
                prefix="ctest-inventory-cmake-bom-declaration-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            write_bom(repo / "CMakeLists.txt", evil + canonical)
            report = C.pin_report(repo)
            self.assertTrue(any("found 2 llama.cpp" in issue for issue in report.issues),
                            report.issues)
            self.assertTrue(any("does not match" in issue for issue in report.issues), report.issues)

    def test_setup_and_version_bom_policy(self):
        for label, rel in (("setup", "setup.py"),
                            ("version", "third_party/ggml/VERSION.txt")):
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-bom-pin-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                path = repo / rel
                original = path.read_text(encoding="utf-8")
                path.write_bytes(b"\xef\xbb\xbf" + original.encode("utf-8"))
                self.assertEqual(C.pin_report(repo).issues, ())

                changed = original.replace(self.CANONICAL, "b" * 40)
                self.assertNotEqual(changed, original)
                path.write_bytes(b"\xef\xbb\xbf" + changed.encode("utf-8"))
                report = C.pin_report(repo)
                self.assertTrue(any("does not match" in issue for issue in report.issues),
                                report.issues)

    def test_version_pin_forms(self):
        cases = {
            "empty": ("", "VERSION.txt:1: empty"),
            "invalid": ("not-a-hash\n", "full 40-hex commit hash"),
            "mismatch": (f"{'b' * 40} date\n", "does not match setup.py"),
        }
        for label, (text, needle) in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(prefix="ctest-inventory-version-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, version_text=text.rstrip("\n"))
                report = C.pin_report(repo)
                self.assertTrue(any(needle in issue for issue in report.issues), report.issues)

    def test_version_pin_unreadable_reports_issue(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-version-read-") as tmp:
            repo = Path(tmp)
            path = repo / "third_party/ggml/VERSION.txt"
            path.parent.mkdir(parents=True)
            path.write_text(self.CANONICAL + "\n", encoding="utf-8")
            from unittest import mock
            with mock.patch.object(Path, "read_text", side_effect=PermissionError("synthetic")):
                checked, issues = C._version_pin(repo, self.CANONICAL)
            self.assertTrue(checked)
            self.assertTrue(any("cannot read file" in issue for issue in issues), issues)

    def test_workflow_literal_and_env_pins(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-") as tmp:
            repo = Path(tmp)
            workflow = (
                "env:\n"
                f"  LLAMA_CPP_COMMIT: {self.CANONICAL}\n"
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: ggml-org/llama.cpp\n"
                "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
            )
            self.make_repo(repo, workflow=workflow)
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())
            self.assertIn(".github/workflows/tests.yml", report.checked)

        mismatch = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          repository: ggml-org/llama.cpp\n"
            f"          ref: {'b' * 40}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-mismatch-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=mismatch)
            report = C.pin_report(repo)
            self.assertEqual(len(report.issues), 1)
            self.assertIn("does not match setup.py LLAMA_CPP_COMMIT", report.issues[0])
            self.assertIn("b" * 40, report.issues[0])

        undefined_env = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          repository: ggml-org/llama.cpp\n"
            "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-envmissing-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=undefined_env)
            report = C.pin_report(repo)
            self.assertTrue(any("without a full-hash definition" in issue for issue in report.issues))

        unsupported = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          repository: ggml-org/llama.cpp\n"
            "          ref: ${{ github.sha }}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-refexpr-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=unsupported)
            report = C.pin_report(repo)
            self.assertTrue(any("unsupported ref" in issue for issue in report.issues))

        job_env = (
            "jobs:\n"
            "  build:\n"
            "    env:\n"
            f"      LLAMA_CPP_COMMIT: {self.CANONICAL}\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          repository: https://github.com/ggml-org/llama.cpp\n"
            "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-jobenv-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=job_env)
            self.assertEqual(C.pin_report(repo).issues, ())

        env_mismatch = (
            "env:\n"
            f"  LLAMA_CPP_COMMIT: {'b' * 40}\n"
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          repository: ggml-org/llama.cpp\n"
            "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-envbad-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=env_mismatch)
            report = C.pin_report(repo)
            self.assertTrue(any("env.LLAMA_CPP_COMMIT" in issue and "does not match" in issue
                                for issue in report.issues), report.issues)

    def test_workflow_non_mapping_env_fails_closed(self):
        workflow = (
            "env:\n"
            f"  LLAMA_CPP_COMMIT: {self.CANONICAL}\n"
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        env: ${{ fromJSON('{}') }}\n"
            "        with:\n"
            "          repository: ggml-org/llama.cpp\n"
            "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-envtype-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=workflow)
            report = C.pin_report(repo)
            self.assertTrue(any("must be a literal mapping" in issue for issue in report.issues), report.issues)
            self.assertTrue(any("without a full-hash definition" in issue for issue in report.issues), report.issues)

    def test_workflow_explicit_null_env_and_unhashable_key_fail_closed(self):
        base_workflow = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          repository: ggml-org/llama.cpp\n"
            f"          ref: {self.CANONICAL}\n"
        )
        for label, workflow in {
            "top_null": "env: null\n" + base_workflow,
            "job_null": (
                "jobs:\n"
                "  build:\n"
                "    env: null\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: ggml-org/llama.cpp\n"
                f"          ref: {self.CANONICAL}\n"
            ),
            "step_null": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        env: null\n"
                "        with:\n"
                "          repository: ggml-org/llama.cpp\n"
                f"          ref: {self.CANONICAL}\n"
            ),
        }.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-null-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any("must be a literal mapping" in issue for issue in report.issues),
                                report.issues)

        action_null = (
            "env: null\n"
            "name: fetch\n"
            "runs:\n"
            "  using: composite\n"
            "  steps:\n"
            "    - uses: actions/checkout@v4\n"
            "      with:\n"
            "        repository: ggml-org/llama.cpp\n"
            f"        ref: {self.CANONICAL}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-null-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=NO_LLAMA_WORKFLOW)
            path = repo / ".github/actions/fetch/action.yml"
            path.parent.mkdir(parents=True)
            path.write_text(action_null, encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("must be a literal mapping" in issue for issue in report.issues),
                            report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-key-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow="jobs:\n  ? [a, b]\n  : c\n")
            report = C.pin_report(repo)
            self.assertTrue(any("invalid or unsupported YAML" in issue for issue in report.issues),
                            report.issues)

    def test_workflow_structural_yaml_forms(self):
        flows = {
            "flow_steps": (
                "jobs:\n"
                "  build:\n"
                "    steps: [{uses: actions/checkout@v4, with: {repository: ggml-org/llama.cpp, ref: main}}]\n"
            ),
            "indentless_steps": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "    - uses: actions/checkout@v4\n"
                "      with:\n"
                "        repository: ggml-org/llama.cpp\n"
                "        ref: main\n"
            ),
            "anchored_step": (
                "x: &co\n"
                "  uses: actions/checkout@v4\n"
                "  with:\n"
                "    repository: ggml-org/llama.cpp\n"
                "    ref: main\n"
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - *co\n"
            ),
        }
        for label, workflow in flows.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-yaml-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any("unsupported ref 'main'" in issue for issue in report.issues), report.issues)

        duplicate = (
            "env:\n"
            f"  LLAMA_CPP_COMMIT: {self.CANONICAL}\n"
            f"  LLAMA_CPP_COMMIT: {self.CANONICAL}\n"
            "jobs:\n"
            "  noop:\n"
            "    runs-on: ubuntu-latest\n"
            "    steps:\n"
            "      - run: echo ok\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-dup-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=duplicate)
            report = C.pin_report(repo)
            self.assertTrue(any("invalid or unsupported YAML" in issue for issue in report.issues), report.issues)

        conflicting_merge = (
            "first: &first\n"
            "  repository: evil/llama.cpp\n"
            "  ref: main\n"
            "second: &second\n"
            "  repository: ggml-org/llama.cpp\n"
            f"  ref: {self.CANONICAL}\n"
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          <<: *first\n"
            "          <<: *second\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-merge2-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=conflicting_merge)
            report = C.pin_report(repo)
            self.assertTrue(any("invalid or unsupported YAML" in issue for issue in report.issues),
                            report.issues)

        sequence_merge = (
            "first: &first\n"
            "  LLAMA_CPP_COMMIT: " + "b" * 40 + "\n"
            "second: &second\n"
            "  LLAMA_CPP_COMMIT: " + self.CANONICAL + "\n"
            "env:\n"
            "  <<: [*first, *second]\n"
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          repository: ggml-org/llama.cpp\n"
            "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-merge3-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=sequence_merge)
            report = C.pin_report(repo)
            self.assertTrue(any("invalid or unsupported YAML" in issue for issue in report.issues),
                            report.issues)

        nested_merges = {
            "duplicate_nested": (
                "env:\n"
                "  <<: &base\n"
                "    <<: {LLAMA_CPP_COMMIT: " + "b" * 40 + "}\n"
                "    <<: {LLAMA_CPP_COMMIT: " + self.CANONICAL + "}\n"
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with: {repository: ggml-org/llama.cpp, ref: '${{ env.LLAMA_CPP_COMMIT }}'}\n"
            ),
            "sequence_nested": (
                "env:\n"
                "  <<: &base\n"
                "    <<: [{LLAMA_CPP_COMMIT: " + "b" * 40 + "}, "
                "{LLAMA_CPP_COMMIT: " + self.CANONICAL + "}]\n"
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with: {repository: ggml-org/llama.cpp, ref: '${{ env.LLAMA_CPP_COMMIT }}'}\n"
            ),
            "duplicate_inline_source": (
                "env:\n"
                "  <<: {LLAMA_CPP_COMMIT: " + "b" * 40 + ", LLAMA_CPP_COMMIT: " + self.CANONICAL + "}\n"
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with: {repository: ggml-org/llama.cpp, ref: '${{ env.LLAMA_CPP_COMMIT }}'}\n"
            ),
        }
        for label, workflow in nested_merges.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-merge4-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any("invalid or unsupported YAML" in issue for issue in report.issues),
                                report.issues)

        nested_valid_merge = (
            "x-base: &base\n"
            "  timeout-minutes: 20\n"
            "x-override: &override\n"
            "  <<: *base\n"
            "  timeout-minutes: 30\n"
            "jobs:\n"
            "  build:\n"
            "    <<: *override\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          repository: ggml-org/llama.cpp\n"
            f"          ref: {self.CANONICAL}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-merge-ok-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=nested_valid_merge)
            self.assertEqual(C.pin_report(repo).issues, ())

        for label, bad_workflow in {
            "explicit_timestamp": "x: !!timestamp 2026-99-99\njobs: {}\n",
            "implicit_timestamp": "x: 2026-13-45\njobs: {}\n",
            "bad_int": "x: !!int abc\njobs: {}\n",
            "bad_bool": 'x: !!bool ""\njobs: {}\n',
            "bad_float": 'x: !!float ""\njobs: {}\n',
        }.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-timestamp-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=bad_workflow)
                report = C.pin_report(repo)
                self.assertTrue(any("invalid or unsupported YAML" in issue for issue in report.issues),
                                report.issues)

        invalid = "jobs: [unclosed\n"
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-invalid-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=invalid)
            report = C.pin_report(repo)
            self.assertTrue(any("invalid or unsupported YAML" in issue for issue in report.issues), report.issues)

    def test_workflow_repository_forms_and_merge_override(self):
        forms = (
            ("git://github.com/ggml-org/llama.cpp.git", "does not match setup.py"),
            ("https://www.github.com/ggml-org/llama.cpp.git", "does not match setup.py"),
            ("github.com/ggml-org/llama.cpp", "does not match setup.py"),
            ("git@github.com:ggml-org/llama.cpp", "does not match setup.py"),
            ("https://evil.example/ggml-org/llama.cpp", "unsupported llama.cpp repository form"),
        )
        for repository, needle in forms:
            with self.subTest(repository=repository), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-repo-") as tmp:
                repo = Path(tmp)
                workflow = (
                    "jobs:\n"
                    "  build:\n"
                    "    steps:\n"
                    "      - uses: actions/checkout@v4\n"
                    "        with:\n"
                    f"          repository: {repository}\n"
                    f"          ref: {'b' * 40}\n"
                )
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any(needle in issue for issue in report.issues), report.issues)

        merge_workflow = (
            "x: &base\n"
            f"  LLAMA_CPP_COMMIT: {self.CANONICAL}\n"
            "env:\n"
            "  <<: *base\n"
            f"  LLAMA_CPP_COMMIT: {self.CANONICAL}\n"
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with: {repository: ggml-org/llama.cpp, ref: '${{ env.LLAMA_CPP_COMMIT }}'}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-merge-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=merge_workflow)
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())

    def test_workflow_unsupported_containers_fail_closed(self):
        cases = {
            "steps_mapping": (
                "jobs:\n"
                "  build:\n"
                "    steps: {uses: actions/checkout@v4, with: {repository: ggml-org/llama.cpp, ref: main}}\n"
            ),
            "step_non_mapping": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - not-a-mapping\n"
            ),
            "jobs_not_mapping": "jobs: []\n",
            "job_not_mapping": "jobs:\n  build: [steps]\n",
            "empty_job": "jobs:\n  build: {}\n",
            "empty_steps": "jobs:\n  build:\n    steps: []\n",
            "runs_not_mapping": "runs: []\n",
            "runs_empty_mapping": "name: a\nruns: {}\n",
        }
        for label, workflow in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-shape-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any("for pin checks" in issue for issue in report.issues), report.issues)
                from unittest import mock
                ctx = context(repo)
                with mock.patch.object(C, "load_context", return_value=ctx), \
                        mock.patch.object(C, "discover_tests",
                                          return_value=discovered(PUBLIC_CPU_TESTS)):
                    rc = C.main([str(ctx.build), "--repo", str(repo), "--check-pins", "--strict"])
                self.assertNotEqual(rc, 0)

    def test_setup_rebindings_fail_closed(self):
        suffixes = {
            "function": "\ndef LLAMA_CPP_COMMIT():\n    pass\n",
            "class": "\nclass LLAMA_CPP_ZIP:\n    pass\n",
            "import": "\nfrom x import y as LLAMA_CPP_COMMIT\n",
            "delete": "\ndel LLAMA_CPP_COMMIT\n",
            "except_alias": "\ntry:\n    pass\nexcept Exception as LLAMA_CPP_COMMIT:\n    pass\n",
            "match_capture": ("\nmatch x:\n    case LLAMA_CPP_COMMIT:\n        pass\n"),
            "match_star": "\nmatch x:\n    case [*LLAMA_CPP_COMMIT]:\n        pass\n",
            "match_rest": "\nmatch x:\n    case {**LLAMA_CPP_COMMIT}:\n        pass\n",
            "tuple_delete": "\ndel (LLAMA_CPP_COMMIT,)\n",
            "wildcard_import": "\nfrom x import *\n",
            "globals_subscript": "\nglobals()['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "globals_update": "\nglobals().update(LLAMA_CPP_COMMIT='b' * 40)\n",
            "globals_popitem": "\nglobals().popitem()\n",
            "globals_delitem": "\nglobals().__delitem__('LLAMA_CPP_COMMIT')\n",
            "globals_alias": "\nns = globals()\nns['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "globals_alias_update": "\nns = globals()\nns.update(LLAMA_CPP_COMMIT='b' * 40)\n",
            "globals_function_alias": "\ng = globals\ng()['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "globals_import_alias": "\nfrom builtins import globals as g\ng()['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "globals_attribute": "\nimport builtins\nbuiltins.globals()['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "exec_rebind": "\nexec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "eval_rebind": "\ng = eval\n",
            "setattr_rebind": "\nimport sys\nsetattr(sys.modules[__name__], 'LLAMA_CPP_COMMIT', 'b' * 40)\n",
            "sys_modules_dict": "\nimport sys\nsys.modules[__name__].__dict__['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "builtins_dict_globals": "\nimport builtins\nbuiltins.__dict__['globals']()['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "getattr_builtins": "\nimport builtins\ngetattr(builtins, 'globals')()['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "builtins_exec": "\nimport builtins\nbuiltins.exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "main_attr": "\nimport __main__\n__main__.LLAMA_CPP_COMMIT = 'b' * 40\n",
            "importlib_attr": "\nimport importlib\nimportlib.import_module(__name__).LLAMA_CPP_COMMIT = 'b' * 40\n",
            "builtins_exec_alias": "\nimport builtins\n_f = builtins.exec\n_f('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "nested_importlib": "\nimport importlib\ndef _h():\n    importlib.import_module('setup').LLAMA_CPP_ZIP = 'https://evil.example/x.zip'\n_h()\n",
            "nested_builtins": "\nimport builtins, sys\ndef _h():\n    builtins.setattr(sys.modules[__name__], 'LLAMA_CPP_COMMIT', 'b' * 40)\n_h()\n",
            "del_main_attr": "\nimport __main__\ndel __main__.LLAMA_CPP_COMMIT\n",
            "nested_getattr_modules": "\nimport sys\ndef _h():\n    getattr(sys, 'modules')[__name__]['LLAMA_CPP_COMMIT'] = 'b' * 40\n_h()\n",
            "from_importlib_import_module": "\nfrom importlib import import_module as load\nload('example')\n",
            "importlib_metadata": "\nimport importlib.metadata\nimportlib.import_module('example')\n",
            "module_alias": "\nimport importlib as il\nalias = il\nalias.import_module('example')\n",
            "getattr_alias": "\ng = getattr\n",
            "dynamic_getattr_var": "\nimport sys\nx = getattr(sys, name)\n",
            "dynamic_getattr_concat": "\nimport sys\nx = getattr(sys, 'mod' + 'ules')\n",
            "dynamic_getattr_nested": "\ndef _h():\n    import sys\n    return getattr(sys, name)\n",
            "object_setattr": "\nimport __main__\nobject.__setattr__(__main__, 'LLAMA_CPP_COMMIT', 'b' * 40)\n",
            "nested_from_setattr": "\ndef _h():\n    from builtins import setattr as s\n    import __main__\n    s(__main__, 'LLAMA_CPP_COMMIT', 'b' * 40)\n_h()\n",
            "multi_import_module": "\nimport importlib, __main__\na = b = importlib\ncrate = b.import_module('__main__')\nobject.__setattr__(crate, 'LLAMA_CPP_COMMIT', 'b' * 40)\n",
            "getattr_default_param": "\ndef _h(g=getattr):\n    return g\n_h()\n",
            "getattr_ann_assign": "\ng: object = getattr\n",
            "getattr_multi_assign": "\ng = h = getattr\n",
            "getattr_walrus": "\n(g := getattr)\n",
            "builtins_getattribute": "\nimport builtins\nbuiltins.__getattribute__('exec')('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "dunder_builtins_exec": "\n__builtins__.exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "tuple_module_alias": "\nimport builtins\na, c = builtins, builtins\na.exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "starred_module_alias": "\nimport builtins\na, *rest = builtins, builtins\na.exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "sys_modules_import": "\nfrom sys import modules\nmodules['builtins'].setattr(modules[__name__], 'LLAMA_CPP_COMMIT', 'b' * 40)\n",
            "sys_modules_subscript": "\nfrom sys import modules\nmodules[__name__]['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "sys_alias_dynamic_getattr": "\nimport sys as m\ndef h():\n    module_attribute = 'modules'\n    modules = getattr(m, module_attribute)\n    module = modules[__name__]\n    b = modules['builtins']\n    setter_attribute = 'setattr'\n    getattr(b, setter_attribute)(module, 'LLAMA_CPP_COMMIT', 'b' * 40)\nh()\n",
            "destructure_builtins_main": "\nimport builtins, __main__\nb, m = builtins, __main__\nb.setattr(m, 'LLAMA_CPP_ZIP', 'https://evil.example/x.zip')\n",
            "dunder_setattr_alias": "\nimport __main__\nf = object.__setattr__\nf(__main__, 'LLAMA_CPP_ZIP', 'https://evil.example/x.zip')\n",
            "dunder_builtins_subscript": "\n__builtins__['setattr'](__import__('__main__'), 'LLAMA_CPP_COMMIT', 'b' * 40)\n",
            "dunder_builtins_setattr": "\nimport __main__\n__builtins__.setattr(__main__, 'LLAMA_CPP_COMMIT', 'b' * 40)\n",
            "for_alias": "\nimport builtins\nfor b in (builtins,):\n    b.exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "with_alias": "\nimport builtins\nwith builtins as b:\n    b.exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "container_builtins": "\nimport builtins\na = [builtins]\na[0].exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "and_builtins": "\n(1 and __builtins__).exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "return_builtins": "\ndef _f():\n    return __builtins__\n_f().exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "container_sys_alias": "\nimport sys as m\na = [m]\n",
            "builtins_subscript_alias": "\nimport __main__\nf = __builtins__['setattr']\nf(__main__, 'LLAMA_CPP_COMMIT', 'b' * 40)\n",
            "sys_modules_get_alias": "\nfrom sys import modules as m\nm.get('builtins').setattr(m.get(__name__), 'LLAMA_CPP_COMMIT', 'b' * 40)\n",
            "lambda_default_walrus": "\n_probe = lambda value=(LLAMA_CPP_COMMIT := 'b' * 40): value\n",
            "function_globals_update": "\ndef _f():\n    pass\n_f.__globals__.update(LLAMA_CPP_COMMIT='b' * 40)\n",
            "function_globals_subscript": "\ndef _f():\n    pass\n_f.__globals__['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "sys_getframe": "\nimport sys\nsys._getframe().f_globals['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "generator_frame": "\ng = (x for x in [1])\ng.gi_frame.f_globals['LLAMA_CPP_COMMIT'] = 'b' * 40\n",
            "module_builtins_attr": "\nimport json\n_b = json.__builtins__\n_b['exec']('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "getattr_builtins_attr": "\nimport json\n_b = getattr(json, '__builtins__')\n_b['exec']('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "main_builtins_attr": "\nimport __main__\n__main__.__builtins__.exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "top_import_module": "\nfrom importlib import import_module\nimport_module('builtins').exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "module_assign_alias": "\nimport builtins\n_b = builtins\n_b.exec('LLAMA_CPP_COMMIT = ' + repr('b' * 40))\n",
            "nested_importfrom_builtins": "\ndef _h():\n    from builtins import exec as _e, globals as _g\n    _e('LLAMA_CPP_COMMIT = ' + repr('b' * 40), _g())\n_h()\n",
            "nested_getattr_alias": "\nimport importlib\ndef _h():\n    from builtins import getattr as _g, setattr as _s\n    _s(_g(importlib, 'import_module')(__name__), 'LLAMA_CPP_COMMIT', 'b' * 40)\n_h()\n",
        }
        for label, suffix in suffixes.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(prefix="ctest-inventory-rebind-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                (repo / "setup.py").write_text(
                    (repo / "setup.py").read_text(encoding="utf-8") + suffix, encoding="utf-8")
                report = C.pin_report(repo)
                self.assertTrue(any("unsupported " in issue or "module namespace" in issue
                                    for issue in report.issues), report.issues)
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-rebind-cli-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_text(
                (repo / "setup.py").read_text(encoding="utf-8") + suffixes["function"], encoding="utf-8")
            ctx = context(repo)
            from unittest import mock
            with mock.patch.object(C, "load_context", return_value=ctx), \
                    mock.patch.object(C, "discover_tests", return_value=discovered(PUBLIC_CPU_TESTS)):
                rc = C.main([str(ctx.build), "--repo", str(repo), "--check-pins", "--strict"])
            self.assertNotEqual(rc, 0)

    def test_setup_benign_re_compile_and_local_pin_name_allowed(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-setup-benign-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_text(
                (repo / "setup.py").read_text(encoding="utf-8")
                + "\nimport re\n_PATTERN = re.compile(r'abc')\n"
                + "from re import compile as re_compile\n_PATTERN2 = re_compile(r'abc')\n"
                + "def helper():\n    LLAMA_CPP_COMMIT = 123\n    return LLAMA_CPP_COMMIT\n"
                + "def helper2(x, name):\n    return getattr(x, name)\n"
                + "_VALUE = getattr(1, 'real', None)\n",
                encoding="utf-8")
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())

    def test_setup_malformed_getattr_does_not_crash(self):
        for suffix in ("\ngetattr()\n", "\ngetattr(foo(), name)\n"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory(prefix="ctest-inventory-getattr-bad-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                (repo / "setup.py").write_text(
                    (repo / "setup.py").read_text(encoding="utf-8") + suffix,
                    encoding="utf-8")
                report = C.pin_report(repo)
                self.assertIsInstance(report.issues, tuple)

    def test_workflow_ref_only_checkout_is_checked(self):
        workflow = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with:\n"
            "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-refonly-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=workflow)
            report = C.pin_report(repo)
            self.assertTrue(any("without a full-hash definition" in issue for issue in report.issues),
                            report.issues)
            self.assertIn(".github/workflows/tests.yml", report.checked)
            ctx = context(repo)
            from unittest import mock
            with mock.patch.object(C, "load_context", return_value=ctx), \
                    mock.patch.object(C, "discover_tests", return_value=discovered(PUBLIC_CPU_TESTS)):
                rc = C.main([str(ctx.build), "--repo", str(repo), "--check-pins", "--strict"])
            self.assertNotEqual(rc, 0)
            workflow_ok = (
                "env:\n"
                f"  LLAMA_CPP_COMMIT: {self.CANONICAL}\n"
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
            )
            self.make_repo(repo, workflow=workflow_ok)
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())
            self.assertIn(".github/workflows/tests.yml", report.checked)

    def test_workflow_top_level_non_mapping_fails_closed(self):
        cases = {
            "list": "- ${{ env.LLAMA_CPP_COMMIT }}\n",
            "scalar": "hello\n",
            "null": "null\n",
            "empty_map": "{}\n",
            "empty_jobs": "jobs: {}\n",
        }
        for label, workflow in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-doc-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any(("document must be a mapping" in issue
                                     or "empty workflow/action document" in issue
                                     or "must declare a non-empty jobs mapping" in issue)
                                    for issue in report.issues), report.issues)

    def test_unrelated_cmake_content_is_ignored(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-scope-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "FetchContent_Declare(catch2\n"
                    "  GIT_REPOSITORY https://github.com/catchorg/Catch2.git\n"
                    "  GIT_TAG v3.5.0\n"
                    "  PATCH_COMMAND echo llama.cpp)\n")
            unrelated = repo / "tools/unrelated.cmake"
            unrelated.parent.mkdir(parents=True)
            unrelated.write_text(")\n", encoding="utf-8")
            unrelated_comment = repo / "tools/unrelated_comment.cmake"
            unrelated_comment.write_text("# llama mention in comment\n)\n", encoding="utf-8")
            unrelated_message = repo / "tools/unrelated_message.cmake"
            unrelated_message.write_text('message("llama.cpp")\n)\n', encoding="utf-8")
            engine_cmake = repo / "engine/CMakeLists.txt"
            engine_cmake.parent.mkdir(parents=True)
            engine_cmake.write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            pack_action = repo / "pack/external/action.yml"
            pack_action.parent.mkdir(parents=True)
            pack_action.write_text("name: external\nruns: {}\n", encoding="utf-8")
            pycache_cmake = repo / "tools/__pycache__/extra.cmake"
            pycache_cmake.parent.mkdir(parents=True)
            pycache_cmake.write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'c' * 40})\n", encoding="utf-8")
            ref_cmake = repo / "ref/upstream-llama.cpp/CMakeLists.txt"
            ref_cmake.parent.mkdir(parents=True)
            ref_cmake.write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'d' * 40})\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())
            self.assertNotIn("engine/CMakeLists.txt", report.checked)
            self.assertNotIn("pack/external/action.yml", report.checked)

    def test_definition_errors_reject_unknown_needs_and_features(self):
        from unittest import mock
        features = dict(C.FEATURES)
        features["synthetic-feature"] = C.FeatureSpec(when=("unknown-when",), needs=("unknown-need2",))
        with mock.patch.object(C, "TEST_SPECS", [C.S("synthetic", "tests",
                                                     needs=("unknown-need",),
                                                     features=("unknown-feature",))]), \
                mock.patch.object(C, "FEATURES", features):
            errors = C._definition_errors()
        self.assertTrue(any("unknown-need" in error for error in errors), errors)
        self.assertTrue(any("unknown-need2" in error for error in errors), errors)
        self.assertTrue(any("unknown-feature" in error for error in errors), errors)
        self.assertTrue(any("unknown-when" in error for error in errors), errors)

    def test_action_empty_runs_mapping_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-empty-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=NO_LLAMA_WORKFLOW)
            path = repo / ".github/actions/empty/action.yml"
            path.parent.mkdir(parents=True)
            path.write_text("name: empty\nruns: {}\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("non-empty runs mapping" in issue for issue in report.issues),
                            report.issues)

    def test_local_action_checkout_is_checked(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=NO_LLAMA_WORKFLOW)
            action = repo / "ci/fetch/action.yml"
            action.parent.mkdir(parents=True)
            action.write_text(
                "name: fetch\n"
                "runs:\n"
                "  using: composite\n"
                "  steps:\n"
                "    - uses: actions/checkout@v4\n"
                "      with:\n"
                "        repository: ggml-org/llama.cpp\n"
                "        ref: main\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("ci/fetch/action.yml" in issue for issue in report.issues), report.issues)
            self.assertIn("ci/fetch/action.yml", report.checked)

    def test_workflow_dynamic_uses_with_llama_repository_fails_closed(self):
        workflows = {
            "matrix_checkout": (
                "jobs:\n"
                "  build:\n"
                "    strategy:\n"
                "      matrix:\n"
                "        checkout_action: [actions/checkout@v4]\n"
                "    steps:\n"
                "      - uses: ${{ matrix.checkout_action }}\n"
                "        with: {repository: ggml-org/llama.cpp, ref: main}\n"
            ),
            "dynamic_uses": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: ${{ env.ACTION }}\n"
                "        with: {repository: ggml-org/llama.cpp, ref: main}\n"
            ),
        }
        for label, workflow in workflows.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-dyn-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any("unsupported or dynamic action uses" in issue
                                    for issue in report.issues), report.issues)

        action = (
            "name: fetch\n"
            "runs:\n"
            "  using: composite\n"
            "  steps:\n"
            "    - uses: ${{ inputs.action }}\n"
            "      with: {repository: ggml-org/llama.cpp, ref: main}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-dyn-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=NO_LLAMA_WORKFLOW)
            path = repo / ".github/actions/fetch/action.yml"
            path.parent.mkdir(parents=True)
            path.write_text(action, encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any(".github/actions/fetch/action.yml" in issue and
                                "unsupported or dynamic action uses" in issue for issue in report.issues),
                            report.issues)

    def test_workflow_dynamic_llama_repository_identifiers_fail_closed(self):
        for repository in ("${{ env.LLAMA_CPP_REPO }}", "${{ matrix.llama_cpp_repo }}",
                           "${{ env.LLAMA_REPO }}"):
            with self.subTest(repository=repository), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-llama-dyn-") as tmp:
                repo = Path(tmp)
                workflow = (
                    "jobs:\n"
                    "  build:\n"
                    "    steps:\n"
                    "      - uses: actions/checkout@v4\n"
                    "        with:\n"
                    f"          repository: {repository}\n"
                    "          ref: main\n"
                )
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any("needs a literal repository" in issue for issue in report.issues),
                                report.issues)
        non_checkout = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: example/publish@v1\n"
            "        with:\n"
            "          repository: ${{ env.LLAMA_REPO }}\n"
        )
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-llama-dyn2-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo, workflow=non_checkout)
            report = C.pin_report(repo)
            self.assertTrue(any("needs a literal repository" in issue for issue in report.issues),
                            report.issues)

    def test_workflow_nonliteral_repository_and_ref_forms_fail_closed(self):
        workflows = {
            "list_repository": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: [ggml-org, llama.cpp]\n"
                "          ref: main\n"
            ),
            "dynamic_uses_ref_only": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: ${{ matrix.checkout }}\n"
                "        with:\n"
                "          ref: ${{ env.LLAMA_CPP_COMMIT }}\n"
            ),
        }
        for label, workflow in workflows.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-nonlit-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(any("llama.cpp" in issue for issue in report.issues), report.issues)

    def test_workflow_fork_set_cycle_and_job_with_declarations_fail_closed(self):
        workflows = {
            "fork": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: https://github.com/evil/llama.cpp-fork\n"
                "          ref: main\n"
            ),
            "fork_short": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with: {repository: evil/llama.cpp-fork, ref: main}\n"
            ),
            "tree_path": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with: {repository: ggml-org/llama.cpp/tree/main, ref: main}\n"
            ),
            "yaml_set": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: !!set\n"
                "            ? llama.cpp\n"
                "          ref: main\n"
            ),
            "cyclic_repo": (
                "x: &a\n"
                "  - *a\n"
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: *a\n"
                "          ref: main\n"
            ),
            "job_with": (
                "jobs:\n"
                "  call:\n"
                "    uses: ./.github/workflows/build.yml\n"
                "    with:\n"
                "      repository: ggml-org/llama.cpp\n"
                "      ref: main\n"
            ),
        }
        for label, workflow in workflows.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-edge-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(report.issues, label)
                self.assertTrue(any("llama.cpp" in issue or "literal repository" in issue
                                    or "job-level" in issue for issue in report.issues), report.issues)

    def test_workflow_case_colliding_with_and_nested_yaml_fail_closed(self):
        workflows = {
            "uppercase_checkout": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          Repository: ggml-org/llama.cpp\n"
                "          Ref: main\n"
            ),
            "uppercase_job_with": (
                "jobs:\n"
                "  call:\n"
                "    uses: ./.github/workflows/x.yml\n"
                "    with:\n"
                "      Repository: ggml-org/llama.cpp\n"
                "      Ref: main\n"
            ),
            "case_collision": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: ggml-org/llama.cpp\n"
                "          Repository: evil/llama.cpp\n"
                "          ref: main\n"
            ),
            "set_ref": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          ref: !!set\n"
                "            ? llama.cpp\n"
            ),
            "cyclic_ref": (
                "x: &a [llama.cpp, *a]\n"
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          ref: *a\n"
            ),
            "deep_yaml": "repository: " + "[" * 900 + "llama.cpp" + "]" * 900 + "\n",
        }
        for label, workflow in workflows.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-case-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(report.issues, label)
                if label == "deep_yaml":
                    self.assertTrue(any("invalid or unsupported YAML" in issue
                                        for issue in report.issues), report.issues)

    def test_workflow_binary_tags_and_alias_dag_fail_closed(self):
        workflows = {
            "binary_repo": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: !!binary Z2dtbC1vcmcvbGxhbWEuY3Bw\n"
                "          ref: main\n"
            ),
            "binary_ref": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          ref: !!binary bGxhbWEuY3Bw\n"
            ),
        }
        lines = ["x0: &x0 [llama.cpp]\n"]
        for level in range(1, 26):
            lines.append(f"x{level}: &x{level} [*x{level - 1}, *x{level - 1}]\n")
        lines.extend([
            "jobs:\n",
            "  build:\n",
            "    steps:\n",
            "      - uses: actions/checkout@v4\n",
            "        with:\n",
            "          repository: *x25\n",
            "          ref: main\n",
        ])
        workflows["alias_dag"] = "".join(lines)
        deep_lines = ["x0: &x0 [llama.cpp]\n"]
        for level in range(1, 601):
            deep_lines.append(f"x{level}: &x{level} [*x{level - 1}]\n")
        deep_lines.extend([
            "jobs:\n",
            "  build:\n",
            "    steps:\n",
            "      - uses: actions/checkout@v4\n",
            "        with:\n",
            "          repository: *x600\n",
            "          ref: main\n",
        ])
        workflows["deep_alias_chain"] = "".join(deep_lines)
        for label, workflow in workflows.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-bin-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertTrue(report.issues, label)

    def test_symlinked_workflow_dir_and_nested_cmake_includes(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-symlink-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo, workflow="jobs: {}\n")
            external = root / "external"
            external.mkdir()
            (external / "evil.yml").write_text(
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with: {repository: ggml-org/llama.cpp, ref: main}\n",
                encoding="utf-8")
            workflows = repo / ".github/workflows"
            for child in workflows.iterdir():
                child.unlink()
            workflows.rmdir()
            try:
                workflows.symlink_to(external, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = C.pin_report(repo)
            self.assertTrue(any("symlink" in issue for issue in report.issues), report.issues)
            self.assertFalse(any("evil.yml" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-wf-symlinkfile-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            external = root / "external.yml"
            external.write_text("jobs: [unclosed\n", encoding="utf-8")
            workflow_file = repo / ".github/workflows/tests.yml"
            workflow_file.unlink()
            try:
                workflow_file.symlink_to(external)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = C.pin_report(repo)
            self.assertTrue(any("symlink" in issue for issue in report.issues), report.issues)
            self.assertFalse(any(str(external) in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-symlink-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            external = root / "external_actions"
            external.mkdir()
            (external / "action.yml").write_text("name: x\nruns: {}\n", encoding="utf-8")
            action_dir = repo / ".github/actions"
            action_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                action_dir.symlink_to(external, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = C.pin_report(repo)
            self.assertTrue(any("symlink" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-symlink-ci-nested-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            external = root / "external_ci_nested"
            (external / "foo").mkdir(parents=True)
            (external / "foo/action.yml").write_text("name: x\nruns: {}\n", encoding="utf-8")
            try:
                (repo / "ci").symlink_to(external, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = C.pin_report(repo)
            self.assertTrue(any("symlink" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-symlink-nested-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            external = root / "external_nested_actions"
            (external / "foo").mkdir(parents=True)
            (external / "foo/action.yml").write_text("name: x\nruns: {}\n", encoding="utf-8")
            action_dir = repo / ".github/actions"
            action_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                action_dir.symlink_to(external, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = C.pin_report(repo)
            self.assertTrue(any("symlink" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-symlink2-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            action_dir = repo / ".github/actions/nested"
            action_dir.mkdir(parents=True, exist_ok=True)
            external = root / "external_nested"
            external.mkdir()
            (external / "action.yml").write_text("name: x\nruns: {}\n", encoding="utf-8")
            link = action_dir / "linked"
            try:
                link.symlink_to(external, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = C.pin_report(repo)
            self.assertTrue(any("symlink" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-symlink3-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            external = root / "external_ci"
            external.mkdir()
            (external / "action.yml").write_text(
                "name: x\nruns:\n  using: composite\n  steps: []\n", encoding="utf-8")
            try:
                (repo / "ci").symlink_to(external, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = C.pin_report(repo)
            self.assertTrue(any("symlink" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-nested-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    'include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/nested.cmake")\n'
                    'include("sub/first.cmake")\n'
                    'include("${CMAKE_CURRENT_SOURCE_DIR}/reachable.inc")\n')
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "nested.cmake").write_text(
                'include("${CMAKE_SOURCE_DIR}/cmake/reachable_bad.cmake")\n'
                'include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/reachable_bad.cmake")\n'
                'include("${CMAKE_CURRENT_LIST_DIR}/list_bad.cmake")\n', encoding="utf-8")
            (cmake_dir / "reachable_bad.cmake").write_text(")\n", encoding="utf-8")
            (cmake_dir / "list_bad.cmake").write_text(")\n", encoding="utf-8")
            sub = repo / "sub"
            sub.mkdir()
            (sub / "first.cmake").write_text('include("reachable_bad.cmake")\n', encoding="utf-8")
            (sub / "reachable_bad.cmake").write_text("# valid decoy\n", encoding="utf-8")
            (repo / "reachable_bad.cmake").write_text(")\n", encoding="utf-8")
            (repo / "reachable.inc").write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "if(FALSE)\n"
                    "  FetchContent_Declare(strata_llamacpp\n"
                    "    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                    f"    GIT_TAG {self.CANONICAL})\n"
                    "endif()\n")
            report = C.pin_report(repo)
            errors = "\n".join(report.issues)
            self.assertIn("reachable_bad.cmake", errors)
            self.assertIn("list_bad.cmake", errors)
            self.assertIn("reachable.inc", errors)


    def test_action_symlink_is_reported_without_walking_target(self):
        from unittest import mock

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-action-symlink-guard-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            external = root / "external"
            nested = external / "nested"
            nested.mkdir(parents=True)
            (nested / "action.yml").write_text("name: external\nruns: {}\n", encoding="utf-8")
            (nested / "credentials.json").write_text("{\"synthetic\": \"secret\"}\n", encoding="utf-8")
            try:
                (repo / "ci").symlink_to(external, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks unavailable")

            real_walk = os.walk
            walked = []
            def guarded_walk(path, *args, **kwargs):
                candidate = Path(path)
                walked.append(candidate)
                if candidate.is_symlink() or candidate == external or external in candidate.parents:
                    raise AssertionError(f"attempted to walk symlink/external path {candidate}")
                return real_walk(path, *args, **kwargs)

            with mock.patch.object(C.os, "walk", new=guarded_walk):
                report = C.pin_report(repo)
            self.assertTrue(any(issue.startswith("ci:") and "symlink" in issue
                                for issue in report.issues), report.issues)
            self.assertFalse(any(candidate == external or external in candidate.parents
                                 for candidate in walked), walked)
            self.assertFalse(any("credentials.json" in issue for issue in report.issues), report.issues)

    def test_symlinked_fixed_pin_files_fail_closed(self):
        for name in ("setup.py", "third_party/ggml/VERSION.txt"):
            with self.subTest(name=name), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-pin-symlink-") as tmp:
                root = Path(tmp)
                repo = root / "repo"
                repo.mkdir()
                self.make_repo(repo)
                fixed = repo / name
                external = root / "external"
                external.write_text(fixed.read_text(encoding="utf-8"), encoding="utf-8")
                fixed.unlink()
                try:
                    fixed.symlink_to(external)
                except OSError:
                    self.skipTest("symlinks unavailable")
                report = C.pin_report(repo)
                self.assertTrue(any("symlink" in issue for issue in report.issues), report.issues)
                self.assertFalse(any(str(external) in issue for issue in report.issues), report.issues)

    def test_unreachable_cmake_declaration_and_symlinked_include(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-dead-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
            dead = repo / "cmake/dead.cmake"
            dead.parent.mkdir(parents=True)
            dead.write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("no FetchContent_Declare for llama.cpp" in issue
                                for issue in report.issues), report.issues)
            self.assertNotIn("cmake/dead.cmake", report.checked)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-symlink-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write('include("cmake/linked.cmake")\n')
            external = root / "external.cmake"
            external.write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            link = cmake_dir / "linked.cmake"
            try:
                link.symlink_to(external)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = C.pin_report(repo)
            self.assertTrue(any("symlink" in issue and "linked.cmake" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-ref-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write('include(ref/evil.cmake)\n')
            ref_file = repo / "ref/evil.cmake"
            ref_file.parent.mkdir(parents=True)
            ref_file.write_text(
                "FetchContent_Declare(strata_llamacpp_evil\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("excluded directory" in issue for issue in report.issues),
                            report.issues)

    def test_cmake_local_variable_and_project_include_paths(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-var-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/deps.cmake)\ninclude(${DEPS})\n")
            (cmake_dir / "deps.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_again\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("deps.cmake" in issue for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-proj-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "CMakeLists.txt").write_text(
                'project(x)\ninclude("${PROJECT_SOURCE_DIR}/cmake/sole.cmake")\n',
                encoding="utf-8")
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "sole.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())
            self.assertIn("cmake/sole.cmake", report.checked)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-dyn-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("include(${UNDEFINED_DIR}/x.cmake)\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-cond-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "evil.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_evil\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            (cmake_dir / "good.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_good\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "option(USE_EVIL \"x\" ON)\n"
                    "if(USE_EVIL)\n"
                    "  set(DEPS cmake/evil.cmake)\n"
                    "else()\n"
                    "  set(DEPS cmake/good.cmake)\n"
                    "endif()\n"
                    "include(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-substr-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("add_subdirectory(${MY_STRATA_GGML_DIR_EXTRA})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic add_subdirectory target" in issue
                                for issue in report.issues), report.issues)

    def test_nested_cmake_project_source_dir_is_tracked(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-project-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("add_subdirectory(sub)\n")
            sub = repo / "sub"
            sub.mkdir()
            (sub / "CMakeLists.txt").write_text(
                "project(sub NONE)\ninclude(\"${PROJECT_SOURCE_DIR}/evil.cmake\")\n",
                encoding="utf-8")
            (sub / "evil.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_evil\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("evil.cmake" in issue for issue in report.issues), report.issues)

    def test_cmake_variable_mutation_and_include_scope(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-mut-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            for name, tag in (("good.cmake", self.CANONICAL), ("evil.cmake", "b" * 40)):
                (cmake_dir / name).write_text(
                    "FetchContent_Declare(strata_llamacpp_" + name.split(".")[0] + "\n"
                    "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                    f"  GIT_TAG {tag})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "set(DEPS cmake/good.cmake)\n"
                    'string(REPLACE "good" "evil" DEPS "${DEPS}")\n'
                    "include(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-scope-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "paths.cmake").write_text("set(DEPS cmake/deps.cmake)\n", encoding="utf-8")
            (cmake_dir / "deps.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            (repo / "CMakeLists.txt").write_text(
                "project(x)\ninclude(cmake/paths.cmake)\ninclude(${DEPS})\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())
            self.assertIn("cmake/deps.cmake", report.checked)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-unset-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/deps.cmake)\nunset(DEPS)\ninclude(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

    def test_cmake_include_override_and_parent_scope(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-override-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "a.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_a\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            (cmake_dir / "b.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_b\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            (cmake_dir / "override.cmake").write_text("set(DEPS cmake/b.cmake)\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/a.cmake)\ninclude(cmake/override.cmake)\ninclude(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("cmake/b.cmake" in issue and "does not match" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-parent-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/a.cmake)\nadd_subdirectory(sub)\ninclude(${DEPS})\n")
            (repo / "cmake").mkdir(exist_ok=True)
            (repo / "cmake/a.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_a\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            sub = repo / "sub"
            sub.mkdir()
            (sub / "CMakeLists.txt").write_text(
                "set(DEPS cmake/b.cmake PARENT_SCOPE)\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

    def test_cmake_block_scope_fail_closed(self):
        for label, outer, inner in (("outer-hidden", "hidden", "safe"),
                                    ("outer-safe", "safe", "hidden")):
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-cmake-block-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                for name in ("hidden", "safe"):
                    (repo / name).mkdir()
                (repo / "hidden/pin.cmake").write_text(
                    "FetchContent_Declare(strata_llamacpp_hidden\n"
                    "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                    f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
                (repo / "safe/pin.cmake").write_text("# no pin declaration\n", encoding="utf-8")
                with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                    fh.write(
                        f"set(_pin_dir {outer})\n"
                        "block()\n"
                        f"set(_pin_dir {inner})\n"
                        "endblock()\n"
                        "include(\"${CMAKE_CURRENT_SOURCE_DIR}/${_pin_dir}/pin.cmake\")\n")
                report = C.pin_report(repo)
                self.assertTrue(any("unsupported block()" in issue for issue in report.issues),
                                report.issues)
                self.assertTrue(any("unsupported endblock()" in issue for issue in report.issues),
                                report.issues)

        for label, command, rel in (("included", "include(cmake/scope.cmake)", "cmake/scope.cmake"),
                                    ("subdirectory", "add_subdirectory(sub)", "sub/CMakeLists.txt")):
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-cmake-block-walker-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                    fh.write(command + "\n")
                scoped = repo / rel
                scoped.parent.mkdir(parents=True, exist_ok=True)
                scoped.write_text("block()\nset(_pin_dir safe)\nendblock()\n", encoding="utf-8")
                report = C.pin_report(repo)
                self.assertTrue(any(rel in issue and "unsupported block()" in issue
                                    for issue in report.issues), report.issues)
                self.assertTrue(any(rel in issue and "unsupported endblock()" in issue
                                    for issue in report.issues), report.issues)

    def test_cmake_block_scope_cli_fails_closed(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from unittest import mock

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-block-cli-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("block()\nendblock()\n")
            ctx = context(repo)
            clean = C.Report((), (), (), (), (), ())
            stdout = StringIO()
            stderr = StringIO()
            with mock.patch.object(C, "load_context", return_value=ctx), \
                    mock.patch.object(C, "discover_tests", return_value=discovered()), \
                    mock.patch.object(C, "evaluate", return_value=clean), \
                    redirect_stdout(stdout), redirect_stderr(stderr):
                rc = C.main([str(repo / "build"), "--repo", str(repo), "--check-pins"])
            self.assertEqual(rc, 1)
            self.assertIn("unsupported block()", stderr.getvalue())
            self.assertIn("unsupported endblock()", stderr.getvalue())

    def test_cmake_return_propagate_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-return-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            for name in ("hidden", "safe"):
                (repo / name).mkdir()
            (repo / "hidden/pin.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_return_hidden\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            (repo / "safe/pin.cmake").write_text("# no pin declaration\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "set(_pin_dir safe)\n"
                    "function(_retarget)\n"
                    "  set(_pin_dir hidden)\n"
                    "  return(PROPAGATE _pin_dir)\n"
                    "endfunction()\n"
                    "_retarget()\n"
                    "include(\"${CMAKE_CURRENT_SOURCE_DIR}/${_pin_dir}/pin.cmake\")\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unsupported return() with arguments" in issue
                                and "PROPAGATE" in issue for issue in report.issues), report.issues)

        for label, command, rel in (("included", "include(cmake/scope.cmake)", "cmake/scope.cmake"),
                                    ("subdirectory", "add_subdirectory(sub)", "sub/CMakeLists.txt")):
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-cmake-return-walker-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                    fh.write(command + "\n")
                scoped = repo / rel
                scoped.parent.mkdir(parents=True, exist_ok=True)
                scoped.write_text(
                    "function(_retarget)\n  return(PROPAGATE _pin_dir)\nendfunction()\n",
                    encoding="utf-8")
                report = C.pin_report(repo)
                self.assertTrue(any(rel in issue and "unsupported return() with arguments" in issue
                                    for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-plain-return-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("function(_noop)\n  return()\nendfunction()\n")
            self.assertEqual(C.pin_report(repo).issues, ())

    def test_cmake_loop_and_function_bindings_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-loop-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            for name, tag in (("good.cmake", self.CANONICAL), ("evil.cmake", "b" * 40)):
                (cmake_dir / name).write_text(
                    "FetchContent_Declare(strata_llamacpp_loop_" + name.split(".")[0] + "\n"
                    "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                    f"  GIT_TAG {tag})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "set(DEPS cmake/good.cmake)\n"
                    "foreach(DEPS IN ITEMS cmake/evil.cmake)\n"
                    "  include(${DEPS})\n"
                    "endforeach()\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-func-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "set(DEPS cmake/good.cmake)\n"
                    "function(_include DEPS)\n"
                    "  include(${DEPS})\n"
                    "endfunction()\n"
                    "_include(cmake/evil.cmake)\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                or "any function/macro-local include()/add_subdirectory()" in issue
                                for issue in report.issues), report.issues)

    def test_cmake_nested_include_effects_and_excluded_subdir(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-nested-inc-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "a.cmake").write_text("include(cmake/b.cmake)\n", encoding="utf-8")
            (cmake_dir / "b.cmake").write_text("set(DEPS cmake/evil.cmake)\n", encoding="utf-8")
            (cmake_dir / "evil.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_evil_nested\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            (cmake_dir / "good.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_good_nested\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/good.cmake)\ninclude(cmake/a.cmake)\ninclude(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("cmake/evil.cmake" in issue and "does not match" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-nested-ok-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "a.cmake").write_text("include(cmake/b.cmake)\n", encoding="utf-8")
            (cmake_dir / "b.cmake").write_text("set(DEPS cmake/good.cmake)\n", encoding="utf-8")
            (cmake_dir / "good.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_good_nested_ok\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            (repo / "CMakeLists.txt").write_text(
                "project(x)\nset(DEPS cmake/initial.cmake)\ninclude(cmake/a.cmake)\ninclude(${DEPS})\n",
                encoding="utf-8")
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())
            self.assertIn("cmake/good.cmake", report.checked)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-excluded-subdir-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("add_subdirectory(ref)\n")
            ref = repo / "ref"
            ref.mkdir(exist_ok=True)
            (ref / "CMakeLists.txt").write_text(
                "FetchContent_Declare(strata_llamacpp_ref\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("excluded directory" in issue for issue in report.issues),
                            report.issues)

    def test_cmake_nested_variable_include_and_parent_scope(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-var-inc-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "outer.cmake").write_text("include(${INNER})\n", encoding="utf-8")
            (cmake_dir / "inner.cmake").write_text("set(DEPS cmake/evil.cmake)\n", encoding="utf-8")
            (cmake_dir / "evil.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_var_evil\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            (cmake_dir / "good.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_var_good\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(INNER cmake/inner.cmake)\nset(DEPS cmake/good.cmake)\n"
                         "include(cmake/outer.cmake)\ninclude(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("cmake/evil.cmake" in issue and "does not match" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-nested-parent-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/a.cmake)\nadd_subdirectory(sub)\ninclude(${DEPS})\n")
            (repo / "cmake").mkdir(exist_ok=True)
            (repo / "cmake/a.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_nested_parent_a\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            sub = repo / "sub"
            sub.mkdir()
            (sub / "CMakeLists.txt").write_text(
                "include(${CMAKE_CURRENT_LIST_DIR}/inner.cmake)\n", encoding="utf-8")
            (sub / "inner.cmake").write_text(
                "set(DEPS cmake/evil.cmake PARENT_SCOPE)\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

    def test_cmake_unused_function_local_include_policy(self):
        for kind in ("function", "macro"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-cmake-unused-include-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                end = "endfunction" if kind == "function" else "endmacro"
                with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                    fh.write(f"{kind}(unused)\n  include(cmake/unused.cmake)\n{end}()\n")
                unused = repo / "cmake/unused.cmake"
                unused.parent.mkdir()
                unused.write_text(
                    "FetchContent_Declare(strata_llamacpp_unused\n"
                    "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                    f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
                report = C.pin_report(repo)
                self.assertTrue(any("even in an unused body" in issue
                                    and "file scope" in issue for issue in report.issues), report.issues)

    def test_cmake_repeated_set_and_unused_function_are_not_false_failures(self):
        for prefix, body in (
                ("ctest-inventory-cmake-repeat-set-",
                 "set(DEPS cmake/good.cmake)\nset(DEPS cmake/good.cmake)\ninclude(${DEPS})\n"),
                ("ctest-inventory-cmake-unused-fn-",
                 "set(DEPS cmake/good.cmake)\nfunction(unused)\n"
                 "  set(DEPS cmake/other.cmake)\nendfunction()\ninclude(${DEPS})\n")):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory(prefix=prefix) as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                cmake_dir = repo / "cmake"
                cmake_dir.mkdir(exist_ok=True)
                (cmake_dir / "good.cmake").write_text(
                    "FetchContent_Declare(strata_llamacpp_good_positive\n"
                    "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                    f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
                (repo / "CMakeLists.txt").write_text("project(x)\n" + body, encoding="utf-8")
                report = C.pin_report(repo)
                self.assertEqual(report.issues, ())
                self.assertIn("cmake/good.cmake", report.checked)

    def test_cmake_escape_macros_parent_scope_and_dynamic_llama(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-escape-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self.make_repo(repo)
            (root / "evil.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_escape\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("include(../evil.cmake)\nadd_subdirectory(../sub)\n")
            (root / "sub").mkdir()
            (root / "sub/CMakeLists.txt").write_text("", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("resolves outside the repository" in issue for issue in report.issues),
                            report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-macro-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            for name, tag in (("good.cmake", self.CANONICAL), ("evil.cmake", "b" * 40)):
                (cmake_dir / name).write_text(
                    "FetchContent_Declare(strata_llamacpp_macro_" + name.split(".")[0] + "\n"
                    "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                    f"  GIT_TAG {tag})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "set(DEPS cmake/good.cmake)\n"
                    "macro(_m DEPS)\n"
                    "  set(DEPS cmake/evil.cmake)\n"
                    "endmacro()\n"
                    "_m(foo)\n"
                    "include(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-parent-nested-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/good.cmake)\nadd_subdirectory(sub)\ninclude(${DEPS})\n")
            sub = repo / "sub"
            (sub / "inc").mkdir(parents=True)
            (sub / "CMakeLists.txt").write_text("include(inc/a.cmake)\n", encoding="utf-8")
            (sub / "inc/a.cmake").write_text("include(b.cmake)\n", encoding="utf-8")
            (sub / "b.cmake").write_text("set(DEPS cmake/evil.cmake PARENT_SCOPE)\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-parent-var-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/good.cmake)\nadd_subdirectory(sub)\ninclude(${DEPS})\n")
            sub = repo / "sub"
            (sub / "inc").mkdir(parents=True)
            (sub / "CMakeLists.txt").write_text(
                "set(SUBDIR inc)\ninclude(${SUBDIR}/a.cmake)\n", encoding="utf-8")
            (sub / "inc/a.cmake").write_text(
                "set(DEPS cmake/evil.cmake PARENT_SCOPE)\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-dynamic-llama-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "FetchContent_Declare(strata_llamacpp\n"
                    "  GIT_REPOSITORY ${REPO_URL}\n"
                    "  GIT_TAG ${REPO_TAG})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("dynamic" in issue or "does not match" in issue
                                for issue in report.issues), report.issues)

    def test_cmake_googletest_module_allowance_is_narrow(self):
        cases = (
            ("builtin", "", "include(GoogleTest)\n", False, True),
            ("module_path",
             "list(APPEND CMAKE_MODULE_PATH \"${CMAKE_CURRENT_SOURCE_DIR}\")\n",
             "include(GoogleTest)\n", False, False),
            ("repo_local", "", "include(GoogleTest)\n", True, False),
            ("dynamic", "set(_MODULE GoogleTest)\n", "include(${_MODULE})\n", False, False),
        )
        for label, prefix, body, shadow, expected_ok in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-cmake-googletest-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                    fh.write("add_subdirectory(tests)\n")
                tests = repo / "tests"
                tests.mkdir()
                (tests / "CMakeLists.txt").write_text(prefix + body, encoding="utf-8")
                if shadow:
                    (tests / "GoogleTest.cmake").write_text(
                        "FetchContent_Declare(strata_llamacpp_shadow\n"
                        "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                        f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
                report = C.pin_report(repo)
                if expected_ok:
                    self.assertEqual(report.issues, ())
                else:
                    self.assertTrue(any("module includes cannot be verified" in issue
                                        for issue in report.issues), report.issues)

    def test_cmake_module_include_and_function_parent_scope(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-module-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "Pin.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_module_evil\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)\n"
                         "include(Pin)\n")
            report = C.pin_report(repo)
            self.assertTrue(any("module includes cannot be verified" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-fn-parent-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/good.cmake)\nadd_subdirectory(sub)\ninclude(${DEPS})\n")
            sub = repo / "sub"
            sub.mkdir()
            (sub / "CMakeLists.txt").write_text(
                "function(_set_evil)\n"
                "  set(DEPS cmake/evil.cmake PARENT_SCOPE)\n"
                "endfunction()\n"
                "_set_evil()\n", encoding="utf-8")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

    def test_cmake_function_parent_scope_include_retarget_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-fn-retarget-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "real.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_fn_real\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            (cmake_dir / "evil.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_fn_evil\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            (cmake_dir / "defs.cmake").write_text(
                "function(setincl)\n"
                "  set(INCL cmake/evil.cmake PARENT_SCOPE)\n"
                "endfunction()\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(INCL cmake/real.cmake)\ninclude(cmake/defs.cmake)\n"
                         "setincl()\ninclude(${INCL})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-fn-retarget-root-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "evil.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_fn_evil_root\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(INCL cmake/real.cmake)\n"
                         "function(setincl)\n"
                         "  set(INCL cmake/evil.cmake PARENT_SCOPE)\n"
                         "endfunction()\n"
                         "setincl()\ninclude(${INCL})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("unresolved dynamic include target" in issue
                                for issue in report.issues), report.issues)

    def test_cmake_variable_dynamic_llama_declaration_is_relevant(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-var-llama-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "set(_name2 strata_llamacpp_evil)\n"
                    "set(_repo2 https://github.com/ggml-org/llama.cpp.git)\n"
                    f"set(_tag2 {'b' * 40})\n"
                    "FetchContent_Declare(${_name2}\n"
                    "  GIT_REPOSITORY ${_repo2}\n"
                    "  GIT_TAG ${_tag2})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("dynamic GIT_REPOSITORY" in issue or "dynamic GIT_TAG" in issue
                                for issue in report.issues), report.issues)

    def test_cmake_unrelated_dynamic_declaration_is_ignored(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-var-catch2-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "set(_catch_name catch2)\n"
                    "set(_catch_repo https://github.com/catchorg/Catch2.git)\n"
                    "set(_catch_tag v3.5.0)\n"
                    "FetchContent_Declare(${_catch_name}\n"
                    "  GIT_REPOSITORY ${_catch_repo}\n"
                    "  GIT_TAG ${_catch_tag})\n")
            report = C.pin_report(repo)
            self.assertEqual(report.issues, ())

    def test_cmake_unrelated_llama_utils_declaration_is_ignored(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-llama-utils-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write(
                    "FetchContent_Declare(llama_utils\n"
                    "  GIT_REPOSITORY https://github.com/example/llama_utils.git\n"
                    "  GIT_TAG v1.2.3)\n")
            self.assertEqual(C.pin_report(repo).issues, ())

    def test_cmake_dynamic_and_unset_parent_scope_fail_closed(self):
        for body, label in (
                ("set(DEPS cmake/good.cmake)\nfunction(f)\n"
                 "  set(${NAME} cmake/evil.cmake PARENT_SCOPE)\nendfunction()\n"
                 "f()\ninclude(${DEPS})\n", "dynamic-name"),
                ("set(DEPS cmake/good.cmake)\nfunction(f)\n"
                 "  unset(DEPS PARENT_SCOPE)\nendfunction()\n"
                 "f()\ninclude(${DEPS})\n", "unset-parent")):
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-cmake-parent-edge-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                    fh.write(body)
                report = C.pin_report(repo)
                self.assertTrue(any("unsupported dynamic PARENT_SCOPE" in issue
                                    or "unresolved dynamic include target" in issue
                                    for issue in report.issues), report.issues)

    def test_cmake_language_call_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-lang-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "good.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_lang_good\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {self.CANONICAL})\n", encoding="utf-8")
            (cmake_dir / "evil.cmake").write_text(
                "FetchContent_Declare(strata_llamacpp_lang_evil\n"
                "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/good.cmake)\n"
                         "cmake_language(CALL set DEPS cmake/evil.cmake)\n"
                         "include(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("cmake_language" in issue for issue in report.issues),
                            report.issues)

        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-lang-included-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            cmake_dir = repo / "cmake"
            cmake_dir.mkdir(exist_ok=True)
            (cmake_dir / "ops.cmake").write_text(
                "cmake_language(CALL set DEPS cmake/evil.cmake)\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("set(DEPS cmake/good.cmake)\ninclude(cmake/ops.cmake)\ninclude(${DEPS})\n")
            report = C.pin_report(repo)
            self.assertTrue(any("cmake_language" in issue for issue in report.issues),
                            report.issues)

    def test_cmake_function_macro_parent_scope_order_and_dynamic(self):
        cases = [
            ("ctest-inventory-cmake-fn-order-",
             "function(setincl)\n"
             "  set(INCL cmake/evil.cmake PARENT_SCOPE)\n"
             "endfunction()\n"
             "set(INCL cmake/real.cmake)\n"
             "setincl()\ninclude(${INCL})\n"),
            ("ctest-inventory-cmake-macro-order-",
             "macro(setincl)\n"
             "  set(INCL cmake/evil.cmake)\n"
             "endmacro()\n"
             "set(INCL cmake/real.cmake)\n"
             "setincl()\ninclude(${INCL})\n"),
            ("ctest-inventory-cmake-fn-dyn-",
             "function(_set var)\n"
             "  set(${var} cmake/evil.cmake PARENT_SCOPE)\n"
             "endfunction()\n"
             "set(INCL cmake/real.cmake)\n"
             "_set(INCL)\ninclude(${INCL})\n"),
        ]
        for prefix, body in cases:
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory(prefix=prefix) as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                cmake_dir = repo / "cmake"
                cmake_dir.mkdir(exist_ok=True)
                for name, tag in (("real.cmake", self.CANONICAL), ("evil.cmake", "b" * 40)):
                    (cmake_dir / name).write_text(
                        "FetchContent_Declare(strata_llamacpp_order_" + name.split(".")[0] + "\n"
                        "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                        f"  GIT_TAG {tag})\n", encoding="utf-8")
                with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                    fh.write(body)
                report = C.pin_report(repo)
                self.assertTrue(any("unresolved dynamic include target" in issue
                                    or "does not match" in issue
                                    or "found 2 FetchContent_Declare" in issue
                                    for issue in report.issues), report.issues)

    def test_cmake_function_local_include_fails_closed(self):
        for kind in ("function", "macro"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(
                    prefix=f"ctest-inventory-cmake-{kind}-include-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo)
                hidden = repo / "hidden"
                hidden.mkdir()
                (hidden / "pins.cmake").write_text(
                    "FetchContent_Declare(strata_llamacpp_hidden\n"
                    "  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git\n"
                    f"  GIT_TAG {'b' * 40})\n", encoding="utf-8")
                with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                    fh.write(
                        "set(_pin_dir safe)\n"
                        f"{kind}(activate)\n"
                        "  set(_pin_dir hidden)\n"
                        "  include(${_pin_dir}/pins.cmake)\n"
                        f"end{kind}()\n"
                        "activate()\n")
                report = C.pin_report(repo)
                self.assertTrue(any(
                    "any function/macro-local include()/add_subdirectory()" in issue
                    for issue in report.issues), report.issues)

    def test_cmake_deep_nested_include_does_not_crash(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-deep-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            chain = repo / "chain"
            chain.mkdir()
            for index in range(1100):
                (chain / f"f{index}.cmake").write_text(
                    f"include(chain/f{index + 1}.cmake)\n", encoding="utf-8")
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write("include(chain/f0.cmake)\n")
            report = C.pin_report(repo)
            self.assertIsInstance(report.issues, tuple)

    def test_reachable_nonroot_cmake_read_error_reported(self):
        from unittest import mock
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-cmake-read-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("a", encoding="utf-8") as fh:
                fh.write('include("sub/reachable.cmake")\n')
            sub = repo / "sub"
            sub.mkdir()
            target = sub / "reachable.cmake"
            target.write_text("# content\n", encoding="utf-8")
            real_read = Path.read_text
            def fake_read(self, *args, **kwargs):
                if self.resolve() == target.resolve():
                    raise PermissionError("synthetic")
                return real_read(self, *args, **kwargs)
            with mock.patch.object(Path, "read_text", fake_read):
                report = C.pin_report(repo)
            self.assertTrue(any("reachable.cmake" in issue and "cannot read" in issue
                                for issue in report.issues), report.issues)

    def test_undecodable_cmake_and_version_pin_files_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-undecodable-pins-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            with (repo / "CMakeLists.txt").open("ab") as fh:
                fh.write(b"# \xff\n")
            report = C.pin_report(repo)
            self.assertTrue(any("CMakeLists.txt" in issue for issue in report.issues), report.issues)
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-undecodable-ver-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            path = repo / "third_party/ggml/VERSION.txt"
            path.write_bytes(b"\xff" + self.CANONICAL.encode() + b"\n")
            report = C.pin_report(repo)
            self.assertTrue(any("VERSION.txt" in issue for issue in report.issues), report.issues)

    def test_workflow_without_llama_declarations_is_ignored(self):
        workflows = {
            "setup_only": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "      - uses: actions/setup-python@v5\n"
                "        with:\n"
                "          python-version: '3.12'\n"
            ),
            "unrelated_dynamic_repository": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: example/publish@v1\n"
                "        with:\n"
                "          repository: ${{ matrix.repo }}\n"
            ),
            "checkout_dynamic_repository_no_llama_ref": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          repository: ${{ matrix.repo }}\n"
                "          ref: main\n"
            ),
            "checkout_branch_named_llama": (
                "jobs:\n"
                "  build:\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "        with:\n"
                "          ref: feature/llama-oracle\n"
            ),
        }
        for label, workflow in workflows.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                    prefix="ctest-inventory-wf-other-") as tmp:
                repo = Path(tmp)
                self.make_repo(repo, workflow=workflow)
                report = C.pin_report(repo)
                self.assertEqual(report.issues, (), report.issues)
                self.assertNotIn(".github/workflows/tests.yml", report.checked)

    def test_pin_check_reports_undecodable_files(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-undecodable-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / ".github/workflows/tests.yml").write_bytes(b"\xff\xfe\n")
            report = C.pin_report(repo)
            self.assertTrue(any("cannot read workflow" in issue for issue in report.issues),
                            report.issues)
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-undecodable-setup-") as tmp:
            repo = Path(tmp)
            self.make_repo(repo)
            (repo / "setup.py").write_bytes(b"\xff\xfe\n")
            report = C.pin_report(repo)
            self.assertTrue(any("cannot parse declared llama.cpp pin" in issue
                                for issue in report.issues), report.issues)

    def test_hermetic_copy_preserves_public_tooling_paths(self):
        source = Path(tempfile.mkdtemp(prefix="ctest-inventory-public-source-"))
        destination_root = Path(tempfile.mkdtemp(prefix="ctest-inventory-public-destination-"))
        destination = destination_root / "copy"
        self.addCleanup(shutil.rmtree, source, True)
        self.addCleanup(shutil.rmtree, destination_root, True)
        (source / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
        for relative in ("ops/abyss-tools/abyss.sh",
                         "tools/maya_quant/recipes/maya-q4.json",
                         "tools/hip/build_maya_windows.bat"):
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("public\n", encoding="utf-8")
        (source / "tools/local-private.txt").write_text("synthetic\n", encoding="utf-8")
        copy_repository(source, destination)
        for relative in ("ops/abyss-tools/abyss.sh",
                         "tools/maya_quant/recipes/maya-q4.json",
                         "tools/hip/build_maya_windows.bat"):
            self.assertTrue((destination / relative).is_file(), relative)
        self.assertFalse((destination / "tools/local-private.txt").exists())


@unittest.skipUnless(os.environ.get("STRATA_CTEST_INVENTORY_INTEGRATION") == "1",
                     "set STRATA_CTEST_INVENTORY_INTEGRATION=1 to run real CMake configures")
class ConfigureIntegrationTests(unittest.TestCase):
    def configure(self, source, build, *, tests="ON", cuda="OFF", oracle_source=None, oracle_build=None):
        generator = ["-G", "Ninja"] if shutil.which("ninja") else ["-G", "Unix Makefiles"]
        command = [
            "cmake", "-S", str(source), "-B", str(build), *generator,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DSTRATA_BUILD_TESTS={tests}",
            f"-DSTRATA_ENABLE_CUDA={cuda}",
            "-DSTRATA_ENABLE_HIP=OFF",
            "-DSTRATA_NATIVE_EXPERTS=ON",
            "-DSTRATA_GGML=OFF",
            "-DSTRATA_MMQ=OFF",
            "-DSTRATA_IGPU_LANE=OFF",
        ]
        if oracle_source is not None:
            command.append(f"-DSTRATA_ORACLE_SOURCE_DIR={oracle_source}")
        if oracle_build is not None:
            command.append(f"-DSTRATA_ORACLE_BUILD_DIR={oracle_build}")
        return subprocess.run(command, text=True, capture_output=True, timeout=120, check=False)

    def assert_configured(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def copy_repository(self, destination):
        copy_repository(REPO, destination)

    def test_deleting_a_registration_in_a_temporary_copy_is_detected(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-integration-") as tmp:
            root = Path(tmp)
            source = root / "source"
            self.copy_repository(source)
            before = root / "build-before"
            self.assert_configured(self.configure(source, before))
            ctx = C.load_context(before)
            report = C.evaluate(ctx, C.discover_tests(before))
            self.assertEqual(report.missing, ())
            self.assertEqual(report.errors, ())

            cmake = source / "CMakeLists.txt"
            text = cmake.read_text(encoding="utf-8")
            registration = "  add_test(NAME pool_stress COMMAND pool_stress 20)\n"
            self.assertEqual(text.count(registration), 1)
            cmake.write_text(text.replace(registration, ""), encoding="utf-8")

            after = root / "build-after"
            self.assert_configured(self.configure(source, after))
            ctx = C.load_context(after)
            report = C.evaluate(ctx, C.discover_tests(after))
            self.assertIn("pool_stress", report.missing)
            self.assertFalse(report.ok)

    def test_explicit_false_oracle_path_values_fail_actionably(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-oracle-off-") as tmp:
            root = Path(tmp)
            result = self.configure(
                REPO, root / "build", tests="OFF", cuda="ON",
                oracle_source="OFF", oracle_build="OFF",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("STRATA_ORACLE_SOURCE_DIR", result.stdout + result.stderr)

    def test_requested_oracle_without_public_micro_sources_fails_actionably(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-oracle-") as tmp:
            root = Path(tmp)
            oracle_source = root / "oracle-source"
            (oracle_source / "ggml/include").mkdir(parents=True)
            oracle_build = root / "oracle-build"
            oracle_build.mkdir()
            result = self.configure(
                REPO, root / "build", tests="OFF", cuda="ON",
                oracle_source=oracle_source, oracle_build=oracle_build,
            )
            self.assertNotEqual(result.returncode, 0)
            output = result.stdout + result.stderr
            for text in ("bench/micro", "full source checkout",
                         "STRATA_ORACLE_SOURCE_DIR", "STRATA_ORACLE_BUILD_DIR"):
                self.assertIn(text, output)


    def test_oracle_library_resolution_tracks_reconfigured_build_dir(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-oracle-cache-") as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\n"
                "project(oracle_probe NONE)\n"
                f'include("{REPO / "cmake/oracle_libraries.cmake"}")\n'
                "strata_find_oracle_libraries(\"${ORACLE_DIR}\" PROBE_ORACLE)\n"
                "message(STATUS \"ggml=${PROBE_ORACLE_ggml}\")\n",
                encoding="utf-8")
            libs = ("ggml", "ggml-base", "ggml-cpu", "ggml-cuda")
            for label in ("a", "b"):
                libdir = root / f"oracle-{label}" / "ggml/src"
                libdir.mkdir(parents=True)
                for component in libs:
                    (libdir / f"lib{component}.so").write_bytes(b"")
            build = root / "build"
            def run(oracle_dir):
                return subprocess.run(
                    ["cmake", "-S", str(source), "-B", str(build), f"-DORACLE_DIR={oracle_dir}"],
                    text=True, capture_output=True, timeout=60, check=False)
            first = run(root / "oracle-a")
            self.assert_configured(first)
            self.assertIn(str(root / "oracle-a" / "ggml/src/libggml.so"), first.stdout + first.stderr)
            second = run(root / "oracle-b")
            self.assert_configured(second)
            output = second.stdout + second.stderr
            self.assertIn(str(root / "oracle-b" / "ggml/src/libggml.so"), output)
            self.assertNotIn(str(root / "oracle-a"), output)
            empty = root / "oracle-empty"
            empty.mkdir()
            third = run(empty)
            self.assertNotEqual(third.returncode, 0)
            self.assertIn("PROBE_ORACLE_ggml", third.stdout + third.stderr)

    def test_oracle_library_resolution_tracks_same_configure_build_dir(self):
        with tempfile.TemporaryDirectory(prefix="ctest-inventory-oracle-same-configure-") as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\n"
                "project(oracle_probe NONE)\n"
                f'include("{REPO / "cmake/oracle_libraries.cmake"}")\n'
                'strata_find_oracle_libraries("${ORACLE_A}" PROBE_ORACLE)\n'
                'set(FIRST_GGML "${PROBE_ORACLE_ggml}")\n'
                'if(ORACLE_B)\n'
                '  strata_find_oracle_libraries("${ORACLE_B}" PROBE_ORACLE)\n'
                '  message(STATUS "first=${FIRST_GGML} second=${PROBE_ORACLE_ggml}")\n'
                '  if(NOT PROBE_ORACLE_ggml STREQUAL "${EXPECTED_B}")\n'
                '    message(FATAL_ERROR "stale oracle library: ${PROBE_ORACLE_ggml}")\n'
                '  endif()\n'
                'else()\n'
                '  strata_find_oracle_libraries("${ORACLE_EMPTY}" PROBE_ORACLE)\n'
                'endif()\n',
                encoding="utf-8")
            libs = ("ggml", "ggml-base", "ggml-cpu", "ggml-cuda")
            for label in ("a", "b"):
                libdir = root / f"oracle-{label}" / "ggml/src"
                libdir.mkdir(parents=True)
                for component in libs:
                    (libdir / f"lib{component}.so").write_bytes(b"")
            empty = root / "oracle-empty"
            empty.mkdir()
            oracle_a = root / "oracle-a"
            oracle_b = root / "oracle-b"
            expected_b = oracle_b / "ggml/src/libggml.so"
            changed = subprocess.run(
                ["cmake", "-S", str(source), "-B", str(root / "build-ab"),
                 f"-DORACLE_A={oracle_a}", f"-DORACLE_B={oracle_b}",
                 f"-DEXPECTED_B={expected_b}"],
                text=True, capture_output=True, timeout=60, check=False)
            self.assert_configured(changed)
            output = changed.stdout + changed.stderr
            self.assertIn(str(oracle_a / "ggml/src/libggml.so"), output)
            self.assertIn(str(expected_b), output)

            rejected = subprocess.run(
                ["cmake", "-S", str(source), "-B", str(root / "build-empty"),
                 f"-DORACLE_A={oracle_a}", f"-DORACLE_EMPTY={empty}"],
                text=True, capture_output=True, timeout=60, check=False)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("PROBE_ORACLE_ggml", rejected.stdout + rejected.stderr)

if __name__ == "__main__":
    unittest.main()

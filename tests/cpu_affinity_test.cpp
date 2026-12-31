// tests/cpu_affinity_test.cpp - Linux affinity capture/restore without 64-bit truncation.
#include "strata/core/thread_affinity.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace cpu = strata::kernels::cpu;
using AffinityPin = strata::core::ThreadAffinityPin;
static_assert(std::is_default_constructible<AffinityPin>::value,
              "ThreadAffinityPin remains default constructible");
static_assert(!std::is_copy_constructible<AffinityPin>::value,
              "ThreadAffinityPin cannot duplicate its owned handle by copy");
static_assert(!std::is_copy_assignable<AffinityPin>::value,
              "ThreadAffinityPin cannot overwrite an owned handle by copy assignment");
static_assert(!std::is_move_constructible<AffinityPin>::value,
              "ThreadAffinityPin cannot transfer its owned handle by move");
static_assert(!std::is_move_assignable<AffinityPin>::value,
              "ThreadAffinityPin cannot overwrite an owned handle by move assignment");

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

static bool same_set(const cpu_set_t& a, const cpu_set_t& b) {
    return cpu::cpu_set_indices(a) == cpu::cpu_set_indices(b);
}

static std::vector<int> online_cpus() {
    std::ifstream f("/sys/devices/system/cpu/online");
    std::string text;
    if (!std::getline(f, text)) return {};
    std::vector<int> out;
    for (size_t i = 0; i < text.size();) {
        size_t comma = text.find(',', i);
        std::string part = text.substr(i, comma == std::string::npos ? std::string::npos : comma - i);
        int a = 0, b = 0;
        const size_t dash = part.find('-');
        if (dash == std::string::npos) { std::istringstream in(part); in >> a; b = a; }
        else { std::istringstream in(part); in >> a; std::istringstream in2(part.substr(dash + 1)); in2 >> b; }
        for (int c = a; c <= b; ++c) out.push_back(c);
        if (comma == std::string::npos) break;
        i = comma + 1;
    }
    return out;
}

int main() {
    strata::core::ThreadAffinityPin affinity;
    check(!affinity.pending(), "default ThreadAffinityPin is not pending");
    check(!affinity.set_from_pin(-1), "negative pin handle reports no pin");
    check(!affinity.pending() && affinity.handle == -1 && !affinity.pinned,
          "negative pin handle clears pending affinity state");
    strata::core::ThreadAffinityPin inconsistent;
    inconsistent.handle = 123;
    inconsistent.pinned = false;
    bool inconsistent_called = false;
    check(inconsistent.pending(), "positive handle alone leaves pin pending");
    check(!inconsistent.restore_with([&](long long) {
        inconsistent_called = true;
        return true;
    }), "inconsistent pending pin fails closed");
    check(!inconsistent_called && inconsistent.pending() && inconsistent.handle == 123,
          "inconsistent pending pin preserves state without invoking restore");

    cpu_set_t wide;
    CPU_ZERO(&wide);
    CPU_SET(0, &wide);
    CPU_SET(63, &wide);
    CPU_SET(64, &wide);
    CPU_SET(65, &wide);
    const std::vector<int> indices = cpu::cpu_set_indices(wide);
    check(indices == std::vector<int>{0, 63, 64, 65}, "cpu_set_indices preserves CPU 63 and 64+");
    const cpu_set_t restored = cpu::cpu_set_from_indices(indices);
    check(CPU_ISSET(0, &restored) && CPU_ISSET(63, &restored) && CPU_ISSET(64, &restored) && CPU_ISSET(65, &restored),
          "cpu_set_from_indices restores sparse high CPUs");

    cpu_set_t only_high;
    CPU_ZERO(&only_high);
    CPU_SET(64, &only_high);
    CPU_SET(65, &only_high);
    check(cpu::cpu_set_indices(only_high) == std::vector<int>{64, 65}, "cpu_set_indices preserves only-high CPUs");

    const cpu_set_t only_high_back = cpu::cpu_set_from_indices(std::vector<int>{64, 65});
    check(CPU_ISSET(64, &only_high_back) && CPU_ISSET(65, &only_high_back) && !CPU_ISSET(63, &only_high_back),
          "cpu_set_from_indices restores only-high CPUs without extra bits");

    cpu_set_t before;
    CPU_ZERO(&before);
    check(sched_getaffinity(0, sizeof before, &before) == 0, "read current affinity");
    const std::vector<int> allowed = cpu::cpu_set_indices(before);
    if (!allowed.empty()) {
        for (int repeat = 0; repeat < 2; ++repeat) {
            const long long previous = cpu::pin_current_thread(allowed.front());
            check(previous > 0, "pin to an allowed CPU returns a positive handle");
            cpu_set_t pinned;
            CPU_ZERO(&pinned);
            check(pthread_getaffinity_np(pthread_self(), sizeof pinned, &pinned) == 0, "read pinned affinity");
            check(cpu::cpu_set_indices(pinned) == std::vector<int>{allowed.front()}, "thread is pinned to selected CPU");
            check(cpu::restore_thread_affinity_checked(previous), "checked restore succeeds");
            cpu_set_t after;
            CPU_ZERO(&after);
            check(pthread_getaffinity_np(pthread_self(), sizeof after, &after) == 0, "read restored affinity");
            check(same_set(before, after), "restore returns exact original affinity");
            check(!cpu::restore_thread_affinity_checked(previous), "duplicate restore reports failure");
            cpu::restore_thread_affinity(previous);
        }
        const long long stale = cpu::pin_current_thread(allowed.front());
        check(cpu::restore_thread_affinity_checked(stale), "new pin restore succeeds");
        const long long newer = cpu::pin_current_thread(allowed.front());
        check(cpu::restore_thread_affinity_checked(stale) == false, "stale handle is rejected after slot reuse");
        cpu_set_t still_pinned;
        CPU_ZERO(&still_pinned);
        check(pthread_getaffinity_np(pthread_self(), sizeof still_pinned, &still_pinned) == 0, "read affinity after stale handle");
        check(cpu::cpu_set_indices(still_pinned) == std::vector<int>{allowed.front()}, "stale handle did not restore newer pin");
        check(cpu::restore_thread_affinity_checked(newer), "newer pin restore succeeds");
        cpu_set_t final_after;
        CPU_ZERO(&final_after);
        check(pthread_getaffinity_np(pthread_self(), sizeof final_after, &final_after) == 0, "read final restored affinity");
        check(same_set(before, final_after), "stale rejection preserved exact original affinity");

        const long long owner_handle = cpu::pin_current_thread(allowed.front());
        check(owner_handle > 0, "cross-thread test acquires an owner handle");
        long long different_thread_handle = -1;
        bool different_thread_restore = true;
        bool different_thread_cleanup = false;
        std::thread different_thread([&]() {
            different_thread_handle = cpu::pin_current_thread(allowed.front());
            different_thread_restore = cpu::restore_thread_affinity_checked(owner_handle);
            different_thread_cleanup = cpu::restore_thread_affinity_checked(different_thread_handle);
        });
        different_thread.join();
        check(different_thread_handle > 0 && different_thread_handle != owner_handle,
              "different thread receives a distinct generation-stamped handle");
        check(!different_thread_restore, "different-thread handle restore reports failure");
        check(different_thread_cleanup,
              "different thread restores its own handle after foreign rejection");
        cpu_set_t owner_still_pinned;
        CPU_ZERO(&owner_still_pinned);
        check(pthread_getaffinity_np(pthread_self(), sizeof owner_still_pinned, &owner_still_pinned) == 0,
              "read owner affinity after cross-thread rejection");
        check(cpu::cpu_set_indices(owner_still_pinned) == std::vector<int>{allowed.front()},
              "cross-thread rejection leaves the owner pin unchanged");
        check(cpu::restore_thread_affinity_checked(owner_handle),
              "owning thread restores after cross-thread rejection");
        cpu_set_t after_cross_thread;
        CPU_ZERO(&after_cross_thread);
        check(pthread_getaffinity_np(pthread_self(), sizeof after_cross_thread, &after_cross_thread) == 0,
              "read affinity after cross-thread rejection cleanup");
        check(same_set(before, after_cross_thread), "cross-thread rejection preserves exact original affinity");

        const long long outer = cpu::pin_current_thread(allowed.front());
        const long long inner = cpu::pin_current_thread(allowed.front());
        check(outer > 0 && inner > 0 && outer != inner, "nested pins use separate slots");
        cpu_set_t nested_before_reject;
        CPU_ZERO(&nested_before_reject);
        check(pthread_getaffinity_np(pthread_self(), sizeof nested_before_reject, &nested_before_reject) == 0,
              "read nested affinity before out-of-order restore");
        check(!cpu::restore_thread_affinity_checked(outer),
              "outer restore before inner fails closed");
        cpu_set_t nested_after_reject;
        CPU_ZERO(&nested_after_reject);
        check(pthread_getaffinity_np(pthread_self(), sizeof nested_after_reject, &nested_after_reject) == 0,
              "read nested affinity after out-of-order restore");
        check(same_set(nested_before_reject, nested_after_reject),
              "out-of-order restore leaves affinity unchanged");
        check(cpu::restore_thread_affinity_checked(inner),
              "inner restore succeeds after outer rejection");
        cpu_set_t nested_mid;
        CPU_ZERO(&nested_mid);
        check(pthread_getaffinity_np(pthread_self(), sizeof nested_mid, &nested_mid) == 0, "read nested mid affinity");
        check(cpu::cpu_set_indices(nested_mid) == std::vector<int>{allowed.front()}, "inner restore returns to outer pin");
        check(cpu::restore_thread_affinity_checked(outer),
              "outer restore succeeds after inner restore");
        cpu_set_t nested_final;
        CPU_ZERO(&nested_final);
        check(pthread_getaffinity_np(pthread_self(), sizeof nested_final, &nested_final) == 0, "read nested final affinity");
        check(same_set(before, nested_final), "nested LIFO restore returns exact original affinity");

        long long first_slot = 0;
        for (int cycle = 0; cycle < 1000; ++cycle) {
            const long long handle = cpu::pin_current_thread(allowed.front());
            check(handle > 0, "many-cycle pin returns handle");
            if (cycle == 0) first_slot = handle >> 32;
            check((handle >> 32) == first_slot, "many-cycle restore reuses bounded slot");
            check(cpu::restore_thread_affinity_checked(handle), "many-cycle checked restore succeeds");
        }
        check(cpu::restore_thread_affinity_checked(1LL << 60) == false, "invalid handle reports restore failure");
        const std::vector<int> online = online_cpus();
        bool found_rejected = false;
        for (int cpu = CPU_SETSIZE - 1; cpu >= 0 && !found_rejected; --cpu) {
            if (!online.empty()
                    && std::find(online.begin(), online.end(), cpu) != online.end()) continue;
            const long long rejected_handle = cpu::pin_current_thread(cpu);
            if (rejected_handle > 0) {
                check(cpu::restore_thread_affinity_checked(rejected_handle),
                      "OS-accepted high CPU probe restores cleanly");
                continue;
            }
            check(rejected_handle == -1, "OS-rejected in-range CPU reports failure");
            cpu_set_t still;
            CPU_ZERO(&still);
            check(pthread_getaffinity_np(pthread_self(), sizeof still, &still) == 0, "read affinity after failed pin");
            check(same_set(still, before), "failed pin leaves affinity unchanged");
            found_rejected = true;
        }
        check(found_rejected, "an OS-rejected in-range CPU was exercised");
        cpu_set_t still;
        CPU_ZERO(&still);
        check(pthread_getaffinity_np(pthread_self(), sizeof still, &still) == 0, "read affinity after failed pin");
        check(same_set(still, before), "failed pin leaves affinity unchanged");

        // SessionLoopScratch::init/free use this same state machine. The
        // injected failure models an OS restore error without consuming the
        // real handle, so the retry below exercises the actual restore path.
        const long long scratch_handle = cpu::pin_current_thread(allowed.front());
        check(affinity.set_from_pin(scratch_handle), "scratch init records a real affinity handle");
        check(affinity.pending() && affinity.pinned && affinity.handle == scratch_handle,
              "scratch init leaves affinity pending");

        const long long overwrite_handle = cpu::pin_current_thread(allowed.front());
        check(overwrite_handle > 0 && overwrite_handle != scratch_handle,
              "overwrite attempt acquires a distinct real handle");
        check(!affinity.set_from_pin(overwrite_handle),
              "pending affinity refuses a replacement handle");
        check(affinity.pending() && affinity.pinned && affinity.handle == scratch_handle,
              "refused replacement preserves the original handle and pinned state");
        check(!affinity.set_from_pin(-1),
              "pending affinity refuses a failed-pin result");
        check(affinity.pending() && affinity.pinned && affinity.handle == scratch_handle,
              "failed-pin result cannot clear pending affinity");
        check(cpu::restore_thread_affinity_checked(overwrite_handle),
              "handle refused by set_from_pin remains valid for LIFO restore");

        bool failed_restore_called = false;
        const bool failed_restore = affinity.restore_with([&](long long handle) {
            failed_restore_called = true;
            check(handle == scratch_handle, "failed free receives the saved affinity handle");
            return false;
        });
        check(failed_restore_called, "free exercises the injected OS restore failure");
        check(!failed_restore, "free reports the injected restore failure");
        check(affinity.pending() && affinity.pinned && affinity.handle == scratch_handle,
              "failed free retains handle and pending state for retry");
        check(affinity.pending(), "re-init guard refuses while restore is pending");

        check(affinity.restore_with(cpu::restore_thread_affinity_checked),
              "free retry restores the real affinity handle");
        check(!affinity.pending() && !affinity.pinned && affinity.handle == -1,
              "successful free retry clears affinity state");
        cpu_set_t after_scratch_retry;
        CPU_ZERO(&after_scratch_retry);
        check(pthread_getaffinity_np(pthread_self(), sizeof after_scratch_retry, &after_scratch_retry) == 0,
              "read affinity after scratch retry");
        check(same_set(before, after_scratch_retry), "scratch retry restores exact original affinity");

        bool noop_restore_called = false;
        check(affinity.restore_with([&](long long) {
            noop_restore_called = true;
            return false;
        }), "cleared affinity restore is a successful no-op");
        check(!noop_restore_called, "cleared affinity restore skips the callback");

        const long long reinit_handle = cpu::pin_current_thread(allowed.front());
        check(affinity.set_from_pin(reinit_handle), "re-init records a fresh real affinity handle");
        check(affinity.pending() && affinity.pinned && affinity.handle == reinit_handle,
              "re-init leaves fresh affinity pending");
        check(affinity.restore_with(cpu::restore_thread_affinity_checked),
              "re-init teardown restores the fresh affinity handle");
        check(!affinity.pending() && !affinity.pinned && affinity.handle == -1,
              "re-init teardown clears affinity state");
        cpu_set_t after_scratch_reinit;
        CPU_ZERO(&after_scratch_reinit);
        check(pthread_getaffinity_np(pthread_self(), sizeof after_scratch_reinit, &after_scratch_reinit) == 0,
              "read affinity after scratch re-init");
        check(same_set(before, after_scratch_reinit), "re-init cycle restores exact original affinity");
    }
    check(cpu::pin_current_thread(-1) == -1, "invalid negative core reports failure");
    check(cpu::pin_current_thread(CPU_SETSIZE) == -1, "out-of-range core reports failure");
    if (failures) {
        std::printf("cpu_affinity_test: %d FAILED\n", failures);
        return 1;
    }
    std::printf("cpu_affinity_test: OK\n");
    return 0;
}

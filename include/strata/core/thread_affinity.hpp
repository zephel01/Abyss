// include/strata/core/thread_affinity.hpp - retryable ownership of a thread affinity pin.
#pragma once

namespace strata::core {

/// Saved affinity state for one pin, without CUDA or OS header dependencies.
///
/// A positive handle remains owned by this object until restore succeeds.
/// Copy and move are disabled so ownership cannot be duplicated or transferred
/// accidentally. The owner must call restore_with during teardown; this
/// OS-independent type cannot restore affinity from its own destructor.
/// A failed restore is not a completed teardown: both fields stay intact so
/// the caller can retry, and pending() lets initialization refuse to replace
/// a pin whose restore is still outstanding.
struct ThreadAffinityPin {
    long long handle = -1;
    bool pinned = false;

    ThreadAffinityPin() = default;
    ThreadAffinityPin(const ThreadAffinityPin&) = delete;
    ThreadAffinityPin& operator=(const ThreadAffinityPin&) = delete;
    ThreadAffinityPin(ThreadAffinityPin&&) = delete;
    ThreadAffinityPin& operator=(ThreadAffinityPin&&) = delete;

    /// True when teardown still needs to restore or retry restoring the pin.
    bool pending() const { return pinned || handle > 0; }

    /// Records the result of a thread pin operation.
    ///
    /// If a restore is already pending, every call returns false and preserves
    /// the existing handle and pinned state, including for a non-positive new
    /// handle. Otherwise a positive handle becomes the owned restore handle
    /// and returns true. A non-positive result means no pin was captured, so
    /// both fields are cleared and false is returned.
    bool set_from_pin(long long new_handle) {
        if (pending()) return false;
        if (new_handle > 0) {
            handle = new_handle;
            pinned = true;
            return true;
        }
        handle = -1;
        pinned = false;
        return false;
    }

    /// Attempts to restore the saved affinity.
    ///
    /// If nothing is pending this is a successful no-op and does not invoke
    /// restore. If pinned is set, restore(handle) is called. An inconsistent
    /// pending state (pinned false with a positive public handle) fails closed
    /// without invoking restore or clearing the fields. Success clears both
    /// fields and returns true; failure leaves both fields unchanged and
    /// returns false so teardown can be retried. Until that retry succeeds,
    /// pending() remains true and reinitialization must be refused.
    template <typename RestoreFn>
    bool restore_with(RestoreFn&& restore) {
        if (!pending()) return true;
        if (!pinned || handle <= 0) return false;
        if (!restore(handle)) return false;
        handle = -1;
        pinned = false;
        return true;
    }
};

}  // namespace strata::core

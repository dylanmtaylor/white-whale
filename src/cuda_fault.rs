//! Sticky CUDA error latch (runtime review R3, docs/notes/code-review-runtime-2026-12-13.md).
//!
//! After a failed step, admission or resume the scheduler probes the engine's devices once
//! (`probe`). A sticky error (illegal address, launch failure, uncorrectable ECC, ...) corrupts the
//! CUDA context: every later call fails with it, so the engine is reported down (`api::liveness`)
//! instead of admitting and failing request after request.
//!
//! Every call in the probe is non-blocking: `cudaStreamQuery` on the legacy default stream returns
//! at once (it enqueues nothing and does not wait for other streams), `cudaGetLastError` only reads
//! and resets the thread's error. The probe can therefore not stall the scheduler on a busy or hung
//! device.

use std::ffi::{c_char, c_void, CStr};

unsafe extern "C" {
    fn cudaGetDevice(device: *mut i32) -> i32;
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaGetDeviceCount(count: *mut i32) -> i32;
    fn cudaStreamQuery(stream: *mut c_void) -> i32;
    fn cudaGetLastError() -> i32;
    fn cudaGetErrorString(code: i32) -> *const c_char;
}

/// CUDA runtime error codes that leave the context unusable (`cudaError_t`).
pub const STICKY: &[(i32, &str)] = &[
    (214, "cudaErrorECCUncorrectable"),
    (700, "cudaErrorIllegalAddress"),
    (702, "cudaErrorLaunchTimeout"),
    (710, "cudaErrorAssert"),
    (714, "cudaErrorHardwareStackError"),
    (715, "cudaErrorIllegalInstruction"),
    (716, "cudaErrorMisalignedAddress"),
    (717, "cudaErrorInvalidAddressSpace"),
    (718, "cudaErrorInvalidPc"),
    (719, "cudaErrorLaunchFailure"),
    (999, "cudaErrorUnknown"),
];

/// The sticky code of one device from two consecutive `cudaGetLastError` results: a code from
/// `STICKY`, or any error the first call did not reset.
pub fn classify(first: i32, second: i32) -> Option<i32> {
    if STICKY.iter().any(|(code, _)| *code == first) {
        Some(first)
    } else if second != 0 {
        Some(second)
    } else {
        None
    }
}

/// `classify` plus the probe's `cudaStreamQuery` result: a sticky code returned by the query
/// latches even if the runtime did not also record it as the thread's last error. A query that
/// is only not ready (600, `cudaErrorNotReady`: work still running) never latches.
pub fn classify_probe(query: i32, first: i32, second: i32) -> Option<i32> {
    classify(first, second).or_else(|| STICKY.iter().any(|(code, _)| *code == query).then_some(query))
}

/// A latched code as a log text: name, code and the CUDA runtime's description.
fn describe(device: i32, code: i32) -> String {
    let name = STICKY.iter().find(|(c, _)| *c == code).map_or("cudaError", |(_, n)| n);
    let text = unsafe { CStr::from_ptr(cudaGetErrorString(code)) }.to_string_lossy();
    format!("device {device}: {name} ({code}): {text}")
}

/// Probe the engine's devices (0 and 1, the ones `Model::open` uses; never a device the engine did
/// not initialise) on the calling thread, restoring the current device. `Some(description)` when
/// one holds a sticky error.
pub fn probe() -> Option<String> {
    let (mut count, mut current) = (0, 0);
    unsafe {
        if cudaGetDeviceCount(&mut count) != 0 {
            count = 0;
        }
        cudaGetDevice(&mut current);
    }
    let mut found = None;
    for device in 0..count.min(2) {
        let (query, first, second) = unsafe {
            cudaSetDevice(device);
            // The thread's last error only holds errors of this thread's calls; a sticky error
            // raised on another host thread is reported by the next call that touches the context
            // (review of fix/api-liveness, F4), so make one that cannot block.
            let query = cudaStreamQuery(std::ptr::null_mut());
            (query, cudaGetLastError(), cudaGetLastError())
        };
        if let Some(code) = classify_probe(query, first, second) {
            found = Some(describe(device, code));
            break;
        }
    }
    unsafe { cudaSetDevice(current) };
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sticky_codes_and_unreset_errors_latch_transient_ones_do_not() {
        for (code, _) in STICKY {
            assert_eq!(classify(*code, *code), Some(*code));
            assert_eq!(classify(*code, 0), Some(*code), "{code}: sticky even when the second probe reads 0");
        }
        // cudaErrorInvalidValue (1), cudaErrorMemoryAllocation (2): reset by the first call.
        assert_eq!(classify(1, 0), None);
        assert_eq!(classify(2, 0), None);
        assert_eq!(classify(0, 0), None);
        // Any error the reset did not clear is sticky.
        assert_eq!(classify(2, 2), Some(2));
        assert_eq!(classify(0, 46), Some(46));
    }

    /// Review F4: the probe's `cudaStreamQuery` result (a sticky error raised on another thread).
    #[test]
    fn a_sticky_stream_query_latches_not_ready_does_not() {
        assert_eq!(classify_probe(700, 0, 0), Some(700));
        assert_eq!(classify_probe(719, 700, 700), Some(700), "the recorded error is reported first");
        // cudaErrorNotReady (600): work in flight, not an error.
        assert_eq!(classify_probe(600, 0, 0), None);
        assert_eq!(classify_probe(600, 600, 0), None);
        assert_eq!(classify_probe(0, 2, 0), None, "a reset OOM stays a per-request failure");
    }
}

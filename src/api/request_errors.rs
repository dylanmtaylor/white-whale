//! One server-side line and a `/metrics` count for every request that ends
//! in an error response, written where the error is produced (the HTTP body
//! alone left no trace in the server log; r80 section 7).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Where in a request's life the error arose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    /// Before the inference queue: authentication, JSON, chat template.
    Request,
    /// The queue or the worker (full, stopped).
    Queue,
    /// Session start (prefix match / restore) at admission.
    Admit,
    /// Restoring a swapped-out session.
    Resume,
    /// A step while the prompt was still being prefilled.
    Prefill,
    /// A step after the prompt (decode, sampling, output parsing).
    Decode,
}

impl Phase {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Queue => "queue",
            Self::Admit => "admit",
            Self::Resume => "resume",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// `/metrics` `request_errors` classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    /// A CUDA allocation the engine could not satisfy ("out of memory").
    OutOfMemory,
    /// Any other server-side failure (HTTP 500).
    Internal,
    /// HTTP 400.
    BadRequest,
    /// HTTP 429.
    Overloaded,
    /// HTTP 401.
    Unauthorized,
}

const CLASSES: usize = 5;

impl Class {
    fn index(self) -> usize {
        match self {
            Self::OutOfMemory => 0,
            Self::Internal => 1,
            Self::BadRequest => 2,
            Self::Overloaded => 3,
            Self::Unauthorized => 4,
        }
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::OutOfMemory => "out_of_memory",
            Self::Internal => "internal",
            Self::BadRequest => "bad_request",
            Self::Overloaded => "overloaded",
            Self::Unauthorized => "unauthorized",
        }
    }
    /// A server-side (500) error: out of memory when the text says so.
    pub(super) fn of_internal(text: &str) -> Self {
        if text.contains("out of memory") { Self::OutOfMemory } else { Self::Internal }
    }
}

static COUNTS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(super) struct Stats {
    pub total: u64,
    pub out_of_memory: u64,
    pub internal: u64,
    pub bad_request: u64,
    pub overloaded: u64,
    pub unauthorized: u64,
}

pub(super) fn stats() -> Stats {
    let n = |c: Class| COUNTS[c.index()].load(Relaxed);
    let s = Stats {
        total: 0,
        out_of_memory: n(Class::OutOfMemory),
        internal: n(Class::Internal),
        bad_request: n(Class::BadRequest),
        overloaded: n(Class::Overloaded),
        unauthorized: n(Class::Unauthorized),
    };
    Stats { total: s.out_of_memory + s.internal + s.bad_request + s.overloaded + s.unauthorized, ..s }
}

/// The log line (one line: newlines in the error text are escaped).
pub(super) fn line(id: &str, phase: Phase, class: Class, text: &str) -> String {
    let text = text.replace('\n', "\\n");
    format!("request error id={id} phase={} class={}: {text}", phase.name(), class.name())
}

/// Log and count one request's error response. `id` is the response id
/// (`msg-…` / `chatcmpl-…`), or "-" before admission assigns one.
pub(super) fn record(id: &str, phase: Phase, class: Class, text: &str) {
    COUNTS[class.index()].fetch_add(1, Relaxed);
    let line = line(id, phase, class, text);
    eprintln!("{line}");
    #[cfg(test)]
    test_log::push(line);
}

/// `record` for an engine error (class from its text).
pub(super) fn record_error(id: &str, phase: Phase, error: &anyhow::Error) {
    let text = format!("{error:#}");
    record(id, phase, Class::of_internal(&text), &text);
}

#[cfg(test)]
pub(super) mod test_log {
    use std::sync::Mutex;
    static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
    pub(in crate::api) fn push(line: String) {
        LINES.lock().unwrap_or_else(|p| p.into_inner()).push(line);
    }
    /// Lines logged so far that contain `needle` (tests run in parallel:
    /// select by a unique text).
    pub(in crate::api) fn matching(needle: &str) -> Vec<String> {
        LINES.lock().unwrap_or_else(|p| p.into_inner()).iter().filter(|l| l.contains(needle)).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_carries_id_phase_class_and_text() {
        assert_eq!(
            line("msg-1-2", Phase::Prefill, Class::OutOfMemory,
                 "split project layers.0.attn.wq_b.weight: allocated: out of memory"),
            "request error id=msg-1-2 phase=prefill class=out_of_memory: \
             split project layers.0.attn.wq_b.weight: allocated: out of memory"
        );
        assert_eq!(line("-", Phase::Request, Class::BadRequest, "a\nb"),
                   "request error id=- phase=request class=bad_request: a\\nb");
    }

    #[test]
    fn classifies_out_of_memory_and_counts_by_class() {
        assert_eq!(Class::of_internal("cudaMalloc(8 bytes): out of memory (device 1, 3 MiB free)"), Class::OutOfMemory);
        assert_eq!(Class::of_internal("bad session"), Class::Internal);
        let before = stats();
        record("-", Phase::Queue, Class::Overloaded, "request_errors unit test: inference queue is full");
        record_error("id-x", Phase::Decode, &anyhow::anyhow!("request_errors unit test: out of memory"));
        let after = stats();
        assert!(after.overloaded > before.overloaded && after.out_of_memory > before.out_of_memory);
        assert!(after.total >= before.total + 2);
        assert_eq!(test_log::matching("request_errors unit test").len(), 2);
    }
}

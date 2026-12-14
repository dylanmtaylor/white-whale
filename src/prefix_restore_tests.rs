//! `WW_PREFIX_RESTORE_ASYNC` reader pool and its use by `PrefixCache`
//! (src/prefix_restore.rs). CPU only.
use super::*;
use crate::attention::AttentionState;
use crate::prefix::{Checksum, PrefixCache, HEADER, MAGIC, MAGIC_BLAKE3, MAGIC_XXH3};
use std::sync::mpsc;

/// A fake slow reader: returns when the sender sends (or is dropped), with
/// 1 KiB of bytes or a checksum error.
fn gated(ok: bool) -> (mpsc::Sender<()>, impl FnOnce() -> Result<Vec<u8>> + Send + 'static) {
    let (tx, rx) = mpsc::channel::<()>();
    (tx, move || {
        let _ = rx.recv();
        if ok {
            Ok(vec![5u8; 1024])
        } else {
            anyhow::bail!("damaged KV payload")
        }
    })
}

fn until(what: &str, cond: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn started(p: Prefetch) -> Ticket {
    match p {
        Prefetch::Started(t) => t,
        Prefetch::NotNeeded => panic!("expected a read, got NotNeeded"),
        Prefetch::Full => panic!("expected a read, got Full"),
        Prefetch::Pinned(_) => panic!("expected a read, got Pinned"),
    }
}

/// The ordering guarantee's building block: a ticket is not ready (the job is
/// not runnable) and its bytes can not be taken before the read lands.
#[test]
fn a_ticket_is_ready_only_after_its_read_lands() {
    let pool = Pool::default();
    let key = [1u8; 32];
    let (go, read) = gated(true);
    let t = started(pool.start(key, 2, read));
    std::thread::sleep(Duration::from_millis(20));
    assert!(!t.ready());
    assert!(pool.take(&key).is_none(), "no bytes before the read lands");
    assert_eq!(pool.counts(), (1, 0, 0, 1));
    go.send(()).unwrap();
    until("the read", || t.ready());
    assert!(t.waited() >= Duration::from_millis(20));
    assert_eq!(pool.counts(), (0, 1, 1024, 1));
    let (bytes, _) = pool.take(&key).unwrap().unwrap();
    assert_eq!(bytes.len(), 1024);
    assert!(pool.take(&key).is_none(), "taken once");
    assert!(t.ready(), "still ready after the take: the admission proceeds");
    assert!(pool.join(&key).is_none(), "nothing left to join: the bytes are in the RAM tier now");
    drop(t);
    assert_eq!(pool.counts(), (0, 0, 0, 0));
}

/// At most `limit` slots (reads in flight + landed bytes held); a read whose
/// tickets were dropped still holds its slot until its thread ends; joining a
/// read takes no slot; dropping the last ticket frees the staged bytes.
#[test]
fn the_pool_holds_at_most_its_limit_of_reads_and_staged_images() {
    let pool = Pool::default();
    let (ga, ra) = gated(true);
    let (gb, rb) = gated(true);
    let a = started(pool.start([1; 32], 2, ra));
    let b = started(pool.start([2; 32], 2, rb));
    assert!(matches!(pool.start([3; 32], 2, || Ok(vec![])), Prefetch::Full));
    assert!(!pool.has_room(2));
    let a2 = pool.join(&[1; 32]).expect("a read in flight is joined");
    assert!(matches!(pool.start([1; 32], 2, || Ok(vec![])), Prefetch::Started(_)), "a started key joins");
    drop(b);
    assert!(!pool.has_room(2), "the dropped read's thread still runs");
    gb.send(()).unwrap();
    until("the dropped read's thread", || pool.has_room(2));
    assert_eq!(pool.counts(), (1, 0, 0, 1));
    ga.send(()).unwrap();
    until("the first read", || a.ready());
    assert_eq!(pool.counts(), (0, 1, 1024, 1));
    assert!(!pool.has_room(1), "landed bytes hold their slot");
    drop(a);
    assert_eq!(pool.counts(), (0, 1, 1024, 1), "a second ticket keeps the slot");
    drop(a2);
    assert_eq!(pool.counts(), (0, 0, 0, 0));
    assert!(pool.has_room(1));
}

/// A failed read lands as an error: the job becomes runnable (its admission
/// then reads synchronously, `restore_at`), and the error is taken once.
#[test]
fn a_failed_read_lands_as_an_error_and_unblocks_its_job() {
    let pool = Pool::default();
    let (go, read) = gated(false);
    let t = started(pool.start([7; 32], 1, read));
    drop(go);
    until("the failed read", || t.ready());
    assert_eq!(pool.take(&[7; 32]).unwrap().unwrap_err(), "damaged KV payload");
    assert!(pool.take(&[7; 32]).is_none());
    drop(t);
    assert_eq!(pool.counts(), (0, 0, 0, 0));
}

/// The parsers behind `WW_PREFIX_RESTORE_ASYNC` / `_READERS`.
#[test]
fn restore_flags_parse_strictly() {
    assert!(!parse_async(None).unwrap() && !parse_async(Some("0")).unwrap() && parse_async(Some("1")).unwrap());
    assert!(parse_async(Some("on")).is_err());
    assert_eq!(parse_readers(None).unwrap(), READERS_DEFAULT);
    assert_eq!(parse_readers(Some("16")).unwrap(), 16);
    for bad in ["0", "17", "06", "+4", "x", "-1"] {
        assert!(parse_readers(Some(bad)).is_err(), "{bad}");
        assert!(!valid_readers(bad), "{bad}");
    }
}

/// A snapshot at position 1 (the layout of the disk-tier test in
/// src/prefix.rs): every window has one row, the ratio-two sources a pending pair.
fn snapshot() -> Result<(Vec<u8>, AttentionState)> {
    let mut data = vec![0u8; 16 + 40 * 512 * 2 + 3 * (2 * 512 * 4) + 584 + 132];
    data[..8].copy_from_slice(b"DS4ATT01");
    data[8] = 1;
    let state = AttentionState::decode_snapshot(&data, 1)?;
    Ok((data, state))
}

/// Identity and the failure fallback at the tier: an asynchronous restore
/// installs the bytes a synchronous one installs; a failed read falls through
/// to the synchronous read (same bytes); a damaged file is discarded and the
/// lookup misses (cold prefill), exactly as without the flag; a snapshot in
/// RAM needs no read.
#[test]
fn an_async_restore_matches_the_synchronous_one_and_failures_fall_back() -> Result<()> {
    let d = tempfile::tempdir()?;
    let (data, state) = snapshot()?;
    let tokens = [22u32, 33];
    PrefixCache::disk_for_tests(d.path(), 0).store(&tokens, 1, 128, &state, false)?;
    // Synchronous reference (no RAM tier, so every lookup reads the file).
    let mut sync = PrefixCache::disk_for_tests(d.path(), 0);
    let (pos, reference, _) = sync.restore_at(&tokens, &[1], 128)?.expect("disk hit");
    assert_eq!((pos, reference.encode_snapshot(1)?), (1, data.clone()));
    assert!(sync.last_disk_read().is_some());
    // Asynchronous: read at queue time, consumed at admission after landing.
    let mut cache = PrefixCache::disk_for_tests(d.path(), 0);
    let key = cache.keys(&tokens, 1, 128)?[0].1;
    let t = started(cache.prefetch(&tokens, &[1], 128, 6)?);
    until("the snapshot read", || t.ready());
    let (pos, restored, _) = cache.restore_at(&tokens, &[1], 128)?.expect("staged hit");
    assert_eq!((pos, restored.encode_snapshot(1)?), (1, data.clone()));
    assert!(cache.readers.take(&key).is_none(), "the staged bytes were consumed");
    assert!(cache.last_disk_read().is_some());
    drop(t);
    // A read that failed (injected for the same key): the synchronous read restores the same bytes.
    let t = started(cache.readers.start(key, 6, || -> Result<Vec<u8>> { anyhow::bail!("damaged KV payload") }));
    until("the failed read", || t.ready());
    let (_, again, _) = cache.restore_at(&tokens, &[1], 128)?.expect("synchronous fallback");
    assert_eq!(again.encode_snapshot(1)?, data);
    drop(t);
    // Bytes that do not decode (a wrong image under the key): read again synchronously.
    let t = started(cache.readers.start(key, 6, || Ok(vec![0u8; 64])));
    until("the bad image", || t.ready());
    let (_, again, _) = cache.restore_at(&tokens, &[1], 128)?.expect("synchronous fallback");
    assert_eq!(again.encode_snapshot(1)?, data);
    drop(t);
    // A damaged file: the asynchronous read fails, the synchronous path
    // discards the file and misses, as a synchronous restore does.
    std::fs::write(cache.file(&key).unwrap(), b"damaged")?;
    let t = started(cache.prefetch(&tokens, &[1], 128, 6)?);
    until("the damaged read", || t.ready());
    assert!(cache.restore_at(&tokens, &[1], 128)?.is_none());
    assert!(!cache.file(&key).unwrap().exists());
    drop(t);
    assert!(matches!(cache.prefetch(&tokens, &[1], 128, 6)?, Prefetch::NotNeeded), "nothing on disk");
    // In RAM: the admission restores from RAM, nothing is read.
    let mut warm = PrefixCache::disk_for_tests(d.path(), 4 << 20);
    warm.store(&tokens, 1, 128, &state, false)?;
    assert!(matches!(warm.prefetch(&tokens, &[1], 128, 6)?, Prefetch::NotNeeded));
    assert_eq!(cache.readers.counts(), (0, 0, 0, 0));
    Ok(())
}

/// `WW_PREFIX_CHECKSUM`: a file names its algorithm in its magic; all three
/// verify, plain and pipelined, and a flipped payload byte (or another
/// algorithm's digest under the magic) is refused (verification is never
/// skipped). The key and the payload are the same bytes under every kind.
#[test]
fn every_checksum_verifies_plain_and_pipelined_and_refuses_a_flipped_byte() -> Result<()> {
    let d = tempfile::tempdir()?;
    // Three 1 MiB pipeline pieces and a short tail.
    let payload: Vec<u8> = (0..(3 << 20) + 5u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8).collect();
    let key = [3u8; 32];
    let kinds = [(Checksum::Sha256, MAGIC), (Checksum::Blake3, MAGIC_BLAKE3), (Checksum::Xxh3, MAGIC_XXH3)];
    for (checksum, magic) in kinds {
        let mut streaming = checksum.streaming();
        for piece in payload.chunks(1 << 20) {
            streaming.update(piece);
        }
        assert_eq!(streaming.finish(), checksum.digest(&payload), "{checksum:?}: streaming = one-shot");
        let path = d.path().join(format!("{}.kv", checksum.label()));
        let mut file = magic.to_vec();
        file.extend_from_slice(&key);
        file.extend_from_slice(&checksum.digest(&payload));
        file.extend_from_slice(&payload);
        assert_eq!(file.len(), HEADER + payload.len());
        std::fs::write(&path, &file)?;
        let read = |pipeline| PrefixCache::read_file_with(&path, &key, payload.len(), 1 << 30, pipeline);
        for pipeline in [None, Some(1 << 20), Some(1 << 30)] {
            assert_eq!(read(pipeline)?, payload, "{checksum:?} {pipeline:?}");
        }
        for at in [HEADER, HEADER + (2 << 20) + 7, file.len() - 1] {
            let mut damaged = file.clone();
            damaged[at] ^= 1;
            std::fs::write(&path, &damaged)?;
            for pipeline in [None, Some(1 << 20)] {
                let e = read(pipeline).unwrap_err();
                assert!(format!("{e:#}").contains("damaged KV payload"), "{checksum:?} {pipeline:?}: {e:#}");
            }
        }
        // A truncated file is refused before any hashing (size check), pipelined too.
        std::fs::write(&path, &file[..file.len() - 1])?;
        assert!(read(None).is_err() && read(Some(1 << 20)).is_err(), "{checksum:?}: truncated");
        for (other, _) in kinds.iter().filter(|(c, _)| *c != checksum) {
            file[40..72].copy_from_slice(&other.digest(&payload));
            std::fs::write(&path, &file)?;
            assert!(read(None).is_err() && read(Some(1 << 20)).is_err(), "{checksum:?} magic, {other:?} digest");
        }
    }
    assert!(crate::prefix::parse_checksum(Some("md5")).is_err());
    assert_eq!(crate::prefix::parse_checksum(Some("xxh3"))?, Checksum::Xxh3);
    Ok(())
}

/// `WW_PREFIX_RESTORE_DIRECT` (src/prefix_direct.rs): the `O_DIRECT` read
/// returns the buffered read's payload for every checksum kind, chunk size
/// (one piece, several, a short tail) and worker count; a flipped payload
/// byte, a truncated file and a wrong key are refused as the buffered read
/// refuses them; where `O_DIRECT` is unsupported it answers `None` (the
/// caller then reads buffered) and counts a fallback.
#[test]
fn a_direct_read_equals_the_buffered_read_and_refuses_what_it_refuses() -> Result<()> {
    use crate::prefix::direct::{self, Settings};
    let d = tempfile::tempdir()?;
    // Three 1 MiB pieces and a tail that is not a multiple of 4096.
    let payload: Vec<u8> = (0..(3 << 20) + 5u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8).collect();
    let key = [4u8; 32];
    for (checksum, magic) in [(Checksum::Sha256, MAGIC), (Checksum::Blake3, MAGIC_BLAKE3), (Checksum::Xxh3, MAGIC_XXH3)] {
        let path = d.path().join(format!("{}.kv", checksum.label()));
        let mut file = magic.to_vec();
        file.extend_from_slice(&key);
        file.extend_from_slice(&checksum.digest(&payload));
        file.extend_from_slice(&payload);
        std::fs::write(&path, &file)?;
        let read = |chunk_mib: usize, threads: usize, key: &[u8; 32]| {
            PrefixCache::read_direct(&path, key, payload.len(), 1 << 30, Settings { on: true, chunk_mib, threads })
        };
        let buffered = PrefixCache::read_file_with(&path, &key, payload.len(), 1 << 30, None)?;
        for (chunk_mib, threads) in [(1, 1), (1, 3), (1, 16), (2, 2), (64, 4)] {
            let got = read(chunk_mib, threads, &key)?.expect("O_DIRECT on the test file system");
            assert_eq!(&got[..], &buffered[..], "{checksum:?} chunk {chunk_mib} MiB x{threads}");
        }
        let e = read(1, 2, &[5u8; 32]).unwrap_err();
        assert!(format!("{e:#}").contains("wrong KV file identity"), "{e:#}");
        for at in [HEADER, HEADER + (2 << 20) + 7, file.len() - 1] {
            let mut damaged = file.clone();
            damaged[at] ^= 1;
            std::fs::write(&path, &damaged)?;
            for (chunk_mib, threads) in [(1, 1), (1, 4)] {
                let e = read(chunk_mib, threads, &key).unwrap_err();
                assert!(format!("{e:#}").contains("damaged KV payload"), "{checksum:?} at {at}: {e:#}");
            }
        }
        std::fs::write(&path, &file[..file.len() - 1])?;
        assert!(read(1, 2, &key).is_err(), "{checksum:?}: truncated");
        std::fs::write(&path, &file[..HEADER - 1])?;
        assert!(read(1, 2, &key).is_err(), "{checksum:?}: shorter than the header");
        std::fs::write(&path, &file)?;
    }
    // Unsupported here: `None`, counted, and `read_target` would read buffered.
    let before = direct::stats::stats().map_or(0, |s| s.fallbacks);
    crate::prefix::direct_io::FORCE_UNSUPPORTED.with(|f| f.set(true));
    let path = d.path().join("xxh3.kv");
    let none = PrefixCache::read_direct(&path, &key, payload.len(), 1 << 30, Settings { on: true, chunk_mib: 1, threads: 2 });
    crate::prefix::direct_io::FORCE_UNSUPPORTED.with(|f| f.set(false));
    assert!(none?.is_none());
    assert!(direct::stats::stats().expect("a fallback was counted").fallbacks > before);
    assert!(direct::parse_direct(Some("on")).is_err() && direct::parse_chunk_mib(Some("0")).is_err());
    assert_eq!((direct::parse_chunk_mib(None)?, direct::parse_threads(None)?), (64, 4));
    Ok(())
}

/// Review 2026-12-13: a piece that fails while other pieces are in flight
/// ends the direct read cleanly (workers joined, no hang): an I/O error
/// (`EIO`) or a worker panic is a read error (the caller's fallback follows);
/// `EINVAL` on a later piece is "unsupported here" (read buffered). A good
/// read of the same file afterwards still succeeds.
#[test]
fn a_direct_read_piece_failure_ends_the_read_cleanly() -> Result<()> {
    use crate::prefix::direct::Settings;
    use crate::prefix::direct_io::FAIL_PIECE;
    let d = tempfile::tempdir()?;
    let payload: Vec<u8> = (0..(5 << 20) + 9u32).map(|i| (i.wrapping_mul(2_246_822_519) >> 13) as u8).collect();
    let key = [6u8; 32];
    let path = d.path().join("pieces.kv");
    let mut file = MAGIC_XXH3.to_vec();
    file.extend_from_slice(&key);
    file.extend_from_slice(&Checksum::Xxh3.digest(&payload));
    file.extend_from_slice(&payload);
    std::fs::write(&path, &file)?;
    let read = |threads| {
        PrefixCache::read_direct(&path, &key, payload.len(), 1 << 30, Settings { on: true, chunk_mib: 1, threads })
    };
    for (piece, code, threads) in [(2usize, 5i32, 4usize), (0, 5, 2), (5, 5, 3), (3, 0, 4), (1, 0, 1)] {
        FAIL_PIECE.lock().unwrap().push((path.clone(), piece, code));
        let got = read(threads);
        FAIL_PIECE.lock().unwrap().retain(|(p, _, _)| p != &path);
        let e = got.err().unwrap_or_else(|| panic!("piece {piece} code {code}: expected an error"));
        let want = if code == 0 { "panicked" } else { "Input/output error" };
        assert!(format!("{e:#}").contains(want), "piece {piece} code {code} x{threads}: {e:#}");
    }
    FAIL_PIECE.lock().unwrap().push((path.clone(), 3, 22));
    let got = read(4);
    FAIL_PIECE.lock().unwrap().retain(|(p, _, _)| p != &path);
    assert!(got?.is_none(), "EINVAL mid-file: unsupported, read buffered");
    assert_eq!(&read(4)?.expect("O_DIRECT on the test file system")[..], &payload[..]);
    Ok(())
}

/// Session Y's A1 case (`WW_PREFIX_QUEUE_PIN`), at the production key block
/// (64 tokens) and eviction orders: six prompts' last checkpoints and four
/// other entries were stored (disk + RAM), and the RAM tier holds eight.
/// The six prompts are queued at once: two are on disk only (asynchronous
/// reads start), four are RAM hits at queue time. Admitted in FIFO order, the
/// two disk restores insert their images into RAM:
///
/// - without the pin they evict the two oldest RAM hits before their
///   admission, which then read the disk synchronously (A1's `sync_reads` 2);
/// - with the pin the RAM hits are not victims (the other entries are), and
///   every queued RAM hit restores from RAM. The pins end at admission (or
///   when a job is dropped) and never exceed 3/4 of the tier.
#[test]
fn queue_pins_keep_queued_ram_hits_through_other_admissions() -> Result<()> {
    use crate::prefix::evict::Mode;
    const SNAP: usize = 1 << 20;
    const POS: usize = 640;
    let prompt = |p: u32| -> Vec<u32> { (0..POS as u32 + 17).map(|i| p * 100_000 + i).collect() };
    let run = |mode: Mode, pin: bool| -> Result<Vec<&'static str>> {
        let d = tempfile::tempdir()?;
        let mut cache = PrefixCache::disk_for_tests(d.path(), 8 * SNAP)
            .with_key_block_for_tests(64)
            .with_evict_mode_for_tests(mode);
        cache.disk_limit = 64 * SNAP;
        // P0-P3, four other entries (W0-W3), P4, P5: P0 and P1 leave RAM.
        for p in [0, 1, 2, 3, 100, 101, 102, 103, 4, 5] {
            cache.store_for_tests(&prompt(p), POS, SNAP, false)?;
        }
        let in_ram: Vec<bool> = (0..6).map(|p| cache.in_ram_for_tests(&prompt(p), POS)).collect::<Result<_>>()?;
        assert_eq!(in_ram, [false, false, true, true, true, true], "{mode:?}: P0, P1 on disk only");
        // Queue all six (`Model::prefetch_restore`: async reads on, the pin as given).
        let mut holds: Vec<Option<Prefetch>> = vec![];
        for p in 0..6 {
            holds.push(Some(cache.prefetch_with(&prompt(p), &[POS], 128, Some(6), pin)?));
        }
        for (p, h) in holds.iter().enumerate() {
            match (p < 2, h.as_ref().unwrap()) {
                (true, Prefetch::Started(t)) => until("a disk read", || t.ready()),
                (false, Prefetch::Pinned(q)) if pin => assert_eq!(q.keys().len(), 2, "target + sidecar"),
                (false, Prefetch::NotNeeded) if !pin => (),
                _ => panic!("{mode:?} pin={pin}: unexpected prefetch for P{p}"),
            }
        }
        if pin {
            assert_eq!(cache.queue_pins_for_tests().keys().len(), 8, "four targets + their sidecar keys");
        }
        // Admit in FIFO order; each hold drops after its admission (`admit`).
        let mut tiers = vec![];
        for p in 0..6 {
            tiers.push(cache.admit_for_tests(&prompt(p), POS)?);
            holds[p as usize] = None;
            cache.check_invariants();
        }
        assert!(cache.queue_pins_for_tests().is_empty(), "every pin released at admission");
        Ok(tiers)
    };
    for mode in [Mode::Chain, Mode::Oldest] {
        let before = run(mode, false)?;
        assert_eq!(before, ["staged", "staged", "sync", "sync", "ram", "ram"], "{mode:?}: A1 reproduced");
        let after = run(mode, true)?;
        assert_eq!(after, ["staged", "staged", "ram", "ram", "ram", "ram"], "{mode:?}: pinned");
    }
    Ok(())
}

/// `WW_PREFIX_QUEUE_PIN` bounds: a dropped (cancelled) job releases its pin;
/// two jobs naming one key keep it until both are gone; a pin that would take
/// the queue pins over 3/4 of the RAM tier is refused (the job proceeds
/// unpinned); with no disk tier a RAM-only tier still pins; with the pins
/// covering every entry a new durable entry stays out of RAM.
#[test]
fn queue_pins_are_released_shared_and_capped() -> Result<()> {
    const SNAP: usize = 1 << 20;
    let prompt = |p: u32| -> Vec<u32> { (0..64 * 3).map(|i| p * 1_000 + i).collect() };
    let mut cache = PrefixCache::ram_only_for_tests(4 * SNAP).with_key_block_for_tests(64);
    for p in 0..4 {
        cache.store_for_tests(&prompt(p), 128, SNAP, false)?;
    }
    let pin = |c: &mut PrefixCache, p| c.prefetch_with(&prompt(p), &[128], 128, None, true);
    let a = pin(&mut cache, 0)?;
    let b = pin(&mut cache, 0)?;
    assert!(matches!((&a, &b), (Prefetch::Pinned(_), Prefetch::Pinned(_))));
    drop(a);
    assert_eq!(cache.queue_pins_for_tests().keys().len(), 2, "the second job still holds P0");
    drop(b);
    assert!(cache.queue_pins_for_tests().is_empty(), "released with the last job");
    // 3/4 of 4 MiB: three 1 MiB pins fit, the fourth is refused.
    let held: Vec<_> = (0..3).map(|p| pin(&mut cache, p)).collect::<Result<_>>()?;
    assert!(held.iter().all(|h| matches!(h, Prefetch::Pinned(_))));
    assert!(matches!(pin(&mut cache, 3)?, Prefetch::NotNeeded), "capped");
    // A new store evicts the one unpinned entry (P3), never a pinned one.
    cache.store_for_tests(&prompt(9), 128, SNAP, false)?;
    for p in 0..3 {
        assert!(cache.in_ram_for_tests(&prompt(p), 128)?, "P{p} pinned");
    }
    assert!(!cache.in_ram_for_tests(&prompt(3), 128)?, "the unpinned entry was the victim");
    cache.check_invariants();
    drop(held);
    assert!(cache.queue_pins_for_tests().is_empty());
    // Off: nothing pinned.
    assert!(matches!(cache.prefetch_with(&prompt(0), &[128], 128, None, false)?, Prefetch::NotNeeded));
    Ok(())
}

/// Review 2026-12-13: a queue pin on an asynchronous store still in flight
/// (no bytes in RAM yet) counts at its bound (6 MiB + 2 KiB per token), not
/// at 0 bytes, so in-flight pins cannot take the queue pins past 3/4 of the
/// tier once their images land.
#[test]
fn queue_pins_on_in_flight_stores_count_toward_the_cap() -> Result<()> {
    const MIB: usize = 1 << 20;
    let prompt = |p: u32| -> Vec<u32> { (0..64 * 3).map(|i| p * 1_000 + i).collect() };
    // 3/4 of 64 MiB = 48 MiB; each in-flight target at 128 tokens counts 6.25 MiB: seven fit.
    let mut cache = PrefixCache::ram_only_for_tests(64 * MIB).with_key_block_for_tests(64);
    let mut senders = vec![];
    for p in 0..8 {
        let key = cache.needs_encode(&prompt(p), 128, 128, true, false)?.expect("a new key");
        let (tx, rx) = mpsc::sync_channel(1);
        cache.push_inflight(crate::prefix::Inflight { key, ram_only: true, image: rx, draft: None });
        senders.push(tx);
    }
    let pins: Vec<Prefetch> = (0..8).map(|p| cache.prefetch_with(&prompt(p), &[128], 128, None, true)).collect::<Result<_>>()?;
    let pinned = pins.iter().filter(|p| matches!(p, Prefetch::Pinned(_))).count();
    assert_eq!(pinned, 7, "the eighth in-flight pin passes 3/4 of the tier");
    assert!(matches!(pins[7], Prefetch::NotNeeded), "capped, the job proceeds unpinned");
    assert_eq!(cache.queue_pins_for_tests().held_bytes(|_| None), 7 * (6 * MIB + 2048 * 128));
    // The oldest store's 1 MiB image is ready: the next pin publishes it first and counts its real size, so
    // the eighth now fits (6 x 6.25 + 1 + 6.25 = 44.75 MiB <= 48).
    senders[0].send(Ok(vec![0u8; MIB])).unwrap();
    let eighth = cache.prefetch_with(&prompt(7), &[128], 128, None, true)?;
    assert!(matches!(eighth, Prefetch::Pinned(_)), "the landed image counts at its size");
    assert!(cache.in_ram_for_tests(&prompt(0), 128)?, "published by the pin's land");
    drop(eighth);
    drop(pins);
    assert!(cache.queue_pins_for_tests().is_empty());
    drop(senders);
    Ok(())
}

/// A fake slow reader returning `len` bytes of `fill` when the sender sends.
fn gated_bytes(fill: u8, len: usize) -> (mpsc::Sender<()>, impl FnOnce() -> Result<Vec<u8>> + Send + 'static) {
    let (tx, rx) = mpsc::channel::<()>();
    (tx, move || {
        let _ = rx.recv();
        Ok(vec![fill; len])
    })
}

/// Review P2 (docs/notes/code-review-prefix-2026-12-13.md): a job cancelled
/// during its read, then the same prompt queued again. The old reader must
/// not fill the new read's slot (its bytes are dropped), and every counter
/// returns to zero once the new read's bytes are taken and its ticket drops.
/// Repeated past the reader limit: before the fix each round leaked one
/// `staged`, so after six rounds every prefetch was `Full` and every restore
/// was read on the scheduler thread.
#[test]
fn a_re_read_after_a_cancelled_read_lands_its_own_bytes_and_leaks_no_slot() {
    let pool = Pool::default();
    let key = [4u8; 32];
    let limit = READERS_DEFAULT;
    for round in 0..7 {
        // J1 queues and starts reading; the client disconnects.
        let (old_go, old_read) = gated_bytes(1, 100);
        let j1 = started(pool.start(key, limit, old_read));
        drop(j1);
        // The retry queues before the old read ends: a new read.
        let main = std::thread::current().id();
        let (new_go, new_read) = gated_bytes(2, 200);
        let off_thread = Arc::new(Mutex::new(None));
        let seen = off_thread.clone();
        let j2 = match pool.start(key, limit, move || {
            *seen.lock().unwrap() = Some(std::thread::current().id() != main);
            new_read()
        }) {
            Prefetch::Started(t) => t,
            _ => panic!("round {round}: the retry's read did not start (a leaked slot makes it Full)"),
        };
        // The old read ends first: J2 must not become ready on its bytes.
        old_go.send(()).unwrap();
        until("the old reader", || pool.counts().0 == 1);
        assert!(!j2.ready(), "round {round}: the old read landed in the new slot");
        assert_eq!(pool.counts(), (1, 0, 0, 1), "round {round}");
        new_go.send(()).unwrap();
        until("the new read", || j2.ready());
        assert_eq!(pool.counts(), (0, 1, 200, 1), "round {round}");
        let (bytes, _) = pool.take(&key).unwrap().unwrap();
        assert_eq!(&bytes[..], &[2u8; 200][..], "round {round}: the new read's own bytes");
        drop(j2);
        assert_eq!(pool.counts(), (0, 0, 0, 0), "round {round}: a slot leaked");
        assert!(pool.has_room(limit));
        assert_eq!(*off_thread.lock().unwrap(), Some(true), "round {round}: the read ran on a reader thread");
    }
}

/// Review P10: a panic inside a read lands as a failed read. The job becomes
/// runnable (its admission reads synchronously), the slot and the reader
/// count are released, and the panic is counted.
#[test]
fn a_panicking_read_lands_as_a_failure_and_releases_its_slot() {
    let pool = Pool::default();
    let key = [6u8; 32];
    let before = stats::PANICKED.load(Relaxed);
    let t = started(pool.start(key, 1, || -> Result<Vec<u8>> { panic!("injected reader panic") }));
    until("the panicked read", || t.ready());
    let error = pool.take(&key).unwrap().unwrap_err();
    assert!(error.contains("injected reader panic"), "{error}");
    assert!(stats::PANICKED.load(Relaxed) > before);
    drop(t);
    assert_eq!(pool.counts(), (0, 0, 0, 0));
    // The slot is free again: the next read runs.
    let (go, read) = gated(true);
    let t = started(pool.start(key, 1, read));
    go.send(()).unwrap();
    until("the next read", || t.ready());
    assert!(pool.take(&key).unwrap().is_ok());
}

/// Review P10 at the tier: a panicking reader falls back to the synchronous
/// read, which restores the same bytes.
#[test]
fn a_panicking_reader_falls_back_to_the_synchronous_restore() -> Result<()> {
    let d = tempfile::tempdir()?;
    let (data, state) = snapshot()?;
    let tokens = [23u32, 34];
    PrefixCache::disk_for_tests(d.path(), 0).store(&tokens, 1, 128, &state, false)?;
    let mut cache = PrefixCache::disk_for_tests(d.path(), 0);
    let key = cache.keys(&tokens, 1, 128)?[0].1;
    let t = started(cache.readers.start(key, 6, || -> Result<Vec<u8>> { panic!("injected reader panic") }));
    until("the panicked read", || t.ready());
    let (_, restored, _) = cache.restore_at(&tokens, &[1], 128)?.expect("synchronous fallback");
    assert_eq!(restored.encode_snapshot(1)?, data);
    drop(t);
    assert_eq!(cache.readers.counts(), (0, 0, 0, 0));
    Ok(())
}

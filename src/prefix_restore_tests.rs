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
    let t = started(cache.readers.start(key, 6, || anyhow::bail!("damaged KV payload")));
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

//! The title's reservations of memory, with the labels the title gave them.
//!
//! On the console every reservation says who may touch the memory:
//! `XMemVirtualAlloc`'s flags name the processors that reach it (CPU, GPU or
//! both) and its protection carries, above the host's bits, the GPU's access
//! (none, read-only, read-write), write-combining and coherence. The host has
//! no such bits and `larp_hle` drops them when it makes the reservation;
//! this table keeps them, by address.
//!
//! In diagnostics builds it also counts, per reservation, what this crate
//! does with the memory: the refreshes asked of its host copies of buffers,
//! the bytes read from it into them, the bytes read from it for any purpose
//! (textures, compares and diagnostics too), and the bytes fetched back and
//! compared after submissions. That is the title's own classification of memory set against
//! our copying, logged with the copy statistics.

// Only diagnostics builds count and log.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, fence};

/// What is counted per reservation.
#[derive(Clone, Copy)]
enum Count {
    /// Refreshes of a host copy whose range starts here.
    Refreshes,
    /// The bytes those refreshes were asked about.
    Asked,
    /// Their time in microseconds.
    RefreshUs,
    /// Reads of title memory into a buffer's host copy that start here.
    Reads,
    /// Bytes read from here into buffers' host copies.
    Read,
    /// Reads of title memory for any purpose that start here.
    AllReads,
    /// Bytes read from here for any purpose.
    AllRead,
    /// Ranges compared after a submission that start here.
    Compares,
    /// Bytes of here compared after submissions.
    Compared,
    /// Bytes of those written back into title memory.
    WrittenBack,
    /// Microseconds refreshes that start here spent asking the write watch
    /// or the guards which pages were written.
    AskUs,
    /// Bytes read into buffers' host copies, by [`Why`] ([`WHYS`] counts).
    Why,
    /// In memory the GPU owns ([`owned`]): refreshes of
    /// its host copies asked for and not made, and their bytes.
    Kept = 16,
    KeptBytes,
    /// Shader writes declared on its host copies and not compared or put
    /// back, and their bytes.
    Unbacked,
    UnbackedBytes,
    /// The title's GPU copies with a side here, done on the card between
    /// host copies instead of in title memory, and their bytes.
    OnCard,
    OnCardBytes,
    /// Bytes written into title memory here by copies done in title memory
    /// (`crate::host::copy_mapped`), counted only in memory the GPU owns
    /// (copy-backs are [`Count::WrittenBack`]).
    Into,
}

const COUNTS: usize = 23;

/// Why a buffer's host copy read title memory.
#[derive(Clone, Copy)]
pub(crate) enum Why {
    /// The page was never copied before.
    First,
    /// The write watch or the guards said the page was written since.
    Written,
    /// The memory is not watched: copied whole at every refresh.
    Unwatched,
    /// A root view read by the engine's size: copied whole, nothing asked.
    BySize,
    /// A final range, copied once per generation (`crate::finals`).
    Final,
}

const WHYS: usize = 5;
const WHY_WORDS: [&str; WHYS] =
    ["never copied before", "said written", "not watched", "a root view by size", "a final range's one copy"];

struct Region {
    base: usize,
    len: usize,
    /// The allocation type, XMem flags and protection as the title passed
    /// them.
    kind: u32,
    flags: u64,
    protect: u32,
    counts: [AtomicU64; COUNTS],
}

static REGIONS: RwLock<Vec<Region>> = RwLock::new(Vec::new());
/// The same counts for memory in no reservation.
static OUTSIDE: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// The title's alias pool is owned by the GPU: its host copies are the
/// only holders of its bytes.
///
/// The pool is the reservation `xmem_aliaspool_reserve_va` makes for the
/// render targets and pass-lifetime buffers of the alias groups; the
/// placer maps the same physical pages under resources whose pass ranges
/// do not overlap. No CPU write or read of a pool resource's bytes is in
/// the title's code, and no resource there gets initial data.
/// Mirrored like other title memory, every
/// copy-back into one resource's range marked the pages of every resource
/// sharing them as written, and the next refresh of each read them again
/// (128 MB a frame, with no write of the title's there).
///
/// A host copy of a range wholly in the pool is a buffer in the card's
/// memory with no CPU side: it is never refreshed from title memory,
/// shader writes to it are not snapshotted, compared or put back, and the
/// title's GPU copies to or from it are done on the card between host
/// copies (`crate::list`). What still reads or writes pool bytes in title
/// memory is counted per reservation ([`log`]).
///
/// How the title reserves its alias pool: `XMemVirtualAlloc(0, size,
/// MEM_RESERVE | 64 KiB pages, 0x23, 0x2404)` (`xmem_aliaspool_reserve_va`
/// 0x145EB1FA0, its only call). Of the title's 23 calls of
/// `XMemVirtualAlloc` no other passes these three: the pager's pool view
/// reserves with 0x23 and 0x2004 (GPU read-write, not write-combined), the
/// write-combined heap and the graphics heap's region 3 commit, and the
/// latter with flags 0x27. Write-combined, GPU read-write memory that only
/// physical pages ever back.
const POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);

/// Who made a range of [`OWNED`] the GPU's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Owner {
    /// An alias pool reservation.
    Pool,
    /// A buffer of the write-combined heap taken from its creation to its
    /// release (`crate::wcheap`).
    Taken,
}

/// The ranges the GPU owns, by start: (end, who made it the GPU's), paired
/// with O(1)-maintained per-owner bounds published through a seqlock.
struct OwnedTable {
    disjoint: bool,
    map: BTreeMap<usize, (usize, Owner)>,
    pool_count: usize,
    pool_min: usize,
    pool_max: usize,
    taken_count: usize,
    taken_min: usize,
    taken_max: usize,
}

impl OwnedTable {
    const fn new() -> Self {
        Self {
            disjoint: true,
            map: BTreeMap::new(),
            pool_count: 0,
            pool_min: usize::MAX,
            pool_max: 0,
            taken_count: 0,
            taken_min: usize::MAX,
            taken_max: 0,
        }
    }

    fn insert_taken(&mut self, start: usize, end: usize) -> bool {
        if meeting(&self.map, start, end).next().is_some() {
            return false;
        }
        self.map.insert(start, (end, Owner::Taken));
        self.taken_count += 1;
        self.taken_min = self.taken_min.min(start);
        self.taken_max = self.taken_max.max(end);
        true
    }

    fn remove_taken(&mut self, start: usize) -> Option<usize> {
        let Some(&(end, Owner::Taken)) = self.map.get(&start) else {
            return None;
        };
        self.map.remove(&start);
        if !self.disjoint {
            self.recompute_bounds();
            return Some(end);
        }
        self.taken_count -= 1;
        if self.taken_count == 0 {
            self.taken_min = usize::MAX;
            self.taken_max = 0;
        } else {
            // Ranges in `map` are strictly disjoint (`start < end`), so both
            // starts and ends increase monotonically in key order.
            if start == self.taken_min {
                self.taken_min = self
                    .map
                    .iter()
                    .find(|(_, v)| v.1 == Owner::Taken)
                    .map_or(usize::MAX, |(&s, _)| s);
            }
            if end == self.taken_max {
                self.taken_max = self
                    .map
                    .iter()
                    .rev()
                    .find(|(_, v)| v.1 == Owner::Taken)
                    .map_or(0, |(_, v)| v.0);
            }
        }
        Some(end)
    }

    fn recompute_bounds(&mut self) {
        self.disjoint = true;
        self.pool_count = 0;
        self.pool_min = usize::MAX;
        self.pool_max = 0;
        self.taken_count = 0;
        self.taken_min = usize::MAX;
        self.taken_max = 0;
        let mut prev_end = 0;
        for (&start, &(end, owner)) in &self.map {
            self.disjoint &= prev_end <= start && start < end;
            prev_end = prev_end.max(end);
            match owner {
                Owner::Pool => {
                    self.pool_count += 1;
                    self.pool_min = self.pool_min.min(start);
                    self.pool_max = self.pool_max.max(end);
                }
                Owner::Taken => {
                    self.taken_count += 1;
                    self.taken_min = self.taken_min.min(start);
                    self.taken_max = self.taken_max.max(end);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct OwnedSnapshot {
    pool_count: usize,
    pool_min: usize,
    pool_max: usize,
    taken_count: usize,
    taken_min: usize,
    taken_max: usize,
}

/// Cache-line-isolated seqlock summary of [`OwnedTable`].
///
/// Writers hold `OwnedIndex::table.write()`, so publishers are strictly
/// serialized. Readers take zero locks and zero atomic RMWs for the common
/// cases (single alias pool, zero/single taken buffer, or any query outside
/// the live pool/taken bounding boxes). An address inside a multi-entry
/// span, an overlapping table, or a concurrent publish can require the
/// exact `table.read()` lookup.
#[repr(align(64))]
struct OwnedFast {
    seq: AtomicU64,
    disjoint: AtomicBool,
    pool_count: AtomicUsize,
    pool_min: AtomicUsize,
    pool_max: AtomicUsize,
    taken_count: AtomicUsize,
    taken_min: AtomicUsize,
    taken_max: AtomicUsize,
}

impl OwnedFast {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            disjoint: AtomicBool::new(true),
            pool_count: AtomicUsize::new(0),
            pool_min: AtomicUsize::new(usize::MAX),
            pool_max: AtomicUsize::new(0),
            taken_count: AtomicUsize::new(0),
            taken_min: AtomicUsize::new(usize::MAX),
            taken_max: AtomicUsize::new(0),
        }
    }

    fn publish(&self, table: &OwnedTable) {
        let s = self.seq.load(Relaxed);
        debug_assert_eq!(s & 1, 0);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        self.disjoint.store(table.disjoint, Relaxed);
        self.pool_count.store(table.pool_count, Relaxed);
        self.pool_min.store(table.pool_min, Relaxed);
        self.pool_max.store(table.pool_max, Relaxed);
        self.taken_count.store(table.taken_count, Relaxed);
        self.taken_min.store(table.taken_min, Relaxed);
        self.taken_max.store(table.taken_max, Relaxed);
        self.seq.store(s.wrapping_add(2), Release);
    }

    #[inline]
    fn snapshot(&self) -> Option<OwnedSnapshot> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        if !self.disjoint.load(Relaxed) {
            return None;
        }
        let snap = OwnedSnapshot {
            pool_count: self.pool_count.load(Relaxed),
            pool_min: self.pool_min.load(Relaxed),
            pool_max: self.pool_max.load(Relaxed),
            taken_count: self.taken_count.load(Relaxed),
            taken_min: self.taken_min.load(Relaxed),
            taken_max: self.taken_max.load(Relaxed),
        };
        // Boehm (2012) §4: `fence(Acquire)` pairs with the writer's `fence(Release)`
        // after the odd `seq` store so relaxed payload loads cannot sink past the
        // re-check; `Acquire` on the final `seq` load strengthens the check cleanly.
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some(snap)
    }
}

struct OwnedIndex {
    table: RwLock<OwnedTable>,
    fast: OwnedFast,
}

impl OwnedIndex {
    const fn new() -> Self {
        Self {
            table: RwLock::new(OwnedTable::new()),
            fast: OwnedFast::new(),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, OwnedTable> {
        self.table.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, OwnedTable> {
        self.table.write().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn owned(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.pool_count == 1 && snap.pool_min <= at && end <= snap.pool_max {
                return true;
            }
            if snap.taken_count == 1 && snap.taken_min <= at && end <= snap.taken_max {
                return true;
            }
            let maybe_pool = snap.pool_count > 1 && snap.pool_min <= at && end <= snap.pool_max;
            let maybe_taken = snap.taken_count > 1 && snap.taken_min <= at && end <= snap.taken_max;
            if !maybe_pool && !maybe_taken {
                return false;
            }
        }
        self.read().map.range(..=at).next_back().is_some_and(|(_, v)| end <= v.0)
    }

    #[inline]
    fn touches_owned(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.pool_count == 1 && snap.pool_min < end && at < snap.pool_max {
                return true;
            }
            if snap.taken_count == 1 && snap.taken_min < end && at < snap.taken_max {
                return true;
            }
            let maybe_pool = snap.pool_count > 1 && snap.pool_min < end && at < snap.pool_max;
            let maybe_taken = snap.taken_count > 1 && snap.taken_min < end && at < snap.taken_max;
            if !maybe_pool && !maybe_taken {
                return false;
            }
        }
        meeting(&self.read().map, at, end).next().is_some()
    }

    #[inline]
    fn touches_taken(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.taken_count == 0 || !(snap.taken_min < end && at < snap.taken_max) {
                return false;
            }
            if snap.taken_count == 1 {
                return true;
            }
        }
        meeting(&self.read().map, at, end).any(|r| r.2 == Owner::Taken)
    }

    #[inline]
    fn in_taken(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.taken_count == 0 || !(snap.taken_min <= at && end <= snap.taken_max) {
                return false;
            }
            if snap.taken_count == 1 {
                return true;
            }
        }
        self.read()
            .map
            .range(..=at)
            .next_back()
            .is_some_and(|(_, v)| end <= v.0 && v.1 == Owner::Taken)
    }

    fn taken_meeting(&self, at: usize, len: usize) -> Vec<usize> {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.taken_count == 0 || !(snap.taken_min < end && at < snap.taken_max) {
                return Vec::new();
            }
            if snap.taken_count == 1 {
                return vec![snap.taken_min];
            }
        }
        meeting(&self.read().map, at, end)
            .filter(|r| r.2 == Owner::Taken)
            .map(|r| r.0)
            .collect()
    }

    /// The taken buffers sharing a byte with `[at, at + len)`, (start, end)
    /// each in order: the bounds a mirror of title memory must avoid
    /// (issue #266: windows over them show title memory's stale bytes).
    fn taken_ranges(&self, at: usize, len: usize) -> Vec<(usize, usize)> {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.taken_count == 0 || !(snap.taken_min < end && at < snap.taken_max) {
                return Vec::new();
            }
            if snap.taken_count == 1 {
                return vec![(snap.taken_min, snap.taken_max)];
            }
        }
        let mut out: Vec<(usize, usize)> = meeting(&self.read().map, at, end)
            .filter(|r| r.2 == Owner::Taken)
            .map(|r| (r.0, r.1))
            .collect();
        out.sort_unstable();
        out
    }

    /// The taken-free gap holding `[address, address + len)`: `(lo, hi)` with
    /// `lo <= address` and `address + len <= hi`, bounded by the taken
    /// buffers around it (`0` below the first, `usize::MAX` above the last).
    /// `None` if the range itself touches a taken buffer: no faithful
    /// window of title memory covers it (issue #266).
    fn taken_gap(&self, address: usize, len: usize) -> Option<(usize, usize)> {
        let end = address.saturating_add(len.max(1));
        let map = &self.read().map;
        if meeting(map, address, end).any(|r| r.2 == Owner::Taken) {
            return None;
        }
        let lo = map
            .range(..address)
            .rev()
            .find(|(_, v)| v.1 == Owner::Taken)
            .map(|(_, v)| v.0)
            .unwrap_or(0);
        let hi = map
            .range(address..)
            .find(|(_, v)| v.1 == Owner::Taken)
            .map(|(&s, _)| s)
            .unwrap_or(usize::MAX);
        Some((lo, hi))
    }

    fn pool_ranges(&self) -> Vec<(usize, usize)> {
        if let Some(snap) = self.fast.snapshot() {
            if snap.pool_count == 0 {
                return Vec::new();
            }
            if snap.pool_count == 1 {
                return vec![(snap.pool_min, snap.pool_max)];
            }
        }
        self.read()
            .map
            .iter()
            .filter(|(_, v)| v.1 == Owner::Pool)
            .map(|(&s, v)| (s, v.0))
            .collect()
    }

    #[inline]
    fn pool_range_of(&self, address: usize) -> Option<(usize, usize)> {
        if let Some(snap) = self.fast.snapshot() {
            if snap.pool_count == 0 || !(snap.pool_min <= address && address < snap.pool_max) {
                return None;
            }
            if snap.pool_count == 1 {
                return Some((snap.pool_min, snap.pool_max));
            }
        }
        self.read()
            .map
            .range(..=address)
            .next_back()
            .filter(|(_, v)| v.1 == Owner::Pool && address < v.0)
            .map(|(&s, v)| (s, v.0))
    }
}

/// The ranges the GPU owns, by start: (end, who made it the GPU's). They do
/// not overlap, so the range an address lies in is the last one starting
/// at or below it: a lookup by address, however many buffers are taken.
/// The alias pool's reservation alive: the title gives a pool back with
/// `VirtualFree`, which we do not see; its next pool's reservation, or
/// another reservation over its addresses, is what says it is gone
/// ([`reserved`]). Taken buffers come and
/// go with the title's creation and release ([`take`], [`untake`]).
static OWNED: OwnedIndex = OwnedIndex::new();
/// Whether a buffer has ever been taken, for diagnostics.
static EVER_TAKEN: AtomicBool = AtomicBool::new(false);
/// Taken buffers now, and their bytes.
static TAKEN_NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The frame each taken buffer was taken in, by start: said with what met
/// the buffer ([`taken_met`]). Locked after [`OWNED`], never before it.
static TAKEN_FRAME: std::sync::Mutex<BTreeMap<usize, u64>> = std::sync::Mutex::new(BTreeMap::new());

/// The taken buffers sharing a byte with `[at, at + len)`, for a log line:
/// of each its start, its length and the frame it was taken in.
/// Capped at 8 entries to avoid formatting multi-kilobyte strings while holding
/// `OWNED` + `TAKEN_FRAME` locks during gameplay.
fn taken_met(at: usize, len: usize) -> String {
    const MAX_SHOWN: usize = 8;
    let end = at.saturating_add(len.max(1));
    let owned = owned_map();
    let frames = TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let mut total = 0usize;
    let mut met: Vec<String> = Vec::with_capacity(MAX_SHOWN);
    for r in meeting(&owned.map, at, end).filter(|r| r.2 == Owner::Taken) {
        total += 1;
        if met.len() < MAX_SHOWN {
            let entry = match frames.get(&r.0) {
                Some(frame) => format!("{:#x}+{:#x} taken in frame {frame}", r.0, r.1 - r.0),
                None => format!("{:#x}+{:#x}", r.0, r.1 - r.0),
            };
            met.push(entry);
        }
    }
    met.reverse();
    if total > MAX_SHOWN {
        met.push(format!("... (+{} more)", total - MAX_SHOWN));
    }
    met.join(", ")
}

/// How many of a kind of read of bytes the GPU does not keep in title
/// memory are said one by one ([`stale_read`], [`window_over_taken`]);
/// after them, each one that doubles the count.
const SAID_EACH: u64 = 16;

fn owned_map() -> std::sync::RwLockReadGuard<'static, OwnedTable> {
    OWNED.read()
}

/// The ranges of `map` sharing a byte with `[at, end)`, highest first.
fn meeting(map: &BTreeMap<usize, (usize, Owner)>, at: usize, end: usize) -> impl Iterator<Item = (usize, usize, Owner)> + '_ {
    map.range(..end).rev().take_while(move |(_, v)| v.0 > at).map(|(&s, &(e, o))| (s, e, o))
}

/// How the title reserves its write-combined heap: `XMemVirtualAlloc(0,
/// size, MEM_COMMIT | MEM_RESERVE | 2 MiB pages, 0x283, 0x2404)` (memtype
/// 2, 0x141E1D4D6, its only call; `xmem_alloc_from_wc_heap` allocates from
/// it). Of the title's 23 calls of `XMemVirtualAlloc` no other passes these
/// three: the coherent heaps pass 0x183 and 0x22004, the nocache arena 64
/// KiB pages and 0x42404, the depth targets' private allocations 0x2004,
/// the alias pool 64 KiB pages and 0x23. CPU write-combined, GPU
/// read-write memory that the title's buffers with cpu_kind 0/1 are
/// allocated from (`crate::wcheap`).
const WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);

/// Inline capacity of the reservation summaries.
const HEAP_INLINE: usize = 8;

/// Inline capacity for [`WC_HEAPS`], [`COHERENT`], [`COMMITTED`],
/// [`EXEC_READ_FAST`] and [`GRAPHICS_HEAP_FAST`].
/// Lock-free seqlock snapshot of up to `INLINE` `[start, end)` ranges,
/// published under `REGIONS.write()` whenever [`reserved`] mutates the table.
///
/// A stable snapshot lets all three readers skip the region lock.
/// `in_execute_read` and `in_graphics_heap` also avoid allocations.
/// Overflow or a shadowed execute-read reservation sets `count` to
/// `usize::MAX` and sends readers to `REGIONS.read()`.
#[repr(align(64))]
struct RangeSnapshot<const INLINE: usize> {
    seq: AtomicU64,
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); INLINE],
}

impl<const INLINE: usize> RangeSnapshot<INLINE> {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; INLINE],
        }
    }

    /// Publishes `ranges`, or marks overflow (`None` or `len > INLINE`) so
    /// readers take the slow path. Caller MUST serialize writers (`REGIONS.write()`).
    fn publish(&self, ranges: Option<&[(usize, usize)]>) {
        let s = self.seq.load(Relaxed);
        debug_assert_eq!(s & 1, 0);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        match ranges {
            Some(slice) if slice.len() <= INLINE => {
                for (i, &(start, end)) in slice.iter().enumerate() {
                    self.slots[i].0.store(start, Relaxed);
                    self.slots[i].1.store(end, Relaxed);
                }
                self.count.store(slice.len(), Relaxed);
            }
            _ => {
                self.count.store(usize::MAX, Relaxed);
            }
        }
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// Whether `[at, end)` lies inside one published range, or `None` if a
    /// concurrent publish or overflow requires the `REGIONS.read()` fallback.
    #[inline]
    fn contains_range(&self, at: usize, end: usize, require_at_lt_end: bool) -> Option<bool> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let count = self.count.load(Relaxed);
        if count > INLINE {
            return None;
        }
        let mut hit = false;
        for i in 0..count {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= at && end <= e && (!require_at_lt_end || at < e) {
                hit = true;
                break;
            }
        }
        // Boehm (2012) §4: `fence(Acquire)` pairs with the writer's `fence(Release)`
        // after the odd `seq` store so relaxed payload loads cannot sink past the
        // re-check; `Acquire` on the final `seq` load strengthens the check cleanly.
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some(hit)
    }

    /// Copies the published ranges as `(u64, u64)`, or `None` on overflow /
    /// concurrent publish.
    fn copy_u64(&self) -> Option<Vec<(u64, u64)>> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let count = self.count.load(Relaxed);
        if count > INLINE {
            return None;
        }
        let mut out = [(0u64, 0u64); INLINE];
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            *dst = (self.slots[i].0.load(Relaxed) as u64, self.slots[i].1.load(Relaxed) as u64);
        }
        // Boehm (2012) §4: `fence(Acquire)` pairs with the writer's `fence(Release)`
        // after the odd `seq` store so relaxed payload loads cannot sink past the
        // re-check; `Acquire` on the final `seq` load strengthens the check cleanly.
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some(out[..count].to_vec())
    }
}

/// Lock-free snapshot of unshadowed [`GPU_EXECUTE_READ`] reservations.
static EXEC_READ_FAST: RangeSnapshot<HEAP_INLINE> = RangeSnapshot::new();

/// Lock-free snapshot of merged [`GRAPHICS_HEAP`] address runs.
static GRAPHICS_HEAP_FAST: RangeSnapshot<HEAP_INLINE> = RangeSnapshot::new();

/// The write-combined heap's reservations.
static WC_HEAPS: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
/// Whether [`WC_HEAPS`] holds any range.
static ANY_WC_HEAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether all of `[at, at + len)` lies in the write-combined heap's
/// reservation; a `len` of 0 asks about the byte at `at`.
pub(crate) fn in_wc_heap(at: usize, len: usize) -> bool {
    if !ANY_WC_HEAP.load(Relaxed) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    WC_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(base, n)| base <= at && end <= base + n)
}

/// Whether any of `[at, at + len)` lies in the write-combined heap.
pub(crate) fn meets_wc_heap(at: usize, len: usize) -> bool {
    if !ANY_WC_HEAP.load(Relaxed) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    WC_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(base, n)| base < end && at < base + n)
}

/// The parts of `[from, to)` in the write-combined heap, in order.
#[cfg(feature = "diagnostics")]
pub(crate) fn wc_heap_parts(from: usize, to: usize) -> Vec<(usize, usize)> {
    if !ANY_WC_HEAP.load(Relaxed) || from >= to {
        return Vec::new();
    }
    let mut parts: Vec<(usize, usize)> = WC_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|&&(base, n)| base < to && from < base + n)
        .map(|&(base, n)| (from.max(base), to.min(base + n)))
        .collect();
    parts.sort_unstable();
    parts
}

/// Whether these arguments of `XMemVirtualAlloc` are the write-combined
/// heap's ([`WC_HEAP`]).
pub(crate) fn is_wc_heap(kind: u32, flags: u64, protect: u32) -> bool {
    (kind, flags, protect) == WC_HEAP
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's.
fn wc_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if (kind, flags, protect) != WC_HEAP {
        return;
    }
    let mut heaps = WC_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(b, n)| b <= base && base + len <= b + n) {
        return;
    }
    heaps.push((base, len));
    ANY_WC_HEAP.store(true, Relaxed);
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{len:#x}"),
        "write-combined heap: its reservation (its buffers' final ranges)"
    );
}

/// The console's "GPU coherent" label in a reservation's protection. The
/// title's coherent heaps (memtypes 0, 4 and 5, its general heap) are made
/// with flags 0x183 and protection 0x22004; buffers with cpu_kind 2 or 3
/// are allocated from them.
const GPU_COHERENT: u32 = 0x2_0000;

/// The reservations whose protection carries [`GPU_COHERENT`].
static COHERENT: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
/// Whether [`COHERENT`] holds any range.
static ANY_COHERENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// coherent; a `len` of 0 asks about the byte at `at`.
pub(crate) fn in_coherent(at: usize, len: usize) -> bool {
    if !ANY_COHERENT.load(Relaxed) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    COHERENT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(base, n)| base <= at && end <= base + n)
}

/// A reservation of `[base, base + len)` with protection `protect`: noted
/// if it is labelled GPU coherent.
fn coherent(base: usize, len: usize, protect: u32) {
    if protect & GPU_COHERENT == 0 {
        return;
    }
    let mut all = COHERENT.write().unwrap_or_else(|e| e.into_inner());
    if all.iter().any(|&(b, n)| b <= base && base + len <= b + n) {
        return;
    }
    all.push((base, len));
    ANY_COHERENT.store(true, Relaxed);
}

/// The title's heaps committed at their reservation: the write-combined
/// heap and the coherent heaps, each made by one call that reserves and
/// commits it read-write (memtype 2,
/// and memtypes 0, 4 and 5, "commit 2 MB"). The runtime answers such a call
/// with plain committed memory and maps no view into it, the title has no
/// call that changes a protection, and it frees them only as it ends: their
/// bytes are readable for the run (`crate::safecopy::read`). The
/// write-combined heap committed as it is used (`crate::wcdemand`) stays
/// one of them: a read outside a live allocation commits its page.
static COMMITTED: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
/// Lock-free cache for the first 16 committed heaps (avoids RwLock contention
/// across translator threads on every `safecopy::read`).
const COMMITTED_FAST_CAP: usize = 16;
static COMMITTED_FAST: [(std::sync::atomic::AtomicUsize, std::sync::atomic::AtomicUsize); COMMITTED_FAST_CAP] =
    [const { (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0)) }; COMMITTED_FAST_CAP];
static COMMITTED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether all of `[at, at + len)` lies in one of the title's heaps
/// committed at their reservation; a `len` of 0 asks about the byte at
/// `at`.
#[inline]
pub(crate) fn in_committed_heap(at: usize, len: usize) -> bool {
    let count = COMMITTED_COUNT.load(std::sync::atomic::Ordering::Acquire);
    if count == 0 {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    let fast_n = count.min(COMMITTED_FAST_CAP);
    for slot in &COMMITTED_FAST[..fast_n] {
        let base = slot.0.load(Relaxed);
        let n = slot.1.load(Relaxed);
        if base <= at && end <= base + n {
            return true;
        }
    }
    if count <= COMMITTED_FAST_CAP {
        return false;
    }
    COMMITTED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .skip(COMMITTED_FAST_CAP)
        .any(|&(base, n)| base <= at && end <= base + n)
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's or one labelled GPU coherent, and the call
/// commits it readable and writable.
fn committed_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_READWRITE: u32 = 4;
    let heap = (kind, flags, protect) == WC_HEAP || protect & GPU_COHERENT != 0;
    if !heap || kind & MEM_COMMIT == 0 || protect & 0xff != PAGE_READWRITE {
        return;
    }
    let mut all = COMMITTED.write().unwrap_or_else(|e| e.into_inner());
    if all.iter().any(|&(b, n)| b <= base && base + len <= b + n) {
        return;
    }
    let idx = all.len();
    all.push((base, len));
    if idx < COMMITTED_FAST_CAP {
        COMMITTED_FAST[idx].0.store(base, Relaxed);
        COMMITTED_FAST[idx].1.store(len, Relaxed);
    }
    COMMITTED_COUNT.store(all.len(), std::sync::atomic::Ordering::Release);
}

/// Whether all of `[at, at + len)` is memory the GPU owns;
/// a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn owned(at: usize, len: usize) -> bool {
    OWNED.owned(at, len)
}

/// Whether any of `[at, at + len)` is memory the GPU owns.
#[inline]
pub(crate) fn touches_owned(at: usize, len: usize) -> bool {
    OWNED.touches_owned(at, len)
}

/// Whether any of `[at, at + len)` lies in a taken buffer
/// (`crate::wcheap`): a read of title memory there reads bytes the GPU no
/// longer keeps in it. Lock-free when no buffer is taken or `[at, at + len)`
/// lies outside the live taken-buffer span.
#[inline]
pub(crate) fn touches_taken(at: usize, len: usize) -> bool {
    OWNED.touches_taken(at, len)
}

/// Whether all of `[at, at + len)` lies in one taken buffer.
#[inline]
pub(crate) fn in_taken(at: usize, len: usize) -> bool {
    OWNED.in_taken(at, len)
}

/// The starts of the taken buffers sharing a byte with `[at, at + len)`.
pub(crate) fn taken_meeting(at: usize, len: usize) -> Vec<usize> {
    OWNED.taken_meeting(at, len)
}

/// The taken buffers sharing a byte with `[at, at + len)`, (start, end)
/// each in order.
pub(crate) fn taken_ranges(at: usize, len: usize) -> Vec<(usize, usize)> {
    OWNED.taken_ranges(at, len)
}

/// The taken-free gap holding `[address, address + len)`, bounded by the
/// taken buffers around it: `None` if the range itself touches a taken
/// buffer.
pub(crate) fn taken_gap(address: usize, len: usize) -> Option<(usize, usize)> {
    OWNED.taken_gap(address, len)
}

/// The buffer at `[start, start + len)` of the write-combined heap is the
/// GPU's from now on (`crate::wcheap`). False, and nothing changes, if any
/// of it is the GPU's already.
pub(crate) fn take(start: usize, len: usize) -> bool {
    let Some(end) = start.checked_add(len).filter(|_| len > 0) else { return false };
    let mut owned = OWNED.write();
    if !owned.insert_taken(start, end) {
        return false;
    }
    TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::frame::current());
    TAKEN_NOW[0].fetch_add(1, Relaxed);
    TAKEN_NOW[1].fetch_add(len as u64, Relaxed);
    OWNED.fast.publish(&owned);
    EVER_TAKEN.store(true, Relaxed);
    true
}

/// The taken buffer at `start` is no longer the GPU's (its release, or a
/// creation that failed). False if none was taken there.
pub(crate) fn untake(start: usize) -> bool {
    let mut owned = OWNED.write();
    let Some(end) = owned.remove_taken(start) else { return false };
    TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).remove(&start);
    TAKEN_NOW[0].fetch_sub(1, Relaxed);
    TAKEN_NOW[1].fetch_sub((end - start) as u64, Relaxed);
    OWNED.fast.publish(&owned);
    true
}

/// Taken buffers now and their bytes.
pub(crate) fn taken_now() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_NOW[i].load(Relaxed))
}

/// The alias pool's reservations now: (start, end).
pub(crate) fn pool_ranges() -> Vec<(usize, usize)> {
    OWNED.pool_ranges()
}

/// The alias pool's reservations the title has made ([`own`]): one for each
/// time it places the pool, the first and at every frame reset.
static POOL_PLACEMENTS: AtomicU64 = AtomicU64::new(0);

/// How many times the title has reserved its alias pool: a reservation at
/// addresses an earlier one had is another placement, with other pages
/// under them.
pub(crate) fn pool_placements() -> u64 {
    POOL_PLACEMENTS.load(Relaxed)
}

/// The alias pool's reservation that holds `address`.
#[inline]
pub(crate) fn pool_range_of(address: usize) -> Option<(usize, usize)> {
    OWNED.pool_range_of(address)
}

/// The pages of title memory in `[from, to)` that show a physical page now,
/// in address order, each with that page's name ([`MappedPages`]). `None`
/// where `larp_hle` cannot say without waiting, or gave no way to ask.
pub(crate) fn pool_pages(from: usize, to: usize) -> Option<Vec<(usize, [usize; 2])>> {
    let mut pages = Vec::new();
    MAPPED_PAGES.get()?(from, to, &mut pages).then_some(pages)
}

/// What `larp_hle`, which maps the title's physical pages
/// (`XMemMapPhysicalPages`), says is mapped in `[from, to)` now: for each
/// 64 KiB page of title memory there that shows a physical page, its
/// address and that page as two numbers, the same for one physical page
/// at every address it is mapped at. `false`, with nothing listed, where
/// it cannot say now without waiting.
pub type MappedPages = fn(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool;

/// [`MappedPages`], once `larp_hle` gives it ([`mapped_pages_from`]).
static MAPPED_PAGES: std::sync::OnceLock<MappedPages> = std::sync::OnceLock::new();

/// `larp_hle` gives the way to ask what physical pages are mapped where
/// ([`MappedPages`]): for the alias pool's layout on the host
/// ([`pool_pages`]) and its line ([`log_pool`]).
pub fn mapped_pages_from(pages: MappedPages) {
    let _ = MAPPED_PAGES.set(pages);
}

/// Logs what the alias pool's reservation holds on the card and in
/// physical pages: the host copies of buffers in it (`crate::shadow`), of
/// textures in it (`textures`: each one's title memory, start and end, and
/// its host copy's bytes, from `crate::resource::census`), and the
/// physical pages the title mapped under it ([`MappedPages`]): how many
/// distinct ones, how many of its addresses show one, and which of them
/// lie under a host copy. The title maps one physical page under several
/// resources whose passes do not overlap; a host copy is memory of its own
/// per resource.
///
/// `LARP_ALIAS_POOL_DUMP=1`: with it, a line for each resource of the
/// pool the layer knows (`all`: every texture whose object lies in it,
/// with its host copy's bytes or 0 and its kind; and the buffers' host
/// copies), with the physical pages under it as numbers of this dump's own
/// (runs `a-b`): which resources the title has share pages, for working out
/// offline how the host could share memory between them.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_pool(textures: &[(usize, usize, u64)], all: &[(usize, usize, u64, usize)]) {
    const PAGE: usize = 64 << 10;
    let mib = |v: u64| v as f64 / (1 << 20) as f64;
    let pool = pool_ranges();
    if pool.is_empty() {
        tracing::debug!("memory of the alias pool: no reservation of it alive");
        return;
    }
    let reserved: usize = pool.iter().map(|&(s, e)| e - s).sum();
    // The ranges of each kind of host copy, by start, each with the
    // highest end up to it (windows may overlap): an address page lies
    // under one of them if the highest end among those starting before the
    // page's end is past the page's start.
    fn under(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        ranges.sort_unstable();
        let mut high = 0;
        for range in &mut ranges {
            high = high.max(range.1);
            range.1 = high;
        }
        ranges
    }
    fn lies(ranges: &[(usize, usize)], at: usize) -> bool {
        let i = ranges.partition_point(|&(s, _)| s < at + PAGE);
        i > 0 && ranges[i - 1].1 > at
    }
    // Buffers' copies and windows', each as `crate::shadow` makes it in
    // the card's memory (64 KiB steps).
    let mut buffers = [0u64; 4];
    let mut buffer_ranges = Vec::new();
    static DUMP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LARP_ALIAS_POOL_DUMP").is_some_and(|v| v == "1"));
    let mut window_ranges = Vec::new();
    for &(from, to) in &pool {
        for (start, len, window) in crate::shadow::owned_in(from as u64, to as u64) {
            let i = if window { 2 } else { 0 };
            buffers[i] += 1;
            buffers[i + 1] += len.next_multiple_of(PAGE as u64);
            let range = (start as usize, (start + len) as usize);
            if window { window_ranges.push(range) } else { buffer_ranges.push(range) }
        }
    }
    let buffer_raw = buffer_ranges.clone();
    let buffer_ranges = under(buffer_ranges);
    let window_ranges = under(window_ranges);
    let texture_ranges = under(textures.iter().map(|&(s, e, _)| (s, e)).collect());
    let texture_host: u64 = textures.iter().map(|t| t.2).sum();
    let texture_title: u64 = textures.iter().map(|t| (t.1 - t.0) as u64).sum();
    let pages = match MAPPED_PAGES.get() {
        None => "physical pages not known: larp_hle gave no way to ask".to_owned(),
        Some(ask) => {
            // Asked with no lock of ours held: `larp_hle` calls into
            // this crate under its own lock.
            let mut mapped = Vec::new();
            let known = pool.iter().all(|&(from, to)| ask(from, to, &mut mapped));
            if known && *DUMP {
                // The physical pages by a number of this dump's, in the
                // order of their own names.
                let mut names: Vec<[usize; 2]> = mapped.iter().map(|m| m.1).collect();
                names.sort_unstable();
                names.dedup();
                let number: std::collections::HashMap<[usize; 2], usize> = names.iter().enumerate().map(|(i, &n)| (n, i)).collect();
                let by_address: std::collections::BTreeMap<usize, usize> = mapped.iter().map(|&(at, page)| (at, number[&page])).collect();
                let line = |kind: &str, start: usize, end: usize, host: u64| {
                    let mut runs = String::new();
                    let mut run: Option<(usize, usize)> = None;
                    let close = |run: (usize, usize), runs: &mut String| {
                        if !runs.is_empty() {
                            runs.push(',');
                        }
                        if run.0 == run.1 { runs.push_str(&run.0.to_string()) } else { runs.push_str(&format!("{}-{}", run.0, run.1)) }
                    };
                    for (_, &page) in by_address.range(start & !(PAGE - 1)..end) {
                        run = match run {
                            Some((a, b)) if page == b + 1 => Some((a, page)),
                            Some(r) => {
                                close(r, &mut runs);
                                Some((page, page))
                            }
                            None => Some((page, page)),
                        };
                    }
                    if let Some(r) = run {
                        close(r, &mut runs);
                    }
                    tracing::debug!("alias pool dump: {kind} at {start:#x} title bytes {} host bytes {host} pages {runs}", end - start);
                };
                tracing::debug!("alias pool dump: begins, {} physical pages, {} textures, {} buffers", names.len(), all.len(), buffer_raw.len());
                for &(start, end, host, kind) in all {
                    line(crate::resource::KINDS[kind], start, end, host);
                }
                for &(start, end) in &buffer_raw {
                    line("buffer", start, end, ((end - start) as u64).next_multiple_of(PAGE as u64));
                }
                tracing::debug!("alias pool dump: ends");
            }
            // Per address page: under a buffer's copy (1), a texture's (2),
            // a window's (4). Per physical page: how many address pages
            // show it, and the kinds of copy any of them lies under.
            let mut by_address = [0u64; 4];
            let mut physical: std::collections::HashMap<[usize; 2], (u64, u8)> =
                std::collections::HashMap::with_capacity(mapped.len());
            for &(at, page) in &mapped {
                let kinds = u8::from(lies(&buffer_ranges, at))
                    | u8::from(lies(&texture_ranges, at)) << 1
                    | u8::from(lies(&window_ranges, at)) << 2;
                for (bit, n) in by_address.iter_mut().take(3).enumerate() {
                    *n += u64::from(kinds >> bit & 1);
                }
                by_address[3] += u64::from(kinds == 0);
                let entry = physical.entry(page).or_default();
                entry.0 += 1;
                entry.1 |= kinds;
            }
            let shared: u64 = physical.values().filter(|p| p.0 > 1).map(|p| p.0).sum();
            let most = physical.values().map(|p| p.0).max().unwrap_or(0);
            // Distinct physical pages any of whose address pages lies under
            // a buffer's copy, a texture's, either, a window's, none of
            // these at any address.
            let mut distinct = [0u64; 5];
            for &(_, kinds) in physical.values() {
                distinct[0] += u64::from(kinds & 1 != 0);
                distinct[1] += u64::from(kinds & 2 != 0);
                distinct[2] += u64::from(kinds & 3 != 0);
                distinct[3] += u64::from(kinds & 4 != 0);
                distinct[4] += u64::from(kinds == 0);
            }
            let page_mib = |n: u64| mib(n * PAGE as u64);
            let [b, t, e, w, none] = distinct;
            if !known {
                "physical pages not known this time: a mapping call held their table".to_owned()
            } else {
                format!(
                    "address pages mapped {} ({:.1} MiB) of {}; distinct physical pages under them {} ({:.1} MiB); \
                     address pages whose physical page another address page of the pool shows too {}, the most address \
                     pages one physical page shows at {most}; distinct physical pages any of whose address pages lies \
                     under a buffer's host copy {b} ({:.1} MiB), a texture's {t} ({:.1} MiB), either {e} ({:.1} MiB), a \
                     window's {w} ({:.1} MiB), none of these at any address {none} ({:.1} MiB); address pages under a \
                     buffer's host copy {}, a texture's {}, a window's {}, none {}",
                    mapped.len(),
                    page_mib(mapped.len() as u64),
                    reserved / PAGE,
                    physical.len(),
                    page_mib(physical.len() as u64),
                    shared,
                    page_mib(b),
                    page_mib(t),
                    page_mib(e),
                    page_mib(w),
                    page_mib(none),
                    by_address[0],
                    by_address[1],
                    by_address[2],
                    by_address[3],
                )
            }
        }
    };
    // XAbstractor: promoted to info — the alias pool's layout is what the
    // CONVERT inventory needs (which reservations hold which volumes).
    tracing::info!(
        "memory of the alias pool: reserved {} ({:.1} MiB); host copies of buffers in it {} {:.1} MiB, of windows \
         outside buffers {} {:.1} MiB, of textures {} {:.1} MiB ({:.1} MiB of title memory); {pages}",
        pool.iter().map(|&(s, e)| format!("{s:#x}+{:#x}", e - s)).collect::<Vec<_>>().join(", "),
        mib(reserved as u64),
        buffers[0],
        mib(buffers[1]),
        buffers[2],
        mib(buffers[3]),
        textures.len(),
        mib(texture_host),
        mib(texture_title),
    );
}

/// The owned ranges as they change with a reservation of `[base, base +
/// len)`: added if it is the pool's, else, where we chose the address (not
/// a part of a reservation the title placed itself), cut out of the pool's
/// ranges: the pool that held those addresses was given back. Taken buffers
/// lie in the write-combined heap, which is never given back.
fn own(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if title_placed && (kind, flags, protect) != POOL {
        return;
    }
    let mut owned = OWNED.write();
    let end = base.saturating_add(len);
    let mut changed = false;
    if (kind, flags, protect) == POOL {
        POOL_PLACEMENTS.fetch_add(1, Relaxed);
        let held = owned.map.range(..=base).next_back().is_some_and(|(_, v)| end <= v.0);
        if !held {
            // One pool at a time: the title releases the whole pool before
            // it reserves the next (a frame reset, a rebuild), so the
            // ranges of an earlier one are free addresses by now.
            let gone: Vec<(usize, usize)> =
                owned.map.iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&b, v)| (b, v.0)).collect();
            for (b, e) in gone {
                owned.map.remove(&b);
                tracing::debug!(
                    base = format_args!("{b:#x}"),
                    len = format_args!("{:#x}", e - b),
                    "alias pool: a reservation of it was given back: the title reserved its next pool"
                );
            }
            owned.map.insert(base, (end, Owner::Pool));
            changed = true;
            tracing::debug!(
                base = format_args!("{base:#x}"),
                len = format_args!("{len:#x}"),
                "alias pool: its reservation (its memory is the GPU's)"
            );
        }
    } else if owned.pool_count > 0 {
        let cut: Vec<(usize, usize)> =
            meeting(&owned.map, base, end).filter(|r| r.2 == Owner::Pool).map(|r| (r.0, r.1)).collect();
        for (b, e) in cut {
            tracing::debug!(
                base = format_args!("{b:#x}"),
                len = format_args!("{:#x}", e - b),
                by = format_args!("{base:#x}+{len:#x}"),
                "alias pool: a reservation of it was given back: another reservation lies over it"
            );
            owned.map.remove(&b);
            if b < base {
                owned.map.insert(b, (base, Owner::Pool));
            }
            if end < e {
                owned.map.insert(end, (e, Owner::Pool));
            }
            changed = true;
        }
    }
    if changed {
        owned.recompute_bounds();
        OWNED.fast.publish(&owned);
    }
}

/// Rebuilds `snapshot` from `regions` for [`in_execute_read`].
fn publish_exec_read<const INLINE: usize>(snapshot: &RangeSnapshot<INLINE>, regions: &[Region]) {
    let mut out = [(0usize, 0usize); INLINE];
    let mut n = 0usize;
    for (idx, h) in regions.iter().enumerate() {
        if h.protect & GPU_EXECUTE_READ == 0 {
            continue;
        }
        let Some(h_end) = h.base.checked_add(h.len) else {
            snapshot.publish(None);
            return;
        };
        // Fast path is exact when no other reservation of smaller or equal
        // length overlaps `h`; otherwise fall back to the full `REGIONS` scan.
        let shadowed = regions.iter().enumerate().any(|(j, r)| {
            j != idx
                && r.len <= h.len
                && r.base < h_end
                && h.base < r.base.saturating_add(r.len)
        });
        if shadowed || n == INLINE {
            snapshot.publish(None);
            return;
        }
        out[n] = (h.base, h_end);
        n += 1;
    }
    snapshot.publish(Some(&out[..n]));
}

/// Rebuilds `snapshot` from `regions` for [`in_graphics_heap`] and [`graphics_heap`].
fn publish_graphics_heap<const INLINE: usize>(snapshot: &RangeSnapshot<INLINE>, regions: &[Region]) {
    let mut raw: Vec<(usize, usize)> = regions
        .iter()
        .filter(|r| r.flags == GRAPHICS_HEAP)
        .map(|r| (r.base, r.base.saturating_add(r.len)))
        .collect();
    raw.sort_unstable();
    let mut runs = [(0usize, 0usize); INLINE];
    let mut n = 0usize;
    for (start, end) in raw {
        if n > 0 && start <= runs[n - 1].1 {
            runs[n - 1].1 = runs[n - 1].1.max(end);
        } else if n < INLINE {
            runs[n] = (start, end);
            n += 1;
        } else {
            snapshot.publish(None);
            return;
        }
    }
    snapshot.publish(Some(&runs[..n]));
}

/// The title reserved `[base, base + len)` with these arguments of
/// `XMemVirtualAlloc`. A reservation inside an earlier one (the parts of a
/// placeholder the title split, each with its own protection) is kept beside
/// it: an address belongs to the smallest reservation that holds it.
/// `title_placed`: the title gave the address (a part of a reservation of
/// its own), we did not choose it.
pub fn reserved(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if len == 0 {
        return;
    }
    RESERVED.fetch_add(1, Relaxed);
    own(base, len, kind, flags, protect, title_placed);
    wc_heap(base, len, kind, flags, protect);
    coherent(base, len, protect);
    committed_heap(base, len, kind, flags, protect);
    let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = regions.iter_mut().find(|r| r.base == base && r.len == len) {
        (r.kind, r.flags, r.protect) = (kind, flags, protect);
    } else {
        regions.push(Region {
            base,
            len,
            kind,
            flags,
            protect,
            counts: [const { AtomicU64::new(0) }; COUNTS],
        });
    }
    publish_exec_read(&EXEC_READ_FAST, &regions);
    publish_graphics_heap(&GRAPHICS_HEAP_FAST, &regions);
}

fn smallest(regions: &[Region], at: usize) -> Option<&Region> {
    regions.iter().filter(|r| r.base <= at && at - r.base < r.len).min_by_key(|r| r.len)
}

/// The counters of the reservation `at` lies in, and where the next border
/// of any reservation above `at` is.
fn counters(regions: &[Region], at: usize) -> (&[AtomicU64; COUNTS], usize) {
    let border = regions
        .iter()
        .flat_map(|r| [r.base, r.base + r.len])
        .filter(|&b| b > at)
        .min()
        .unwrap_or(usize::MAX);
    (smallest(regions, at).map_or(&OUTSIDE, |r| &r.counts), border)
}

/// One event at `from` with `bytes[from..to)` split at the borders of the
/// reservations.
fn count(from: usize, to: usize, event: Count, bytes: Count) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = from;
    while at < to {
        let (c, border) = counters(&regions, at);
        if at == from {
            c[event as usize].fetch_add(1, Relaxed);
        }
        let upto = border.min(to);
        c[bytes as usize].fetch_add((upto - at) as u64, Relaxed);
        at = upto;
    }
}

/// The console's "GPU execute-read" label in a reservation's protection:
/// on the graphics heap only the transient pool carries it (R2;
/// the census line of reservation
/// 0xce90000+0x1b00000, protection 0x8404). The GPU never writes such
/// memory.
const GPU_EXECUTE_READ: u32 = 0x8000;

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// execute-read that is the smallest holding each of its bytes (no
/// reservation with labels of its own inside it meets the range).
#[inline]
pub(crate) fn in_execute_read(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    if let Some(hit) = EXEC_READ_FAST.contains_range(at, end, true) {
        return hit;
    }
    in_execute_read_slow(&REGIONS.read().unwrap_or_else(|e| e.into_inner()), at, end)
}

fn in_execute_read_slow(regions: &[Region], at: usize, end: usize) -> bool {
    let Some(holder) = smallest(regions, at) else {
        return false;
    };
    holder.protect & GPU_EXECUTE_READ != 0
        && end <= holder.base.saturating_add(holder.len)
        && !regions.iter().any(|r| r.base > at && r.base < end && r.len < holder.len)
}

/// The base of the smallest reservation that holds `address`, 0 if none does.
#[cfg(feature = "diagnostics")]
pub(crate) fn base_of(address: usize) -> usize {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions
        .iter()
        .filter(|r| r.base <= address && address - r.base < r.len)
        .min_by_key(|r| r.len)
        .map_or(0, |r| r.base)
}

/// The reservation at `base` (as [`base_of`] gives it) in words: its range
/// and what it is, by the class the layer knows it as, else by its labels.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(base: usize) -> String {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some(r) = regions.iter().filter(|r| r.base == base).min_by_key(|r| r.len) else {
        return "memory in no reservation".to_owned();
    };
    let class = if in_wc_heap(r.base, r.len) {
        "the write-combined heap".to_owned()
    } else if owned(r.base, r.len) {
        "the alias pool".to_owned()
    } else {
        format!("flags {:#x}, protection {:#x}: {}", r.flags, r.protect, words(r.flags, r.protect))
    };
    format!("reservation {:#x}+{:#x} ({class})", r.base, r.len)
}

/// A refresh of a host copy was asked about title memory `[from, from + len)`
/// and took `us`. The time goes to the reservation the range starts in.
pub(crate) fn refreshed(from: usize, len: usize, us: u64) {
    count(from, from + len, Count::Refreshes, Count::Asked);
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::RefreshUs as usize].fetch_add(us, Relaxed);
}

/// Title memory `[from, to)` was read into a buffer's host copy.
pub(crate) fn read(from: usize, to: usize) {
    count(from, to, Count::Reads, Count::Read);
}

/// Title memory `[from, to)` is read into a buffer's host copy for this
/// reason (counted beside [`read`]; what no caller gives a reason for shows
/// as the difference).
pub(crate) fn why(from: usize, to: usize, why: Why) {
    #[cfg(feature = "diagnostics")]
    crate::finals::reading(match why {
        Why::First | Why::Written | Why::Unwatched => crate::finals::Reader::Refresh,
        Why::BySize => crate::finals::Reader::BySize,
        Why::Final => crate::finals::Reader::Once,
    });
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = from;
    while at < to {
        let (c, border) = counters(&regions, at);
        let upto = border.min(to);
        c[Count::Why as usize + why as usize].fetch_add((upto - at) as u64, Relaxed);
        at = upto;
    }
}

/// A refresh that starts at `from` spent `us` asking which pages were
/// written.
pub(crate) fn asked(from: usize, us: u64) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::AskUs as usize].fetch_add(us, Relaxed);
}

/// Reservations told since the start ([`reserved`]): what a list taken
/// from [`with_flags`] is as old as.
static RESERVED: AtomicU64 = AtomicU64::new(0);

/// The count of reservations told so far.
pub(crate) fn told() -> u64 {
    RESERVED.load(Relaxed)
}

/// The reservations made with these XMem flags, as (base, bytes).
pub(crate) fn with_flags(flags: u64) -> Vec<(usize, usize)> {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions.iter().filter(|r| r.flags == flags).map(|r| (r.base, r.len)).collect()
}

/// The flags of the title's reservations that make up its graphics heap.
const GRAPHICS_HEAP: u64 = 0x27;

/// Whether `[at, end)` lies in the title's graphics heap.
#[inline]
pub(crate) fn in_graphics_heap(at: usize, end: usize) -> bool {
    if at >= end {
        return true;
    }
    if let Some(hit) = GRAPHICS_HEAP_FAST.contains_range(at, end, false) {
        return hit;
    }
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut reached = at;
    for (base, len) in regions {
        let region_end = base.saturating_add(len);
        if base <= reached && region_end > reached {
            reached = region_end;
        }
    }
    reached >= end
}

/// The title's graphics heap as runs of addresses `[start, end)`, in
/// order, reservations that touch joined: its transient pool and its frame
/// heaps, with the pools and record regions beside them.
/// The title hands memory there out anew
/// every frame; the reservations themselves stand for the run.
pub(crate) fn graphics_heap() -> Vec<(u64, u64)> {
    if let Some(runs) = GRAPHICS_HEAP_FAST.copy_u64() {
        return runs;
    }
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (base, len) in regions {
        let (start, end) = (base as u64, base.saturating_add(len) as u64);
        match runs.last_mut() {
            Some(run) if start <= run.1 => run.1 = run.1.max(end),
            _ => runs.push((start, end)),
        }
    }
    runs
}

/// `len` bytes at `from` were read by one of the two functions every read
/// of title memory goes through (`crate::host::copy_mapped`, `read_into`).
pub(crate) fn read_any(from: usize, len: usize) {
    count(from, from + len, Count::AllReads, Count::AllRead);
    #[cfg(feature = "diagnostics")]
    crate::finals::read(from, len);
}

/// Title memory `[from, from + len)` was compared with what shaders left in
/// its host copy after a submission, and `written` bytes of it put back.
pub(crate) fn compared(from: usize, len: usize, written: usize) {
    count(from, from + len, Count::Compares, Count::Compared);
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::WrittenBack as usize].fetch_add(written as u64, Relaxed);
}

/// A refresh of a host copy of memory the GPU owns was
/// asked for `[from, from + len)` and not made.
pub(crate) fn kept(from: usize, len: usize) {
    count(from, from + len, Count::Kept, Count::KeptBytes);
}

/// Shaders of a list may write `[from, from + len)` of
/// a host copy of memory the GPU owns; nothing is snapshotted, compared or
/// put back.
pub(crate) fn unbacked(from: usize, len: usize) {
    count(from, from + len, Count::Unbacked, Count::UnbackedBytes);
}

/// A GPU copy of the title's of `len` bytes from `src`
/// to `dst` was done on the card between host copies; counted where the
/// side the GPU owns is (the destination if both are).
pub(crate) fn on_card(dst: usize, src: usize, len: usize) {
    let at = if owned(dst, len) { dst } else { src };
    count(at, at + len, Count::OnCard, Count::OnCardBytes);
}

/// A copy done in title memory writes `[to, to + len)`.
pub(crate) fn into(to: usize, len: usize) {
    if !touches_owned(to, len) {
        return;
    }
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = to;
    while at < to + len {
        let (c, border) = counters(&regions, at);
        let upto = border.min(to + len);
        // (Only where the GPU owns the memory: the line is the pool's.)
        if owned(at, 1) {
            c[Count::Into as usize].fetch_add((upto - at) as u64, Relaxed);
        }
        at = upto;
    }
}

/// What still went through title memory where the GPU
/// owns it, by kind ([`REFUSED_WORDS`]): left undone, or done as before
/// where nothing else can be. Counted in every build, said once each.
pub(crate) static REFUSED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

const REFUSED_WORDS: [&str; 9] = [
    "rectangle lists whose vertices lie in it not drawn",
    "read backs into it not made (a pitch or offset the host cannot copy to)",
    "bottom-of-pipe writes into it made in title memory only",
    "constants in it read from title memory (no room on the card for the list)",
    "title copies over it not made (no host copy)",
    "windows of title memory outside buffers made in it",
    "windows of title memory made partly over a taken buffer (mirrored: their bytes there are title memory's)",
    "windows of title memory already over a buffer when it was taken (mirrored as before)",
    "title copies partly over it made in title memory (a side neither wholly the GPU's nor wholly not)",
];

/// Kinds of [`REFUSED`].
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    Rects,
    ReadBack,
    Write,
    Constants,
    Copy,
    Window,
    /// A window outside buffers made partly over a taken buffer.
    WindowPart,
    /// A window outside buffers that lay over a buffer when it was taken.
    WindowBefore,
    /// A title copy with a side partly in memory the GPU owns.
    CopyPart,
}

/// Something of kind `kind` at `[at, at + len)` went through title memory
/// that the GPU owns ([`REFUSED`]); said once per kind.
pub(crate) fn refused(kind: Refused, at: usize, len: usize) {
    if REFUSED[kind as usize].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            "memory the GPU owns: {} (said once; diagnostics builds count them with the reservations)",
            REFUSED_WORDS[kind as usize]
        );
    }
}

/// A window of title memory outside buffers, `[start, start + bytes)` for
/// an ask of `[at, at + len)` made at `asker`, lies partly over a taken
/// buffer: it is mirrored as any window, so on the card it shows title
/// memory's bytes there and not what the GPU wrote into the buffer.
/// Counted with [`REFUSED`] and said as an error, the first [`SAID_EACH`]
/// one by one with the buffers met and the frame.
#[cold]
pub(crate) fn window_over_taken(at: usize, len: usize, start: usize, bytes: usize, asker: &'static std::panic::Location<'static>) {
    let nth = REFUSED[Refused::WindowPart as usize].fetch_add(1, Relaxed) + 1;
    if nth <= SAID_EACH || nth.is_power_of_two() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            window = format_args!("{start:#x}+{bytes:#x}"),
            asker = %asker,
            nth,
            frame = crate::frame::current(),
            buffers = %taken_met(start, bytes),
            "memory the GPU owns: a window of title memory outside buffers is made partly over a buffer the \
             GPU owns: it shows title memory's bytes there, not what the GPU holds (the first 16 said, then \
             each that doubles the count)"
        );
    }
}

/// Reads of title memory inside taken buffers by the layer
/// (`crate::host::copy_mapped`, `read_into`): bytes the GPU no longer keeps
/// there, read all the same by a reader with no path to the card. Since the
/// start: reads, bytes; and per frame (taken by the frame lines).
pub(crate) static STALE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`STALE`] by where in the layer the read was made.
static STALE_AT: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, u64, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// A read of title memory `[at, at + len)` made at `from` met a taken
/// buffer ([`touches_taken`]): counted, and said as an error, a reader's
/// first [`SAID_EACH`] one by one with the buffers met and the frame: what
/// was read is not what the GPU holds, and whatever is made of it (a
/// buffer's copy on the card, a compare) is wrong from there on. (Said
/// once per reader as a warning, it stood unread at the second of the
/// upscaler's level change in three runs.)
#[cold]
pub(crate) fn stale_read(at: usize, len: usize, from: &'static std::panic::Location<'static>) {
    STALE[0].fetch_add(1, Relaxed);
    STALE[1].fetch_add(len as u64, Relaxed);
    STALE[2].fetch_add(1, Relaxed);
    STALE[3].fetch_add(len as u64, Relaxed);
    let nth = {
        let mut by = STALE_AT.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|e| std::ptr::eq(e.0, from)) {
            Some(e) => {
                e.1 += 1;
                e.2 += len as u64;
                e.1
            }
            None => {
                by.push((from, 1, len as u64));
                1
            }
        }
    };
    if nth <= SAID_EACH || nth.is_power_of_two() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            reader = %from,
            nth,
            frame = crate::frame::current(),
            buffers = %taken_met(at, len),
            "title memory read inside a buffer the GPU owns: the bytes there are not what the GPU holds \
             (a reader's first 16 said, then each that doubles its count)"
        );
    }
}

/// The stale reads by reader since the start, most bytes first.
pub(crate) fn stale_readers() -> Vec<(String, u64, u64)> {
    let by = STALE_AT.lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<(String, u64, u64)> = by.iter().map(|e| (e.0.to_string(), e.1, e.2)).collect();
    out.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

/// The console's protection bits in words.
fn words(flags: u64, protect: u32) -> String {
    let mut w = Vec::new();
    w.push(match flags & 3 {
        1 => "reached by the CPU only",
        2 => "reached by the GPU only",
        3 => "reached by both",
        _ => "reached by neither",
    });
    w.push(match protect & 0xff {
        1 => "CPU no access",
        2 => "CPU read-only",
        4 => "CPU read-write",
        _ => "CPU other",
    });
    for (bit, word) in [
        (0x400, "write-combined"),
        (0x800, "GPU no access"),
        (0x1000, "GPU read-only"),
        (0x2000, "GPU read-write"),
        (0x4000, "GPU execute"),
        (0x8000, "GPU execute-read"),
        (0x1_0000, "GPU execute-read-write"),
        (0x2_0000, "GPU coherent"),
        (0x4_0000, "GPU uncached"),
    ] {
        if protect & bit != 0 {
            w.push(word);
        }
    }
    w.join(", ")
}

/// Logs the counts per frame, the reservations with most bytes read first,
/// and once the whole table.
pub(crate) fn log(frames: f64) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    static TABLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if TABLE.swap(regions.len(), Relaxed) != regions.len() {
        tracing::debug!("  the title's reservations: {} (an address belongs to the smallest that holds it)", regions.len());
        let mut all: Vec<&Region> = regions.iter().collect();
        all.sort_by_key(|r| (r.base, std::cmp::Reverse(r.len)));
        for r in all {
            tracing::debug!(
                "  reservation {:#x}+{:#x} ({:.1} MB): allocation type {:#x}, XMem flags {:#x}, protection {:#x} ({})",
                r.base,
                r.len,
                r.len as f64 / 1e6,
                r.kind,
                r.flags,
                r.protect,
                words(r.flags, r.protect),
            );
        }
    }
    let take = |c: &[AtomicU64; COUNTS]| -> [f64; COUNTS] { std::array::from_fn(|i| c[i].swap(0, Relaxed) as f64 / frames) };
    let mut rows: Vec<(String, [f64; COUNTS])> = regions
        .iter()
        .map(|r| {
            (
                format!("{:#x}+{:#x} (flags {:#x}, protection {:#x}: {})", r.base, r.len, r.flags, r.protect, words(r.flags, r.protect)),
                take(&r.counts),
            )
        })
        .collect();
    rows.push(("none (memory in no reservation)".to_string(), take(&OUTSIDE)));
    rows.retain(|(_, c)| c.iter().any(|&v| v > 0.0));
    rows.sort_by(|a, b| b.1[Count::AllRead as usize].total_cmp(&a.1[Count::AllRead as usize]));
    let sum = |i: Count| rows.iter().map(|(_, c)| c[i as usize]).sum::<f64>();
    tracing::debug!(
        "  title memory by the title's reservations, per frame: {:.0} refreshes of buffers' host copies asked about {:.1} MB \
         in {:.1} ms; {:.1} MB read into those copies in {:.0} reads; {:.1} MB read for any purpose in {:.0} reads; {:.1} MB \
         compared after submissions in {:.0} ranges, {:.2} MB of it written back (bytes are split at the reservations' \
         borders; a refresh's time and a range's written-back bytes go where it starts)",
        sum(Count::Refreshes),
        sum(Count::Asked) / 1e6,
        sum(Count::RefreshUs) / 1e3,
        sum(Count::Read) / 1e6,
        sum(Count::Reads),
        sum(Count::AllRead) / 1e6,
        sum(Count::AllReads),
        sum(Count::Compared) / 1e6,
        sum(Count::Compares),
        sum(Count::WrittenBack) / 1e6,
    );
    for (name, c) in rows {
        let v = |i: Count| c[i as usize];
        tracing::debug!(
            "  by reservation {name}: {:.0} refreshes asked about {:.1} MB in {:.1} ms; {:.2} MB read into copies in {:.0} \
             reads; {:.2} MB read for any purpose in {:.0} reads; {:.2} MB compared in {:.0} ranges, {:.3} MB written back",
            v(Count::Refreshes),
            v(Count::Asked) / 1e6,
            v(Count::RefreshUs) / 1e3,
            v(Count::Read) / 1e6,
            v(Count::Reads),
            v(Count::AllRead) / 1e6,
            v(Count::AllReads),
            v(Count::Compared) / 1e6,
            v(Count::Compares),
            v(Count::WrittenBack) / 1e6,
        );
        let given: f64 = (0..WHYS).map(|i| c[Count::Why as usize + i]).sum();
        if v(Count::Read) > 0.0 || v(Count::AskUs) > 0.0 {
            let whys: Vec<String> = (0..WHYS)
                .filter(|&i| c[Count::Why as usize + i] > 0.0)
                .map(|i| format!("{} {:.2} MB", WHY_WORDS[i], c[Count::Why as usize + i] / 1e6))
                .collect();
            tracing::debug!(
                "    its refreshes asked what was written for {:.1} ms; read into copies because: {}; no reason given {:.2} MB",
                v(Count::AskUs) / 1e3,
                if whys.is_empty() { "nothing".to_owned() } else { whys.join(", ") },
                (v(Count::Read) - given).max(0.0) / 1e6,
            );
        }
        if (Count::Kept as usize..=Count::Into as usize).any(|i| c[i] > 0.0) {
            tracing::debug!(
                "    owned by the GPU: {:.0} refreshes of its host copies not made ({:.1} MB asked); {:.0} ranges shaders \
                 may write not compared ({:.1} MB); {:.1} of the title's copies done on the card between host copies \
                 ({:.2} MB); {:.3} MB written into its title memory by copies done there",
                v(Count::Kept),
                v(Count::KeptBytes) / 1e6,
                v(Count::Unbacked),
                v(Count::UnbackedBytes) / 1e6,
                v(Count::OnCard),
                v(Count::OnCardBytes) / 1e6,
                v(Count::Into) / 1e6,
            );
        }
    }
    {
        let owned: Vec<(usize, usize)> =
            owned_map().map.iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&s, v)| (s, v.0 - s)).collect();
        let [copies, bytes, windows] = crate::shadow::owned_copies();
        let refused: Vec<String> = REFUSED
            .iter()
            .zip(REFUSED_WORDS)
            .filter(|(n, _)| n.load(Relaxed) > 0)
            .map(|(n, w)| format!("{} {w}", n.load(Relaxed)))
            .collect();
        let [taken, taken_bytes] = taken_now();
        tracing::debug!(
            "  memory the GPU owns: {} alias pool ranges ({}) and {taken} taken buffers of the write-combined heap \
             ({:.1} MB); {copies} host copies alive in the card's memory ({:.1} MB), {windows} of them windows \
             outside buffers; since the start: {}",
            owned.len(),
            owned.iter().map(|(b, n)| format!("{b:#x}+{n:#x}")).collect::<Vec<_>>().join(", "),
            taken_bytes as f64 / 1e6,
            bytes as f64 / 1e6,
            if refused.is_empty() { "nothing went through title memory".to_owned() } else { refused.join("; ") },
        );
        if EVER_TAKEN.load(Relaxed) || STALE[0].load(Relaxed) > 0 {
            let frame = [STALE[2].swap(0, Relaxed), STALE[3].swap(0, Relaxed)];
            let readers = stale_readers();
            tracing::debug!(
                "  memory the GPU owns, title memory read inside taken buffers by readers with no path to the card \
                 (stale bytes): per frame {:.1} reads, {:.3} MB; since the start {} reads, {:.2} MB; by reader: {}",
                frame[0] as f64 / frames,
                frame[1] as f64 / 1e6 / frames,
                STALE[0].load(Relaxed),
                STALE[1].load(Relaxed) as f64 / 1e6,
                if readers.is_empty() {
                    "none".to_owned()
                } else {
                    readers.iter().take(12).map(|(at, n, b)| format!("{at} {n} reads {:.2} MB", *b as f64 / 1e6)).collect::<Vec<_>>().join(", ")
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_index_pool_taken_and_bounds_exactness() {
        let idx = OwnedIndex::new();
        let mut reference: BTreeMap<usize, (usize, Owner)> = BTreeMap::new();

        let check_all = |idx: &OwnedIndex, reference: &BTreeMap<usize, (usize, Owner)>| {
            let probes = [
                (0x0000usize, 0x100usize),
                (0x0FFF, 1),
                (0x1000, 0),
                (0x1000, 0x1000),
                (0x1800, 0x1000),
                (0x2000, 0),
                (0x2000, 0x1000),
                (0x2800, 0x1000),
                (0x3000, 0x1000),
                (0x4000, 0x1000),
                (0x4FFF, 1),
                (0x5000, 0x1000),
                (0x5800, 0x0800),
                (0x5800, 0x0801),
                (0x6000, 0x1000),
                (0x7000, 0x1000),
                (0x8000, 0x1000),
                (usize::MAX - 0x10, 0x10),
                (usize::MAX - 1, 1),
                (usize::MAX, 0),
                (usize::MAX, 1),
            ];
            for &(at, len) in &probes {
                let end = at.saturating_add(len.max(1));
                let ref_owned = reference.range(..=at).next_back().is_some_and(|(_, v)| end <= v.0);
                let ref_touches_owned = meeting(reference, at, end).next().is_some();
                let ref_touches_taken = meeting(reference, at, end).any(|r| r.2 == Owner::Taken);
                let ref_in_taken = reference
                    .range(..=at)
                    .next_back()
                    .is_some_and(|(_, v)| end <= v.0 && v.1 == Owner::Taken);
                let ref_taken_meeting: Vec<usize> = meeting(reference, at, end)
                    .filter(|r| r.2 == Owner::Taken)
                    .map(|r| r.0)
                    .collect();
                let ref_pool_of = reference
                    .range(..=at)
                    .next_back()
                    .filter(|(_, v)| v.1 == Owner::Pool && at < v.0)
                    .map(|(&s, v)| (s, v.0));

                assert_eq!(idx.owned(at, len), ref_owned, "owned({at:#x}, {len:#x})");
                assert_eq!(idx.touches_owned(at, len), ref_touches_owned, "touches_owned({at:#x}, {len:#x})");
                assert_eq!(idx.touches_taken(at, len), ref_touches_taken, "touches_taken({at:#x}, {len:#x})");
                assert_eq!(idx.in_taken(at, len), ref_in_taken, "in_taken({at:#x}, {len:#x})");
                assert_eq!(idx.taken_meeting(at, len), ref_taken_meeting, "taken_meeting({at:#x}, {len:#x})");
                assert_eq!(idx.pool_range_of(at), ref_pool_of, "pool_range_of({at:#x})");
            }
            let ref_pools: Vec<(usize, usize)> = reference
                .iter()
                .filter(|(_, v)| v.1 == Owner::Pool)
                .map(|(&s, v)| (s, v.0))
                .collect();
            assert_eq!(idx.pool_ranges(), ref_pools);
        };

        // 1. Empty table.
        check_all(&idx, &reference);

        // 2. Single alias pool [0x5000, 0x8000).
        {
            let mut t = idx.write();
            t.map.insert(0x5000, (0x8000, Owner::Pool));
            t.recompute_bounds();
            idx.fast.publish(&t);
            reference.insert(0x5000, (0x8000, Owner::Pool));
        }
        check_all(&idx, &reference);

        // 3. Single taken buffer adjacent to nothing [0x2000, 0x3000) — gap [0x3000, 0x5000) stays lock-free.
        {
            let mut t = idx.write();
            assert!(t.insert_taken(0x2000, 0x3000));
            assert!(!t.insert_taken(0x2800, 0x3800)); // overlapping rejected
            idx.fast.publish(&t);
            reference.insert(0x2000, (0x3000, Owner::Taken));
        }
        check_all(&idx, &reference);

        // 4. Multiple taken buffers, including one adjacent to the pool and one at usize::MAX.
        for &(s, e) in &[(0x1000, 0x2000), (0x4000, 0x5000), (usize::MAX - 0x10, usize::MAX)] {
            {
                let mut t = idx.write();
                assert!(t.insert_taken(s, e));
                idx.fast.publish(&t);
            }
            reference.insert(s, (e, Owner::Taken));
            check_all(&idx, &reference);
        }

        // 5. Cut the pool in the middle -> pool_count == 2.
        {
            let mut t = idx.write();
            t.map.remove(&0x5000);
            t.map.insert(0x5000, (0x6000, Owner::Pool));
            t.map.insert(0x7000, (0x8000, Owner::Pool));
            t.recompute_bounds();
            idx.fast.publish(&t);
            reference.remove(&0x5000);
            reference.insert(0x5000, (0x6000, Owner::Pool));
            reference.insert(0x7000, (0x8000, Owner::Pool));
        }
        check_all(&idx, &reference);

        // 6. Remove taken buffers in min -> max -> middle -> last order to exercise bound recomputation.
        for start in [0x1000, usize::MAX - 0x10, 0x2000, 0x4000] {
            {
                let mut t = idx.write();
                assert!(t.remove_taken(start).is_some());
                idx.fast.publish(&t);
            }
            reference.remove(&start);
            check_all(&idx, &reference);
        }
        // Removing a Pool key as Taken must fail.
        {
            let mut t = idx.write();
            assert!(t.remove_taken(0x5000).is_none());
            assert_eq!(t.taken_count, 0);
            assert_eq!(t.taken_min, usize::MAX);
            assert_eq!(t.taken_max, 0);
        }
        check_all(&idx, &reference);
    }

    #[test]
    fn owned_index_overlapping_ranges_use_the_locked_lookup() {
        let idx = OwnedIndex::new();
        {
            let mut table = idx.write();
            assert!(table.insert_taken(0x2000, 0x3000));
            table.map.insert(0x1000, (0x4000, Owner::Pool));
            table.recompute_bounds();
            idx.fast.publish(&table);
        }

        assert!(idx.fast.snapshot().is_none());
        assert!(!idx.owned(0x2800, 0x1000));
        assert_eq!(idx.pool_range_of(0x2800), None);
        {
            let mut table = idx.write();
            assert_eq!(table.remove_taken(0x2000), Some(0x3000));
            idx.fast.publish(&table);
        }
        assert!(idx.fast.snapshot().is_some());
        assert!(idx.owned(0x2800, 0x1000));
        assert_eq!(idx.pool_range_of(0x2800), Some((0x1000, 0x4000)));
    }

    #[test]
    fn owned_index_concurrent_seqlock_stress() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;

        const READERS: usize = 4;
        const ITERS: usize = 2_000;
        const POOL_BASE: usize = 0x5000_0000;
        const POOL_END: usize = 0x6000_0000;
        const GAP_ADDR: usize = 0x3000_0000;

        let idx = OwnedIndex::new();
        {
            let mut t = idx.write();
            t.map.insert(POOL_BASE, (POOL_END, Owner::Pool));
            t.recompute_bounds();
            idx.fast.publish(&t);
        }

        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (idx_ref, done_ref, start_ref) = (&idx, &done, &start);

        std::thread::scope(|s| {
            for r in 0..READERS {
                s.spawn(move || {
                    start_ref.wait();
                    let mut n = 0usize;
                    while !done_ref.load(Acquire) || n < 64 {
                        // Permanent pool must never disappear or look taken.
                        assert!(idx_ref.owned(POOL_BASE + 0x1000, 0x1000));
                        assert!(idx_ref.touches_owned(POOL_END - 0x10, 0x100));
                        assert_eq!(idx_ref.pool_range_of(POOL_BASE + 0x2000), Some((POOL_BASE, POOL_END)));
                        assert!(!idx_ref.touches_taken(POOL_BASE, 0x1000));
                        assert!(!idx_ref.in_taken(POOL_BASE, 0x1000));

                        // Permanent unowned gap between taken buffers and pool must stay clear.
                        assert!(!idx_ref.owned(GAP_ADDR, 0x1000));
                        assert!(!idx_ref.touches_owned(GAP_ADDR, 0x1000));
                        assert!(!idx_ref.touches_taken(GAP_ADDR, 0x1000));
                        assert!(idx_ref.pool_range_of(GAP_ADDR).is_none());

                        // Probing dynamic taken region must never panic or return inconsistent states.
                        let addr = 0x1000_0000 + ((n + r) & 31) * 0x1_0000;
                        let in_t = idx_ref.in_taken(addr, 0x1000);
                        if in_t {
                            assert!(idx_ref.pool_range_of(addr).is_none());
                        }
                        n += 1;
                    }
                });
            }

            s.spawn(move || {
                start_ref.wait();
                for step in 0..ITERS {
                    let slot = step & 31;
                    let base = 0x1000_0000 + slot * 0x1_0000;
                    {
                        let mut t = idx_ref.write();
                        if t.map.contains_key(&base) {
                            assert!(t.remove_taken(base).is_some());
                        } else {
                            assert!(t.insert_taken(base, base + 0x4000));
                        }
                        idx_ref.fast.publish(&t);
                    }
                }
                done_ref.store(true, Release);
            });
        });
    }

    #[test]
    fn exec_read_and_graphics_heap_snapshots_match_slow_path() {
        let make_region = |base: usize, len: usize, flags: u64, protect: u32| Region {
            base,
            len,
            kind: 0,
            flags,
            protect,
            counts: [const { AtomicU64::new(0) }; COUNTS],
        };

        // Case 1: unshadowed execute-read reservation nested inside a larger outer graphics-heap placeholder.
        let regions = vec![
            make_region(0x1000_0000, 0x1000_0000, GRAPHICS_HEAP, 0x2004),
            make_region(0x1200_0000, 0x0100_0000, GRAPHICS_HEAP, GPU_EXECUTE_READ | 0x404),
            make_region(0x2000_0000, 0x0400_0000, GRAPHICS_HEAP, 0x2004), // adjacent to first!
            make_region(0x3000_0000, 0x0200_0000, GRAPHICS_HEAP, 0x2004), // disjoint run
            make_region(0x4000_0000, 0x0200_0000, 0x183, 0x22004),        // non-graphics heap
        ];
        let exec_snap: RangeSnapshot<HEAP_INLINE> = RangeSnapshot::new();
        let gfx_snap: RangeSnapshot<HEAP_INLINE> = RangeSnapshot::new();
        publish_exec_read(&exec_snap, &regions);
        publish_graphics_heap(&gfx_snap, &regions);

        assert_eq!(exec_snap.count.load(Acquire), 1);
        assert_eq!(gfx_snap.copy_u64(), Some(vec![(0x1000_0000, 0x2400_0000), (0x3000_0000, 0x3200_0000)]));

        for &(at, len) in &[
            (0x0FFF_FFFFusize, 1usize),
            (0x1000_0000, 0x100),
            (0x11FF_FFFF, 2),
            (0x1200_0000, 0),
            (0x1200_0000, 0x0100_0000),
            (0x1200_0000, 0x0100_0001),
            (0x12FF_FFFF, 0),
            (0x1300_0000, 0),
            (0x1FFF_F000, 0x2000),
            (0x23FF_F000, 0x2000),
            (0x3000_0000, 0x0200_0000),
            (0x4000_0000, 0x1000),
            (usize::MAX, 1),
        ] {
            let end = at.saturating_add(len.max(1));
            assert_eq!(
                exec_snap.contains_range(at, end, true),
                Some(in_execute_read_slow(&regions, at, end)),
                "exec_read({at:#x}, {len:#x})"
            );
            // Compare graphics heap snapshot against slow merge algorithm.
            let mut gh: Vec<(usize, usize)> = regions
                .iter()
                .filter(|r| r.flags == GRAPHICS_HEAP)
                .map(|r| (r.base, r.len))
                .collect();
            gh.sort_unstable();
            let mut reached = at;
            for (b, n) in gh {
                if b <= reached && b.saturating_add(n) > reached {
                    reached = b.saturating_add(n);
                }
            }
            let slow_gfx = reached >= end;
            let fast_gfx = if at >= end {
                true
            } else {
                gfx_snap.contains_range(at, end, false).unwrap()
            };
            assert_eq!(fast_gfx, slow_gfx, "graphics_heap({at:#x}..{end:#x})");
        }

        // Case 2: smaller nested non-execute-read reservation shadows execute-read -> must mark overflow.
        let mut shadowed = regions;
        shadowed.push(make_region(0x1210_0000, 0x0010_0000, GRAPHICS_HEAP, 0x2004));
        publish_exec_read(&exec_snap, &shadowed);
        assert_eq!(exec_snap.count.load(Acquire), usize::MAX);
        assert_eq!(exec_snap.contains_range(0x1200_0000, 0x1200_0100, true), None);

        // Case 3: equal-length overlapping reservation shadows execute-read -> must mark overflow.
        let mut equal_overlap = vec![
            make_region(0x5000_0000, 0x1000, GRAPHICS_HEAP, GPU_EXECUTE_READ),
            make_region(0x5000_0800, 0x1000, GRAPHICS_HEAP, 0x2004),
        ];
        publish_exec_read(&exec_snap, &equal_overlap);
        assert_eq!(exec_snap.count.load(Acquire), usize::MAX);
        equal_overlap.pop();
        publish_exec_read(&exec_snap, &equal_overlap);
        assert_eq!(exec_snap.count.load(Acquire), 1);
        assert_eq!(exec_snap.contains_range(0x5000_0000, 0x5000_1000, true), Some(true));

        // Case 4: > INLINE disjoint graphics-heap runs -> must mark overflow cleanly.
        let many_gfx: Vec<Region> = (0..=HEAP_INLINE)
            .map(|i| make_region((i + 1) * 0x1000_0000, 0x1000, GRAPHICS_HEAP, 0x2004))
            .collect();
        publish_graphics_heap(&gfx_snap, &many_gfx);
        assert_eq!(gfx_snap.count.load(Acquire), usize::MAX);
        assert_eq!(gfx_snap.contains_range(0x1000_0000, 0x1000_0100, false), None);
        assert_eq!(gfx_snap.copy_u64(), None);
    }

    #[test]
    fn range_snapshot_concurrent_publish_never_tears() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;

        const READERS: usize = 4;
        let snap: RangeSnapshot<4> = RangeSnapshot::new();
        let set_a = [(0x1000usize, 0x2000usize), (0x3000, 0x4000)];
        let set_b = [(0x5000usize, 0x6000usize), (0x7000, 0x8000), (0x9000, 0xA000)];
        snap.publish(Some(&set_a));

        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (snap_ref, done_ref, start_ref) = (&snap, &done, &start);

        std::thread::scope(|s| {
            for _ in 0..READERS {
                s.spawn(move || {
                    start_ref.wait();
                    while !done_ref.load(Acquire) {
                        if let Some(runs) = snap_ref.copy_u64() {
                            let is_a = runs == [(0x1000, 0x2000), (0x3000, 0x4000)];
                            let is_b = runs == [(0x5000, 0x6000), (0x7000, 0x8000), (0x9000, 0xA000)];
                            assert!(is_a || is_b, "torn RangeSnapshot observed: {runs:?}");
                        }
                        if let Some(hit_gap) = snap_ref.contains_range(0x2400, 0x2500, true) {
                            assert!(!hit_gap);
                        }
                    }
                });
            }
            s.spawn(move || {
                start_ref.wait();
                for i in 0..5_000usize {
                    match i % 3 {
                        0 => snap_ref.publish(Some(&set_a)),
                        1 => snap_ref.publish(Some(&set_b)),
                        _ => snap_ref.publish(None),
                    }
                }
                snap_ref.publish(Some(&set_a));
                done_ref.store(true, Release);
            });
        });
        assert_eq!(snap.copy_u64(), Some(vec![(0x1000, 0x2000), (0x3000, 0x4000)]));
    }

    /// `taken_ranges` bounds and `taken_gap` clipping for issue #266:
    /// mirrors of title memory must avoid taken buffers, and an ask inside
    /// one gets no window.
    #[test]
    fn taken_ranges_and_gap_bound_mirrors_around_taken_buffers() {
        let idx = OwnedIndex::new();
        // Empty table: nothing met, the whole space is the gap.
        assert!(idx.taken_ranges(0x1000, 0x1000).is_empty());
        assert_eq!(idx.taken_gap(0x1000, 0x1000), Some((0, usize::MAX)));

        // A pool reservation is not a taken buffer, and is ignored by both.
        {
            let mut t = idx.write();
            t.map.insert(0x5000, (0x8000, Owner::Pool));
            assert!(t.insert_taken(0x2000, 0x3000));
            assert!(t.insert_taken(0x4000, 0x5000));
            assert!(t.insert_taken(usize::MAX - 0x10, usize::MAX));
            t.recompute_bounds();
            idx.fast.publish(&t);
        }

        // Ranges met: exact bounds, in order, pools excluded. Ranges only
        // adjacent to a taken buffer meet nothing.
        assert_eq!(idx.taken_ranges(0x1000, 0x2000), vec![(0x2000, 0x3000)]);
        assert_eq!(
            idx.taken_ranges(0x1000, 0x8000),
            vec![(0x2000, 0x3000), (0x4000, 0x5000)]
        );
        assert_eq!(
            idx.taken_ranges(usize::MAX - 0x20, 0x20),
            vec![(usize::MAX - 0x10, usize::MAX)]
        );
        assert!(idx.taken_ranges(0x5000, 0x1000).is_empty());
        assert!(idx.taken_ranges(0x3000, 0x1000).is_empty());

        // Gaps: bounded by the taken buffers around them.
        assert_eq!(idx.taken_gap(0x1000, 0x1000), Some((0, 0x2000)));
        assert_eq!(idx.taken_gap(0x3000, 0x1000), Some((0x3000, 0x4000)));
        assert_eq!(idx.taken_gap(0x6000, 0x1000), Some((0x5000, usize::MAX - 0x10)));

        // Touching or inside a taken buffer: no gap.
        assert_eq!(idx.taken_gap(0x2000, 1), None);
        assert_eq!(idx.taken_gap(0x2FFF, 1), None);
        assert_eq!(idx.taken_gap(0x1FFF, 2), None);
        assert_eq!(idx.taken_gap(0x2FFF, 0x1001), None);
        assert_eq!(idx.taken_gap(usize::MAX - 0x10, 1), None);

        // A single taken buffer exercises the snapshot fast paths.
        let one = OwnedIndex::new();
        {
            let mut t = one.write();
            assert!(t.insert_taken(0x9000, 0xA000));
            t.recompute_bounds();
            one.fast.publish(&t);
        }
        assert_eq!(one.taken_ranges(0x9500, 0x100), vec![(0x9000, 0xA000)]);
        assert!(one.taken_ranges(0xB000, 0x100).is_empty());
        assert_eq!(one.taken_gap(0x1000, 0x100), Some((0, 0x9000)));
        assert_eq!(one.taken_gap(0xB000, 0x100), Some((0xA000, usize::MAX)));
        assert_eq!(one.taken_gap(0x9500, 0x100), None);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_owned_and_exec_read_vs_rwlock() {
        use std::time::Instant;

        let idx = OwnedIndex::new();
        let old_owned: RwLock<BTreeMap<usize, (usize, Owner)>> = RwLock::new(BTreeMap::new());
        {
            let mut t = idx.write();
            let mut old = old_owned.write().unwrap();
            t.map.insert(0x5_0000_0000, (0x5_4000_0000, Owner::Pool));
            old.insert(0x5_0000_0000, (0x5_4000_0000, Owner::Pool));
            for i in 0..256usize {
                let b = 0x2_0000_0000 + i * 0x20_0000;
                assert!(t.insert_taken(b, b + 0x10_0000));
                old.insert(b, (b + 0x10_0000, Owner::Taken));
            }
            t.recompute_bounds();
            idx.fast.publish(&t);
        }

        // Typical mix: graphics heap / coherent heap misses + alias pool hits.
        let fast_probes = [
            (0x1_2340_0000usize, 0x1000usize),
            (0x3_4560_0000usize, 0x1000usize),
            (0x5_1234_0000usize, 0x4000usize),
            (0x4_0000_1000usize, 0x2000usize),
        ];
        // Worst-case fallback mix: inside the multi-taken [taken_min, taken_max)
        // bounding box (hits, gaps, and offset reads all fall back to `OWNED.read()`).
        let in_span_probes = [
            (0x2_0000_0000usize, 0x1000usize),
            (0x2_0010_4000usize, 0x1000usize),
            (0x2_0020_8000usize, 0x2000usize),
            (0x2_1000_0000usize, 0x4000usize),
        ];
        let threads = 8usize;
        let iters = 1_000_000usize;

        for (label, probes) in [
            ("early-out (1 pool + outside taken span)", fast_probes),
            ("in-span fallback (inside 256-taken span)", in_span_probes),
        ] {
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let mut hits = 0usize;
                        for i in 0..iters {
                            let (at, len) = probes[i & 3];
                            let end = at.saturating_add(len.max(1));
                            let ok = old_owned
                                .read()
                                .unwrap()
                                .range(..=at)
                                .next_back()
                                .is_some_and(|(_, v)| end <= v.0);
                            hits += usize::from(ok);
                        }
                        std::hint::black_box(hits);
                    });
                }
            });
            let old_dt = t0.elapsed();

            let t1 = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let mut hits = 0usize;
                        for i in 0..iters {
                            let (at, len) = probes[i & 3];
                            hits += usize::from(idx.owned(at, len));
                        }
                        std::hint::black_box(hits);
                    });
                }
            });
            let new_dt = t1.elapsed();

            eprintln!(
                "8T x {iters} owned() [{label}]: old(RwLock+BTreeMap)={:.2} ms -> new(OwnedIndex seqlock)={:.2} ms, speedup={:.2}x",
                old_dt.as_secs_f64() * 1e3,
                new_dt.as_secs_f64() * 1e3,
                old_dt.as_secs_f64() / new_dt.as_secs_f64(),
            );
        }
    }
}

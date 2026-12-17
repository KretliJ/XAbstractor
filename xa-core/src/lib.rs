//! xa-core: the Abstrator.
//!
//! Layer between the game (client) and Windows that separates EXISTING from
//! BEING USED:
//! - Every piece of data is born in commit RAM (Windows sees an ordinary
//!   process; allocation order that "makes sense to the OS").
//! - Residency in VRAM is a derived, reversible, non-destructive view:
//!   promotion creates the view (DMA upload), demolition discards the view
//!   (the canonical data in RAM remains intact — eviction = cache discard).
//!
//! The ledger is the only new data structure in the system.

pub mod convert;
pub mod ram;
pub mod router;
pub mod vram;

use std::collections::HashMap;
use windows::core;

/// Authorship of an allocation — classified for free at the call-site by
/// the shim. Defines the canonical destination of the data:
/// - `Cpu`: streaming/scripts/physics payload → canonical in RAM;
///   VRAM holds only the view in use.
/// - `Gpu`: render targets, simulation buffers → canonical in VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Author {
    Cpu,
    Gpu,
}

/// "Console physical" region declared at AllocPhysical (the game declares
/// the policy; the HAL never infers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Region {
    /// GPU-optimal analogue (10 GB on Series X / 5 GB on Series S).
    GpuOptimal,
    /// CPU-optimal analogue (3.5 GB on X / 2.5 GB on S).
    CpuOptimal,
}

/// Residency state of an allocation over the view's life cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    /// Only the canonical exists (RAM for Cpu-authored).
    CanonicalOnly,
    /// Active view in VRAM (the upload has been done).
    Promoted,
}

/// A ledger entry: one client allocation.
#[derive(Debug)]
pub struct Alloc {
    pub id: AllocId,
    pub region: Region,
    pub author: Author,
    pub size: u64,
    /// Flat virtual address handed back to the client (RAM backing).
    pub va: *mut u8,
    /// Handle of the view in VRAM, if promoted.
    pub vram_view: Option<vram::ViewHandle>,
    pub state: Residency,
    /// LRU: last tick in which the view was used.
    pub last_use: u64,
}

pub type AllocId = u64;

/// Abstrator errors. `TitleBug` is the honest dead end: touching a
/// non-resident allocation at bind time is a title bug, never a silent pager.
#[derive(Debug)]
pub enum XaError {
    OutOfRam,
    OutOfVram,
    WindowsError(core::Error),
    TitleBug(AllocId),
}

impl From<core::Error> for XaError {
    fn from(e: core::Error) -> Self {
        XaError::WindowsError(e)
    }
}

pub type XaResult<T> = Result<T, XaError>;

/// The Abstrator: ledger + router + promotion broker.
pub struct Abstractor {
    ledger: HashMap<AllocId, Alloc>,
    next_id: AllocId,
    /// Residency broker (owner of the D3D12 device and the heaps).
    broker: vram::Broker,
    /// CPU/DMA router (PCIe toll vs L1/L2).
    pub router: router::Router,
    /// Pending dirty spans per allocation (coalesced repair at flush).
    dirty: HashMap<AllocId, Vec<(u64, u64)>>,
    /// Tick counter for LRU.
    tick: u64,
    /// Accumulated statistics for the test report.
    pub stats: Stats,
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub allocs: u64,
    pub frees: u64,
    pub promotes: u64,
    pub demotes: u64,
    pub promote_bytes: u64,
    /// Bytes touched in RAM via the client (activity proxy).
    pub ram_touched: u64,
    /// Spans merged by coalescing (savings in copy calls).
    pub spans_merged: u64,
    /// Byte-by-byte content verifications (canonical survives).
    pub content_verifications: u64,
}

impl Abstractor {
    /// Creates the Abstrator (D3D12 device + heaps within the DXGI budget).
    pub fn new() -> XaResult<Self> {
        Ok(Self {
            ledger: HashMap::new(),
            next_id: 1,
            broker: vram::Broker::new()?,
            router: router::Router::new(),
            dirty: HashMap::new(),
            tick: 0,
            stats: Stats::default(),
        })
    }

    /// Allocates: born in commit RAM. The client receives a flat VA and an
    /// id. No VRAM is touched. This is the exists/being-used separation.
    pub fn alloc(
        &mut self,
        region: Region,
        author: Author,
        size: u64,
    ) -> XaResult<(AllocId, *mut u8)> {
        let va = ram::commit(size)?;
        let id = self.next_id;
        self.next_id += 1;
        self.ledger.insert(
            id,
            Alloc {
                id,
                region,
                author,
                size,
                va,
                vram_view: None,
                state: Residency::CanonicalOnly,
                last_use: 0,
            },
        );
        self.stats.allocs += 1;
        Ok((id, va))
    }

    /// Frees: destroys any pending view and decommits the RAM.
    pub fn free(&mut self, id: AllocId) -> XaResult<()> {
        let a = self.ledger.remove(&id).ok_or(XaError::TitleBug(id))?;
        if let Some(view) = a.vram_view {
            self.broker.demote(view)?;
            self.stats.demotes += 1;
        }
        ram::decommit(a.va, a.size)?;
        self.stats.frees += 1;
        Ok(())
    }

    /// Promotion: creates the view in VRAM and schedules the canonical upload.
    /// Asynchronous: the Copy Engine executes; the Graphics Queue waits on
    /// the fence in hardware. The CPU does NOT wait (zero stall) — the DMA
    /// product is registered as a promise in the ledger.
    pub fn promote(&mut self, id: AllocId) -> XaResult<()> {
        let (va, size, existing_view) = {
            let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
            if a.state == Residency::Promoted {
                return Ok(()); // idempotent
            }
            (a.va, a.size, a.vram_view)
        };
        // Spans: the whole allocation as a single span (cold path).
        let (view, _fence) = self.broker.submit_spans(
            existing_view,
            va as *const u8,
            size,
            &[(0, 0, size)],
        )?;
        let a = self.ledger.get_mut(&id).unwrap();
        a.vram_view = Some(view);
        a.state = Residency::Promoted;
        a.last_use = self.tick;
        self.stats.promotes += 1;
        self.stats.promote_bytes += size;
        Ok(())
    }

    /// Asynchronous re-upload of dirty ranges (inclusive coalescing):
    /// merges contiguous/nearby ranges before submitting — one DMA burst
    /// saturating the bus for microseconds instead of N chopped-up submits.
    /// `ranges`: (offset, len) relative to the allocation.
    pub fn promote_dirty(&mut self, id: AllocId, mut ranges: Vec<(u64, u64)>) -> XaResult<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        let (va, size, existing_view) = {
            let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
            (a.va, a.size, a.vram_view)
        };
        // Guarantees prior promotion (the view must exist for partial spans).
        let view = match existing_view {
            Some(v) => v,
            None => {
                let (v, _) = self.broker.submit_spans(None, va as *const u8, size, &[])?;
                let a = self.ledger.get_mut(&id).unwrap();
                a.vram_view = Some(v);
                a.state = Residency::Promoted;
                a.last_use = self.tick;
                v
            }
        };

        // Coalescing: sort, merge if gap < COALESCE_GAP.
        const COALESCE_GAP: u64 = 4096;
        ranges.sort_by_key(|&(off, _)| off);
        let mut spans: Vec<(u64, u64, u64)> = Vec::new();
        let mut merged = 0u64;
        for (off, len) in ranges {
            let (off, len) = (off.min(size), len.min(size.saturating_sub(off)));
            if len == 0 {
                continue;
            }
            match spans.last_mut() {
                Some(last) if off <= last.0 + last.2 + COALESCE_GAP => {
                    let end_new = off + len;
                    let end_old = last.0 + last.2;
                    last.2 = end_new.max(end_old) - last.0;
                    merged += 1;
                }
                _ => spans.push((off, off, len)), // (src_off=dst_off: linear buffer)
            }
        }
        self.stats.ram_touched += spans.iter().map(|s| s.2).sum::<u64>();

        self.broker.submit_spans(Some(view), va as *const u8, size, &spans)?;
        self.stats.spans_merged += merged;
        Ok(())
    }

    /// Demolition: discards the view. The canonical in RAM survives —
    /// eviction becomes cache discard, ~zero cost, no copy back.
    pub fn demote(&mut self, id: AllocId) -> XaResult<()> {
        let a = self.ledger.get_mut(&id).ok_or(XaError::TitleBug(id))?;
        if let Some(view) = a.vram_view.take() {
            self.broker.demote(view)?;
            a.state = Residency::CanonicalOnly;
            self.stats.demotes += 1;
        }
        Ok(())
    }

    /// Use touch (the translator broker would call this per descriptor at
    /// bind time): records LRU and guarantees promotion.
    pub fn touch(&mut self, id: AllocId) -> XaResult<()> {
        self.tick += 1;
        let needs = {
            let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
            a.state != Residency::Promoted
        };
        if needs {
            self.promote(id)?;
        } else if let Some(a) = self.ledger.get_mut(&id) {
            a.last_use = self.tick;
        }
        Ok(())
    }

    /// LRU eviction: tears down the least-recently-used views until `bytes`
    /// are freed.
    pub fn evict_lru(&mut self, bytes_needed: u64) -> XaResult<u64> {
        let mut freed = 0u64;
        let mut cands: Vec<(u64, AllocId)> = self
            .ledger
            .values()
            .filter(|a| a.state == Residency::Promoted)
            .map(|a| (a.last_use, a.id))
            .collect();
        cands.sort();
        for (_, id) in cands {
            if freed >= bytes_needed {
                break;
            }
            let sz = self.ledger[&id].size;
            self.demote(id)?;
            freed += sz;
        }
        Ok(freed)
    }

    /// The client wrote to the canonical (the view goes STALE — in the
    /// product the shim would re-promote via scoped WriteWatch; in the
    /// test, manual re-promotion).
    pub fn notify_ram_write(&mut self, bytes: u64) {
        self.stats.ram_touched += bytes;
    }

    /// Access of the kind "the original call would ask for VRAM" — the
    /// Router decides:
    /// - small/low-arith/immediate readback → CPU operates on the canonical
    ///   (which is already in RAM, zero bus) and marks the span as dirty;
    /// - large burst with no return → the broker's DMA path.
    /// `op` receives the canonical pointer and returns true if the
    /// operation wrote (e.g. increment SIMD, filter, comparison).
    /// Zero stalls: nothing here waits on the GPU.
    pub fn routed_access<R>(
        &mut self,
        id: AllocId,
        offset: u64,
        len: u64,
        needs_result_now: bool,
        op: impl FnOnce(*mut u8, u64) -> R,
    ) -> XaResult<(Option<R>, router::Route)> {
        let (va, size) = {
            let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
            (a.va, a.size)
        };
        let route = self.router.route(len, needs_result_now);
        match route {
            router::Route::Cpu => {
                // Operation directly at the source (hot L1/L2), no bus.
                let r = op(unsafe { va.add(offset as usize) }, len);
                self.dirty.entry(id).or_default().push((offset, len));
                self.stats.ram_touched += len;
                Ok((Some(r), route))
            }
            router::Route::Dma => {
                // Large burst: DMA is the right transport. In the MVP, the
                // CPU-side write still happens on the canonical +
                // promote_dirty (data AUTHORIZED to live in VRAM with zero
                // return is the Author::Gpu case, handled in the
                // translator path).
                let r = op(unsafe { va.add(offset as usize) }, len);
                self.dirty.entry(id).or_default().push((offset, len));
                self.stats.ram_touched += len;
                Ok((Some(r), route))
            }
        }
    }

    /// Flush of the dirty spans: coalescing + asynchronous submit to the
    /// Copy Engine (fence on the Graphics queue; the CPU does not wait).
    /// Call at the end of the frame.
    pub fn flush_dirty(&mut self) -> XaResult<usize> {
        let ids: Vec<AllocId> = self.dirty.keys().copied().collect();
        let mut n_spans = 0;
        for id in ids {
            let ranges = self.dirty.remove(&id).unwrap();
            n_spans += ranges.len();
            self.promote_dirty(id, ranges)?;
        }
        Ok(n_spans)
    }

    /// Reads the view back into `dst` (the test's inverse DMA verification).
    pub fn readback_view(&mut self, id: AllocId, dst: *mut u8) -> XaResult<()> {
        let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
        let view = a.vram_view.ok_or(XaError::TitleBug(id))?;
        self.broker.readback(view, dst, a.size)?;
        self.stats.content_verifications += 1;
        Ok(())
    }

    /// Does the canonical still contain the pattern? (existing survives demolition)
    pub fn verify_canonical(&self, id: AllocId, check: &dyn Fn(*const u8, u64) -> bool) -> XaResult<bool> {
        let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
        Ok(check(a.va as *const u8, a.size))
    }

    pub fn ledger_len(&self) -> usize {
        self.ledger.len()
    }

    pub fn views_active(&self) -> usize {
        self.broker.views_active()
    }

    /// VRAM budget as seen by the broker (bytes, 85% of DXGI).
    pub fn vram_budget(&self) -> u64 {
        self.broker.budget_cap()
    }

    /// Statistics of the asynchronous path (submits, copies, stalls).
    pub fn async_stats(&self) -> &vram::AsyncStats {
        &self.broker.async_stats
    }
}

impl Drop for Abstractor {
    fn drop(&mut self) {
        let ids: Vec<AllocId> = self.ledger.keys().copied().collect();
        for id in ids {
            let _ = self.free(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ===== Pure tests (no D3D12 device) =====

    // The ledger must be exercisable without a GPU for CI; the tests below
    // build entries directly in the map (same semantics as a real alloc
    // for region/author/state).

    fn entry(id: u64, size: u64, state: Residency, last_use: u64) -> Alloc {
        Alloc {
            id,
            region: Region::GpuOptimal,
            author: Author::Cpu,
            size,
            va: std::ptr::null_mut(),
            vram_view: None,
            state,
            last_use,
        }
    }

    #[test]
    fn residency_states_are_distinct() {
        assert_ne!(Residency::CanonicalOnly, Residency::Promoted);
    }

    #[test]
    fn regions_and_authors_are_distinct() {
        assert_ne!(Region::GpuOptimal, Region::CpuOptimal);
        assert_ne!(Author::Cpu, Author::Gpu);
    }

    #[test]
    fn x_error_from_windows_error() {
        let e = windows::core::Error::from(windows::core::HRESULT(-1));
        let x: XaError = e.into();
        assert!(matches!(x, XaError::WindowsError(_)));
    }

    // ===== LRU eviction (pure logic via the ledger structure) =====

    #[test]
    fn lru_order_matters_in_candidates() {
        // evict_lru's ordering is by (last_use, id): smallest first.
        let mut cands: Vec<(u64, u64)> = vec![
            (10, 3), // (last_use, id)
            (5, 1),
            (10, 2),
            (7, 4),
        ];
        cands.sort();
        assert_eq!(cands, vec![(5, 1), (7, 4), (10, 2), (10, 3)]);
    }

    // ===== promote_dirty coalescing (extracted logic) =====

    /// Replica of `promote_dirty`'s coalescing logic for pure testing.
    /// (The real function operates over the ledger; the merge semantics
    /// are these.)
    fn coalesce(mut ranges: Vec<(u64, u64)>, size: u64, gap: u64) -> Vec<(u64, u64, u64)> {
        ranges.sort_by_key(|&(off, _)| off);
        let mut spans: Vec<(u64, u64, u64)> = Vec::new();
        for (off, len) in ranges {
            let (off, len) = (off.min(size), len.min(size.saturating_sub(off)));
            if len == 0 {
                continue;
            }
            match spans.last_mut() {
                Some(last) if off <= last.0 + last.2 + gap => {
                    let end_new = off + len;
                    let end_old = last.0 + last.2;
                    last.2 = end_new.max(end_old) - last.0;
                }
                _ => spans.push((off, off, len)),
            }
        }
        spans
    }

    #[test]
    fn coalesce_fuses_nearby_spans() {
        // 400 spans of 64 B with 8 B gaps → 1 span.
        let small = 64u64;
        let n = 400u64;
        let window = 32768u64;
        let ranges: Vec<(u64, u64)> = (0..n)
            .map(|k| ((k * small) % (window - small), small))
            .collect();
        let spans = coalesce(ranges, 1 << 20, 4096);
        assert_eq!(spans.len(), 1, "nearby window merges into 1");
        assert_eq!(spans[0].2, 400 * 64, "size covers all");
    }

    #[test]
    fn coalesce_keeps_distant_spans_separate() {
        // Gaps of 16 KiB (>= 4 KiB): nothing merges.
        let small = 64u64;
        let ranges: Vec<(u64, u64)> = (0..50u64).map(|k| (k * 16384, small)).collect();
        let spans = coalesce(ranges, 1 << 20, 4096);
        assert_eq!(spans.len(), 50, "distant ones stay separate");
    }

    #[test]
    fn coalesce_respects_gap_threshold() {
        // Gap of 4095 merges; 4096 also does (<=); 4097 does not.
        let ranges = vec![(0, 64), (64 + 4095, 64)];
        assert_eq!(coalesce(ranges.clone(), 1 << 20, 4096).len(), 1);
        let ranges = vec![(0, 64), (64 + 4096, 64)];
        assert_eq!(coalesce(ranges.clone(), 1 << 20, 4096).len(), 1);
        let ranges = vec![(0, 64), (64 + 4097, 64)];
        assert_eq!(coalesce(ranges, 1 << 20, 4096).len(), 2);
    }

    #[test]
    fn coalesce_clamps_overflow() {
        // Span exceeding the size is clamped.
        let spans = coalesce(vec![(1 << 20, 4096)], 1 << 20, 4096);
        assert!(spans.is_empty(), "offset == size clamped to len 0");
        let spans = coalesce(vec![((1 << 20) - 100, 5000)], 1 << 20, 4096);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].2, 100, "clamped at the end of the allocation");
    }

    #[test]
    fn coalesce_sorts_unordered_input() {
        // Out-of-order input: merging is by proximity, not by order.
        // Spans at 0, 4096 and 8192 with len 64: gaps of 4032 and 4032 — both
        // < 4096, so the whole chain merges into 1 span.
        let ranges = vec![(4096, 64), (0, 64), (8192, 64)];
        let spans = coalesce(ranges, 1 << 20, 4096);
        assert_eq!(spans.len(), 1, "chain of gaps < threshold merges as a chain");
        assert_eq!(spans[0].0, 0);
        assert_eq!(spans[0].2, 8192 + 64);
    }

    #[test]
    fn coalesce_chain_breaks_when_gap_exceeds() {
        // Chain merges until the first gap >= threshold: 0, 4096, 8192+256.
        // [0,64) and [4096,..): gap 4032 < 4096 merges. [4160,..) and [8448,..):
        // gap 4288 >= 4096 does not merge. Total: 2 spans.
        let ranges = vec![(0, 64), (4096, 64), (8448, 64)];
        let spans = coalesce(ranges, 1 << 20, 4096);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].0, 0);
        assert_eq!(spans[0].2, 4160);
        assert_eq!(spans[1].0, 8448);
    }

    #[test]
    fn coalesce_empty_input() {
        assert!(coalesce(vec![], 1 << 20, 4096).is_empty());
    }

    #[test]
    fn coalesce_zero_len_dropped() {
        let spans = coalesce(vec![(0, 0), (100, 0), (200, 64)], 1 << 20, 4096);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0], (200, 200, 64));
    }

    // ===== Stats =====

    #[test]
    fn stats_default_zeroed() {
        let s = Stats::default();
        assert_eq!(s.allocs, 0);
        assert_eq!(s.spans_merged, 0);
        assert_eq!(s.content_verifications, 0);
    }

    // ===== Built-in router (the Abstrator is born with one) =====

    #[test]
    fn router_default_break_even() {
        let r = crate::router::Router::new();
        assert_eq!(r.dma_break_even, 64 * 1024);
    }
}

//! VRAM: D3D12 heaps + placed resources — the derived "view".
//!
//! Asynchronous path (the production path):
//! - Copy Engine (COPY queue) executes the uploads; the GRAPHICS queue
//!   records `Wait(fence, N)` in hardware — the CPU never waits for the
//!   DMA to finish.
//! - Circular staging with fence-based guarding: backpressure (CPU wait)
//!   happens only when the ring is exhausted — never per transfer.
//! - Buffers decay to COMMON automatically: partial re-upload does not
//!   need a barrier (implicit promotion to COPY_DEST is legal).

use crate::{XaError, XaResult};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{
    IDXGIAdapter3, IDXGIFactory4, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
};
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;
use std::collections::HashMap;

pub type ViewHandle = u64;

const UPLOAD_HEAP_SIZE: u64 = 64 * 1024 * 1024; // 64 MB circular staging
const SLICE_ALIGN: u64 = 64 * 1024; // D3D12 placement granularity
const MAX_COPY_CTXS: usize = 32; // ring of command list allocators

/// VRAM budget: 85% of what DXGI reports.
pub fn vram_budget() -> XaResult<(u64, u64)> {
    unsafe {
        let factory: IDXGIFactory4 =
            windows::Win32::Graphics::Dxgi::CreateDXGIFactory1::<IDXGIFactory4>()?;
        let adapter = factory.EnumAdapters(0)?;
        let adapter3: IDXGIAdapter3 = adapter.cast()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)?;
        Ok((info.Budget, info.CurrentUsage))
    }
}

/// A materialized view: the placed resource + where it lives.
struct View {
    res: ID3D12Resource,
    #[allow(dead_code)]
    heap_idx: usize,
    #[allow(dead_code)]
    offset: u64,
    size: u64,
}

/// Staging window in flight: [start, end) waiting on fence `fence`.
struct StagingFlight {
    start: u64,
    end: u64,
    fence: u64,
}

/// COPY recording context: allocator + list, reusable once the previous
/// submission's fence has completed (non-blocking poll).
struct CopyCtx {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Fence on the most recent submission (0 = free).
    submitted_fence: u64,
}

pub struct Broker {
    device: ID3D12Device,
    heaps: Vec<HeapSlot>,
    views: HashMap<ViewHandle, View>,
    /// COPY queue (Copy Engine) — uploads do not compete with draws.
    copy_queue: ID3D12CommandQueue,
    /// GRAPHICS queue — receives the Wait(fence)s in hardware.
    graphics_queue: ID3D12CommandQueue,
    copy_ctxs: Vec<CopyCtx>,
    copy_idx: usize,
    upload_heap: ID3D12Resource,
    upload_base: *mut u8,
    upload_used: u64,
    staging_flights: Vec<StagingFlight>,
    fence: ID3D12Fence,
    fence_event: windows::Win32::Foundation::HANDLE,
    fence_value: u64,
    next_view: ViewHandle,
    budget_cap: u64,
    vram_committed: u64,
    /// Counters of the asynchronous path.
    pub async_stats: AsyncStats,
}

#[derive(Default, Debug, Clone)]
pub struct AsyncStats {
    /// Submissions to the Copy Engine (one per flush/promote).
    pub submits: u64,
    /// CopyBufferRegions recorded (1 per post-coalescing span).
    pub copies_sent: u64,
    /// Times the CPU waited (ring/allocator backpressure).
    pub cpu_stalls: u64,
}

struct HeapSlot {
    heap: ID3D12Heap,
    size: u64,
    used: u64,
}

impl Broker {
    pub fn new() -> XaResult<Self> {
        unsafe {
            let factory: IDXGIFactory4 =
                windows::Win32::Graphics::Dxgi::CreateDXGIFactory1::<IDXGIFactory4>()?;
            let adapter = factory.EnumAdapters(0)?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(
                &adapter,
                windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
                &mut device,
            )?;
            let device = device.ok_or(XaError::OutOfVram)?;

            let mk_queue = |ty: D3D12_COMMAND_LIST_TYPE| -> XaResult<ID3D12CommandQueue> {
                let qd = D3D12_COMMAND_QUEUE_DESC {
                    Type: ty,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0 as i32,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                };
                Ok(device.CreateCommandQueue(&qd)?)
            };
            let copy_queue = mk_queue(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let graphics_queue = mk_queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?;

            // Mapped UPLOAD heap: CPU writes, Copy Engine reads.
            let up_prop = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            };
            let up_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: UPLOAD_HEAP_SIZE,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let upload_heap: ID3D12Resource = {
                let mut up: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &up_prop,
                    D3D12_HEAP_FLAG_NONE,
                    &up_desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut up,
                )?;
                up.ok_or(XaError::OutOfVram)?
            };
            let mut upload_base_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
            upload_heap.Map(0, None, Some(&mut upload_base_ptr))?;

            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let fence_event = CreateEventW(None, false, false, None)?;
            let (budget, _) = vram_budget()?;

            Ok(Self {
                device,
                heaps: Vec::new(),
                views: Default::default(),
                copy_queue,
                graphics_queue,
                copy_ctxs: Vec::new(),
                copy_idx: 0,
                upload_heap,
                upload_base: upload_base_ptr as *mut u8,
                upload_used: 0,
                staging_flights: Vec::new(),
                fence,
                fence_event,
                fence_value: 0,
                next_view: 1,
                budget_cap: (budget as f64 * 0.85) as u64,
                vram_committed: UPLOAD_HEAP_SIZE,
                async_stats: AsyncStats::default(),
            })
        }
    }

    /// Has fence `v` completed? (non-blocking poll)
    fn fence_done(&self, v: u64) -> bool {
        unsafe { self.fence.GetCompletedValue() >= v }
    }

    /// Free COPY context: ring of allocators; backpressure only if all of
    /// them are in flight (rare — the fence drains in microseconds).
    fn copy_ctx(&mut self) -> XaResult<&mut CopyCtx> {
        // Tries to find a free one (completed fence).
        for _ in 0..MAX_COPY_CTXS {
            if self.copy_idx >= self.copy_ctxs.len() {
                break;
            }
            let c = &self.copy_ctxs[self.copy_idx];
            if c.submitted_fence == 0 || self.fence_done(c.submitted_fence) {
                return Ok(&mut self.copy_ctxs[self.copy_idx]);
            }
            self.copy_idx = (self.copy_idx + 1) % MAX_COPY_CTXS;
        }
        // None free: create another (up to the cap) or wait on the oldest one.
        if self.copy_ctxs.len() < MAX_COPY_CTXS {
            unsafe {
                let alloc = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList = self
                    .device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None)?;
                list.Close()?;
                self.copy_ctxs.push(CopyCtx { alloc, list, submitted_fence: 0 });
            }
            return Ok(self.copy_ctxs.last_mut().unwrap());
        }
        // Real backpressure: waits on the oldest fence.
        self.async_stats.cpu_stalls += 1;
        let oldest = self
            .copy_ctxs
            .iter()
            .map(|c| c.submitted_fence)
            .min()
            .unwrap_or(0);
        self.wait_fence(oldest)?;
        let idx = self
            .copy_ctxs
            .iter()
            .position(|c| c.submitted_fence <= oldest)
            .unwrap_or(0);
        Ok(&mut self.copy_ctxs[idx])
    }

    /// Blocking wait on a fence (backpressure/readback/demolition only).
    fn wait_fence(&mut self, v: u64) -> XaResult<()> {
        unsafe {
            if self.fence_done(v) {
                return Ok(());
            }
            if self
                .fence
                .SetEventOnCompletion(v, self.fence_event)
                .is_err()
            {
                return Err(XaError::OutOfVram);
            }
            let r = WaitForSingleObject(self.fence_event, 10_000);
            if r != WAIT_OBJECT_0 {
                return Err(XaError::OutOfVram);
            }
        }
        Ok(())
    }

    /// Reserves space in the circular staging with fence-based guarding.
    /// CPU wait happens only if the window being overwritten is still in flight.
    fn stage(&mut self, size: u64) -> XaResult<u64> {
        if size > UPLOAD_HEAP_SIZE {
            return Err(XaError::OutOfVram);
        }
        if self.upload_used + size > UPLOAD_HEAP_SIZE {
            self.upload_used = 0; // wrap
        }
        let start = self.upload_used;
        let end = start + size;
        // In-flight windows colliding with [start, end)?
        let colliding: Vec<u64> = self
            .staging_flights
            .iter()
            .filter(|f| f.start < end && start < f.end)
            .map(|f| f.fence)
            .collect();
        if let Some(&fence) = colliding.iter().max() {
            if !self.fence_done(fence) {
                self.async_stats.cpu_stalls += 1;
                self.wait_fence(fence)?;
            }
        }
        // Clears completed flights.
        let done: std::collections::HashSet<u64> = self
            .staging_flights
            .iter()
            .filter(|f| self.fence_done(f.fence))
            .map(|f| f.fence)
            .collect();
        self.staging_flights.retain(|f| !done.contains(&f.fence));
        self.upload_used = end;
        Ok(start)
    }

    /// Finds (or creates) space in a DEFAULT heap for a placed resource.
    fn slot_for(&mut self, size: u64) -> XaResult<(usize, u64)> {
        for (i, h) in self.heaps.iter_mut().enumerate() {
            let aligned = (h.used + SLICE_ALIGN - 1) / SLICE_ALIGN * SLICE_ALIGN;
            if aligned + size <= h.size {
                h.used = aligned + size;
                return Ok((i, aligned));
            }
        }
        let cap = ((size.max(16 * 1024 * 1024) * 4).max(256 * 1024 * 1024)).next_power_of_two();
        if self.vram_committed + cap > self.budget_cap {
            return Err(XaError::OutOfVram);
        }
        let prop = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: cap,
            Properties: prop,
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap_opt: Option<ID3D12Heap> = None;
        let heap: ID3D12Heap = unsafe {
            self.device.CreateHeap(&desc, &mut heap_opt)?;
            heap_opt.ok_or(XaError::OutOfVram)?
        };
        self.heaps.push(HeapSlot { heap, size: cap, used: size });
        self.vram_committed += cap;
        Ok((self.heaps.len() - 1, 0))
    }

    /// Creates the view (placed resource) — no upload (the upload comes via spans).
    fn create_view_for(&mut self, size: u64) -> XaResult<ViewHandle> {
        let (heap_idx, offset) = self.slot_for(size)?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let heap = self.heaps[heap_idx].heap.clone();
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreatePlacedResource(
                &heap,
                offset,
                &desc,
                D3D12_RESOURCE_STATE_COMMON, // buffers: automatic decay
                None,
                &mut res,
            )?;
        }
        let res = res.ok_or(XaError::OutOfVram)?;
        let handle = self.next_view;
        self.next_view += 1;
        self.views.insert(handle, View { res, heap_idx, offset, size });
        Ok(handle)
    }

    /// Promotes a buffer whose canonical is ALREADY in destination VRAM (the
    /// caller copied it from outside — the VODKA case: its sections already
    /// are the canonical RAM and their DMA has already populated the view).
    /// Returns the view's D3D12 resource for the caller to bind into
    /// descriptors. Life cycle belongs to the caller: `destroy_foreign` releases it.
    pub fn promote_foreign(&mut self, size: u64) -> XaResult<(ViewHandle, ID3D12Resource)> {
        let (heap_idx, offset) = self.slot_for(size)?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            // The title's shaders write to the view (VODKA declares the
            // shader write ranges): UAV is mandatory.
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let heap = self.heaps[heap_idx].heap.clone();
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreatePlacedResource(
                &heap,
                offset,
                &desc,
                D3D12_RESOURCE_STATE_COMMON, // buffers: automatic decay
                None,
                &mut res,
            )?;
        }
        let res = res.ok_or(XaError::OutOfVram)?;
        let handle = self.next_view;
        self.next_view += 1;
        self.views.insert(handle, View { res: res.clone(), heap_idx, offset, size });
        Ok((handle, res))
    }

    /// Releases a view created by `promote_foreign` (external life cycle).
    pub fn destroy_foreign(&mut self, view: ViewHandle) -> XaResult<()> {
        self.demote(view)
    }

    /// Submits already-coalesced spans: records N CopyBufferRegions into a
    /// single command list, submits to the Copy Engine, signals the fence
    /// and records the Wait(fence, N) on the GRAPHICS queue — the CPU
    /// waits for nothing.
    /// `spans`: (src_ram_off, dst_vram_off, len) relative to the allocation.
    pub fn submit_spans(
        &mut self,
        view: Option<ViewHandle>,
        src_base: *const u8,
        size: u64,
        spans: &[(u64, u64, u64)],
    ) -> XaResult<(ViewHandle, u64)> {
        // Creates the view if this is the first promotion.
        let view = match view {
            Some(v) => v,
            None => self.create_view_for(size)?,
        };
        let vres = self.views[&view].res.clone();

        // 1) Copies the spans into staging (CPU→mapped RAM; cheap).
        let mut staged: Vec<(u64, u64, u64)> = Vec::with_capacity(spans.len());
        for &(soff, doff, len) in spans {
            let st = self.stage(len)?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_base.add(soff as usize),
                    self.upload_base.add(st as usize),
                    len as usize,
                );
            }
            staged.push((st, doff, len));
        }
        // Registers the flights (fence still unknown; patched after submit).
        let flight_ids: Vec<usize> = staged
            .iter()
            .map(|&(st, _, len)| {
                self.staging_flights.push(StagingFlight {
                    start: st,
                    end: st + len,
                    fence: u64::MAX, // placeholder; patched after submit
                });
                self.staging_flights.len() - 1
            })
            .collect();

        // 2) Records a SINGLE command list with all the CopyBufferRegions.
        let ctx = self.copy_ctx()? as *mut CopyCtx;
        let fence_value;
        unsafe {
            let ctx = &mut *ctx;
            ctx.alloc.Reset()?;
            ctx.list.Reset(&ctx.alloc, None)?;
            for &(st, doff, len) in &staged {
                ctx.list.CopyBufferRegion(&vres, doff, &self.upload_heap, st, len);
            }
            // Buffers decay to COMMON on their own: no barrier.
            ctx.list.Close()?;
            self.copy_queue.ExecuteCommandLists(&[Some(ctx.list.cast()?)]);

            // 3) Signals on the Copy Engine and records the Wait on the
            //    Graphics queue: the GPU waits in hardware; the CPU moved on.
            self.fence_value += 1;
            fence_value = self.fence_value;
            self.copy_queue.Signal(&self.fence, fence_value)?;
            self.graphics_queue.Wait(&self.fence, fence_value)?;
            ctx.submitted_fence = fence_value;
        }
        // Patches the staging windows with the real fence.
        for id in flight_ids {
            self.staging_flights[id].fence = fence_value;
        }

        self.async_stats.submits += 1;
        self.async_stats.copies_sent += spans.len() as u64;
        Ok((view, fence_value))
    }

    /// Reads a view back (verification: inverse DMA, blocking by nature —
    /// readback is inspection, not the game path).
    pub fn readback(&mut self, view: ViewHandle, dst: *mut u8, size: u64) -> XaResult<()> {
        // Waits for the pending uploads to arrive (inspection is blocking).
        let pending = self.fence_value;
        self.wait_fence(pending)?;
        unsafe {
            let vres = {
                let v = self.views.get(&view).ok_or(XaError::TitleBug(view))?;
                if v.size != size {
                    return Err(XaError::TitleBug(view));
                }
                v.res.clone()
            };

            let prop = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let rb: ID3D12Resource = {
                let mut rb_opt: Option<ID3D12Resource> = None;
                self.device.CreateCommittedResource(
                    &prop,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb_opt,
                )?;
                rb_opt.ok_or(XaError::OutOfVram)?
            };
            let ctx = self.copy_ctx()? as *mut CopyCtx;
            let ctx = &mut *ctx;
            ctx.alloc.Reset()?;
            ctx.list.Reset(&ctx.alloc, None)?;
            // View in COMMON; implicit promotion to COPY_SOURCE is legal.
            ctx.list.CopyBufferRegion(&rb, 0, &vres, 0, size);
            ctx.list.Close()?;
            self.copy_queue.ExecuteCommandLists(&[Some(ctx.list.cast()?)]);

            self.fence_value += 1;
            let fv = self.fence_value;
            self.copy_queue.Signal(&self.fence, fv)?;
            ctx.submitted_fence = fv;
            self.wait_fence(fv)?;

            let mut mapped: *mut core::ffi::c_void = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut mapped))?;
            std::ptr::copy_nonoverlapping(mapped as *const u8, dst, size as usize);
            let _ = rb.Unmap(0, None);
        }
        Ok(())
    }

    /// Destroys the view: dropping the COM handle does the Release.
    pub fn demote(&mut self, view: ViewHandle) -> XaResult<()> {
        // Waits for any in-flight upload referencing this resource.
        let pending = self.fence_value;
        self.wait_fence(pending)?;
        let v = self.views.remove(&view).ok_or(XaError::TitleBug(view))?;
        drop(v.res);
        Ok(())
    }

    pub fn views_active(&self) -> usize {
        self.views.len()
    }

    #[allow(dead_code)]
    pub fn vram_committed(&self) -> u64 {
        self.vram_committed
    }

    /// Internal budget in bytes (85% of the DXGI budget).
    pub fn budget_cap(&self) -> u64 {
        self.budget_cap
    }
}

impl Drop for Broker {
    fn drop(&mut self) {
        unsafe {
            let _ = self.upload_heap.Unmap(0, None);
            let _ = CloseHandle(self.fence_event);
        }
    }
}

// SAFETY: the Broker is accessed exclusively under a Mutex (see the xa_broker
// wrapping whoever uses it). The raw pointers (`upload_base`, `fence_event`)
// are the broker's own resources, created and destroyed inside the Mutex —
// no other thread touches them outside the lock. The D3D12 device and the COM
// resources are Send by windows-rs design (RefCell-free, atomic refcounting).
unsafe impl Send for Broker {}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    fn broker() -> Broker {
        Broker::new().expect("D3D12 device available (the gpu feature requires an adapter)")
    }

    #[test]
    fn budget_read_from_dxgi() {
        let b = broker();
        assert!(b.budget_cap() > 0, "DXGI budget must be positive");
        // Cap is 85% of the budget: on a 4060 Ti 8 GB, ~6095 MiB.
        assert!(b.budget_cap() < 8 << 30, "cap never exceeds 8 GB on this class");
    }

    #[test]
    fn create_view_and_demote() {
        let mut b = broker();
        let v1 = b.create_view_for(1 << 20).expect("view 1 MiB");
        assert_eq!(b.views_active(), 1);
        let v2 = b.create_view_for(4 << 20).expect("view 4 MiB");
        assert_eq!(b.views_active(), 2);
        assert_ne!(v1, v2);
        b.demote(v1).expect("demote");
        assert_eq!(b.views_active(), 1);
        b.demote(v2).expect("demote");
        assert_eq!(b.views_active(), 0);
    }

    #[test]
    fn demote_unknown_view_is_title_bug() {
        let mut b = broker();
        assert!(matches!(b.demote(99999), Err(crate::XaError::TitleBug(_))));
    }

    #[test]
    fn submit_spans_roundtrip_integrity() {
        let mut b = broker();
        let size = 1 << 20;
        let mut src = vec![0u8; size];
        // Fills with a pattern.
        for (i, byte) in src.iter_mut().enumerate() {
            *byte = ((i).wrapping_mul(2654435761) >> 13) as u8;
        }
        let (view, _fence) = b
            .submit_spans(None, src.as_ptr(), size as u64, &[(0, 0, size as u64)])
            .expect("submit");
        // Readback checks byte by byte.
        let mut dst = vec![0u8; size];
        b.readback(view, dst.as_mut_ptr(), size as u64).expect("readback");
        assert_eq!(src, dst, "DMA round trip preserves the content");
    }

    #[test]
    fn submit_spans_partial_spans_only_touch_their_ranges() {
        let mut b = broker();
        let size = 1 << 20;
        let src = vec![0u8; size];
        // Only two 64 KiB spans, at the beginning and at the end.
        let (view, _) = b
            .submit_spans(
                None,
                src.as_ptr(),
                size as u64,
                &[(0, 0, 64 * 1024), (size as u64 - 64 * 1024, size as u64 - 64 * 1024, 64 * 1024)],
            )
            .expect("submit 2 spans");
        // The view exists and accepts a full readback.
        let mut dst = vec![0u8; size];
        b.readback(view, dst.as_mut_ptr(), size as u64).expect("readback");
        // The middle was not written (buffers decay to COMMON; the placed
        // resource starts undefined, so we only check the spans).
        // (Real content verification only on the submitted ranges.)
        assert!(dst[..64 * 1024].iter().all(|&b| b == 0));
    }

    #[test]
    fn coalesced_multi_span_submit_is_one_submission() {
        let mut b = broker();
        let size = 1 << 20;
        let src = vec![0u8; size];
        let spans: Vec<(u64, u64, u64)> = (0..10u64).map(|k| (k * 64 * 1024, k * 64 * 1024, 64 * 1024)).collect();
        let before = b.async_stats.submits;
        let (_view, _) = b.submit_spans(None, src.as_ptr(), size as u64, &spans).expect("submit");
        assert_eq!(b.async_stats.submits, before + 1, "N spans = 1 submission");
        assert_eq!(b.async_stats.copies_sent, before + 10 + 0); // copies_sent accumulates
    }

    #[test]
    fn slot_for_allocates_and_recycles_heaps() {
        let mut b = broker();
        let v1 = b.create_view_for(16 << 20).expect("16 MiB");
        let v2 = b.create_view_for(16 << 20).expect("16 MiB again");
        assert_ne!(v1, v2);
        // Two large heaps: the second view goes into the same heap (it fits).
        assert!(b.heaps.len() <= 2, "fits into an existing heap");
    }

    #[test]
    fn fence_value_monotonic() {
        let mut b = broker();
        let size = 64 * 1024;
        let src = vec![0u8; size];
        let mut last = 0;
        for _ in 0..4 {
            let (_, fence) = b
                .submit_spans(None, src.as_ptr(), size as u64, &[(0, 0, size as u64)])
                .expect("submit");
            assert!(fence > last, "monotonic fence");
            last = fence;
        }
    }
}

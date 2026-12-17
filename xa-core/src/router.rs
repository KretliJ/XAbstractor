//! Router: classifies each operation between the CPU path and the DMA path.
//!
//! Rule (measured, not guessed): PCIe charges a high toll per transaction
//! + fence synchronization (~1–2 µs round-trip) while L1/L2 responds in
//! nanoseconds. Small, low-arithmetic operations or ones with immediate
//! readback win on the CPU — even more so here because the CPU-authored
//! canonical is ALREADY in RAM: the CPU route operates at the source with
//! zero bus traffic, and the VRAM view is lazily repaired by the coalesced
//! promote_dirty. PCIe is reserved for large bursts with no immediate
//! return (massive geometry/pixel/tensor throughput).
//!
//! (Inherited name: the concept is now called CONVERT — see `convert.rs`.)

/// Estimated PCIe toll per transaction+fence (ns). Calibrated by measurement.
pub const DMA_TOLL_NS: u64 = 1_500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// Operates on the canonical in RAM (zero bus); queues dirty spans for
    /// the coalesced view repair.
    Cpu,
    /// Large burst with no immediate return: Copy Engine + fence on Graphics.
    Dma,
}

pub struct Router {
    /// Size above which DMA wins (bytes). Tunable by measurement.
    pub dma_break_even: u64,
    pub cpu_ops: u64,
    pub dma_ops: u64,
}

impl Router {
    pub fn new() -> Self {
        Self {
            // 64 KiB: with a ~1.5 µs toll and DMA at ~20 GB/s effective, a
            // 64 KiB transfer costs ~3.2 µs — the toll still dominates
            // below that.
            dma_break_even: 64 * 1024,
            cpu_ops: 0,
            dma_ops: 0,
        }
    }

    /// Decides the route. `needs_result_now` = the operation needs the data
    /// back immediately (readback): DMA pays the toll going AND coming back,
    /// so the break-even doubles.
    pub fn route(&mut self, size: u64, needs_result_now: bool) -> Route {
        let limit = if needs_result_now {
            self.dma_break_even * 2
        } else {
            self.dma_break_even
        };
        let r = if size <= limit { Route::Cpu } else { Route::Dma };
        match r {
            Route::Cpu => self.cpu_ops += 1,
            Route::Dma => self.dma_ops += 1,
        }
        r
    }
}

impl Default for Router {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn below_break_even_goes_cpu() {
        let mut r = Router::new();
        assert_eq!(r.route(64 * 1024, false), Route::Cpu);
        assert_eq!(r.route(1, false), Route::Cpu);
    }

    #[test]
    fn above_break_even_goes_dma() {
        let mut r = Router::new();
        assert_eq!(r.route(64 * 1024 + 1, false), Route::Dma);
        assert_eq!(r.route(2 << 20, false), Route::Dma);
    }

    #[test]
    fn needs_result_now_doubles_limit() {
        let mut r = Router::new();
        // 96 KiB: DMA if the result is not needed right now...
        assert_eq!(r.route(96 * 1024, false), Route::Dma);
        // ...but CPU if it is (the toll is paid going and coming back).
        assert_eq!(r.route(96 * 1024, true), Route::Cpu);
        // Exactly double is still the limit.
        assert_eq!(r.route(128 * 1024, true), Route::Cpu);
        assert_eq!(r.route(128 * 1024 + 1, true), Route::Dma);
    }

    #[test]
    fn counters_track_routes() {
        let mut r = Router::new();
        r.route(1, false);
        r.route(1, false);
        r.route(1 << 20, false);
        assert_eq!(r.cpu_ops, 2);
        assert_eq!(r.dma_ops, 1);
    }

    #[test]
    fn boundary_is_inclusive() {
        let mut r = Router::new();
        // Exactly at the limit goes to CPU (<=).
        assert_eq!(r.route(64 * 1024, true), Route::Cpu);
        let mut r2 = Router::new();
        r2.dma_break_even = 4096;
        assert_eq!(r2.route(4096, false), Route::Cpu);
        assert_eq!(r2.route(4097, false), Route::Dma);
    }
}

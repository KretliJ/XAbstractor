//! CONVERT: classification and filter of calls crossing GPU→CPU.
//!
//! The four classes (decided by verification in VODKA, memory #368–371):
//! - `Convert`: independent + low-arith + data in canonical + no new
//!   overhead + low priority. Runs synchronously on the CPU.
//! - `ConvertAsync`: independent but the result is consumed later —
//!   runs on a medium/low priority worker with fence-based delivery.
//! - `Conditional`: async is viable but creates new cost (e.g. detile) —
//!   only converts when the CPU is idle (meter signal).
//! - `KeepGpu`: critical path or co-execution dependent — never crosses.
//!
//! The filter is the `classify` function: three questions in order
//! (independence → overhead → priority), each one cutting.

/// Kinds of work the swapped-out core can route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Work {
    /// Compare/hash of 64 KiB chunks (the VODKA copyback): each chunk reads
    /// only its own range, result is a "differs" bitmap.
    HashCompare,
    /// Scatter of entries (src_off/dst_off/len): pure memmove per entry.
    Scatter,
    /// "Before-twin" hash of the chunks before submit (may lag 1 frame).
    HashBeforeTwin,
    /// BCn unswizzle (detile): new cost on the CPU (365 MB/s measured),
    /// justified only with an idle CPU.
    GpuDetile,
    /// Index/position decode for RT build: critical path of the SAME
    /// frame (decode→build→trace).
    RtDecode,
    /// RT structure builds: incremental, hardware-specific.
    RtBuild,
    /// Draws / DispatchMesh / DispatchRays: the reason the silicon exists.
    Render,
    /// Presentation path: absolute ordering with the present.
    Present,
}

/// The filter's decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Route {
    /// Synchronous CPU, over the hot canonical.
    Convert,
    /// CPU on a medium/low priority worker, fence-based delivery.
    ConvertAsync,
    /// CPU only if the CPU idleness meter fires.
    Conditional,
    /// Stays on the GPU.
    KeepGpu,
}

/// Characteristics of a call-site, filled in during manual classification
/// (the call-site code declares; the filter does not infer).
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub work: Work,
    /// The call does not depend on running alongside others (ordering).
    pub order_independent: bool,
    /// The CPU path costs no more than the GPU one and creates no new work.
    pub no_new_overhead: bool,
    /// Can run at medium/low priority without delaying the frame.
    pub low_priority_ok: bool,
    /// The result is consumed later than one CPU worker's latency.
    pub result_deferred: bool,
    /// The CPU is idle at this moment (meter signal; ignored when the
    /// site is not Conditional).
    pub cpu_idle: bool,
}

/// The classification function: the three questions in order.
pub fn classify(s: &Site) -> Route {
    use Work::*;
    // Question 1: co-execution dependency kills anything.
    if !s.order_independent {
        return Route::KeepGpu;
    }
    // Work the render or RT silicon exists to do.
    match s.work {
        RtBuild | Render | Present => return Route::KeepGpu,
        RtDecode => {
            // Same-frame critical path: frame priority wins.
            return Route::KeepGpu;
        }
        _ => {}
    }
    // Question 2: new overhead is not conversion, it is regression.
    match s.work {
        GpuDetile => {
            if !s.cpu_idle {
                return Route::KeepGpu;
            }
            // Idle: the new cost fits — but it is still async.
            return Route::Conditional;
        }
        _ => {}
    }
    if !s.no_new_overhead {
        return Route::KeepGpu;
    }
    // Question 3: low/medium priority requires a deferred result for async.
    if s.low_priority_ok && s.result_deferred {
        Route::ConvertAsync
    } else if s.low_priority_ok {
        Route::Convert
    } else {
        Route::KeepGpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(work: Work) -> Site {
        Site {
            work,
            order_independent: true,
            no_new_overhead: true,
            low_priority_ok: true,
            result_deferred: true,
            cpu_idle: false,
        }
    }

    #[test]
    fn hash_compare_converts() {
        let mut s = site(Work::HashCompare);
        s.result_deferred = false;
        assert_eq!(classify(&s), Route::Convert);
    }

    #[test]
    fn scatter_converts() {
        let mut s = site(Work::Scatter);
        s.result_deferred = false;
        assert_eq!(classify(&s), Route::Convert);
    }

    #[test]
    fn hash_before_twin_is_async() {
        assert_eq!(classify(&site(Work::HashBeforeTwin)), Route::ConvertAsync);
    }

    #[test]
    fn detile_conditional_only_when_cpu_idle() {
        let mut s = site(Work::GpuDetile);
        s.cpu_idle = false;
        assert_eq!(classify(&s), Route::KeepGpu);
        s.cpu_idle = true;
        assert_eq!(classify(&s), Route::Conditional);
    }

    #[test]
    fn rt_decode_never_crosses_critical_path() {
        // Final filter rejected the RT decode: same-frame critical path.
        assert_eq!(classify(&site(Work::RtDecode)), Route::KeepGpu);
    }

    #[test]
    fn co_execution_dependency_kills_everything() {
        let mut s = site(Work::HashCompare);
        s.order_independent = false;
        assert_eq!(classify(&s), Route::KeepGpu);
    }

    #[test]
    fn new_overhead_kills_conversion() {
        let mut s = site(Work::HashCompare);
        s.no_new_overhead = false;
        assert_eq!(classify(&s), Route::KeepGpu);
    }

    #[test]
    fn high_priority_kills_conversion() {
        let mut s = site(Work::HashCompare);
        s.low_priority_ok = false;
        assert_eq!(classify(&s), Route::KeepGpu);
    }

    #[test]
    fn render_rt_present_always_gpu() {
        for w in [Work::RtBuild, Work::Render, Work::Present] {
            assert_eq!(classify(&site(w)), Route::KeepGpu, "{w:?}");
        }
    }

    #[test]
    fn deferred_but_not_low_priority_stays_gpu() {
        // Async viable but the site needs the result at high priority.
        let mut s = site(Work::HashCompare);
        s.low_priority_ok = false;
        s.result_deferred = true;
        assert_eq!(classify(&s), Route::KeepGpu);
    }
}

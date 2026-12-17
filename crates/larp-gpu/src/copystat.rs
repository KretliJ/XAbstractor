//! Diagnostics: where the submission copies of title memory go (which
//! ranges, how often, of what memory) and what limits their rate, logged
//! with the frame-rate line.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Counters since the last line.
pub(crate) enum C {
    Submissions,
    Copies,
    CopyBytes,
    Refreshes,
    RefreshBytes,
    Skipped,
    SkippedBytes,
    Runs,
    RunUs,
    Queries,
    QueryUs,
    MoveUs,
    Unmapped,
    /// Write-watch askings and their time.
    Watches,
    WatchUs,
    /// Bytes of watched ranges checked, and of those found unchanged.
    Checked,
    Unchanged,
    /// Copies that met an unmapped page.
    Fallbacks,
    /// Writes taken by the guard on view memory.
    GuardFaults,
    /// Frames presented since the last line (what the line divides by).
    Frames,
    /// Calls of list methods that record into a host list, and the
    /// nanoseconds they took, summed over the title's recording threads.
    RecordCalls,
    RecordNs,
    /// Waiting for host pipelines being made (`pipeline::make`).
    PipelineWaitUs,
    /// Dynamic descriptor slots: runs asked for, refused (no free run),
    /// and the nanoseconds of the searches.
    DynamicAsked,
    DynamicRefused,
    DynamicNs,
    /// Marker texts for device-removed data (`HostList::note`).
    NoteNs,
    /// Ranges given to shaders (steps), their snapshots, and the bytes
    /// compared after the submission.
    GpuWrites,
    SnapshotUs,
    BackCompared,
    /// Reading around unmapped pages after a failed bulk read.
    SparseUs,
    /// Guarding view memory (part of the write-watch askings' time).
    GuardUs,
    /// Bytes copied whole because their memory is neither write-watched
    /// nor a view (`Shadow::update_free`).
    WholeBytes,
    /// Submissions with ranges shaders write (they need the GPU's results
    /// before they return).
    BackSubmissions,
    /// The title's frame waits (`frame::wait`) and the time slept in them,
    /// over all its threads.
    PaceWaits,
    PaceUs,
    /// After a present: until the title's first list call and until its
    /// first submission; and from its last submission to its next present.
    UntilRecordUs,
    UntilSubmitUs,
    TailUs,
    /// Resetting host lists (`HostList::reset`).
    ResetNs,
    /// What shaders wrote: finding the 64 KiB pieces that differ, how many
    /// do, and putting them into title memory.
    BackScanUs,
    BackDiffer,
    BackSyncUs,
    /// Held submissions a present ran although their waits were not met.
    Forced,
    /// Ranges named through unordered access views by shaders that cannot
    /// store to buffers, not given to shaders as written, and their bytes.
    GpuWritesLeftOut,
    GpuWritesLeftOutBytes,
    /// Waits for memory values looked at (`list::ValueWait::met`) and the
    /// nanoseconds the looks took, on every thread.
    WaitChecks,
    WaitCheckNs,
    /// Host lists made (`Host::new_list`: for the lists a queue holds and
    /// for the parts of lists cut at waits) and the nanoseconds that took.
    HostLists,
    HostListNs,
    /// Host lists that ran and were dropped, not kept for another recording
    /// (`crate::list::recycle`): ones their submission did not run, and
    /// ones over the pool's count or bytes.
    HostListsNotRun,
    HostListsOver,
    /// Parts of held submissions that ran while the part behind them could
    /// have run with them (its waits were met already).
    PartsTogether,
    /// Microseconds of the copies counted in `WholeBytes`.
    WholeUs,
    /// Submissions by how long the card was waited for (under 2 ms, 2-8,
    /// 8-32, longer), and the microseconds waited in each class.
    CardUnder2,
    Card2To8,
    Card8To32,
    CardOver32,
    CardUnder2Us,
    Card2To8Us,
    Card8To32Us,
    CardOver32Us,
    /// Submissions that hand nothing back to the title (no range shaders
    /// write, no value written when done), and the microseconds the card
    /// was waited for them.
    NothingBack,
    NothingBackUs,
    /// Waits for every earlier shader write recorded into host lists: for
    /// the title's barrier groups, for its barriers on buffers, and the
    /// indirect commands bounded (each a dispatch of ours between two such
    /// waits).
    WaitsForGroups,
    WaitsForBuffers,
    IndirectBounded,
    /// Timing run: lists run and waited for on their own.
    TimedGroups,
    /// Timing run: what the waits for them took past their timestamped
    /// commands (µs): submission and wake-up, the list's start before its
    /// first command, commands past the timestamps; the first list of a
    /// submission ([`C::TimedOutsideFirstUs`]) also holds the card copies'
    /// list sent ahead of it.
    TimedOutsideUs,
    TimedOutsideFirstUs,
    /// Timing run: commands past a list's timestamps (not timed).
    UntimedCommands,
}
const COUNTERS: usize = 80;
static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(c: C, n: u64) {
    COUNT[c as usize].fetch_add(n, Relaxed);
}

/// Counter `c` since the last [`log`] took it (for the profiler's plots).
pub(crate) fn count(c: C) -> u64 {
    COUNT[c as usize].load(Relaxed)
}

/// Per source range (start, length): copies, bytes, microseconds, memory type.
type Ranges = HashMap<(usize, usize), (u64, u64, u64, u32)>;
static RANGES: Mutex<Option<Ranges>> = Mutex::new(None);

/// Per range copied whole because its memory is not watched (start,
/// length): copies and microseconds.
static WHOLE: Mutex<Option<HashMap<(usize, usize), (u64, u64)>>> = Mutex::new(None);

/// `len` bytes at `src`, memory that is not watched, were copied whole in
/// `us`.
pub(crate) fn whole(src: usize, len: usize, us: u64) {
    add(C::WholeUs, us);
    let mut map = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry((src, len)).or_insert((0, 0));
    e.0 += 1;
    e.1 += us;
}

/// The longest wait for the card since the last line: microseconds, and
/// what ran (lists and pipelines).
static LONGEST: Mutex<(u64, String)> = Mutex::new((0, String::new()));

/// The waits for the card since the last line by what ran (lists and
/// pipelines): how many, and their microseconds.
static WAITS_BY_WORK: Mutex<Option<HashMap<String, (u64, u64)>>> = Mutex::new(None);

/// GPU timestamps can be less than a microsecond apart. Keep nanoseconds
/// through all the sums, converting to milliseconds only for the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CommandTiming {
    pub(crate) calls: u64,
    pub(crate) ns: u64,
    longest_ns: u64,
}

impl CommandTiming {
    fn sample(ms: f64) -> Self {
        let ns = (ms * 1e6).round() as u64;
        Self { calls: 1, ns, longest_ns: ns }
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.calls += other.calls;
        self.ns += other.ns;
        self.longest_ns = self.longest_ns.max(other.longest_ns);
    }

    pub(crate) fn ms_per_frame(self, frames: f64) -> f64 {
        self.ns as f64 / 1e6 / frames
    }

    pub(crate) fn longest_ms(self) -> f64 {
        self.longest_ns as f64 / 1e6
    }
}

/// With `LARP_GPU_TIMING`: the commands' time on the card since the last
/// line by what they ran (a pipeline, or the kind of command).
static COMMANDS_BY_WORK: Mutex<Option<HashMap<String, CommandTiming>>> = Mutex::new(None);

/// What the timing run's commands read, as `State::placements` names it.
/// The last four are the host's own buffers of programs that read title
/// memory by address or pick buffers from the view heap: the directory of
/// title memory by address in the PC's or the card's memory, the fault
/// notes (PC memory), the element strides by heap slot in the PC's
/// memory.
const MEM_WORDS: [&str; 9] = ["pcw", "pcb", "mapped", "card", "up", "dir-pc", "dir-card", "faults-pc", "strides-pc"];

/// The words of [`MEM_WORDS`] that a program reads in the PC's memory on
/// its common path (every access, not only a miss): host copies there,
/// and our directory or stride table there.
const PC_WORDS: [&str; 4] = ["pcw", "pcb", "dir-pc", "strides-pc"];

/// The timing run's commands by where what they read lives: reading some
/// host copy in the PC's memory, the others; then by [`PC_WORDS`], binding
/// anything in the PC's memory read on the common path, and the others;
/// then those reading each of [`MEM_WORDS`] (a command may count in
/// several).
static MEM_TIMED: Mutex<[CommandTiming; 4 + MEM_WORDS.len()]> =
    Mutex::new([CommandTiming { calls: 0, ns: 0, longest_ns: 0 }; 4 + MEM_WORDS.len()]);

/// How many of the timing run's slowest programs (by card time a frame,
/// as the report ranks them) get their bindings said in the report.
const WHERE_COUNT: usize = 24;

/// The keys ([`command_key`]) of the slowest programs of the last report,
/// whose commands note what they bind ([`where_note`]) until the next one.
static WHERE_WANTED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// What the commands of [`WHERE_WANTED`] bind, by key: the last command's
/// text, and how many commands noted one since the last report.
static WHERE_SEEN: Mutex<Option<HashMap<String, (String, u64)>>> = Mutex::new(None);

/// Whether the command whose note is `op` is one of the slowest programs
/// of the last report: then the caller says what it binds ([`where_note`]).
pub(crate) fn where_wanted(op: &str) -> Option<String> {
    let wanted = WHERE_WANTED.lock().unwrap_or_else(|e| e.into_inner());
    if wanted.is_empty() {
        return None;
    }
    let key = command_key(op);
    wanted.contains(&key).then_some(key)
}

/// What a command of a slowest program binds ([`where_wanted`]).
pub(crate) fn where_note(key: String, text: String) {
    let mut seen = WHERE_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let e = seen.get_or_insert_with(HashMap::new).entry(key).or_insert((String::new(), 0));
    e.0 = text;
    e.1 += 1;
}

/// A command took `ms` on the card (timing run). `op` is its note: the
/// kind and size first, then the pipeline in brackets, then what it binds.
pub(crate) fn command_took(op: &str, ms: f64) {
    let sample = CommandTiming::sample(ms);
    // By where what it reads lives (`State::placements`, the note's
    // `{mem ...}`).
    if let Some(at) = op.rfind("{mem ") {
        let list = op[at + 5..].split('}').next().unwrap_or("");
        let has = |w: &str| list.split(',').any(|p| p == w);
        let pc = has("pcw") || has("pcb");
        let any_pc = PC_WORDS.iter().any(|w| has(w));
        let mut by = MEM_TIMED.lock().unwrap_or_else(|e| e.into_inner());
        let mut add = |i: usize| by[i].merge(sample);
        if pc {
            add(0);
        } else {
            add(1);
        }
        if any_pc {
            add(2);
        } else {
            add(3);
        }
        for (i, w) in MEM_WORDS.iter().enumerate() {
            if has(w) {
                add(4 + i);
            }
        }
    }
    let mut by = COMMANDS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner());
    by.get_or_insert_with(HashMap::new).entry(command_key(op)).or_default().merge(sample);
}

/// What a command's note is summed under: its pipeline (`[compute ...]`,
/// `[mesh ..., pixel ...]`) with the command's first word, or without a
/// pipeline its first two words.
fn command_key(op: &str) -> String {
    let head = op.split(" | ").next().unwrap_or(op);
    let word = head.split(' ').next().unwrap_or("");
    match (head.find('['), head.find(']')) {
        (Some(a), Some(b)) if a < b => format!("{word} {}", &head[a..=b]),
        _ => head.split(' ').take(2).collect::<Vec<_>>().join(" "),
    }
}

#[derive(Default)]
struct IndirectTimings {
    compute: CommandTiming,
    mesh: CommandTiming,
    vertex: CommandTiming,
    other: CommandTiming,
    total: CommandTiming,
}

/// Classify the complete command keys by the first pipeline stage. Keep
/// distinct pixel shader pairs intact for the per-pipeline ranking.
fn indirect_timings(by: &[(String, CommandTiming)]) -> IndirectTimings {
    let mut groups = IndirectTimings::default();
    for (what, timing) in by {
        let mut words = what.split_ascii_whitespace();
        if words.next() != Some("indirect") {
            continue;
        }
        let group = match words.next() {
            Some("[compute") => &mut groups.compute,
            Some("[mesh") => &mut groups.mesh,
            Some("[vertex") => &mut groups.vertex,
            _ => &mut groups.other,
        };
        group.merge(*timing);
        groups.total.merge(*timing);
    }
    groups
}

/// The card was waited for `us` for a submission; `what` names it if it is
/// the longest since the last line.
pub(crate) fn card_waited(us: u64, what: impl FnOnce() -> String) {
    let (n, t) = match us {
        0..2_000 => (C::CardUnder2, C::CardUnder2Us),
        2_000..8_000 => (C::Card2To8, C::Card2To8Us),
        8_000..32_000 => (C::Card8To32, C::Card8To32Us),
        _ => (C::CardOver32, C::CardOver32Us),
    };
    add(n, 1);
    add(t, us);
    // Every submission is named (some forty a frame): the same lists run
    // every frame, and the eight longest waits of a line were one list
    // eight times.
    let text = what();
    {
        let mut by = WAITS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let e = by.get_or_insert_with(HashMap::new).entry(text.clone()).or_insert((0, 0));
        e.0 += 1;
        e.1 += us;
    }
    let mut longest = LONGEST.lock().unwrap_or_else(|e| e.into_inner());
    if us > longest.0 {
        *longest = (us, text);
    }
}

/// Per range compared after a submission (start, length): times, and the
/// bytes of it written back to the title.
static COMPARED: Mutex<Option<HashMap<(usize, usize), (u64, u64)>>> = Mutex::new(None);

/// `len` bytes at `src` were compared after a submission and `written` of
/// them put back into title memory.
pub(crate) fn compared(src: usize, len: usize, written: usize) {
    crate::regions::compared(src, len, written);
    let mut map = COMPARED.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry((src, len)).or_insert((0, 0));
    e.0 += 1;
    e.1 += written as u64;
}

/// A copy of `len` bytes from `src` (memory type `kind`) took `us`.
pub(crate) fn range(src: usize, len: usize, us: u64, kind: u32) {
    crate::regions::refreshed(src, len, us);
    let mut map = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let e = map
        .get_or_insert_with(HashMap::new)
        .entry((src, len))
        .or_insert((0, 0, 0, kind));
    e.0 += 1;
    e.1 += len as u64;
    e.2 += us;
}

/// Our own allocations alive now, by size of block (under 4 KiB, to 64 KiB,
/// to 1 MiB, larger): bytes, then blocks. "Our own" is the Rust code of
/// every crate in the process: in diagnostics builds [`Counting`] stands in
/// front of the system's heap. The memory map's "process heap segments"
/// hold the blocks under about half a megabyte of ours, of the graphics
/// runtime and of the driver alike (3.5 GB in one run's gameplay, growing by
/// some 2 MB a frame, and nothing said whose): this says which part is
/// ours. Bigger blocks are allocations of their own in the map.
static OWN: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The class of [`OWN`] a block of `size` bytes counts in.
fn block_class(size: usize) -> usize {
    match size {
        0..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        _ => 3,
    }
}

fn own(size: usize, made: bool) {
    let class = block_class(size);
    if made {
        OWN[class].fetch_add(size as u64, Relaxed);
        OWN[4 + class].fetch_add(1, Relaxed);
    } else {
        OWN[class].fetch_sub(size as u64, Relaxed);
        OWN[4 + class].fetch_sub(1, Relaxed);
    }
}

/// Our own blocks of [`BIG`] bytes and more alive now: where each is (0:
/// none) and its bytes. The memory map lists the process's big allocations
/// by size without saying whose they are (one run: one of 544 MB, one of
/// 401 MB, two of 174 MB, two of 115 MB); the sizes here say which of them
/// are ours.
static BIG_AT: [std::sync::atomic::AtomicUsize; 64] = [const { std::sync::atomic::AtomicUsize::new(0) }; 64];
static BIG_BYTES: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
const BIG: usize = 32 << 20;

/// A block of [`BIG`] bytes or more was made at `at`, or released there.
fn big(at: *mut u8, size: usize, made: bool) {
    if size < BIG {
        return;
    }
    for (place, bytes) in BIG_AT.iter().zip(&BIG_BYTES) {
        if made {
            if place.compare_exchange(0, at as usize, Relaxed, Relaxed).is_ok() {
                bytes.store(size as u64, Relaxed);
                return;
            }
        } else if place.load(Relaxed) == at as usize {
            bytes.store(0, Relaxed);
            place.store(0, Relaxed);
            return;
        }
    }
}

/// The sizes of our own big blocks alive, largest first, in MB.
fn big_blocks() -> String {
    let mut sizes: Vec<u64> = BIG_BYTES.iter().map(|b| b.load(Relaxed)).filter(|&b| b != 0).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let text: Vec<String> = sizes.iter().map(|b| format!("{:.2}", *b as f64 / (1 << 20) as f64)).collect();
    if text.is_empty() { "none".into() } else { text.join(", ") }
}

/// An allocator with every block counted in [`OWN`] (two atomic additions
/// per allocation and per release: diagnostics builds only). The `larp`
/// binary makes it its global allocator around mimalloc; a library never
/// does, so the binary alone picks what stands behind it.
pub struct Counting<A>(pub A);

// SAFETY: every call goes to the inner allocator unchanged; only counters
// are kept beside it.
unsafe impl<A: std::alloc::GlobalAlloc> std::alloc::GlobalAlloc for Counting<A> {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { self.0.alloc(layout) };
        if !at.is_null() {
            own(layout.size(), true);
            big(at, layout.size(), true);
        }
        at
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { self.0.alloc_zeroed(layout) };
        if !at.is_null() {
            own(layout.size(), true);
            big(at, layout.size(), true);
        }
        at
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: std::alloc::Layout) {
        own(layout.size(), false);
        big(at, layout.size(), false);
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.dealloc(at, layout) };
    }

    unsafe fn realloc(&self, at: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let moved = unsafe { self.0.realloc(at, layout, size) };
        if !moved.is_null() {
            own(layout.size(), false);
            own(size, true);
            big(at, layout.size(), false);
            big(moved, size, true);
        }
        moved
    }
}

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The PC's memory in bytes: physical memory free, and what is left to
/// commit.
fn system_memory() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullAvailPageFile)
}

/// Asks which of the pages in `asked` (address, answer) are in physical
/// memory and adds the bytes each stands for (kind, bytes) to its kind.
fn in_memory(asked: &mut Vec<[usize; 2]>, stands: &mut Vec<(usize, u64)>, present: &mut [u64; 10]) {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: our own process; `asked` holds that many entries of two
    // words each, as the call fills them in.
    let ok = unsafe {
        K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32)
    } != 0;
    if ok {
        for (a, &(kind, bytes)) in asked.iter().zip(stands.iter()) {
            // Bit 0 of the answer: the page is in the process's memory.
            if a[1] & 1 != 0 {
                present[kind] += bytes;
            }
        }
    }
    asked.clear();
    stands.clear();
}

/// Logs what the process has committed by kind, from a walk of its address
/// space, and how much of each kind is in physical memory (one page in
/// sixteen is asked about). The kinds tell the title's own memory from
/// ours: the title's heaps and page views lie at console addresses (below
/// 1 TiB), everything the host allocates lies far above. One run, seen
/// from outside at 18.0 GB private: 4.6 GB the title's heaps, 2.6 GB in
/// 162 segments of the process heap, 2.7 GB in 707 allocations of 4 MiB
/// (windows of title memory), 0.46 GB the pipeline library's file; mapped
/// and so not private: 6.2 GB the title's page pool, 2.0 GB the driver's
/// shader cache file.
/// shortcut: the walk takes about 0.6 s on a thread of its own, and a
/// query of a region of gigabytes holds up other threads' memory calls
/// for its length (89 ms for the 6.2 GB pool), so it runs with every
/// sixth memory line only.
fn log_memory_map() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE,
        VirtualQuery,
    };
    const KINDS: [&str; 10] = [
        "the title's heaps (private, console addresses)",
        "views of the title's pages (mapped, console addresses)",
        "the title's page pool (mapped, 1 GB and more)",
        "process heap segments (private, 15.8 MB each)",
        "windows of title memory and other 4 MiB allocations",
        "write-combined (buffers shared with the card)",
        "other private allocations of 1 MB and more",
        "other private allocations under 1 MB",
        "files and other mappings at host addresses",
        "programs and libraries",
    ];
    /// Console addresses lie below this.
    const HOST: usize = 1 << 40;
    /// One page asked about stands for this much.
    const STEP: usize = 64 << 10;
    let started = std::time::Instant::now();
    // Allocation, start, bytes, committed, type, protection.
    type Region = (usize, usize, usize, bool, u32, u32);
    let mut regions: Vec<Region> = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        if m.State != MEM_FREE {
            regions.push((
                m.AllocationBase as usize,
                m.BaseAddress as usize,
                m.RegionSize,
                m.State == MEM_COMMIT,
                m.Type,
                m.Protect,
            ));
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
    }
    // Each allocation's whole size, reserved parts included.
    let mut whole: HashMap<usize, usize> = HashMap::new();
    for r in &regions {
        *whole.entry(r.0).or_default() += r.2;
    }
    let kind = |r: &Region| -> usize {
        let size = whole.get(&r.0).copied().unwrap_or(0);
        let console = r.0 < HOST;
        if r.4 == MEM_IMAGE {
            9
        } else if r.4 == MEM_MAPPED {
            match (console, size >= 1 << 30) {
                (false, _) => 8,
                (true, true) => 2,
                (true, false) => 1,
            }
        } else if console {
            0
        } else if size == 0xfd_0000 {
            3
        } else if size == 4 << 20 {
            4
        } else if r.5 & PAGE_WRITECOMBINE != 0 {
            5
        } else if size >= 1 << 20 {
            6
        } else {
            7
        }
    };
    let mut committed = [0u64; 10];
    let mut present = [0u64; 10];
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(4096);
    let mut stands: Vec<(usize, u64)> = Vec::with_capacity(4096);
    for r in regions.iter().filter(|r| r.3) {
        let k = kind(r);
        committed[k] += r.2 as u64;
        let mut offset = 0;
        while offset < r.2 {
            asked.push([r.1 + offset, 0]);
            stands.push((k, STEP.min(r.2 - offset) as u64));
            if asked.len() == 4096 {
                in_memory(&mut asked, &mut stands, &mut present);
            }
            offset += STEP;
        }
    }
    if !asked.is_empty() {
        in_memory(&mut asked, &mut stands, &mut present);
    }
    let text: Vec<String> = (0..KINDS.len())
        .filter(|&k| committed[k] > 0)
        .map(|k| format!("{} {} MB ({} MB in memory)", KINDS[k], committed[k] >> 20, present[k] >> 20))
        .collect();
    tracing::debug!(
        "memory map ({} regions, {} ms): {}",
        regions.len(),
        started.elapsed().as_millis(),
        text.join("; ")
    );
    // The private allocations the kinds above leave as "other" (and the
    // write-combined ones), grouped by their size: the sizes name their
    // owners (the pipeline library's file to the byte, a snapshot buffer
    // of a title heap's size, the driver's blocks). Committed bytes by
    // allocation first, then allocations by (kind, whole size).
    let mut by_allocation: HashMap<usize, (usize, u64)> = HashMap::new();
    for r in regions.iter().filter(|r| r.3) {
        let k = kind(r);
        if k == 5 || k == 6 {
            by_allocation.entry(r.0).or_insert((k, 0)).1 += r.2 as u64;
        }
    }
    let mut groups: HashMap<(usize, usize), (u64, u64)> = HashMap::new();
    for (base, &(k, bytes)) in &by_allocation {
        let group = groups.entry((k, whole.get(base).copied().unwrap_or(0))).or_default();
        group.0 += 1;
        group.1 += bytes;
    }
    let mut groups: Vec<((usize, usize), (u64, u64))> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1.1));
    let biggest: Vec<String> = groups
        .iter()
        .take(20)
        .map(|&((k, size), (n, bytes))| {
            format!(
                "{n} of {:.2} MB{}: {} MB",
                size as f64 / (1 << 20) as f64,
                if k == 5 { " write-combined" } else { "" },
                bytes >> 20
            )
        })
        .collect();
    tracing::debug!(
        "memory map, other private allocations by size, the {} biggest groups of {} (committed): {}",
        biggest.len(),
        groups.len(),
        biggest.join("; ")
    );
}

/// Logs where the memory is: the process and the PC, then what this crate
/// holds by kind (alive now), then the host buffers made since the start.
fn log_memory() {
    use std::sync::atomic::Ordering::Relaxed;
    let mb = |v: u64| v as f64 / (1 << 20) as f64;
    let (working, private) = process_memory();
    let (free, left) = system_memory();
    let copies = crate::shadow::memory();
    let textures = [0, 1].map(|i| crate::resource::HOST_TEXTURES[i].load(Relaxed));
    let made: Vec<u64> = crate::host::MADE.iter().map(|m| m.load(Relaxed)).collect();
    let windows = crate::shadow::windows();
    let textures_now = crate::resource::census();
    let census = textures_now.counts;
    let copies_made = crate::resource::COPIES_MADE.load(Relaxed);
    let card = crate::host::host()
        .and_then(|h| h.video_memory())
        .unwrap_or_default();
    // Everything the system says of the two memory groups, beside the
    // budget and use the lines below print.
    if let Some(h) = crate::host::host() {
        h.log_video_memory("with the memory line");
    }
    // What else holds memory: the map, on a thread of its own, with every
    // sixth line; and what the shader table keeps.
    static LINES: AtomicU64 = AtomicU64::new(0);
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if LINES.fetch_add(1, Relaxed) % 6 == 5 && !WALKING.swap(true, Relaxed) {
        let walk = std::thread::Builder::new().name("larp-memory-map".into()).spawn(|| {
            log_memory_map();
            WALKING.store(false, Relaxed);
        });
        if walk.is_err() {
            WALKING.store(false, Relaxed);
        }
    }
    let kept = crate::pipeline::kept();
    tracing::debug!(
        "memory kept beside the lines below: {} shader containers {:.0} MB, {} translations \
         {:.0} MB",
        kept[0],
        mb(kept[1]),
        kept[2],
        mb(kept[3]),
    );
    tracing::debug!(
        "memory of textures: {} title textures have no host copy yet ({:.0} MB of title memory); \
         host copies the host renders to or writes: {} alive {:.0} MB; host copies the title \
         fills: {} alive {:.0} MB ({} of them placed); {} host copies made in all; the card: \
         {:.0} MB in use of a budget of {:.0} MB, {:.0} MB of the PC's memory shared with it in use",
        census[2],
        mb(census[3]),
        census[0],
        mb(census[1]),
        census[4],
        mb(census[5]),
        census[6],
        copies_made,
        mb(card[1]),
        mb(card[0]),
        mb(card[3]),
    );
    log_texture_kinds(&textures_now);
    crate::regions::log_pool(&textures_now.in_pool, &textures_now.pool_all);
    crate::poolheap::report();
    tracing::debug!(
        "memory let go since the start: {} windows outside buffers {:.0} MB; of the windows alive, \
         {:.0} MB lie between the lowest and highest address asked for in each",
        windows[0],
        mb(windows[1]),
        mb(windows[2]),
    );
    tracing::debug!(
        "memory: {:.0} MB private ({:.0} MB of it in memory; the PC has {:.0} MB free and {:.0} MB \
         left to commit); host copies of title memory: {} alive {:.0} MB, of them {} windows \
         outside buffers {:.0} MB; snapshot buffers kept: {} reserving {:.0} MB; host textures: {} \
         alive {:.0} MB, \
         {} placed in title memory; made so far: {} upload buffers {:.0} MB, {} shared buffers \
         {:.0} MB, {} card buffers {:.0} MB",
        mb(private),
        mb(working),
        mb(free),
        mb(left),
        copies[0],
        mb(copies[1]),
        copies[2],
        mb(copies[3]),
        copies[4],
        mb(copies[5]),
        textures[0],
        mb(textures[1]),
        crate::resource::placed_textures(),
        made[0],
        mb(made[1]),
        made[2],
        mb(made[3]),
        made[4],
        mb(made[5]),
    );
    tracing::debug!(
        "memory, placed textures: {} of them were asked for again with other filler words in their description (one resource and host copy each since the filler left the key)",
        crate::resource::placed_filler_twins()
    );
    // What the line above leaves open: what is alive of the buffers "made
    // so far", what the windows hold and what holds them, and what our own
    // code has allocated.
    let alive: Vec<u64> = crate::host::ALIVE.iter().map(|a| a.load(Relaxed)).collect();
    let window = crate::shadow::window_use();
    let views = crate::descriptor::views_kept();
    let own: Vec<u64> = OWN.iter().map(|o| o.load(Relaxed)).collect();
    tracing::debug!(
        "memory, what holds it: {} host lists alive; their scratch memory: {} chunks {:.0} MB, of them {} chunks {:.0} MB spare ({} taken from the spare ones so far); their other upload buffers: {} alive {:.0} MB; windows outside buffers: {:.0} MB of their pages ever copied, {} shown by descriptor slots {:.0} MB, {} held by lists or the pass over the heap {:.0} MB, {} asked for without a length {:.0} MB; buffer views of the heap whose slot showed another copy than the one brought up to date: {}; distinct views kept: {} ({} free) {:.0} MB; our own allocations: {:.0} MB in {} blocks (under 4 KiB {:.0} MB in {}, to 64 KiB {:.0} MB in {}, to 1 MiB {:.0} MB in {}, larger {:.0} MB in {})",
        alive[0],
        alive[1],
        mb(alive[2]),
        alive[3],
        mb(alive[4]),
        alive[5],
        alive[6],
        mb(alive[7]),
        mb(window[0]),
        window[1],
        mb(window[2]),
        window[3],
        mb(window[4]),
        window[5],
        mb(window[6]),
        crate::draw::HEAP_VIEWS_ELSEWHERE.load(Relaxed),
        views[0],
        views[1],
        mb(views[2]),
        mb(own[..4].iter().sum()),
        own[4..].iter().sum::<u64>(),
        mb(own[0]),
        own[4],
        mb(own[1]),
        own[5],
        mb(own[2]),
        own[6],
        mb(own[3]),
        own[7],
    );
    // Round 2: what the view table still holds and what goes around it,
    // what host lists cost, the card's share that is the layer's own or
    // the title's no more, and which big blocks are ours.
    let lists: Vec<u64> = crate::host::LISTS.iter().map(|l| l.load(Relaxed)).collect();
    tracing::debug!(
        "memory, more: views named whole in their records since the start: {} constant buffer \
         views, {} views of placed memory; of the view table's entries {} are constant buffer \
         views and {} views of placed memory; shapes of placed views kept: {}; host lists: {} \
         made by the host, {} preludes made for them, private bytes grew {:.0} MB while \
         lists were made; twins of depth textures: {:.0} MB; host copies of \
         placed textures whose title memory is not mapped any more (estimate): {:.0} MB, of \
         them still shown by a descriptor slot {:.0} MB; our own blocks of 32 MB and more, in MB: {}",
        views[6],
        views[7],
        views[3],
        views[4],
        views[5],
        lists[0],
        lists[1],
        lists[2] as i64 as f64 / (1 << 20) as f64,
        mb(census[7]),
        mb(census[8]),
        mb(census[9]),
        big_blocks(),
    );
    // Round 3: whether windows hold the same memory more than once (they
    // can, once they are cut finer than 4 MiB), and how many host lists
    // the title made and never used.
    tracing::debug!(
        "memory, windows: the {:.0} MB of windows lie over {:.0} MB of title memory (the rest is \
         memory that is in more than one window, and is copied once for each); host lists never \
         reset since they were made: {}",
        mb(copies[3]),
        mb(crate::shadow::window_cover()),
        lists[3],
    );
}

/// Logs what the title textures' host copies are ([`crate::resource::Census`]):
/// by where the title's object lies, its kind and the host copy's size; the
/// largest; and the depth textures' twins, made with their texture, set
/// against those ever asked for.
fn log_texture_kinds(c: &crate::resource::Census) {
    use crate::resource::{KINDS, SIZES};
    let mib = |v: u64| v as f64 / (1 << 20) as f64;
    let place = |by: &[[[u64; 2]; SIZES.len()]; KINDS.len()]| {
        let sum = |cells: &[[u64; 2]]| cells.iter().fold([0u64; 2], |a, c| [a[0] + c[0], a[1] + c[1]]);
        let all = sum(by.iter().map(|k| sum(&k[..])).collect::<Vec<_>>().as_slice());
        let kinds: Vec<String> = KINDS
            .iter()
            .zip(by)
            .filter(|(_, k)| k.iter().any(|c| c[0] > 0))
            .map(|(name, k)| {
                let [n, bytes] = sum(&k[..]);
                let sizes: Vec<String> = SIZES
                    .iter()
                    .zip(k)
                    .filter(|(_, c)| c[0] > 0)
                    .map(|(size, c)| format!("{size} {} {:.1} MiB", c[0], mib(c[1])))
                    .collect();
                format!("{name} {n} {:.1} MiB ({})", mib(bytes), sizes.join(", "))
            })
            .collect();
        format!("{} {:.1} MiB: {}", all[0], mib(all[1]), if kinds.is_empty() { "none".to_owned() } else { kinds.join(", ") })
    };
    tracing::debug!(
        "memory of textures, host copies by place, kind and size: in the alias pool {}; outside the alias pool {}; \
         no host copy yet: in the alias pool {} ({:.1} MiB of title memory), outside it {} ({:.1} MiB)",
        place(&c.by[0]),
        place(&c.by[1]),
        c.unmade[0][0],
        mib(c.unmade[0][1]),
        c.unmade[1][0],
        mib(c.unmade[1][1]),
    );
    tracing::debug!(
        "memory of textures, the {} largest host copies: {}",
        c.largest.len(),
        c.largest.iter().map(|(_, what)| what.as_str()).collect::<Vec<_>>().join("; "),
    );
    let t = &c.twins;
    tracing::debug!(
        "memory of textures, depth twins: {} colour twins {:.1} MiB, {} depth plane twins {:.1} MiB, {} through \
         buffers {:.1} MiB; asked for an unordered access view or barrier since made: {} colour twins {:.1} MiB, {} \
         depth plane twins {:.1} MiB; depth textures none of whose twins was ever asked for: {}, their twins and \
         through buffers {:.1} MiB",
        t[0],
        mib(t[1]),
        t[2],
        mib(t[3]),
        t[4],
        mib(t[5]),
        t[6],
        mib(t[7]),
        t[8],
        mib(t[9]),
        t[10],
        mib(t[11]),
    );
}

/// Microseconds since the first call.
fn now_us() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// When the last frame was presented and when the last submission returned
/// ([`now_us`]), and whether a list call and a submission followed that
/// present yet.
static PRESENTED_AT: AtomicU64 = AtomicU64::new(0);
static SUBMITTED_AT: AtomicU64 = AtomicU64::new(0);
static RECORDED_SINCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static SUBMITTED_SINCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// What a thread that submits did between its submissions and in them
/// (microseconds; list calls in nanoseconds).
#[derive(Default, Clone, Copy)]
struct Submitter {
    submissions: u64,
    /// From a submission's return to the next one's call: wall time, of it
    /// the thread running (user, kernel), and inside our list calls.
    between: u64,
    between_user: u64,
    between_kernel: u64,
    between_ours: u64,
    /// Waiting for the submission lock itself; from holding it to the
    /// preparing (settles for flights in the air, the sweep:
    /// these two were once one figure, "waiting for the submission lock");
    /// running inside submissions; their wall time in all.
    lock: u64,
    before: u64,
    inside_user: u64,
    inside_kernel: u64,
    inside_wall: u64,
}

/// By thread: the submitting threads, and list-call time (nanoseconds,
/// calls) of every recording thread.
static SUBMITTERS: Mutex<Vec<(u32, Submitter)>> = Mutex::new(Vec::new());
static RECORDERS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// This thread's last submission: when it returned ([`now_us`]) and the
    /// thread's processor time then (user, kernel).
    static LEFT: std::cell::Cell<Option<(u64, u64, u64)>> = const { std::cell::Cell::new(None) };
    /// The thread's processor time when its running submission was called,
    /// and the time then ([`now_us`]).
    static ENTERED: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// List-call nanoseconds of this thread since its last submission.
    static OURS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// List-call time not yet added to `RECORDERS` (nanoseconds, calls).
    static UNSENT: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn micros(t: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10
}

/// This thread's processor time so far (user, kernel), in microseconds.
fn thread_times() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own thread and four valid out pointers.
    unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    (micros(user), micros(kernel))
}

/// The process's processor time so far (user, kernel), in microseconds.
fn process_times() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own process and four valid out pointers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    (micros(user), micros(kernel))
}

fn submitter(all: &mut Vec<(u32, Submitter)>, id: u32) -> &mut Submitter {
    let at = match all.iter().position(|s| s.0 == id) {
        Some(at) => at,
        None => {
            all.push((id, Submitter::default()));
            all.len() - 1
        }
    };
    &mut all[at].1
}

/// A list call on this thread that began at `started` has returned.
pub(crate) fn recorded(started: std::time::Instant) {
    let ns = started.elapsed().as_nanos() as u64;
    add(C::RecordCalls, 1);
    add(C::RecordNs, ns);
    if !RECORDED_SINCE.load(Relaxed) && !RECORDED_SINCE.swap(true, Relaxed) {
        let began = now_us().saturating_sub(ns / 1000);
        add(C::UntilRecordUs, began.saturating_sub(PRESENTED_AT.load(Relaxed)));
        first_call_after_present(began);
    }
    OURS.with(|o| o.set(o.get() + ns));
    let (unsent, calls) = UNSENT.with(|u| u.get());
    let (unsent, calls) = (unsent + ns, calls + 1);
    // By thread, a couple of milliseconds at a time.
    if unsent < 2_000_000 {
        UNSENT.with(|u| u.set((unsent, calls)));
        return;
    }
    UNSENT.with(|u| u.set((0, 0)));
    let id = thread_id();
    let mut all = RECORDERS.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|r| r.0 == id) {
        Some(r) => (r.1, r.2) = (r.1 + unsent, r.2 + calls),
        None => all.push((id, unsent, calls)),
    }
}

/// A submission is called on this thread (before it waits for the
/// submission lock).
pub(crate) fn submission_begins() {
    let now = now_us();
    if !SUBMITTED_SINCE.load(Relaxed) && !SUBMITTED_SINCE.swap(true, Relaxed) {
        add(C::UntilSubmitUs, now.saturating_sub(PRESENTED_AT.load(Relaxed)));
    }
    let (user, kernel) = thread_times();
    ENTERED.with(|e| e.set((user, kernel, now)));
    let ours = OURS.with(|o| o.replace(0));
    if let Some((left, u, k)) = LEFT.with(|l| l.get()) {
        let mut all = SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner());
        let s = submitter(&mut all, thread_id());
        s.between += now.saturating_sub(left);
        s.between_user += user.saturating_sub(u);
        s.between_kernel += kernel.saturating_sub(k);
        s.between_ours += ours;
    }
}

/// The submission returns; it waited `lock` microseconds for the
/// submission lock, and `before` from then until its preparing began.
pub(crate) fn submission_ends(lock: u64, before: u64) {
    let now = now_us();
    SUBMITTED_AT.store(now, Relaxed);
    let (user, kernel) = thread_times();
    let (u, k, called) = ENTERED.with(|e| e.get());
    LEFT.with(|l| l.set(Some((now, user, kernel))));
    OURS.with(|o| o.set(0));
    let mut all = SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner());
    let s = submitter(&mut all, thread_id());
    s.submissions += 1;
    s.lock += lock;
    s.before += before;
    s.inside_user += user.saturating_sub(u);
    s.inside_kernel += kernel.saturating_sub(k);
    s.inside_wall += now.saturating_sub(called);
}

/// The title calls its present (before our own copy to the window runs).
pub(crate) fn present_begins() {
    add(C::TailUs, now_us().saturating_sub(SUBMITTED_AT.load(Relaxed)));
}

/// A frame was presented.
pub(crate) fn presented() {
    add(C::Frames, 1);
    PRESENTED_AT.store(now_us(), Relaxed);
    RECORDED_SINCE.store(false, Relaxed);
    SUBMITTED_SINCE.store(false, Relaxed);
}

fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    u64::from(c.PageFaultCount)
}

/// Logs the counters per frame, and the ranges that took most bytes. The
/// counters run from line to line, so they are divided by the frames
/// presented since the last line, not by `frames` (the frames of the last
/// second or more: a 4 s frame after an unlogged 4 s frame showed two
/// frames' counts as one's).
pub(crate) fn log(frames: f64) {
    let counted = COUNT[C::Frames as usize].swap(0, Relaxed);
    let frames = if counted > 0 { counted as f64 } else { frames };
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let faults = page_faults();
    let faults = faults - FAULTS.swap(faults, Relaxed).min(faults);
    let c: Vec<f64> = COUNT
        .iter()
        .map(|a| a.swap(0, Relaxed) as f64 / frames)
        .collect();
    let mb = |v: f64| v / 1e6;
    let ms = |v: f64| v / 1e3;
    // XAbstractor: promoted to info — the CONVERT inventory (which copies
    // move which volumes) needs this line in a plain release build.
    tracing::info!(
        "copies per frame: {:.1} submissions; {:.0} title copies {:.1} MB; {:.0} refreshes {:.1} MB, \
         {:.0} skipped {:.1} MB; {:.0} runs {:.1} ms; {:.0} queries {:.2} ms, moves {:.2} ms, \
         {:.2} MB unmapped; {:.0} page faults; {:.0} watches {:.2} ms, {:.1} MB checked, {:.1} MB \
         unchanged; {:.1} fallbacks; {:.0} guard faults",
        c[C::Submissions as usize],
        c[C::Copies as usize],
        mb(c[C::CopyBytes as usize]),
        c[C::Refreshes as usize],
        mb(c[C::RefreshBytes as usize]),
        c[C::Skipped as usize],
        mb(c[C::SkippedBytes as usize]),
        c[C::Runs as usize],
        ms(c[C::RunUs as usize]),
        c[C::Queries as usize],
        ms(c[C::QueryUs as usize]),
        ms(c[C::MoveUs as usize]),
        mb(c[C::Unmapped as usize]),
        faults as f64 / frames,
        c[C::Watches as usize],
        ms(c[C::WatchUs as usize]),
        mb(c[C::Checked as usize]),
        mb(c[C::Unchanged as usize]),
        c[C::Fallbacks as usize],
        c[C::GuardFaults as usize],
    );
    tracing::debug!(
        "recording per frame ({frames:.0} frames): {:.0} list calls {:.1} ms (all recording \
         threads); {:.1} ms waiting for pipelines; dynamic slots: {:.0} runs asked, {:.0} \
         refused, {:.1} ms searching; notes {:.1} ms; shader-written ranges: {:.0} steps in \
         {:.1} submissions, snapshots {:.1} ms, {:.1} MB compared back; sparse reads {:.1} ms; \
         guards {:.1} ms; {:.1} MB copied whole (memory not watched); {:.1} frame waits \
         sleeping {:.1} ms (all threads); ranges of shaders that cannot store to buffers: \
         {:.0} steps {:.1} MB left out",
        c[C::RecordCalls as usize],
        c[C::RecordNs as usize] / 1e6,
        ms(c[C::PipelineWaitUs as usize]),
        c[C::DynamicAsked as usize],
        c[C::DynamicRefused as usize],
        c[C::DynamicNs as usize] / 1e6,
        c[C::NoteNs as usize] / 1e6,
        c[C::GpuWrites as usize],
        c[C::BackSubmissions as usize],
        ms(c[C::SnapshotUs as usize]),
        mb(c[C::BackCompared as usize]),
        ms(c[C::SparseUs as usize]),
        ms(c[C::GuardUs as usize]),
        mb(c[C::WholeBytes as usize]),
        c[C::PaceWaits as usize],
        ms(c[C::PaceUs as usize]),
        c[C::GpuWritesLeftOut as usize],
        mb(c[C::GpuWritesLeftOutBytes as usize]),
    );
    let [aliased, mapped, many] = [0, 1, 2].map(|n| crate::watch::ALIASES[n].load(std::sync::atomic::Ordering::Relaxed));
    tracing::debug!(
        "other views of guarded blocks, since the start: {aliased} blocks guarded with other views of their bytes, \
         {mapped} noted written because a view of their bytes was mapped, {many} pages of more than {} views guarded at \
         one address",
        crate::watch::MANY_VIEWS
    );
    // Where the wall clock of a frame goes: the phases of a frame, the
    // processor time of the whole process, and what each submitting and
    // recording thread did.
    static CPU: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let (user, kernel) = process_times();
    let (user, kernel) = {
        let mut last = CPU.lock().unwrap_or_else(|e| e.into_inner());
        let spent = (user.saturating_sub(last.0), kernel.saturating_sub(last.1));
        *last = (user, kernel);
        (spent.0 as f64 / 1e3 / frames, spent.1 as f64 / 1e3 / frames)
    };
    tracing::debug!(
        "frame account per frame: after a present {:.1} ms until the first list call and {:.1} ms \
         until the first submission; {:.1} ms from the last submission to the present call; \
         lists reset in {:.1} ms; the process ran {user:.0} ms user + {kernel:.0} ms kernel on \
         all threads; what shaders wrote: {:.1} ms finding {:.0} pieces that differ, {:.1} ms \
         putting them back; {:.1} held \
         submissions run at the present with their waits not met; waits for memory values: \
         {:.0} looks {:.1} ms; {:.0} host lists made {:.1} ms, {:.0} dropped at their landing as not run by their \
         submission and {:.0} as over the idle pool's bounds; {:.0} parts of held submissions \
         ran alone that the next part could have run with",
        ms(c[C::UntilRecordUs as usize]),
        ms(c[C::UntilSubmitUs as usize]),
        ms(c[C::TailUs as usize]),
        c[C::ResetNs as usize] / 1e6,
        ms(c[C::BackScanUs as usize]),
        c[C::BackDiffer as usize],
        ms(c[C::BackSyncUs as usize]),
        c[C::Forced as usize],
        c[C::WaitChecks as usize],
        c[C::WaitCheckNs as usize] / 1e6,
        c[C::HostLists as usize],
        c[C::HostListNs as usize] / 1e6,
        c[C::HostListsNotRun as usize],
        c[C::HostListsOver as usize],
        c[C::PartsTogether as usize],
    );
    // What is copied whole, largest first: memory nobody tells us about.
    let whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut whole: Vec<_> = whole.into_iter().flatten().collect();
    whole.sort_by_key(|&((_, len), (n, _))| std::cmp::Reverse(len as u64 * n));
    tracing::debug!(
        "  copied whole (memory not watched): {:.1} ms per frame in {} ranges; the largest follow",
        ms(c[C::WholeUs as usize]),
        whole.len()
    );
    for ((src, len), (n, us)) in whole.into_iter().take(6) {
        tracing::debug!(
            "  copied whole from {src:#x}+{len:#x}: {:.1}x/frame, {:.2} MB/frame, {:.2} ms/frame",
            n as f64 / frames,
            (len as u64 * n) as f64 / 1e6 / frames,
            us as f64 / 1e3 / frames
        );
    }
    // The waiting for the card: many short waits or a few long ones, how
    // much of it is for submissions the title gets nothing back from, and
    // the longest one.
    let longest = std::mem::take(&mut *LONGEST.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  waiting for the card per frame: {:.1} submissions under 2 ms ({:.1} ms), {:.1} of 2-8 ms \
         ({:.1} ms), {:.1} of 8-32 ms ({:.1} ms), {:.1} longer ({:.1} ms); {:.1} submissions hand \
         nothing back to the title ({:.1} ms of the waiting); the longest since the last line: \
         {:.1} ms, {}",
        c[C::CardUnder2 as usize],
        ms(c[C::CardUnder2Us as usize]),
        c[C::Card2To8 as usize],
        ms(c[C::Card2To8Us as usize]),
        c[C::Card8To32 as usize],
        ms(c[C::Card8To32Us as usize]),
        c[C::CardOver32 as usize],
        ms(c[C::CardOver32Us as usize]),
        c[C::NothingBack as usize],
        ms(c[C::NothingBackUs as usize]),
        longest.0 as f64 / 1e3,
        longest.1
    );
    let by = WAITS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut by: Vec<_> = by.into_iter().flatten().collect();
    by.sort_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
    for (what, (n, us)) in by.into_iter().take(12) {
        tracing::debug!(
            "  the card's time by what ran: {:.1} ms a frame in {:.1} submissions a frame: {}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            what.chars().take(700).collect::<String>()
        );
    }
    let by = COMMANDS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut by: Vec<_> = by.into_iter().flatten().collect();
    by.sort_by_key(|(_, timing)| std::cmp::Reverse(timing.ns));
    // All of them together, and by their first word: the forty lines below
    // are the heaviest only (100 of 226 ms waited in one run), and what the
    // commands do not account for is the layer's own lists (the card
    // copies' passes, preludes) and the waits themselves.
    if !by.is_empty() {
        let mut all = CommandTiming::default();
        let mut kinds: Vec<(&str, CommandTiming)> = Vec::new();
        for (what, timing) in &by {
            all.merge(*timing);
            let word = what.split(' ').next().unwrap_or("");
            match kinds.iter_mut().find(|k| k.0 == word) {
                Some(k) => k.1.merge(*timing),
                None => kinds.push((word, *timing)),
            }
        }
        kinds.sort_by_key(|(_, timing)| std::cmp::Reverse(timing.ns));
        let part = |t: CommandTiming| format!("{:.1} ms in {:.0}", t.ms_per_frame(frames), t.calls as f64 / frames);
        let text: Vec<String> = kinds.iter().map(|(word, t)| format!("{word} {}", part(*t))).collect();
        tracing::debug!(
            "  the card's time by command (timing run), all {} kinds together: {:.1} ms a frame; by first word: {}",
            by.len(),
            all.ms_per_frame(frames),
            text.join(", ")
        );
        let indirect = indirect_timings(&by);
        let per_frame = |t: CommandTiming| format!("{:.3} ms in {:.2} calls", t.ms_per_frame(frames), t.calls as f64 / frames);
        tracing::debug!(
            "  the card's time by indirect pipeline (timing run), per frame: compute {}, mesh {}, vertex {}, other {}, total {}",
            per_frame(indirect.compute),
            per_frame(indirect.mesh),
            per_frame(indirect.vertex),
            per_frame(indirect.other),
            per_frame(indirect.total),
        );
        crate::bvh::timing_line(&by, frames);
        let mem = std::mem::take(&mut *MEM_TIMED.lock().unwrap_or_else(|e| e.into_inner()));
        let words: Vec<String> = MEM_WORDS
            .iter()
            .zip(&mem[4..])
            .map(|(w, &v)| format!("{w} {}", part(v)))
            .collect();
        tracing::debug!(
            "  the card's time by where commands' buffers live (timing run): reading host copies in the PC's memory {}, \
             the rest {}; binding anything in the PC's memory that they read on every access (a copy, our directory of \
             title memory by address or our stride table there) {}, binding none {}; by what \
             they read (a command counts under each): {} (pcw: windows in the PC's memory, pcb: title buffers' copies \
             there, mapped: windows mapped in the card's memory, card: copies in the card's \
             memory, up: constant buffers filled in scratch memory, dir-pc/dir-card: our directory of title memory by \
             address, read before every access by address, faults-pc: our fault notes, written only where an access \
             finds no copy, strides-pc: our element strides by heap slot, read before every access through a view \
             picked from the heap; views picked from the heap by index are not looked at)",
            part(mem[0]),
            part(mem[1]),
            part(mem[2]),
            part(mem[3]),
            words.join(", ")
        );
    }
    // The slowest programs' bindings, noted by their commands since the
    // last report; and those whose commands note them until the next.
    let wanted: Vec<String> = by.iter().take(WHERE_COUNT).map(|(what, _)| what.clone()).collect();
    let seen = WHERE_SEEN.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    for (rank, (what, timing)) in by.iter().take(WHERE_COUNT).enumerate() {
        if let Some((text, noted)) = seen.get(what) {
            tracing::debug!(
                "  where the slowest programs' memory is (timing run) #{}: {what}: {:.2} ms a frame in {:.1} commands \
                 a frame ({noted} noted since the last report; the last one): {text}",
                rank + 1,
                timing.ms_per_frame(frames),
                timing.calls as f64 / frames,
            );
        }
    }
    *WHERE_WANTED.lock().unwrap_or_else(|e| e.into_inner()) = wanted;
    for (what, timing) in by.into_iter().take(40) {
        tracing::debug!(
            "  the card's time by command (timing run): {:.2} ms a frame in {:.1} commands a frame, the longest {:.2} ms: {what}",
            timing.ms_per_frame(frames),
            timing.calls as f64 / frames,
            timing.longest_ms()
        );
    }
    tracing::debug!(
        "  waits for every earlier shader write, per frame: {:.0} for the title's barrier groups, {:.0} \
         for its barriers on buffers; {:.0} indirect commands bounded (a dispatch of ours between two \
         such waits each)",
        c[C::WaitsForGroups as usize],
        c[C::WaitsForBuffers as usize],
        c[C::IndirectBounded as usize],
    );
    if c[C::TimedGroups as usize] > 0.0 {
        tracing::debug!(
            "  the timing run's waits past the timed commands, per frame: {:.1} lists waited for on their own; {:.1} ms \
             in the first list of each submission (with the card copies' list sent ahead of it), {:.1} ms in the others \
             (submission and wake-up, each list's start); {:.0} commands past a list's {} timestamps, not timed",
            c[C::TimedGroups as usize],
            ms(c[C::TimedOutsideFirstUs as usize]),
            ms(c[C::TimedOutsideUs as usize]),
            c[C::UntimedCommands as usize],
            crate::host::STAMPS
        );
    }
    crate::draw::window_report(frames);
    crate::barriers::stats::report(frames);
    crate::passes::report(frames);
    crate::rootsize::report(frames);
    crate::pipeline::blobs_report();
    crate::pipeline::live_quads_report();
    crate::draw::input_report(frames);
    crate::shadow::kept_report(frames);
    crate::heapfeed::report(frames);
    crate::pipeline::lane_reads_report();
    crate::pipeline::lds_meetings_report();
    crate::shader_replace::report();
    crate::writers::report();
    crate::vmcalls::report(frames);
    crate::pieces::report(frames);
    crate::bvh::report(frames);
    crate::dlss::report(frames);
    crate::sharpen::report(frames);
    crate::dlssfg::report(frames);
    crate::rt::report(frames);
    crate::loopreport::report();
    crate::query::report(frames);
    crate::texevents::report(frames);
    crate::formatviews::report(frames);
    crate::halves::report(frames);
    crate::copyback::report(frames);
    // What is compared after submissions, largest first, and how much of
    // it shaders had written.
    let compared = COMPARED.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut compared: Vec<_> = compared.into_iter().flatten().collect();
    compared.sort_by_key(|&((_, len), (n, _))| std::cmp::Reverse(len as u64 * n));
    tracing::debug!("  compared after submissions: {} ranges; the largest follow", compared.len());
    for ((src, len), (n, written)) in compared.into_iter().take(8) {
        tracing::debug!(
            "  compared {src:#x}+{len:#x}: {:.1}x/frame, {:.2} MB/frame, {:.3} MB/frame of it written back",
            n as f64 / frames,
            (len as u64 * n) as f64 / 1e6 / frames,
            written as f64 / 1e6 / frames
        );
    }
    let mut submitters = std::mem::take(&mut *SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner()));
    submitters.sort_by_key(|s| std::cmp::Reverse(s.1.submissions));
    for &(id, s) in submitters.iter().take(4) {
        let per = |v: u64| v as f64 / 1e3 / frames;
        tracing::debug!(
            "  thread {id} submitted {:.1}x/frame: between its submissions {:.1} ms (running \
             {:.1} ms user + {:.1} ms kernel; {:.1} ms in list calls), in them {:.1} ms (running \
             {:.1} ms user + {:.1} ms kernel; {:.1} ms waiting for the submission lock itself, \
             {:.1} ms from holding it to the preparing: settles for flights in the air and the sweep)",
            s.submissions as f64 / frames,
            per(s.between),
            per(s.between_user),
            per(s.between_kernel),
            s.between_ours as f64 / 1e6 / frames,
            per(s.inside_wall),
            per(s.inside_user),
            per(s.inside_kernel),
            per(s.lock),
            per(s.before),
        );
    }
    let mut recorders = std::mem::take(&mut *RECORDERS.lock().unwrap_or_else(|e| e.into_inner()));
    recorders.sort_by_key(|r| std::cmp::Reverse(r.1));
    let busiest: Vec<String> = recorders
        .iter()
        .take(6)
        .map(|r| format!("thread {} {:.0} ms in {:.0} calls", r.0, r.1 as f64 / 1e6 / frames, r.2 as f64 / frames))
        .collect();
    tracing::debug!("  list calls by thread: {} threads; {}", recorders.len(), busiest.join(", "));
    log_threads(frames);
    log_memory();
    let ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut ranges: Vec<_> = ranges.into_iter().flatten().collect();
    // The same ranges by their time: what a refresh costs is mostly its
    // askings of the write watch and the guards, not its bytes.
    {
        let (n, us): (u64, u64) = ranges.iter().fold((0, 0), |a, &(_, (n, _, us, _))| (a.0 + n, a.1 + us));
        let mut by_time = ranges.clone();
        by_time.sort_by_key(|&(_, (_, _, us, _))| std::cmp::Reverse(us));
        let top: u64 = by_time.iter().take(10).map(|&(_, (_, _, us, _))| us).sum();
        tracing::debug!(
            "  refreshed ranges: {} distinct, {:.0} refreshes {:.1} ms a frame; the ten slowest {:.1} ms of it; \
             under 1 ms a refresh: {:.1} ms in {:.0}",
            by_time.len(),
            n as f64 / frames,
            us as f64 / 1e3 / frames,
            top as f64 / 1e3 / frames,
            by_time.iter().filter(|&&(_, (n, _, us, _))| us < 1000 * n.max(1)).map(|&(_, (_, _, us, _))| us).sum::<u64>() as f64
                / 1e3
                / frames,
            by_time.iter().filter(|&&(_, (n, _, us, _))| us < 1000 * n.max(1)).map(|&(_, (n, _, _, _))| n).sum::<u64>() as f64
                / frames,
        );
        for ((src, len), (n, bytes, us, _)) in by_time.into_iter().take(10) {
            tracing::debug!(
                "  slow refresh of {src:#x}+{len:#x}: {:.1}x/frame, {:.2} MB/frame asked, {:.2} ms/frame",
                n as f64 / frames,
                bytes as f64 / 1e6 / frames,
                us as f64 / 1e3 / frames
            );
        }
    }
    ranges.sort_by_key(|&(_, (_, bytes, _, _))| std::cmp::Reverse(bytes));
    for ((src, len), (n, bytes, us, _)) in ranges.into_iter().take(10) {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery(src as *const _, &mut info, size_of_val(&info)) };
        let kind = info.Type;
        tracing::debug!(
            "  copied from {src:#x}+{len:#x} (memory {kind:#x}): {:.1}x/frame, {:.2} MB/frame, {:.2} ms/frame",
            n as f64 / frames,
            bytes as f64 / 1e6 / frames,
            us as f64 / 1e3 / frames
        );
    }
    crate::regions::log(frames);
    crate::finals::report(frames);
    crate::shadow::padded_report(frames);
    crate::askwhy::report(frames);
}

thread_local! {
    /// The thread is one of ours ([`own_thread`]).
    static OWN_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread is one of ours (the relay): fence events it sets are
/// counted as set by us, behind flights.
pub(crate) fn own_thread() {
    OWN_THREAD.with(|o| o.set(true));
}

/// The title's fence events (`crate::fence`): who asked for each that was
/// not set at once, and when ([`now_us`]).
static FENCE_ASKS: Mutex<Vec<(usize, u64, u32)>> = Mutex::new(Vec::new());
/// Since the last report: events set that had waited, their microseconds,
/// the longest, those set by a thread of ours (behind flights); frames in
/// which an event was set between the present and the first list call,
/// the microseconds from that event to the call, those where the call was
/// on the thread that had asked for the event.
static FENCE_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// By the thread that asked: events, microseconds until they were set.
static FENCE_ASKERS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
/// The last event set that had waited: when, and the thread that asked.
static FENCE_LAST_SET: Mutex<(u64, u32)> = Mutex::new((0, 0));

/// The title asked for `event` at a fence value not reached yet.
pub(crate) fn fence_asked(event: usize) {
    let mut asks = FENCE_ASKS.lock().unwrap_or_else(|e| e.into_inner());
    asks.retain(|a| a.0 != event);
    asks.push((event, now_us(), thread_id()));
}

/// The fence reached the value `event` waited for: it is set now.
pub(crate) fn fence_set(event: usize) {
    let now = now_us();
    let ask = {
        let mut asks = FENCE_ASKS.lock().unwrap_or_else(|e| e.into_inner());
        asks.iter().position(|a| a.0 == event).map(|i| asks.swap_remove(i))
    };
    let Some((_, asked, asker)) = ask else {
        return;
    };
    let waited = now.saturating_sub(asked);
    FENCE_STATS[0].fetch_add(1, Relaxed);
    FENCE_STATS[1].fetch_add(waited, Relaxed);
    FENCE_STATS[2].fetch_max(waited, Relaxed);
    if OWN_THREAD.with(|o| o.get()) {
        FENCE_STATS[3].fetch_add(1, Relaxed);
    }
    {
        let mut askers = FENCE_ASKERS.lock().unwrap_or_else(|e| e.into_inner());
        match askers.iter_mut().find(|a| a.0 == asker) {
            Some(a) => (a.1, a.2) = (a.1 + 1, a.2 + waited),
            None => askers.push((asker, 1, waited)),
        }
    }
    *FENCE_LAST_SET.lock().unwrap_or_else(|e| e.into_inner()) = (now, asker);
}

/// The first list call after a present began at `began` ([`now_us`]).
fn first_call_after_present(began: u64) {
    let (set, asker) = *FENCE_LAST_SET.lock().unwrap_or_else(|e| e.into_inner());
    if set > PRESENTED_AT.load(Relaxed) && set <= began {
        FENCE_STATS[4].fetch_add(1, Relaxed);
        FENCE_STATS[5].fetch_add(began - set, Relaxed);
        FENCE_STATS[6].fetch_add(u64::from(asker == thread_id()), Relaxed);
    }
}

/// The title's fence events, and by the thread that asked for them.
fn log_threads(frames: f64) {
    let per = |us: u64| us as f64 / 1e3 / frames;
    let fence = FENCE_STATS.each_ref().map(|f| f.swap(0, Relaxed));
    let mut askers = std::mem::take(&mut *FENCE_ASKERS.lock().unwrap_or_else(|e| e.into_inner()));
    askers.sort_by_key(|a| std::cmp::Reverse(a.2));
    let asked: Vec<String> = askers
        .iter()
        .take(6)
        .map(|a| format!("thread {} {:.1} events {:.1} ms", a.0, a.1 as f64 / frames, per(a.2)))
        .collect();
    tracing::debug!(
        "  the title's fence events per frame: {:.1} asked for a value not reached yet, set {:.1} ms after the \
         asking on average ({:.1} ms in all, the longest since the last line {:.1} ms), {:.1} of them by a thread \
         of ours landing flights (fence signals sent ahead wait for the flights before them); by the thread that \
         asked: {}; an event was set between a present and the first list call after it in {:.0}% of frames, the \
         call {:.1} ms after it on average, on the thread that had asked for it in {:.0}% of those",
        fence[0] as f64 / frames,
        fence[1] as f64 / 1e3 / fence[0].max(1) as f64,
        per(fence[1]),
        fence[2] as f64 / 1e3,
        fence[3] as f64 / frames,
        if asked.is_empty() { "none".to_owned() } else { asked.join(", ") },
        100.0 * fence[4] as f64 / frames,
        fence[5] as f64 / 1e3 / fence[4].max(1) as f64,
        100.0 * fence[6] as f64 / fence[4].max(1) as f64,
    );
}

#[cfg(test)]
mod timing_tests {
    use super::{CommandTiming, command_key, indirect_timings};

    #[test]
    fn sub_microsecond_samples_round_to_nanoseconds_before_summing() {
        let mut timing = CommandTiming::default();
        for _ in 0..4_000 {
            timing.merge(CommandTiming::sample(0.000_249_6));
            timing.merge(CommandTiming::sample(0.000_250_4));
        }
        assert_eq!(timing.calls, 8_000);
        assert_eq!(timing.ns, 2_000_000);
        assert_eq!(timing.ms_per_frame(2.0), 1.0);
        assert_eq!(timing.longest_ms(), 0.000_250);
    }

    #[test]
    fn indirect_keys_keep_the_full_pipeline_pair() {
        let key = |pixel: &str| {
            command_key(&format!(
                "indirect kind 1 max 4 at 0x10 [vertex 25ebc92075b62822, pixel {pixel}] targets [] | bindings"
            ))
        };
        let first = key("48e74d16cbfa45e3");
        let second = key("1702071f810bed34");
        assert_eq!(first, "indirect [vertex 25ebc92075b62822, pixel 48e74d16cbfa45e3]");
        assert_ne!(first, second);
        let groups = indirect_timings(&[(first, CommandTiming::sample(0.25)), (second, CommandTiming::sample(0.5))]);
        assert_eq!(groups.vertex.calls, 2);
        assert_eq!(groups.vertex.ns, 750_000);
        assert_eq!(groups.vertex.longest_ns, 500_000);
        assert_eq!(groups.vertex, groups.total);
    }

    #[test]
    fn indirect_groups_conserve_all_calls_and_time_beyond_top_forty() {
        let mut by: Vec<_> = (0..40)
            .map(|i| (format!("dispatch [compute {i:016x}]"), CommandTiming::sample(1.0)))
            .collect();
        let mut compute = CommandTiming::sample(0.2);
        compute.merge(CommandTiming::sample(0.1));
        by.extend([
            (command_key("indirect [compute a53a7977fe762268]"), compute),
            (command_key("indirect [mesh 0a2ea81ca59d6510, pixel 19acd330dacc8f32]"), CommandTiming::sample(0.16)),
            (command_key("indirect [vertex 25ebc92075b62822, pixel 48e74d16cbfa45e3]"), CommandTiming::sample(0.08)),
            (command_key("indirect [unknown abc, pixel def]"), CommandTiming::sample(0.04)),
            (command_key("indirect kind 7 max 1"), CommandTiming::sample(0.02)),
            (command_key("indirectly [compute abc]"), CommandTiming::sample(0.01)),
        ]);
        let groups = indirect_timings(&by);
        assert_eq!(groups.compute, compute);
        assert_eq!(groups.mesh, CommandTiming::sample(0.16));
        assert_eq!(groups.vertex, CommandTiming::sample(0.08));
        assert_eq!((groups.other.calls, groups.other.ns), (2, 60_000));
        let mut sum = CommandTiming::default();
        for group in [groups.compute, groups.mesh, groups.vertex, groups.other] {
            sum.merge(group);
        }
        assert_eq!(sum, groups.total);
        assert_eq!((sum.calls, sum.ns), (6, 600_000));
    }
}

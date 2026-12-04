//! Thread-local CPU wall-time scopes and logical tensor-storage accounting.
//!
//! Instrumented scopes include their children. Tensor memory counts logical
//! persistent buffers created/resized during the session, not allocator traffic,
//! temporary kernel vectors, preexisting buffers or scoped GEMM worker memory.
//! A source location is an instrumentation/call site, not a captured call stack.
use crate::{Error, Result, Tensor};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fmt::Write as _,
    panic::Location,
    path::Path,
    rc::{Rc, Weak},
    time::Instant,
};

thread_local! {
    static ACTIVE: RefCell<Option<Rc<RefCell<Recorder>>>> = const { RefCell::new(None) };
}

#[derive(Clone, Debug)]
pub struct ProfilerOptions {
    pub record_shapes: bool,
    pub profile_memory: bool,
    pub with_source: bool,
    /// Bounds stored events, including memory events and unfinished scopes.
    pub max_events: usize,
}
impl Default for ProfilerOptions {
    fn default() -> Self {
        Self {
            record_shapes: true,
            profile_memory: true,
            with_source: false,
            max_events: 100_000,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TensorMetadata {
    pub shape: Vec<usize>,
    pub dtype: String,
}
#[derive(Clone, Debug)]
pub struct SourceLocation {
    pub file: String,
    pub line: u32,
    pub column: u32,
}
#[derive(Clone, Debug)]
pub struct ProfileEvent {
    pub id: u64,
    pub parent_id: Option<u64>,
    pub name: String,
    pub step: u64,
    pub start_ns: u64,
    pub duration_ns: u64,
    /// Time spent as the innermost recorded scope on this thread.
    pub self_duration_ns: u64,
    pub inputs: Vec<TensorMetadata>,
    pub source: Option<SourceLocation>,
    /// The scope remained open at finish (duration stops at session finish).
    pub unfinished: bool,
    pub panicking: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryAction {
    Allocate,
    Resize,
    Free,
}
#[derive(Clone, Debug)]
pub struct MemoryEvent {
    pub storage_id: u64,
    pub action: MemoryAction,
    pub timestamp_ns: u64,
    pub step: u64,
    pub old_bytes: u64,
    pub new_bytes: u64,
    pub live_bytes: u64,
}
#[derive(Clone, Debug)]
pub enum TraceEvent {
    Scope(ProfileEvent),
    Memory(MemoryEvent),
}
#[derive(Clone, Debug, Default)]
pub struct MemorySummary {
    pub storage_allocations: u64,
    pub storage_resizes: u64,
    /// New logical buffers plus positive logical size changes; excludes temporary allocations.
    pub allocated_bytes: u64,
    /// Released logical buffers plus negative logical size changes.
    pub freed_bytes: u64,
    pub live_bytes: u64,
    pub peak_live_bytes: u64,
    pub counters_saturated: bool,
}
#[derive(Clone, Debug)]
pub struct OperationStats {
    pub name: String,
    pub inputs: Vec<TensorMetadata>,
    pub calls: u64,
    /// Inclusive CPU wall time; summing nested rows double counts children.
    pub total_duration_ns: u64,
    pub self_duration_ns: u64,
    pub min_duration_ns: u64,
    pub max_duration_ns: u64,
}
#[derive(Clone, Debug)]
pub struct ProfileReport {
    pub duration_ns: u64,
    pub steps: u64,
    pub events: Vec<TraceEvent>,
    pub dropped_events: u64,
    pub memory: MemorySummary,
    pub thread_name: String,
}

/// Sort metric for CPU operation summaries. Times refer to the caller thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CpuSort {
    #[default]
    SelfTime,
    TotalTime,
    Calls,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TableOptions {
    pub sort_by: CpuSort,
    pub group_by_shapes: bool,
    /// Select scopes opened during this logical profiler step.
    pub step: Option<u64>,
    pub row_limit: Option<usize>,
}

#[derive(Debug)]
struct OpenScope {
    event: ProfileEvent,
}
#[derive(Debug)]
struct Recorder {
    options: ProfilerOptions,
    started: Instant,
    step: u64,
    next_id: u64,
    used_events: usize,
    dropped: u64,
    open: Vec<OpenScope>,
    last_scope_change: u64,
    events: Vec<TraceEvent>,
    memory: MemorySummary,
    finished: bool,
    thread_name: String,
}
fn ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().try_into().unwrap_or(u64::MAX)
}
fn add_counter(value: &mut u64, increment: u64, saturated: &mut bool) {
    match value.checked_add(increment) {
        Some(total) => *value = total,
        None => {
            *value = u64::MAX;
            *saturated = true;
        }
    }
}
impl Recorder {
    fn reserve(&mut self) -> bool {
        if self.used_events >= self.options.max_events {
            self.dropped = self.dropped.saturating_add(1);
            false
        } else {
            self.used_events += 1;
            true
        }
    }
    fn id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }
    fn memory_change(&mut self, id: u64, action: MemoryAction, old: u64, new: u64) {
        if self.finished {
            return;
        }
        let m = &mut self.memory;
        if action == MemoryAction::Allocate {
            add_counter(&mut m.storage_allocations, 1, &mut m.counters_saturated);
        }
        if action == MemoryAction::Resize {
            add_counter(&mut m.storage_resizes, 1, &mut m.counters_saturated);
        }
        if new >= old {
            let delta = new - old;
            add_counter(&mut m.allocated_bytes, delta, &mut m.counters_saturated);
            add_counter(&mut m.live_bytes, delta, &mut m.counters_saturated);
            m.peak_live_bytes = m.peak_live_bytes.max(m.live_bytes);
        } else {
            add_counter(&mut m.freed_bytes, old - new, &mut m.counters_saturated);
            m.live_bytes = m.live_bytes.saturating_sub(old - new);
        }
        let live = m.live_bytes;
        if self.reserve() {
            self.events.push(TraceEvent::Memory(MemoryEvent {
                storage_id: id,
                action,
                timestamp_ns: ns(self.started),
                step: self.step,
                old_bytes: old,
                new_bytes: new,
                live_bytes: live,
            }));
        }
    }
    fn charge_innermost_scope(&mut self, now: u64) {
        if let Some(scope) = self.open.last_mut() {
            scope.event.self_duration_ns += now.saturating_sub(self.last_scope_change);
        }
        self.last_scope_change = now;
    }
    fn end(&mut self, id: u64, unfinished: bool, now: u64) {
        if let Some(position) = self.open.iter().position(|s| s.event.id == id) {
            self.charge_innermost_scope(now);
            let mut event = self.open.remove(position).event;
            event.duration_ns = now.saturating_sub(event.start_ns);
            event.unfinished = unfinished;
            event.panicking = std::thread::panicking();
            self.events.push(TraceEvent::Scope(event));
        }
    }
}

/// One profiler per thread. Dropping a session disables it; `finish` additionally
/// returns an immutable report. Guards still open at finish become unfinished events.
#[derive(Debug)]
#[must_use = "retain the profiler until the end of the recording session"]
pub struct Profiler {
    recorder: Rc<RefCell<Recorder>>,
    stopped: bool,
}
impl Profiler {
    pub fn start(options: ProfilerOptions) -> Result<Self> {
        if options.max_events == 0 {
            return Err(Error::InvalidArgument(
                "profiler max_events must be positive".into(),
            ));
        }
        ACTIVE
            .try_with(|active| {
                let mut slot = active.borrow_mut();
                if slot.is_some() {
                    return Err(Error::InvalidArgument(
                        "a profiler is already active on this thread".into(),
                    ));
                }
                let recorder = Rc::new(RefCell::new(Recorder {
                    options,
                    started: Instant::now(),
                    step: 0,
                    next_id: 1,
                    used_events: 0,
                    dropped: 0,
                    open: Vec::new(),
                    last_scope_change: 0,
                    events: Vec::new(),
                    memory: MemorySummary::default(),
                    finished: false,
                    thread_name: std::thread::current()
                        .name()
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("{:?}", std::thread::current().id())),
                }));
                *slot = Some(recorder.clone());
                Ok(Self {
                    recorder,
                    stopped: false,
                })
            })
            .map_err(|_| {
                Error::InvalidArgument("profiler thread-local context was destroyed".into())
            })?
    }
    /// Advance the logical training step attached to subsequent events.
    pub fn step(&self) -> Result<()> {
        let mut r = self.recorder.borrow_mut();
        r.step = r
            .step
            .checked_add(1)
            .ok_or_else(|| Error::InvalidArgument("profiler step overflow".into()))?;
        Ok(())
    }
    fn stop(&mut self) {
        if self.stopped {
            return;
        }
        let _ = ACTIVE.try_with(|active| {
            let mut slot = active.borrow_mut();
            if slot.as_ref().is_some_and(|r| Rc::ptr_eq(r, &self.recorder)) {
                *slot = None;
            }
        });
        let mut r = self.recorder.borrow_mut();
        let now = ns(r.started);
        while let Some(id) = r.open.last().map(|s| s.event.id) {
            r.end(id, true, now);
        }
        r.finished = true;
        self.stopped = true;
    }
    pub fn finish(mut self) -> ProfileReport {
        self.stop();
        let mut r = self.recorder.borrow_mut();
        let mut events = std::mem::take(&mut r.events);
        events.sort_by_key(|event| match event {
            TraceEvent::Scope(e) => e.start_ns,
            TraceEvent::Memory(e) => e.timestamp_ns,
        });
        ProfileReport {
            duration_ns: ns(r.started),
            steps: r.step,
            events,
            dropped_events: r.dropped,
            memory: r.memory.clone(),
            thread_name: r.thread_name.clone(),
        }
    }
}
impl Drop for Profiler {
    fn drop(&mut self) {
        self.stop();
    }
}

#[derive(Debug, Default)]
#[must_use = "retain this guard for the duration of the recorded scope"]
pub struct RecordGuard {
    recorder: Weak<RefCell<Recorder>>,
    id: u64,
}
impl Drop for RecordGuard {
    fn drop(&mut self) {
        if let Some(r) = self.recorder.upgrade() {
            let mut r = r.borrow_mut();
            if !r.finished {
                let now = ns(r.started);
                r.end(self.id, false, now);
            }
        }
    }
}
fn begin(name: &str, inputs: &[&Tensor], source: &'static Location<'static>) -> RecordGuard {
    ACTIVE
        .try_with(|slot| {
            let active = slot.borrow();
            let Some(recorder) = active.as_ref() else {
                return RecordGuard::default();
            };
            let mut r = recorder.borrow_mut();
            if r.finished || !r.reserve() {
                return RecordGuard::default();
            }
            let id = r.id();
            let inputs = if r.options.record_shapes {
                inputs
                    .iter()
                    .map(|x| TensorMetadata {
                        shape: x.shape(),
                        dtype: format!("{:?}", x.dtype()),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let source = r.options.with_source.then(|| SourceLocation {
                file: source.file().into(),
                line: source.line(),
                column: source.column(),
            });
            let start_ns = ns(r.started);
            r.charge_innermost_scope(start_ns);
            let event = ProfileEvent {
                id,
                parent_id: r.open.last().map(|s| s.event.id),
                name: name.into(),
                step: r.step,
                start_ns,
                duration_ns: 0,
                self_duration_ns: 0,
                inputs,
                source,
                unfinished: false,
                panicking: false,
            };
            r.open.push(OpenScope { event });
            RecordGuard {
                recorder: Rc::downgrade(recorder),
                id,
            }
        })
        .unwrap_or_default()
}
#[track_caller]
pub fn record_function(name: &str) -> RecordGuard {
    begin(name, &[], Location::caller())
}
#[track_caller]
pub(crate) fn record_operation(name: &'static str, inputs: &[&Tensor]) -> RecordGuard {
    begin(name, inputs, Location::caller())
}
pub fn is_enabled() -> bool {
    ACTIVE
        .try_with(|slot| slot.borrow().is_some())
        .unwrap_or(false)
}

/// Record a fallible closure. The active session is cleared on error or unwind.
pub fn profile<T>(
    options: ProfilerOptions,
    run: impl FnOnce() -> Result<T>,
) -> Result<(T, ProfileReport)> {
    let session = Profiler::start(options)?;
    let value = run()?;
    Ok((value, session.finish()))
}

/// Tracks a logical buffer, including dtype-resize and final storage release.
#[derive(Debug, Default)]
pub(crate) struct StorageTracker {
    recorder: Weak<RefCell<Recorder>>,
    id: u64,
    bytes: u64,
}
pub(crate) fn track_storage(bytes: usize) -> StorageTracker {
    ACTIVE
        .try_with(|slot| {
            let active = slot.borrow();
            let Some(r) = active.as_ref() else {
                return StorageTracker::default();
            };
            let mut recorder = r.borrow_mut();
            if recorder.finished || !recorder.options.profile_memory {
                return StorageTracker::default();
            }
            let id = recorder.id();
            let bytes = bytes as u64;
            recorder.memory_change(id, MemoryAction::Allocate, 0, bytes);
            StorageTracker {
                recorder: Rc::downgrade(r),
                id,
                bytes,
            }
        })
        .unwrap_or_default()
}
impl StorageTracker {
    pub(crate) fn resize(&mut self, bytes: usize) {
        let active = ACTIVE.try_with(|slot| slot.borrow().clone()).ok().flatten();
        let same = self
            .recorder
            .upgrade()
            .zip(active)
            .is_some_and(|(a, b)| Rc::ptr_eq(&a, &b));
        if same {
            if let Some(r) = self.recorder.upgrade() {
                let bytes = bytes as u64;
                if self.bytes != bytes {
                    r.borrow_mut()
                        .memory_change(self.id, MemoryAction::Resize, self.bytes, bytes);
                    self.bytes = bytes;
                }
            }
        } else {
            *self = track_storage(bytes);
        }
    }
}
impl Drop for StorageTracker {
    fn drop(&mut self) {
        if let Some(r) = self.recorder.upgrade() {
            r.borrow_mut()
                .memory_change(self.id, MemoryAction::Free, self.bytes, 0);
        }
    }
}

impl ProfileReport {
    pub fn key_averages(&self, group_by_shapes: bool) -> Vec<OperationStats> {
        self.cpu_averages(TableOptions {
            sort_by: CpuSort::TotalTime,
            group_by_shapes,
            ..Default::default()
        })
    }

    /// Aggregate inclusive and exclusive time; unrecorded work is charged to its
    /// closest recorded enclosing scope. Memory events contribute no scope time.
    pub fn cpu_averages(&self, options: TableOptions) -> Vec<OperationStats> {
        let mut groups: BTreeMap<(String, Vec<TensorMetadata>), OperationStats> = BTreeMap::new();
        for event in &self.events {
            let TraceEvent::Scope(e) = event else {
                continue;
            };
            if options.step.is_some_and(|step| step != e.step) {
                continue;
            }
            let inputs = if options.group_by_shapes {
                e.inputs.clone()
            } else {
                Vec::new()
            };
            let row = groups
                .entry((e.name.clone(), inputs.clone()))
                .or_insert_with(|| OperationStats {
                    name: e.name.clone(),
                    inputs,
                    calls: 0,
                    total_duration_ns: 0,
                    self_duration_ns: 0,
                    min_duration_ns: u64::MAX,
                    max_duration_ns: 0,
                });
            row.calls = row.calls.saturating_add(1);
            row.total_duration_ns = row.total_duration_ns.saturating_add(e.duration_ns);
            row.self_duration_ns = row.self_duration_ns.saturating_add(e.self_duration_ns);
            row.min_duration_ns = row.min_duration_ns.min(e.duration_ns);
            row.max_duration_ns = row.max_duration_ns.max(e.duration_ns);
        }
        let mut result: Vec<_> = groups.into_values().collect();
        result.sort_by(|a, b| {
            let metric = |r: &OperationStats| match options.sort_by {
                CpuSort::SelfTime => r.self_duration_ns,
                CpuSort::TotalTime => r.total_duration_ns,
                CpuSort::Calls => r.calls,
            };
            metric(b)
                .cmp(&metric(a))
                .then(a.name.cmp(&b.name))
                .then(a.inputs.cmp(&b.inputs))
        });
        if let Some(limit) = options.row_limit {
            result.truncate(limit);
        }
        result
    }
    pub fn table(&self) -> String {
        self.table_with_options(TableOptions {
            sort_by: CpuSort::TotalTime,
            ..Default::default()
        })
    }
    pub fn table_with_options(&self, options: TableOptions) -> String {
        let mut out = String::from(
            "CPU inclusive wall time (nested rows overlap)\noperation | calls | total us | mean us | self us",
        );
        if options.group_by_shapes {
            out.push_str(" | inputs");
        }
        out.push('\n');
        for row in self.cpu_averages(options) {
            let _ = write!(
                out,
                "{} | {} | {:.3} | {:.3} | {:.3}",
                row.name,
                row.calls,
                row.total_duration_ns as f64 / 1000.,
                row.total_duration_ns as f64 / (1000. * row.calls as f64),
                row.self_duration_ns as f64 / 1000.
            );
            if options.group_by_shapes {
                let _ = write!(out, " | {:?}", row.inputs);
            }
            out.push('\n');
        }
        let _ = writeln!(
            out,
            "Tensor storage: live={} peak={} allocated={} freed={} bytes; dropped events={}",
            self.memory.live_bytes,
            self.memory.peak_live_bytes,
            self.memory.allocated_bytes,
            self.memory.freed_bytes,
            self.dropped_events
        );
        out
    }
    /// Chrome/Perfetto trace-event JSON. One session represents one caller thread.
    pub fn chrome_trace_json(&self) -> String {
        let mut out = String::from("{\"traceEvents\":[");
        let pid = std::process::id();
        let _ = write!(
            out,
            "{{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":{pid},\"tid\":1,\"args\":{{\"name\":{}}}}}",
            quoted(&self.thread_name)
        );
        for event in &self.events {
            out.push(',');
            match event {
                TraceEvent::Scope(e) => {
                    let _ = write!(
                        out,
                        "{{\"ph\":\"X\",\"cat\":\"cpu\",\"name\":{},\"pid\":{pid},\"tid\":1,\"ts\":{:.3},\"dur\":{:.3},\"args\":{{\"id\":{},\"step\":{},\"unfinished\":{},\"panicking\":{},\"inputs\":[",
                        quoted(&e.name),
                        e.start_ns as f64 / 1000.,
                        e.duration_ns as f64 / 1000.,
                        e.id,
                        e.step,
                        e.unfinished,
                        e.panicking
                    );
                    for (i, t) in e.inputs.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        let _ = write!(out, "{{\"dtype\":{},\"shape\":[", quoted(&t.dtype));
                        for (j, d) in t.shape.iter().enumerate() {
                            if j > 0 {
                                out.push(',');
                            }
                            let _ = write!(out, "{d}");
                        }
                        out.push_str("]}");
                    }
                    out.push(']');
                    let _ = write!(out, ",\"self_duration_ns\":{}", e.self_duration_ns);
                    if let Some(parent) = e.parent_id {
                        let _ = write!(out, ",\"parent_id\":{parent}");
                    }
                    if let Some(source) = &e.source {
                        let _ = write!(
                            out,
                            ",\"source\":{{\"file\":{},\"line\":{},\"column\":{}}}",
                            quoted(&source.file),
                            source.line,
                            source.column
                        );
                    }
                    out.push_str("}}");
                }
                TraceEvent::Memory(e) => {
                    let _ = write!(
                        out,
                        "{{\"ph\":\"i\",\"s\":\"t\",\"cat\":\"tensor_memory\",\"name\":\"tensor::{:?}\",\"pid\":{pid},\"tid\":1,\"ts\":{:.3},\"args\":{{\"storage_id\":{},\"step\":{},\"old_bytes\":{},\"new_bytes\":{},\"live_bytes\":{}}}}}",
                        e.action,
                        e.timestamp_ns as f64 / 1000.,
                        e.storage_id,
                        e.step,
                        e.old_bytes,
                        e.new_bytes,
                        e.live_bytes
                    );
                }
            }
        }
        let _ = write!(
            out,
            "],\"displayTimeUnit\":\"ms\",\"metadata\":{{\"duration_ns\":{},\"dropped_events\":{},\"memory_scope\":\"logical_tensor_storage_created_or_resized_in_session\"}}}}",
            self.duration_ns, self.dropped_events
        );
        out
    }
    pub fn export_chrome_trace(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.chrome_trace_json())?;
        Ok(())
    }
}
fn quoted(value: &str) -> String {
    let mut out = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < '\u{20}' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

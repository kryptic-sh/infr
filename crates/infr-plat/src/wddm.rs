//! Windows' video-memory accounting (WDDM), through DXGI: what the OS lets this process use of an
//! adapter's memory, which Vulkan's `VK_EXT_memory_budget` only mirrors.
//!
//! Safe wrappers over the few `IDXGIAdapter3` calls a measurement needs: finding the adapter a
//! Vulkan device is by its LUID, reading a segment group's budget and usage, reserving video
//! memory, and the budget-change notification event. Windows only; every other platform has no
//! such module, so a caller is itself `#[cfg(windows)]`.

use windows::core::Interface;
use windows::Win32::Foundation::{CloseHandle, HANDLE, LUID, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ERROR_NOT_FOUND,
    DXGI_MEMORY_SEGMENT_GROUP, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

/// An adapter's locally unique identifier, as Vulkan's `deviceLUID` and DXGI's `AdapterLuid` both
/// give it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Luid {
    pub low: u32,
    pub high: i32,
}

impl Luid {
    /// A Vulkan `deviceLUID`: the `LUID` struct's bytes, `LowPart` then `HighPart`, little-endian.
    pub fn from_vulkan(bytes: [u8; 8]) -> Self {
        Self {
            low: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            high: i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        }
    }
}

impl From<LUID> for Luid {
    fn from(l: LUID) -> Self {
        Self {
            low: l.LowPart,
            high: l.HighPart,
        }
    }
}

/// A DXGI memory segment group: the adapter's own memory, or the system memory it shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    Local,
    NonLocal,
}

impl Segment {
    fn raw(self) -> DXGI_MEMORY_SEGMENT_GROUP {
        match self {
            Segment::Local => DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
            Segment::NonLocal => DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
        }
    }
}

/// `DXGI_QUERY_VIDEO_MEMORY_INFO`, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoMemory {
    /// What the OS currently lets this process use.
    pub budget: u64,
    /// What this process uses now.
    pub current_usage: u64,
    /// The most this process could reserve now.
    pub available_for_reservation: u64,
    /// What this process has reserved.
    pub current_reservation: u64,
}

/// A DXGI adapter that supports `IDXGIAdapter3`, node 0. Cloning shares the COM object.
#[derive(Clone)]
pub struct Adapter {
    inner: IDXGIAdapter3,
    name: String,
    luid: Luid,
}

fn adapter_name(desc: &DXGI_ADAPTER_DESC1) -> String {
    let len = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    String::from_utf16_lossy(&desc.Description[..len])
}

impl Adapter {
    /// The adapter whose LUID is `luid`. The error names every adapter DXGI lists when none
    /// matches, or when the match has no `IDXGIAdapter3`.
    pub fn by_luid(luid: Luid) -> Result<Self, String> {
        // SAFETY: `CreateDXGIFactory1` writes a new COM pointer of the requested interface type
        // into a local; the `windows` crate wraps it in an owning `IDXGIFactory1`.
        let factory: IDXGIFactory1 =
            unsafe { CreateDXGIFactory1() }.map_err(|e| format!("CreateDXGIFactory1: {e}"))?;
        let mut seen = Vec::new();
        for i in 0.. {
            // SAFETY: `factory` is a live COM object and the call has no other preconditions; an
            // index past the last adapter is `DXGI_ERROR_NOT_FOUND`, which ends the loop, and any
            // other error is returned.
            let adapter = match unsafe { factory.EnumAdapters1(i) } {
                Ok(a) => a,
                Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(e) => return Err(format!("IDXGIFactory1::EnumAdapters1({i}): {e}")),
            };
            // SAFETY: `adapter` is a live COM object and `GetDesc1` fills and returns a value.
            let desc = unsafe { adapter.GetDesc1() }
                .map_err(|e| format!("IDXGIAdapter1::GetDesc1({i}): {e}"))?;
            let found = Luid::from(desc.AdapterLuid);
            let name = adapter_name(&desc);
            if found == luid {
                let inner = adapter
                    .cast::<IDXGIAdapter3>()
                    .map_err(|e| format!("{name}: no IDXGIAdapter3: {e}"))?;
                return Ok(Self {
                    inner,
                    name,
                    luid: found,
                });
            }
            seen.push(format!("{name} {found:?}"));
        }
        Err(format!("no DXGI adapter has {luid:?}; DXGI lists {seen:?}"))
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn luid(&self) -> Luid {
        self.luid
    }

    /// The budget and usage of `segment`.
    pub fn query(&self, segment: Segment) -> Result<VideoMemory, String> {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: `inner` is a live COM object and `info` is a valid, writable out-struct that
        // lives across the call.
        unsafe { self.inner.QueryVideoMemoryInfo(0, segment.raw(), &mut info) }
            .map_err(|e| format!("QueryVideoMemoryInfo({segment:?}): {e}"))?;
        Ok(VideoMemory {
            budget: info.Budget,
            current_usage: info.CurrentUsage,
            available_for_reservation: info.AvailableForReservation,
            current_reservation: info.CurrentReservation,
        })
    }

    /// Reserve `bytes` of `segment` for this process (`0` releases it).
    pub fn set_reservation(&self, segment: Segment, bytes: u64) -> Result<(), String> {
        // SAFETY: `inner` is a live COM object; the arguments are plain values.
        unsafe {
            self.inner
                .SetVideoMemoryReservation(0, segment.raw(), bytes)
        }
        .map_err(|e| format!("SetVideoMemoryReservation({segment:?}, {bytes}): {e}"))
    }
}

/// The budget-change notification: an auto-reset event the OS signals when the adapter's budget
/// changes. Unregistered and closed on drop.
pub struct BudgetEvent {
    adapter: IDXGIAdapter3,
    event: HANDLE,
    cookie: u32,
}

impl BudgetEvent {
    pub fn register(adapter: &Adapter) -> Result<Self, String> {
        // SAFETY: no security attributes, no name; creates an auto-reset, unsignalled event and
        // returns its handle, which this value owns until `drop`.
        let event = unsafe { CreateEventW(None, false, false, None) }
            .map_err(|e| format!("CreateEventW: {e}"))?;
        // SAFETY: `inner` is a live COM object and `event` a valid event handle, closed only
        // after the registration is undone (`drop`).
        match unsafe {
            adapter
                .inner
                .RegisterVideoMemoryBudgetChangeNotificationEvent(event)
        } {
            Ok(cookie) => Ok(Self {
                adapter: adapter.inner.clone(),
                event,
                cookie,
            }),
            Err(e) => {
                // SAFETY: `event` is the handle created above, owned here and not yet shared.
                let closed = unsafe { CloseHandle(event) };
                debug_assert!(closed.is_ok(), "closing an event handle");
                Err(format!(
                    "RegisterVideoMemoryBudgetChangeNotificationEvent: {e}"
                ))
            }
        }
    }

    /// Wait up to `timeout_ms` for the notification: `true` when it fired (and is reset),
    /// `false` on a timeout.
    pub fn wait(&self, timeout_ms: u32) -> Result<bool, String> {
        // SAFETY: `event` is a valid handle owned by `self` for the whole call.
        match unsafe { WaitForSingleObject(self.event, timeout_ms) } {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            other => Err(format!("WaitForSingleObject returned {other:?}")),
        }
    }
}

impl Drop for BudgetEvent {
    fn drop(&mut self) {
        // SAFETY: `cookie` came from the registration of this `adapter` and is unregistered
        // once; the handle is owned by `self` and closed once, after it.
        unsafe {
            self.adapter
                .UnregisterVideoMemoryBudgetChangeNotification(self.cookie);
            let closed = CloseHandle(self.event);
            debug_assert!(closed.is_ok(), "closing an event handle");
        }
    }
}

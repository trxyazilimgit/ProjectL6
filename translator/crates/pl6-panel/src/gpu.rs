//! GPU telemetry, sampled once a second on the worker thread from back-ends that are all optional:
//! - `win`: DXGI (adapter name, dedicated VRAM size, LUID) + the Windows performance counters through PDH
//!   ("GPU Adapter Memory", "GPU Process Memory", "GPU Engine"), on every WDDM 2.x driver (NVIDIA, AMD, Intel);
//! - `nvml`: NVIDIA's nvml.dll, loaded at run time (power, temperature, load, memory, fan, clock);
//! - `adl`: AMD's ADL (atiadlxx.dll), loaded at run time, PMLog sensors (power, temperatures, activity, fan).
//!   Untested: this machine has no AMD card; every call is checked and the structs' sizes are tested.
//!
//! Nothing here links a vendor library: a machine with neither DLL gets the `win` numbers only.

#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

/// Where a value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    /// Windows performance counters / DXGI.
    Win,
    /// NVIDIA NVML.
    Nvml,
    /// AMD ADL.
    Adl,
}

/// One sample.
#[derive(Clone, Debug, Default)]
pub struct GpuTelemetry {
    /// The adapter (DXGI description).
    pub adapter: Option<String>,
    /// Dedicated VRAM in bytes (DXGI).
    pub vram_total: Option<u64>,
    /// Dedicated VRAM in use, bytes.
    pub vram_used: Option<(u64, Src)>,
    /// Shared memory in use, bytes (Windows counters).
    pub shared_used: Option<u64>,
    /// GPU load %.
    pub load: Option<(f32, Src)>,
    /// The game's dedicated VRAM, bytes (Windows counters).
    pub game_vram: Option<u64>,
    /// The game's 3D engine load % (Windows counters).
    pub game_load: Option<f32>,
    /// Power draw, W.
    pub power_w: Option<(f32, Src)>,
    /// Power limit, W.
    pub power_limit_w: Option<f32>,
    /// Temperature (edge / GPU), °C.
    pub temp_c: Option<(f32, Src)>,
    /// Hotspot temperature, °C (ADL).
    pub hotspot_c: Option<f32>,
    /// Fan, %.
    pub fan_pct: Option<f32>,
    /// Graphics clock, MHz.
    pub clock_mhz: Option<f32>,
    /// NVML's used memory (for the comparison with the Windows counter), bytes.
    pub nvml_vram_used: Option<u64>,
    /// The Windows counters' used memory, bytes.
    pub win_vram_used: Option<u64>,
    /// ADL loaded but the card / driver gives no power sensor.
    pub adl_no_power: bool,
}

/// mW -> W.
pub fn mw_to_w(mw: u32) -> f32 {
    mw as f32 / 1000.0
}

/// bytes -> GB (10^9).
pub fn bytes_to_gb(b: u64) -> f64 {
    b as f64 / 1e9
}

/// A back-end.
pub trait Backend {
    /// Its short name.
    fn name(&self) -> &'static str;
    /// Adds what it knows to `t`.
    fn sample(&mut self, t: &mut GpuTelemetry, game_pid: Option<u32>);
}

/// All back-ends that loaded, plus what the probe found (for the self-check and the tooltip).
pub struct GpuMonitor {
    backends: Vec<Box<dyn Backend>>,
    /// One line per back-end: loaded or why not.
    pub probe: Vec<String>,
}

impl GpuMonitor {
    /// Probes every back-end.
    pub fn new() -> Self {
        let mut probe = Vec::new();
        let mut backends: Vec<Box<dyn Backend>> = Vec::new();
        let win = WinCounters::new();
        probe.push(match &win {
            Ok(w) => format!("gpu: Windows counters on, adapter {}", w.adapter.as_deref().unwrap_or("?")),
            Err(e) => format!("gpu: Windows counters off: {e}"),
        });
        let adapter_name = win.as_ref().ok().and_then(|w| w.adapter.clone());
        let vendor = win.as_ref().ok().map_or(0, |w| w.vendor);
        if let Ok(w) = win {
            backends.push(Box::new(w));
        }
        match Nvml::load(&NVML_DLLS, adapter_name.as_deref()) {
            Ok(n) => {
                probe.push(format!("gpu: NVML found ({})", n.name));
                backends.push(Box::new(n));
            }
            Err(e) => probe.push(format!("gpu: NVML not found ({e})")),
        }
        if vendor == 0 || vendor == 0x1002 {
            match Adl::load(&ADL_DLLS) {
                Ok(a) => {
                    probe.push(format!("gpu: ADL found, adapter {}, Overdrive {}, PMLog supported: {}, power sensor: {} (untested on AMD hardware)", a.adapter_index, a.overdrive, if a.pmlog { "yes" } else { "no" }, if a.power { "yes" } else { "no" }));
                    backends.push(Box::new(a));
                }
                Err(e) => probe.push(format!("gpu: ADL not found ({e})")),
            }
        } else {
            probe.push("gpu: ADL not tried (not an AMD adapter)".into());
        }
        GpuMonitor { backends, probe }
    }

    /// The back-ends that loaded.
    pub fn loaded(&self) -> Vec<&'static str> {
        self.backends.iter().map(|b| b.name()).collect()
    }

    /// One sample.
    pub fn sample(&mut self, game_pid: Option<u32>) -> GpuTelemetry {
        let mut t = GpuTelemetry::default();
        for b in &mut self.backends {
            b.sample(&mut t, game_pid);
        }
        t
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Windows: DXGI + PDH.

/// The counter paths (English names: PdhAddEnglishCounterW, so a Turkish Windows works too).
pub const C_ADAPTER_DEDICATED: &str = r"\GPU Adapter Memory(*)\Dedicated Usage";
/// Shared memory of each adapter.
pub const C_ADAPTER_SHARED: &str = r"\GPU Adapter Memory(*)\Shared Usage";
/// Dedicated memory of each process.
pub const C_PROCESS_DEDICATED: &str = r"\GPU Process Memory(*)\Dedicated Usage";
/// Engine utilization of each process and engine.
pub const C_ENGINE: &str = r"\GPU Engine(*)\Utilization Percentage";

/// The counter instance tag of an adapter LUID (`luid_0x00000000_0x0000D1A6`).
pub fn luid_tag(high: i32, low: u32) -> String {
    format!("luid_0x{:08x}_0x{:08x}", high as u32, low)
}

/// A counter path for one process' instances (`\GPU Engine(pid_1234*engtype_3D)\Utilization Percentage`).
#[cfg_attr(not(test), allow(dead_code))]
pub fn process_counter_path(counter_set: &str, pid: u32, suffix: &str, counter: &str) -> String {
    format!(r"\{counter_set}(pid_{pid}*{suffix})\{counter}")
}

/// Whether a counter instance belongs to process `pid`.
pub fn instance_is_pid(instance: &str, pid: u32) -> bool {
    instance.to_ascii_lowercase().starts_with(&format!("pid_{pid}_"))
}

/// From the engine instances (`pid_P_luid_.._phys_0_eng_N_engtype_X`, value %): the adapter's load (the busiest
/// engine, summed over processes, as Task Manager shows it) and the game's 3D load.
pub fn aggregate_engines(items: &[(String, f64)], luid: Option<&str>, game_pid: Option<u32>) -> (Option<f32>, Option<f32>) {
    use std::collections::HashMap;
    let mut per_engine: HashMap<String, f64> = HashMap::new();
    let mut game = None::<f64>;
    let mut any = false;
    for (name, v) in items {
        let n = name.to_ascii_lowercase();
        if let Some(l) = luid {
            if !n.contains(&l.to_ascii_lowercase()) {
                continue;
            }
        }
        any = true;
        let eng = n.find("_luid_").map_or(n.as_str(), |i| &n[i..]).to_string();
        *per_engine.entry(eng).or_default() += v;
        if let Some(p) = game_pid {
            if instance_is_pid(&n, p) && n.ends_with("engtype_3d") {
                *game.get_or_insert(0.0) += v;
            }
        }
    }
    let load = any.then(|| per_engine.values().copied().fold(0.0, f64::max).min(100.0) as f32);
    (load, game.map(|g| g.min(100.0) as f32))
}

struct WinCounters {
    adapter: Option<String>,
    vendor: u32,
    total: Option<u64>,
    luid: Option<String>,
    query: windows::Win32::System::Performance::PDH_HQUERY,
    c_ded: windows::Win32::System::Performance::PDH_HCOUNTER,
    c_shared: windows::Win32::System::Performance::PDH_HCOUNTER,
    c_proc: windows::Win32::System::Performance::PDH_HCOUNTER,
    c_engine: windows::Win32::System::Performance::PDH_HCOUNTER,
}

impl WinCounters {
    fn new() -> Result<Self, String> {
        use windows::core::HSTRING;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE};
        use windows::Win32::System::Performance::*;
        // The adapter with the most dedicated memory (the discrete GPU the game runs on).
        let mut best: Option<(String, u32, u64, String)> = None;
        unsafe {
            if let Ok(f) = CreateDXGIFactory1::<IDXGIFactory1>() {
                let mut i = 0;
                while let Ok(a) = f.EnumAdapters1(i) {
                    i += 1;
                    let Ok(d) = a.GetDesc1() else { continue };
                    if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                        continue;
                    }
                    let len = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
                    let name = String::from_utf16_lossy(&d.Description[..len]);
                    let mem = d.DedicatedVideoMemory as u64;
                    if best.as_ref().is_none_or(|b| mem > b.2) {
                        best = Some((name, d.VendorId, mem, luid_tag(d.AdapterLuid.HighPart, d.AdapterLuid.LowPart)));
                    }
                }
            }
        }
        let mut q = PDH_HQUERY::default();
        unsafe {
            let r = PdhOpenQueryW(None, 0, &mut q);
            if r != 0 {
                return Err(format!("PdhOpenQueryW 0x{r:x}"));
            }
        }
        let add = |path: &str| -> PDH_HCOUNTER {
            let mut c = PDH_HCOUNTER::default();
            unsafe {
                let _ = PdhAddEnglishCounterW(q, &HSTRING::from(path), 0, &mut c);
            }
            c
        };
        let s = WinCounters {
            adapter: best.as_ref().map(|b| b.0.clone()),
            vendor: best.as_ref().map_or(0, |b| b.1),
            total: best.as_ref().map(|b| b.2),
            luid: best.as_ref().map(|b| b.3.clone()),
            c_ded: add(C_ADAPTER_DEDICATED),
            c_shared: add(C_ADAPTER_SHARED),
            c_proc: add(C_PROCESS_DEDICATED),
            c_engine: add(C_ENGINE),
            query: q,
        };
        unsafe {
            let _ = PdhCollectQueryData(q);
        }
        Ok(s)
    }

    fn array(c: windows::Win32::System::Performance::PDH_HCOUNTER) -> Vec<(String, f64)> {
        use windows::Win32::System::Performance::*;
        if c.0.is_null() {
            return Vec::new();
        }
        let mut size = 0u32;
        let mut count = 0u32;
        unsafe {
            let r = PdhGetFormattedCounterArrayW(c, PDH_FMT(PDH_FMT_DOUBLE.0 | 0x8000), &mut size, &mut count, None);
            if r != PDH_MORE_DATA || size == 0 {
                return Vec::new();
            }
            // u64 storage keeps the items aligned.
            let mut buf = vec![0u64; (size as usize).div_ceil(8) + 1];
            let items = buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
            let r = PdhGetFormattedCounterArrayW(c, PDH_FMT(PDH_FMT_DOUBLE.0 | 0x8000), &mut size, &mut count, Some(items));
            if r != 0 {
                return Vec::new();
            }
            (0..count as usize)
                .filter_map(|i| {
                    let it = &*items.add(i);
                    if it.FmtValue.CStatus > 1 {
                        return None;
                    }
                    let name = it.szName.to_string().ok()?;
                    Some((name, it.FmtValue.Anonymous.doubleValue))
                })
                .collect()
        }
    }
}

impl Drop for WinCounters {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::System::Performance::PdhCloseQuery(self.query);
        }
    }
}

impl Backend for WinCounters {
    fn name(&self) -> &'static str {
        "win"
    }

    fn sample(&mut self, t: &mut GpuTelemetry, game_pid: Option<u32>) {
        unsafe {
            if windows::Win32::System::Performance::PdhCollectQueryData(self.query) != 0 {
                return;
            }
        }
        t.adapter.clone_from(&self.adapter);
        t.vram_total = self.total;
        let luid = self.luid.as_deref();
        let mine = |v: Vec<(String, f64)>| -> Option<f64> {
            let m: Vec<f64> = v
                .iter()
                .filter(|(n, _)| luid.is_none_or(|l| n.to_ascii_lowercase().contains(l)))
                .map(|x| x.1)
                .collect();
            (!m.is_empty()).then(|| m.iter().sum())
        };
        if let Some(d) = mine(Self::array(self.c_ded)) {
            t.vram_used = Some((d as u64, Src::Win));
            t.win_vram_used = Some(d as u64);
        }
        t.shared_used = mine(Self::array(self.c_shared)).map(|x| x as u64);
        if let Some(p) = game_pid {
            let v: f64 = Self::array(self.c_proc)
                .iter()
                .filter(|(n, _)| instance_is_pid(n, p) && luid.is_none_or(|l| n.to_ascii_lowercase().contains(l)))
                .map(|x| x.1)
                .sum();
            t.game_vram = (v > 0.0).then_some(v as u64);
        }
        let (load, game) = aggregate_engines(&Self::array(self.c_engine), luid, game_pid);
        if let Some(l) = load {
            t.load = Some((l, Src::Win));
        }
        t.game_load = game;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// NVIDIA NVML.

/// Where nvml.dll is looked for.
pub const NVML_DLLS: [&str; 2] = ["nvml.dll", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"];

type NvmlDevice = *mut c_void;

/// nvmlUtilization_t.
#[repr(C)]
#[derive(Default)]
pub struct NvmlUtilization {
    /// GPU %.
    pub gpu: c_uint,
    /// Memory controller %.
    pub memory: c_uint,
}

/// nvmlMemory_t.
#[repr(C)]
#[derive(Default)]
pub struct NvmlMemory {
    /// Bytes.
    pub total: u64,
    /// Bytes.
    pub free: u64,
    /// Bytes.
    pub used: u64,
}

struct Nvml {
    _lib: libloading::Library,
    dev: NvmlDevice,
    name: String,
    power: unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int,
    limit: unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int,
    temp: unsafe extern "C" fn(NvmlDevice, c_int, *mut c_uint) -> c_int,
    util: unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> c_int,
    mem: unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int,
    fan: unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int,
    clock: unsafe extern "C" fn(NvmlDevice, c_int, *mut c_uint) -> c_int,
}

fn load_lib(names: &[&str]) -> Result<libloading::Library, String> {
    let mut last = String::from("no name");
    for n in names {
        match unsafe { libloading::Library::new(n) } {
            Ok(l) => return Ok(l),
            Err(e) => last = format!("{n}: {e}"),
        }
    }
    Err(last)
}

macro_rules! sym {
    ($lib:expr, $name:literal, $t:ty) => {{
        let s: libloading::Symbol<$t> =
            unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.map_err(|e| format!("{}: {e}", $name))?;
        *s
    }};
}

impl Nvml {
    fn load(names: &[&str], adapter: Option<&str>) -> Result<Nvml, String> {
        let lib = load_lib(names)?;
        let init = sym!(lib, "nvmlInit_v2", unsafe extern "C" fn() -> c_int);
        let count_f = sym!(lib, "nvmlDeviceGetCount_v2", unsafe extern "C" fn(*mut c_uint) -> c_int);
        let by_index = sym!(lib, "nvmlDeviceGetHandleByIndex_v2", unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> c_int);
        let name_f = sym!(lib, "nvmlDeviceGetName", unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> c_int);
        let r = unsafe { init() };
        if r != 0 {
            return Err(format!("nvmlInit_v2 returned {r}"));
        }
        let mut count = 0;
        if unsafe { count_f(&mut count) } != 0 || count == 0 {
            return Err("no NVIDIA device".into());
        }
        // The device whose name matches the DXGI adapter, else the first.
        let mut chosen: Option<(NvmlDevice, String)> = None;
        for i in 0..count {
            let mut d: NvmlDevice = std::ptr::null_mut();
            if unsafe { by_index(i, &mut d) } != 0 {
                continue;
            }
            let mut buf = [0 as c_char; 96];
            let name = if unsafe { name_f(d, buf.as_mut_ptr(), buf.len() as c_uint) } == 0 {
                let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
                String::from_utf8_lossy(&bytes).into_owned()
            } else {
                String::new()
            };
            let matches = adapter.is_some_and(|a| !name.is_empty() && (a.contains(&name) || name.contains(a)));
            if chosen.is_none() || matches {
                chosen = Some((d, name));
                if matches {
                    break;
                }
            }
        }
        let (dev, name) = chosen.ok_or("no NVIDIA device handle")?;
        Ok(Nvml {
            power: sym!(lib, "nvmlDeviceGetPowerUsage", unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int),
            limit: sym!(lib, "nvmlDeviceGetEnforcedPowerLimit", unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int),
            temp: sym!(lib, "nvmlDeviceGetTemperature", unsafe extern "C" fn(NvmlDevice, c_int, *mut c_uint) -> c_int),
            util: sym!(lib, "nvmlDeviceGetUtilizationRates", unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> c_int),
            mem: sym!(lib, "nvmlDeviceGetMemoryInfo", unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int),
            fan: sym!(lib, "nvmlDeviceGetFanSpeed", unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int),
            clock: sym!(lib, "nvmlDeviceGetClockInfo", unsafe extern "C" fn(NvmlDevice, c_int, *mut c_uint) -> c_int),
            _lib: lib,
            dev,
            name,
        })
    }
}

impl Backend for Nvml {
    fn name(&self) -> &'static str {
        "nvml"
    }

    fn sample(&mut self, t: &mut GpuTelemetry, _game_pid: Option<u32>) {
        let d = self.dev;
        unsafe {
            let mut v = 0;
            if (self.power)(d, &mut v) == 0 {
                t.power_w = Some((mw_to_w(v), Src::Nvml));
            }
            if (self.limit)(d, &mut v) == 0 {
                t.power_limit_w = Some(mw_to_w(v));
            }
            if (self.temp)(d, 0, &mut v) == 0 {
                t.temp_c = Some((v as f32, Src::Nvml));
            }
            let mut u = NvmlUtilization::default();
            if (self.util)(d, &mut u) == 0 {
                t.load = Some((u.gpu as f32, Src::Nvml));
            }
            let mut m = NvmlMemory::default();
            if (self.mem)(d, &mut m) == 0 {
                t.nvml_vram_used = Some(m.used);
                if t.vram_used.is_none() {
                    t.vram_used = Some((m.used, Src::Nvml));
                }
                if t.vram_total.is_none() {
                    t.vram_total = Some(m.total);
                }
            }
            if (self.fan)(d, &mut v) == 0 {
                t.fan_pct = Some(v as f32);
            }
            if (self.clock)(d, 0, &mut v) == 0 {
                t.clock_mhz = Some(v as f32);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// AMD ADL (untested here: no AMD card on this machine).

/// Where ADL is looked for (64-bit first).
pub const ADL_DLLS: [&str; 2] = ["atiadlxx.dll", "atiadlxy.dll"];

/// ADL_MAX_PATH.
pub const ADL_MAX_PATH: usize = 256;
/// ADL_PMLOG_MAX_SENSORS.
pub const ADL_PMLOG_MAX_SENSORS: usize = 256;
/// ADL_PMLOG sensor indexes (adl_defines.h, ADL_PMLOG_SENSORS).
pub mod pmlog {
    /// Graphics clock, MHz.
    pub const CLK_GFXCLK: usize = 1;
    /// Edge temperature, °C.
    pub const TEMPERATURE_EDGE: usize = 8;
    /// Fan, %.
    pub const FAN_PERCENTAGE: usize = 15;
    /// Graphics activity, %.
    pub const INFO_ACTIVITY_GFX: usize = 19;
    /// ASIC power, W.
    pub const ASIC_POWER: usize = 23;
    /// Hotspot temperature, °C.
    pub const TEMPERATURE_HOTSPOT: usize = 27;
    /// Graphics power, W.
    pub const GFX_POWER: usize = 30;
}

/// AdapterInfo (adl_structures.h, Windows layout).
#[repr(C)]
pub struct AdlAdapterInfo {
    /// Size of the structure.
    pub i_size: c_int,
    /// ADL adapter index.
    pub i_adapter_index: c_int,
    /// Unique device id.
    pub str_udid: [c_char; ADL_MAX_PATH],
    /// PCI bus.
    pub i_bus_number: c_int,
    /// PCI device.
    pub i_device_number: c_int,
    /// PCI function.
    pub i_function_number: c_int,
    /// Vendor id.
    pub i_vendor_id: c_int,
    /// Adapter name.
    pub str_adapter_name: [c_char; ADL_MAX_PATH],
    /// Display name.
    pub str_display_name: [c_char; ADL_MAX_PATH],
    /// Present.
    pub i_present: c_int,
    /// Exists.
    pub i_exist: c_int,
    /// Driver path.
    pub str_driver_path: [c_char; ADL_MAX_PATH],
    /// Driver path extension.
    pub str_driver_path_ext: [c_char; ADL_MAX_PATH],
    /// PnP string.
    pub str_pnp_string: [c_char; ADL_MAX_PATH],
    /// OS display index.
    pub i_os_display_index: c_int,
}

/// ADLSingleSensorData.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AdlSensor {
    /// Supported.
    pub supported: c_int,
    /// Value.
    pub value: c_int,
}

/// ADLPMLogDataOutput.
#[repr(C)]
pub struct AdlPmLogOutput {
    /// Size of the structure.
    pub size: c_int,
    /// The sensors.
    pub sensors: [AdlSensor; ADL_PMLOG_MAX_SENSORS],
}

type AdlContext = *mut c_void;
type AdlMalloc = unsafe extern "C" fn(c_int) -> *mut c_void;

/// ADL allocates through this; the few small blocks (adapter info, once) are kept for the process' life.
unsafe extern "C" fn adl_malloc(size: c_int) -> *mut c_void {
    let size = (size.max(1) as usize).next_multiple_of(8);
    let layout = std::alloc::Layout::from_size_align(size, 8).expect("layout");
    unsafe { std::alloc::alloc_zeroed(layout) as *mut c_void }
}

struct Adl {
    _lib: libloading::Library,
    ctx: AdlContext,
    adapter_index: c_int,
    pmlog: bool,
    overdrive: c_int,
    power: bool,
    query: unsafe extern "C" fn(AdlContext, c_int, *mut AdlPmLogOutput) -> c_int,
    destroy: unsafe extern "C" fn(AdlContext) -> c_int,
}

impl Adl {
    fn load(names: &[&str]) -> Result<Adl, String> {
        let lib = load_lib(names)?;
        let create = sym!(lib, "ADL2_Main_Control_Create", unsafe extern "C" fn(AdlMalloc, c_int, *mut AdlContext) -> c_int);
        let destroy = sym!(lib, "ADL2_Main_Control_Destroy", unsafe extern "C" fn(AdlContext) -> c_int);
        let number = sym!(lib, "ADL2_Adapter_NumberOfAdapters_Get", unsafe extern "C" fn(AdlContext, *mut c_int) -> c_int);
        let info = sym!(lib, "ADL2_Adapter_AdapterInfo_Get", unsafe extern "C" fn(AdlContext, *mut AdlAdapterInfo, c_int) -> c_int);
        let caps = sym!(lib, "ADL2_Overdrive_Caps", unsafe extern "C" fn(AdlContext, c_int, *mut c_int, *mut c_int, *mut c_int) -> c_int);
        let query = sym!(lib, "ADL2_New_QueryPMLogData_Get", unsafe extern "C" fn(AdlContext, c_int, *mut AdlPmLogOutput) -> c_int);
        let mut ctx: AdlContext = std::ptr::null_mut();
        let r = unsafe { create(adl_malloc, 1, &mut ctx) };
        if r != 0 || ctx.is_null() {
            return Err(format!("ADL2_Main_Control_Create returned {r}"));
        }
        let fail = |e: String| -> Result<Adl, String> {
            unsafe { destroy(ctx) };
            Err(e)
        };
        let mut n = 0;
        if unsafe { number(ctx, &mut n) } != 0 || n <= 0 || n > 256 {
            return fail(format!("no AMD adapter ({n})"));
        }
        let mut infos: Vec<AdlAdapterInfo> = (0..n).map(|_| unsafe { std::mem::zeroed() }).collect();
        for i in infos.iter_mut() {
            i.i_size = std::mem::size_of::<AdlAdapterInfo>() as c_int;
        }
        let bytes = (std::mem::size_of::<AdlAdapterInfo>() * n as usize) as c_int;
        if unsafe { info(ctx, infos.as_mut_ptr(), bytes) } != 0 {
            return fail("ADL2_Adapter_AdapterInfo_Get failed".into());
        }
        let Some(a) = infos.iter().find(|i| i.i_present != 0 && (i.i_vendor_id == 1002 || i.i_vendor_id == 0x1002)) else {
            return fail("no present AMD adapter".into());
        };
        let index = a.i_adapter_index;
        let (mut sup, mut en, mut ver) = (0, 0, 0);
        let caps_ok = unsafe { caps(ctx, index, &mut sup, &mut en, &mut ver) } == 0;
        // PMLog comes with Overdrive 8 and later; a first query tells for sure.
        let mut probe: Box<AdlPmLogOutput> = Box::new(unsafe { std::mem::zeroed() });
        probe.size = std::mem::size_of::<AdlPmLogOutput>() as c_int;
        let query_ok = unsafe { query(ctx, index, &mut *probe) } == 0;
        let pmlog = query_ok || (caps_ok && sup != 0 && ver >= 8);
        let power = query_ok
            && [pmlog::ASIC_POWER, pmlog::GFX_POWER].iter().any(|&i| probe.sensors[i].supported != 0);
        Ok(Adl { _lib: lib, ctx, adapter_index: index, pmlog, overdrive: ver, power, query, destroy })
    }
}

impl Drop for Adl {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.ctx) };
    }
}

impl Backend for Adl {
    fn name(&self) -> &'static str {
        "adl"
    }

    fn sample(&mut self, t: &mut GpuTelemetry, _game_pid: Option<u32>) {
        t.adl_no_power = !self.power;
        if !self.pmlog {
            return;
        }
        let mut out: Box<AdlPmLogOutput> = Box::new(unsafe { std::mem::zeroed() });
        out.size = std::mem::size_of::<AdlPmLogOutput>() as c_int;
        if unsafe { (self.query)(self.ctx, self.adapter_index, &mut *out) } != 0 {
            return;
        }
        let get = |i: usize| -> Option<f32> {
            let s = out.sensors.get(i)?;
            (s.supported != 0).then_some(s.value as f32)
        };
        if let Some(p) = get(pmlog::ASIC_POWER).or_else(|| get(pmlog::GFX_POWER)) {
            t.power_w = Some((p, Src::Adl));
        }
        if let Some(c) = get(pmlog::TEMPERATURE_EDGE) {
            t.temp_c = Some((c, Src::Adl));
        }
        t.hotspot_c = get(pmlog::TEMPERATURE_HOTSPOT);
        if let Some(l) = get(pmlog::INFO_ACTIVITY_GFX) {
            t.load = Some((l, Src::Adl));
        }
        t.fan_pct = get(pmlog::FAN_PERCENTAGE).or(t.fan_pct);
        t.clock_mhz = get(pmlog::CLK_GFXCLK).or(t.clock_mhz);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// History and peaks for the graphs.

/// Samples kept: 5 minutes at one a second.
pub const GPU_HISTORY: usize = 300;

/// The last 5 minutes of samples (NaN: no value).
#[derive(Clone, Debug, Default)]
pub struct GpuHistory {
    /// VRAM used, GB.
    pub vram_gb: std::collections::VecDeque<f32>,
    /// Load, %.
    pub load: std::collections::VecDeque<f32>,
    /// Power, W.
    pub power: std::collections::VecDeque<f32>,
    /// Temperature, °C.
    pub temp: std::collections::VecDeque<f32>,
    /// The game's VRAM, GB.
    pub game_vram_gb: std::collections::VecDeque<f32>,
    /// The game's 3D load, %.
    pub game_load: std::collections::VecDeque<f32>,
}

/// Peaks since the game run started.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuPeaks {
    /// VRAM used, GB.
    pub vram_gb: f32,
    /// Load, %.
    pub load: f32,
    /// Power, W.
    pub power: f32,
    /// Temperature, °C.
    pub temp: f32,
    /// The game's VRAM, GB.
    pub game_vram_gb: f32,
}

impl GpuHistory {
    /// Adds a sample (and raises `peaks`).
    pub fn push(&mut self, t: &GpuTelemetry, peaks: &mut GpuPeaks) {
        let f = |v: Option<f32>| v.unwrap_or(f32::NAN);
        let vals = [
            f(t.vram_used.map(|x| bytes_to_gb(x.0) as f32)),
            f(t.load.map(|x| x.0)),
            f(t.power_w.map(|x| x.0)),
            f(t.temp_c.map(|x| x.0)),
            f(t.game_vram.map(|x| bytes_to_gb(x) as f32)),
            f(t.game_load),
        ];
        for (q, v) in [&mut self.vram_gb, &mut self.load, &mut self.power, &mut self.temp, &mut self.game_vram_gb, &mut self.game_load]
            .into_iter()
            .zip(vals)
        {
            if q.len() == GPU_HISTORY {
                q.pop_front();
            }
            q.push_back(v);
        }
        let up = |p: &mut f32, v: f32| {
            if v.is_finite() && v > *p {
                *p = v;
            }
        };
        up(&mut peaks.vram_gb, vals[0]);
        up(&mut peaks.load, vals[1]);
        up(&mut peaks.power, vals[2]);
        up(&mut peaks.temp, vals[3]);
        up(&mut peaks.game_vram_gb, vals[4]);
    }
}

/// VRAM use is within 5 % of the dedicated size.
pub fn vram_near_full(used: u64, total: u64) -> bool {
    total > 0 && used as f64 >= total as f64 * 0.95
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn struct_sizes() {
        // adl_structures.h: 2 ints + 256 + 4 ints + 2*256 + 2 ints + 3*256 + 1 int.
        assert_eq!(std::mem::size_of::<AdlAdapterInfo>(), 1572);
        assert_eq!(std::mem::size_of::<AdlSensor>(), 8);
        assert_eq!(std::mem::size_of::<AdlPmLogOutput>(), 4 + 256 * 8);
        assert_eq!(std::mem::size_of::<NvmlMemory>(), 24);
        assert_eq!(std::mem::size_of::<NvmlUtilization>(), 8);
    }

    #[test]
    fn history_and_peaks() {
        let mut h = GpuHistory::default();
        let mut p = GpuPeaks::default();
        let t = GpuTelemetry { vram_used: Some((5_900_000_000, Src::Win)), power_w: Some((142.0, Src::Nvml)), ..Default::default() };
        for _ in 0..(GPU_HISTORY + 5) {
            h.push(&t, &mut p);
        }
        assert_eq!(h.vram_gb.len(), GPU_HISTORY);
        assert!(h.load.back().unwrap().is_nan());
        assert!((p.vram_gb - 5.9).abs() < 1e-6);
        assert_eq!(p.power, 142.0);
        assert!(vram_near_full(7_700_000_000, 8_000_000_000));
        assert!(!vram_near_full(7_000_000_000, 8_000_000_000));
        assert!(!vram_near_full(1, 0));
    }

    #[test]
    fn conversions() {
        assert_eq!(mw_to_w(142_500), 142.5);
        assert!((bytes_to_gb(5_900_000_000) - 5.9).abs() < 1e-9);
    }

    #[test]
    fn counter_paths() {
        assert_eq!(luid_tag(0, 0xD1A6), "luid_0x00000000_0x0000d1a6");
        assert_eq!(
            process_counter_path("GPU Engine", 1234, "engtype_3D", "Utilization Percentage"),
            r"\GPU Engine(pid_1234*engtype_3D)\Utilization Percentage"
        );
        assert!(instance_is_pid("pid_1234_luid_0x00000000_0x0000D1A6_phys_0_eng_0_engtype_3D", 1234));
        assert!(!instance_is_pid("pid_12345_luid_0x00000000_0x0000D1A6_phys_0", 1234));
    }

    #[test]
    fn engine_aggregation() {
        let l = "luid_0x00000000_0x0000d1a6";
        let items = vec![
            (format!("pid_10_{l}_phys_0_eng_0_engtype_3D"), 40.0),
            (format!("pid_11_{l}_phys_0_eng_0_engtype_3D"), 25.0),
            (format!("pid_10_{l}_phys_0_eng_3_engtype_Copy"), 10.0),
            ("pid_10_luid_0x00000000_0x0000ffff_phys_0_eng_0_engtype_3D".to_string(), 99.0),
        ];
        let (load, game) = aggregate_engines(&items, Some(l), Some(10));
        assert_eq!(load, Some(65.0));
        assert_eq!(game, Some(40.0));
        let (load, game) = aggregate_engines(&[], Some(l), Some(10));
        assert_eq!((load, game), (None, None));
    }

    #[test]
    fn missing_libraries_fail_gracefully() {
        assert!(Nvml::load(&["pl6_no_such_nvml.dll"], None).is_err());
        assert!(Adl::load(&["pl6_no_such_adl.dll"]).is_err());
    }

    #[test]
    fn monitor_samples_without_panicking() {
        let mut m = GpuMonitor::new();
        assert!(!m.probe.is_empty());
        let _ = m.sample(None);
    }
}

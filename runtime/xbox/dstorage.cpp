// Xbox DirectStorage for a mapped title: DStorageGetFactory and the IDStorageFactoryX2 / IDStorageQueueX2 /
// IDStorageFileX / IDStorageStatusArrayX objects of the console API (dstorage_xs_abi.h).
//
// Served as dstorage_xs.dll, xcrdapi.dll and dstorage.dll!DStorageGetFactory; docs/directstorage.md has the evidence
// for those names, the console ABI and what each method does here. In short:
//   - OpenFile resolves kernel32.dll!CreateFileW through the shim registry, so a GAME: path goes through the
//     runtime's console path mapping and write overlay (file_system.cpp) exactly as the title's own CreateFileW.
//   - Each queue has one worker thread that runs its submitted entries in order: a request reads a file range or
//     copies a memory range into the destination, a status entry, fence signal or event runs when every entry before
//     it has. Completion is therefore in queue order, as the API guarantees.
//   - zlib, BCPack, swizzle and physical-page requests fail with E_NOTIMPL for now (later PRs: they become stages
//     between execute_request's read and its destination write).
// Nothing here goes online or touches the GPU.
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>
#include "../diag/page_trace.h"
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "bcpack/bcpack.h"          // pl6::bcpack (native BCPack decoder)
#include "../d3d12/pso/shader_library.h"  // pl6::zlib_inflate
#include "dstorage_xs_abi.h"
#include "../diag/startup_timing.h"
#include "../vk/heap_track.h"  // PROJECTL6_HEAP_SYNC_TRACK_KERNEL
#include "../loader/shims.h"

using namespace dsx;

namespace {

// ---- Logging ------------------------------------------------------------------------------------------------------

// Process-lifetime state is allocated once and never freed: a worker thread may still run while statics are destroyed
// at exit.
std::mutex& log_mutex() {
    static auto* m = new std::mutex;
    return *m;
}

void log_once(const std::string& key, const std::string& line) {
    static auto* seen = new std::set<std::string>;
    std::lock_guard lock(log_mutex());
    if (!seen->insert(key).second) return;
    std::fprintf(stderr, "[rt] dstorage: %s\n", line.c_str());
}

std::string guid_text(const GUID& g) {
    char b[48];
    std::snprintf(b, sizeof b, "{%08lx-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x}", g.Data1, g.Data2, g.Data3,
                  g.Data4[0], g.Data4[1], g.Data4[2], g.Data4[3], g.Data4[4], g.Data4[5], g.Data4[6], g.Data4[7]);
    return b;
}

bool same_guid(const GUID& a, const GUID& b) { return std::memcmp(&a, &b, sizeof(GUID)) == 0; }

std::string hr_text(HRESULT hr) {
    char b[16];
    std::snprintf(b, sizeof b, "0x%08lx", static_cast<unsigned long>(hr));
    return b;
}

// ---- Interface ids ------------------------------------------------------------------------------------------------
//
// The X interfaces' ids are not public. A creating call (DStorageGetFactory, CreateQueue*, OpenFile,
// CreateStatusArray) accepts an id it has not seen for the kind of object it hands out and logs it the first time, so
// the first boot records the console's ids. It refuses an id seen for another kind, a PC DirectStorage id of another
// shape, and the system COM interfaces (IMarshal, IAgileObject, ...), which a DirectStorage object never implements.
// QueryInterface is stricter (docs/d3d12_vulkan.md: an unknown id is E_NOINTERFACE): it accepts IUnknown, the
// declared ids (dstorage_xs_abi.h) and the ids a creating call accepted for that kind, and logs anything else. This is
// a policy, not a fact; it lives here so a measured id list can replace it.

enum class Kind { Factory, Queue, File, StatusArray };

const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Factory: return "factory";
        case Kind::Queue: return "queue";
        case Kind::File: return "file";
        case Kind::StatusArray: return "status array";
    }
    return "?";
}

// System interfaces: the COM base range {xxxxxxxx-0000-0000-C000-000000000046} (IClassFactory, IMarshal,
// IStdMarshalInfo, IExternalConnection, IMultiQI, IClientSecurity, IServerSecurity, IRpcOptions, IMarshal2,
// IWeakReferenceSource, IDispatch, IPersist, ...) and these others.
constexpr GUID kSystemInterfaceIds[] = {
    {0x94ea2b94, 0xe9cc, 0x49e0, {0xc0, 0xff, 0xee, 0x64, 0xca, 0x8f, 0x5b, 0x90}},  // IAgileObject
    {0xecc8691b, 0xc1db, 0x4dc0, {0x85, 0x5e, 0x65, 0xf6, 0xc5, 0x51, 0xaf, 0x49}},  // INoMarshal
    {0x1c733a30, 0x2a1c, 0x11ce, {0xad, 0xe5, 0x00, 0xaa, 0x00, 0x44, 0x77, 0x3d}},  // ICallFactory
    {0xaf86e2e0, 0xb12d, 0x4c6a, {0x9c, 0x5a, 0xd7, 0xaa, 0x65, 0x10, 0x1e, 0x90}},  // IInspectable
    {0xdf0b3d60, 0x548f, 0x101b, {0x8e, 0x65, 0x08, 0x00, 0x2b, 0x2b, 0xd1, 0x19}},  // ISupportErrorInfo
    {0xb196b283, 0xbab4, 0x101a, {0xb6, 0x9c, 0x00, 0xaa, 0x00, 0x34, 0x1d, 0x07}},  // IProvideClassInfo
    {0xb196b284, 0xbab4, 0x101a, {0xb6, 0x9c, 0x00, 0xaa, 0x00, 0x34, 0x1d, 0x07}},  // IConnectionPointContainer
    {0xfc4801a3, 0x2ba9, 0x11cf, {0xa2, 0x29, 0x00, 0xaa, 0x00, 0x3d, 0x73, 0x52}},  // IObjectWithSite
};

bool system_interface(const GUID& g) {
    static const uint8_t kComBase[8] = {0xc0, 0, 0, 0, 0, 0, 0, 0x46};
    if (g.Data2 == 0 && g.Data3 == 0 && std::memcmp(g.Data4, kComBase, 8) == 0) return true;
    for (const GUID& s : kSystemInterfaceIds)
        if (same_guid(g, s)) return true;
    return false;
}

// The ids declared for a kind: the PC IDStorageStatusArray id, whose interface has the console one's shape (console
// D3D12 binaries reuse the PC SDK's ids). No other X interface id is known.
bool declared(const GUID& g, Kind kind) {
    for (const GUID& id : kStatusArrayIds)
        if (same_guid(g, id)) return kind == Kind::StatusArray;
    return false;
}

bool declared_for_any(const GUID& g) {
    for (const GUID& id : kStatusArrayIds)
        if (same_guid(g, id)) return true;
    return false;
}

class IidPolicy {
public:
    bool accept_creating(REFIID riid, Kind kind, const char* caller) {
        if (same_guid(riid, __uuidof(IUnknown)) || declared(riid, kind)) return true;
        if (system_interface(riid)) return refuse(riid, caller, "a system COM interface");
        if (declared_for_any(riid)) return refuse(riid, caller, "an id declared for another kind of object");
        for (const GUID& pc : kPcInterfaceIds)
            if (same_guid(riid, pc))
                return refuse(riid, caller, "a PC DirectStorage interface; only the console ABI is served");
        std::lock_guard lock(mutex_);
        for (const auto& [id, k] : learned_)
            if (same_guid(id, riid)) {
                if (k == kind) return true;
                return refuse(riid, caller, std::string("seen before as a ") + kind_name(k) + " interface");
            }
        learned_.push_back({riid, kind});
        log_once("learn" + guid_text(riid), std::string(caller) + " asked for " + guid_text(riid) + ": serving the " +
                                                kind_name(kind) + " interface");
        return true;
    }

    bool accept_query(REFIID riid, Kind kind, const char* caller) {
        if (same_guid(riid, __uuidof(IUnknown)) || declared(riid, kind)) return true;
        {
            std::lock_guard lock(mutex_);
            for (const auto& [id, k] : learned_)
                if (same_guid(id, riid) && k == kind) return true;
        }
        return refuse(riid, caller, std::string("not an id a ") + kind_name(kind) + " was created with");
    }

private:
    static bool refuse(REFIID riid, const char* caller, const std::string& why) {
        log_once(std::string("refuse") + caller + guid_text(riid),
                 std::string(caller) + " asked for " + guid_text(riid) + ": " + why + " (E_NOINTERFACE)");
        return false;
    }

    std::mutex mutex_;
    std::vector<std::pair<GUID, Kind>> learned_;
};

IidPolicy& iid_policy() {
    static auto* p = new IidPolicy;
    return *p;
}

// A bad argument to a factory or queue method, logged once per method and kind: a wrong vtable guess for the console
// interfaces would show up here first, as arguments that make no sense for the method.
HRESULT bad_call(const char* method, HRESULT hr, const char* what) {
    log_once(std::string("bad") + method + what,
             std::string(method) + ": " + what + " (" + hr_text(hr) +
                 "; logged once; a wrong vtable slot guess would show up like this)");
    return hr;
}

// ---- Statistics (IDStorageFactoryX1::GetStats) --------------------------------------------------------------------

struct Stats {
    std::mutex mutex;
    DSTORAGE_STATS s{};
    uint32_t live_queues = 0;  // all priorities; SetStagingBufferSize is refused while queues or files exist
};

Stats& stats() {
    static auto* s = new Stats;
    return *s;
}

DSTORAGE_PRIORITY_STATS& priority_stats(DSTORAGE_STATS& s, DSTORAGE_PRIORITY p) {
    switch (p) {
        case DSTORAGE_PRIORITY_LOW: return s.LowPriorityStats;
        case DSTORAGE_PRIORITY_HIGH: return s.HighPriorityStats;
        case DSTORAGE_PRIORITY_REALTIME: return s.RealtimePriorityStats;
        default: return s.NormalPriorityStats;
    }
}

void count_error() {
    std::lock_guard lock(stats().mutex);
    ++stats().s.ErrorCount;
}

// ---- Live objects ---------------------------------------------------------------------------------------------------
//
// A request names its file and a status entry its array by pointer. Only objects this shim made and that are still
// alive are used; anything else is an error in the request, never a call through a stranger's vtable.

std::mutex& live_mutex() {
    static auto* m = new std::mutex;
    return *m;
}
// One set per kind, so a status array passed as a file (or the other way round) is not found.
std::unordered_set<const void*>& live_files() {
    static auto* s = new std::unordered_set<const void*>;
    return *s;
}
std::unordered_set<const void*>& live_status_arrays() {
    static auto* s = new std::unordered_set<const void*>;
    return *s;
}

// AddRef only if the count has not reached zero (an object being released is not revived).
bool add_ref_if_live(std::atomic<ULONG>& refs) {
    ULONG r = refs.load();
    while (r != 0)
        if (refs.compare_exchange_weak(r, r + 1)) return true;
    return false;
}

// ---- Status arrays ------------------------------------------------------------------------------------------------

class StatusArray final : public IDStorageStatusArrayX {
public:
    StatusArray(uint32_t capacity, std::unique_ptr<std::atomic<HRESULT>[]> entries)
        : capacity_(capacity), entries_(std::move(entries)) {
        for (uint32_t i = 0; i < capacity_; ++i) entries_[i].store(S_OK, std::memory_order_relaxed);
        std::lock_guard lock(live_mutex());
        live_status_arrays().insert(static_cast<IDStorageStatusArrayX*>(this));
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (!iid_policy().accept_query(riid, Kind::StatusArray, "IDStorageStatusArrayX::QueryInterface"))
            return E_NOINTERFACE;
        AddRef();
        *ppv = static_cast<IDStorageStatusArrayX*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r;
        {
            std::lock_guard lock(live_mutex());
            r = --refs_;
            if (r == 0) live_status_arrays().erase(static_cast<IDStorageStatusArrayX*>(this));
        }
        if (r == 0) delete this;
        return r;
    }

    // IsComplete is GetHResult(index) != E_PENDING (the reference says so); an index past the array is not pending.
    bool STDMETHODCALLTYPE IsComplete(UINT32 index) override { return GetHResult(index) != E_PENDING; }
    HRESULT STDMETHODCALLTYPE GetHResult(UINT32 index) override {
        if (index >= capacity_) return E_DSTORAGE_INDEX_BOUND;
        return entries_[index].load(std::memory_order_acquire);
    }

    uint32_t capacity() const { return capacity_; }
    void set_pending(uint32_t index) { entries_[index].store(E_PENDING, std::memory_order_release); }
    void complete(uint32_t index, HRESULT hr) { entries_[index].store(hr, std::memory_order_release); }
    std::atomic<ULONG>& refs() { return refs_; }

private:
    std::atomic<ULONG> refs_{1};
    const uint32_t capacity_;
    std::unique_ptr<std::atomic<HRESULT>[]> entries_;
};

// ---- Files --------------------------------------------------------------------------------------------------------

class File final : public IDStorageFileX {
public:
    File(HANDLE handle, std::wstring path) : handle_(handle), path_(std::move(path)) {
        {
            std::lock_guard lock(live_mutex());
            live_files().insert(static_cast<IDStorageFileX*>(this));
        }
        std::lock_guard lock(stats().mutex);
        auto& s = stats().s;
        ++s.CurrentOpenFileCount;
        ++s.CumulativeOpenFileCount;
        s.MaxOpenFileCount = std::max(s.MaxOpenFileCount, s.CurrentOpenFileCount);
    }
    ~File() {
        Close();
        std::lock_guard lock(stats().mutex);
        --stats().s.CurrentOpenFileCount;
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (!iid_policy().accept_query(riid, Kind::File, "IDStorageFileX::QueryInterface")) return E_NOINTERFACE;
        AddRef();
        *ppv = static_cast<IDStorageFileX*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r;
        {
            std::lock_guard lock(live_mutex());
            r = --refs_;
            if (r == 0) live_files().erase(static_cast<IDStorageFileX*>(this));
        }
        if (r == 0) delete this;
        return r;
    }

    // Waits for the submitted requests that read this file, then closes the handle. A request submitted later fails
    // with E_DSTORAGE_FILE_NOT_OPEN. Waiting only for submitted requests keeps a Close from blocking forever on a
    // request that sits unsubmitted in a queue with auto-submit disabled.
    void STDMETHODCALLTYPE Close() override {
        std::unique_lock lock(mutex_);
        closed_ = true;
        idle_.wait(lock, [&] { return pending_ == 0; });
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
    }

    // A new handle the caller closes (GENERIC_READ, FILE_SHARE_READ, as the reference describes it). ReOpenFile,
    // not DuplicateHandle: a duplicate shares the file position with the shim's own reads, so the title's ReadFile
    // through it would start wherever the worker's last read ended.
    HANDLE STDMETHODCALLTYPE GetHandle() override {
        std::lock_guard lock(mutex_);
        if (closed_ || handle_ == INVALID_HANDLE_VALUE) {
            SetLastError(ERROR_INVALID_HANDLE);
            return INVALID_HANDLE_VALUE;
        }
        return ReOpenFile(handle_, GENERIC_READ, FILE_SHARE_READ, 0);
    }

    // Called when a request naming this file is submitted. False once the file is closed.
    bool add_pending() {
        std::lock_guard lock(mutex_);
        if (closed_) return false;
        ++pending_;
        return true;
    }
    void finish_pending() {
        std::lock_guard lock(mutex_);
        if (--pending_ == 0) idle_.notify_all();
    }
    // Valid while the caller holds a pending count: Close does not close the handle before it drops to zero.
    HANDLE handle() const { return handle_; }
    const std::wstring& path() const { return path_; }
    std::atomic<ULONG>& refs() { return refs_; }

private:
    std::atomic<ULONG> refs_{1};
    std::mutex mutex_;
    std::condition_variable idle_;
    HANDLE handle_;
    const std::wstring path_;
    uint32_t pending_ = 0;
    bool closed_ = false;
};

StatusArray* live_status_array(IDStorageStatusArrayX* p) {
    std::lock_guard lock(live_mutex());
    if (!p || !live_status_arrays().count(p)) return nullptr;
    auto* a = static_cast<StatusArray*>(p);
    return add_ref_if_live(a->refs()) ? a : nullptr;
}

File* live_file(IDStorageFileX* p) {
    std::lock_guard lock(live_mutex());
    if (!p || !live_files().count(p)) return nullptr;
    auto* f = static_cast<File*>(p);
    return add_ref_if_live(f->refs()) ? f : nullptr;
}

// ---- Reads --------------------------------------------------------------------------------------------------------

// memmove that turns an access violation into an error instead of ending the process. No C++ objects here: a
// function with __try cannot have any that need unwinding.
bool guarded_move(void* destination, const void* source, size_t size) {
    __try {
        std::memmove(destination, source, size);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                  : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

// ---- BCPack -------------------------------------------------------------------------------------------------------
//
// BCPack chunks are decoded by tools/bcpack.py (the clean-room reference decoder) through tools/bcpack_pipe.py, one
// Python process kept running for the life of the game; since the native decoder below, only with
// PROJECTL6_BCPACK_PYTHON=1 (see bcpack_decode). The script is found through
// PROJECTL6_TOOLS_DIR, else in a tools folder next to the executable or up to four folders above it; Python through
// PROJECTL6_PYTHON, else py -3, else python. Without either, BCPack requests fail as before (logged once).
struct BcpackService {
    std::mutex mutex;
    bool tried = false;
    HANDLE in = nullptr, out = nullptr, process = nullptr;

    static std::wstring env(const wchar_t* name) {
        wchar_t buf[MAX_PATH] = {};
        const DWORD n = pl6_env::GetW(name, buf, MAX_PATH);
        return n && n < MAX_PATH ? std::wstring(buf) : std::wstring();
    }

    static std::wstring find_script() {
        const std::wstring dir = env(L"PROJECTL6_TOOLS_DIR");
        if (!dir.empty()) return dir + L"/bcpack_pipe.py";  // Windows takes either slash
        wchar_t exe[MAX_PATH];
        const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return {};
        std::wstring at(exe, n);
        for (int up = 0; up < 6; ++up) {
            const std::size_t slash = at.find_last_of(L"/\x5c");  // either slash (0x5c is the backslash)
            if (slash == std::wstring::npos) break;
            at.resize(slash);
            const std::wstring candidate = at + L"/tools/bcpack_pipe.py";
            if (GetFileAttributesW(candidate.c_str()) != INVALID_FILE_ATTRIBUTES) return candidate;
        }
        return {};
    }

    bool start_with(const std::wstring& python, const std::wstring& script) {
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        HANDLE child_in_r = nullptr, child_in_w = nullptr, child_out_r = nullptr, child_out_w = nullptr;
        if (!CreatePipe(&child_in_r, &child_in_w, &sa, 1 << 20)) return false;
        if (!CreatePipe(&child_out_r, &child_out_w, &sa, 1 << 20)) {
            CloseHandle(child_in_r), CloseHandle(child_in_w);
            return false;
        }
        SetHandleInformation(child_in_w, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(child_out_r, HANDLE_FLAG_INHERIT, 0);
        STARTUPINFOW si{sizeof(si)};
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = child_in_r;
        si.hStdOutput = child_out_w;
        si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        PROCESS_INFORMATION pi{};
        std::wstring cmd = python + L" -I \"" + script + L"\"";
        const BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE,
                                       CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS, nullptr, nullptr, &si, &pi);
        CloseHandle(child_in_r), CloseHandle(child_out_w);
        if (!ok) {
            CloseHandle(child_in_w), CloseHandle(child_out_r);
            return false;
        }
        CloseHandle(pi.hThread);
        // A launcher that exits at once (no such Python) is a failure, not a service.
        if (WaitForSingleObject(pi.hProcess, 300) == WAIT_OBJECT_0) {
            CloseHandle(pi.hProcess), CloseHandle(child_in_w), CloseHandle(child_out_r);
            return false;
        }
        in = child_in_w, out = child_out_r, process = pi.hProcess;
        return true;
    }

    bool start(std::string& why) {
        if (process) return true;
        if (tried) {
            why = "the BCPack decoder service is not running";
            return false;
        }
        tried = true;
        const std::wstring script = find_script();
        if (script.empty()) {
            why = "tools/bcpack_pipe.py was not found (set PROJECTL6_TOOLS_DIR)";
            return false;
        }
        const std::wstring chosen = env(L"PROJECTL6_PYTHON");
        const std::wstring pythons[] = {chosen.empty() ? L"py -3" : L"\"" + chosen + L"\"", L"python"};
        for (const std::wstring& python : pythons)
            if (start_with(python, script)) {
                std::fprintf(stderr, "[rt] dstorage: BCPack decoder service started (%ls)\n", script.c_str());
                return true;
            }
        why = "could not start Python for tools/bcpack_pipe.py (set PROJECTL6_PYTHON)";
        return false;
    }

    static bool write_all(HANDLE h, const void* data, std::size_t size) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        while (size) {
            DWORD done = 0;
            if (!WriteFile(h, p, static_cast<DWORD>(std::min<std::size_t>(size, 1u << 20)), &done, nullptr) || !done)
                return false;
            p += done, size -= done;
        }
        return true;
    }
    static bool read_all(HANDLE h, void* data, std::size_t size) {
        auto* p = static_cast<std::uint8_t*>(data);
        while (size) {
            DWORD done = 0;
            if (!ReadFile(h, p, static_cast<DWORD>(std::min<std::size_t>(size, 1u << 20)), &done, nullptr) || !done)
                return false;
            p += done, size -= done;
        }
        return true;
    }

    void stop() {
        if (in) CloseHandle(in);
        if (out) CloseHandle(out);
        if (process) TerminateProcess(process, 1), CloseHandle(process);
        in = out = process = nullptr;
    }

    bool decode(unsigned codec, const std::vector<std::uint8_t>& source, std::size_t size,
                std::vector<std::uint8_t>& blocks, std::string& why) {
        const std::lock_guard lock(mutex);
        if (!start(why)) return false;
        const std::uint32_t header[3] = {codec, static_cast<std::uint32_t>(size),
                                         static_cast<std::uint32_t>(source.size())};
        std::uint32_t answer[2] = {};
        if (!write_all(in, header, sizeof header) || !write_all(in, source.data(), source.size()) ||
            !read_all(out, answer, sizeof answer) || answer[1] > (64u << 20)) {
            why = "the BCPack decoder service stopped";
            stop();
            return false;
        }
        std::vector<std::uint8_t> body(answer[1]);
        if (!read_all(out, body.data(), body.size())) {
            why = "the BCPack decoder service stopped";
            stop();
            return false;
        }
        if (answer[0] != 0) {
            why.assign(body.begin(), body.end());
            return false;
        }
        blocks.swap(body);
        return true;
    }
};

// The native decoder (runtime/xbox/bcpack/bcpack.h, a port of tools/bcpack.py) is the default: same output, no Python, and
// requests decode in parallel. It uses the service's options (provisional entries, best-effort budget 0.5 unless
// PROJECTL6_BCPACK_BEST_EFFORT=0) and the same history tables (PROJECTL6_BCPACK_HISTORY, else
// Documents\ProjectL6\bcpack_history or Documents\ProjectL6\work\bcpack_history), for BC6H and BC7 only.
// PROJECTL6_BCPACK_PYTHON=1 sends the requests to the Python service above instead, for comparison.
struct BcpackNative {
    std::shared_ptr<const pl6::bcpack::History> history;
    pl6::bcpack::Options options;

    BcpackNative() {
        const std::string path = pl6::bcpack::find_history_path();
        std::string error;
        if (!path.empty()) history = pl6::bcpack::load_history(path, error);
        options = pl6::bcpack::service_options(history.get());
        if (history)
            std::fprintf(stderr, "[rt] dstorage: BCPack native decoder, history tables from %s\n", path.c_str());
        else if (!path.empty())
            std::fprintf(stderr, "[rt] dstorage: BCPack native decoder; history tables %s did not load: %s\n",
                         path.c_str(), error.c_str());
        else
            std::fprintf(stderr, "[rt] dstorage: BCPack native decoder, no history tables (set PROJECTL6_BCPACK_HISTORY; "
                                 "BC6H/BC7 chunks that need them fail)\n");
    }

    bool decode(unsigned codec, const std::vector<std::uint8_t>& source, std::size_t size,
                std::vector<std::uint8_t>& blocks, std::string& why) const {
        pl6::bcpack::Options o = options;
        if (codec != 6 && codec != 7) o.history = nullptr;  // as tools/bcpack_pipe.py
        const pl6::bcpack::Result r = pl6::bcpack::decode(source.data(), source.size(), codec, size, o, blocks);
        if (r.status == pl6::bcpack::Status::ok) return true;
        why = r.message;
        // A BC6H/BC7 chunk whose blocks lean on built-in history entries the calibrated tables do not have past the
        // best-effort budget (half the chunk) failed the whole request: Series S runs 7-8, "BC7 chunk has 443/768
        // blocks from unknown built-in" on ped and prop textures, so those assets never
        // loaded. A texture with approximate blocks is better than a load the title waits on or drops: such a chunk
        // is decoded again with the budget at the whole chunk (unknown entries keep their neutral values). Logged
        // (first 16). PROJECTL6_BCPACK_APPROXIMATE=0 fails them as before.
        static const bool approximate = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_BCPACK_APPROXIMATE", v, sizeof v) && v[0] == '0');
        }();
        if (approximate && r.status == pl6::bcpack::Status::provisional && (codec == 6 || codec == 7) &&
            r.message.find("unknown built-in") != std::string::npos) {
            o.allow_provisional = true;
            o.best_effort_fraction = 1.0;
            const pl6::bcpack::Result again =
                pl6::bcpack::decode(source.data(), source.size(), codec, size, o, blocks);
            static std::atomic<unsigned> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 16)
                std::fprintf(stderr, "[rt] dstorage: BCPack mode %u chunk decoded approximately (%s): %s\n", codec,
                             again.status == pl6::bcpack::Status::ok ? "ok" : again.message.c_str(),
                             r.message.c_str());
            if (again.status == pl6::bcpack::Status::ok) return true;
        }
        return false;
    }
};

// PROJECTL6_BCPACK_DUMP=<folder>: every distinct BCPack request (its source bytes, mode and decoded size) is written
// to <folder> as req_<FNV-1a 64 of the source>_m<mode>_<source size>_<decoded size>.bcpk ("BCPK", u32 version 1,
// u32 mode, u32 decoded size, u32 source size, the source), the corpus format of tools/bcpack_corpus.py and
// runtime/test/bcpack_test.cpp. Game data: keep the folder outside the repository. At most 20,000 files per run.
void bcpack_dump(unsigned codec, const std::vector<std::uint8_t>& source, std::size_t size) {
    static const std::wstring dir = [] {
        wchar_t buf[MAX_PATH] = {};
        const DWORD n = pl6_env::GetW(L"PROJECTL6_BCPACK_DUMP", buf, MAX_PATH);
        if (!n || n >= MAX_PATH) return std::wstring();
        std::error_code ec;
        std::filesystem::create_directories(buf, ec);
        std::fprintf(stderr, "[rt] dstorage: BCPack requests are written to %ls (PROJECTL6_BCPACK_DUMP)%s\n", buf,
                     ec ? " - the folder could not be created" : "");
        return std::wstring(buf);
    }();
    static std::atomic<unsigned> written{0};
    if (dir.empty() || written.load(std::memory_order_relaxed) >= 20000) return;
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (const std::uint8_t b : source) h = (h ^ b) * 0x100000001b3ull;
    wchar_t name[96];
    swprintf_s(name, L"\\req_%016llx_m%u_%zu_%zu.bcpk", static_cast<unsigned long long>(h), codec, source.size(), size);
    const HANDLE f = CreateFileW((dir + name).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return;  // already written (the same request again), or not writable
    const std::uint32_t header[5] = {0x4b504342u /* "BCPK" */, 1, codec, static_cast<std::uint32_t>(size),
                                     static_cast<std::uint32_t>(source.size())};
    DWORD done = 0;
    bool ok = WriteFile(f, header, sizeof header, &done, nullptr) && done == sizeof header;
    if (ok && !source.empty())
        ok = WriteFile(f, source.data(), static_cast<DWORD>(source.size()), &done, nullptr) && done == source.size();
    CloseHandle(f);
    if (ok) written.fetch_add(1, std::memory_order_relaxed);
}

bool bcpack_decode(unsigned codec, const std::vector<std::uint8_t>& source, std::size_t size,
                   std::vector<std::uint8_t>& blocks, std::string& why) {
    bcpack_dump(codec, source, size);
    static const bool python = [] {
        wchar_t v[4] = {};
        const bool on = pl6_env::GetW(L"PROJECTL6_BCPACK_PYTHON", v, 4) && v[0] == L'1';
        if (on) std::fprintf(stderr, "[rt] dstorage: BCPack requests go to the Python service (PROJECTL6_BCPACK_PYTHON=1)\n");
        return on;
    }();
    if (python) {
        static BcpackService service;
        return service.decode(codec, source, size, blocks, why);
    }
    static const BcpackNative native;  // thread-safe one-time initialisation; read-only afterwards
    return native.decode(codec, source, size, blocks, why);
}

HRESULT read_error(DWORD error) {
    switch (error) {
        case ERROR_NOACCESS:
        case ERROR_INVALID_USER_BUFFER: return E_DSTORAGE_ACCESS_VIOLATION;
        case ERROR_HANDLE_EOF: return E_DSTORAGE_END_OF_FILE;
        default: return HRESULT_FROM_WIN32(error);
    }
}

// Reads exactly "size" bytes at "offset" of a synchronous handle into "destination".
HRESULT read_file_range(HANDLE handle, uint64_t offset, void* destination, uint32_t size) {
    LARGE_INTEGER length{};
    if (!GetFileSizeEx(handle, &length)) return HRESULT_FROM_WIN32(GetLastError());
    const uint64_t file_size = static_cast<uint64_t>(length.QuadPart);
    if (offset > file_size || size > file_size - offset) return E_DSTORAGE_END_OF_FILE;
    auto* out = static_cast<uint8_t*>(destination);
    uint32_t done = 0;
    while (done < size) {
        OVERLAPPED at{};
        const uint64_t position = offset + done;
        at.Offset = static_cast<DWORD>(position);
        at.OffsetHigh = static_cast<DWORD>(position >> 32);
        DWORD got = 0;
        if (!ReadFile(handle, out + done, size - done, &got, &at)) {
            const DWORD error = GetLastError();
            // An access error here is a page of the destination the kernel could not write (logged, counted).
            pl6::heap_track::note_kernel_write_result("DirectStorage file read", out + done, size - done, error);
            return read_error(error);
        }
        if (got == 0) return E_DSTORAGE_END_OF_FILE;  // the file shrank since the size check
        done += got;
    }
    return S_OK;
}

// ---- Queues -------------------------------------------------------------------------------------------------------

class Queue;

// A summary every 30 s (from the queue workers and EnqueueRequest; PROJECTL6_DSTORAGE_SUMMARY=0 off): what was
// enqueued, run, failed (by HRESULT), cancelled; status entries completed (and with a failure); fence signals and
// events; what is still enqueued, submitted or not; when the last request finished. A title that waits on a load
// after a failed or never-run request shows it here.
struct Summary {
    std::atomic<unsigned long long> enqueued{0}, ok{0}, failed{0}, cancelled{0}, statuses{0}, status_failed{0},
        signals{0}, events{0};
    std::atomic<unsigned long long> last_done{0}, last_summary{0};
    std::mutex mutex;
    std::map<long, unsigned long long> by_hr;  // failed requests by HRESULT
    std::map<std::wstring, unsigned long long> failed_files;
};
Summary& summary() {
    static Summary* s = new Summary;
    return *s;
}
// Live queues, for the hang dump (rt::dstorage_debug::state).
std::mutex& queue_registry_mutex() {
    static std::mutex m;
    return m;
}
std::set<Queue*>& queue_registry() {
    static std::set<Queue*> s;
    return s;
}

struct Entry {
    enum class Type { Request, Status, Signal, Event } type = Type::Request;
    DSTORAGE_REQUEST request{};
    File* file = nullptr;          // a reference, for a file request naming a live file
    bool file_counted = false;     // the file's pending count was raised at submit
    bool cancelled = false;        // CancelRequestsWithTag matched it before it started
    bool counted = false;          // a request the title passed: counted in the statistics when it is submitted
    HRESULT enqueue_error = S_OK;  // found at enqueue: reported when the entry is reached, in order
    StatusArray* status = nullptr;  // a reference
    IDStorageStatusArrayX* status_as_given = nullptr;
    uint32_t index = 0;
    ID3D12Fence* fence = nullptr;  // a reference
    uint64_t value = 0;
    HANDLE event = nullptr;  // a duplicate the entry owns
    // Where a request's time goes (the SLOW request line): its source read, the decode and the destination write
    // (a write into title memory can wait on the D3D12 layer: run 40 had 12 KiB zlib requests of 30-78 s). Per
    // entry, as PROJECTL6_DSTORAGE_PARALLEL runs several of a queue's requests at once.
    struct Phases {
        ULONGLONG read = 0, decode = 0, write = 0;
    };
    mutable Phases phases;
    bool executed = false;  // PROJECTL6_DSTORAGE_PARALLEL: run already, on the pool, with this result
    HRESULT result = S_OK;
};

// PROJECTL6_DSTORAGE_PARALLEL (default 4 helper threads; 0 or 1: each queue's worker runs its requests one at a time,
// as before): the requests a queue's worker finds in a row (no status, signal or event entry between them, at most
// 16) run at once on this pool and are then finished (status, statistics, failures) in their order. DirectStorage
// orders nothing among the requests between two such entries; status, signal and event entries still run after
// every request before them. Runs 102/103: 4175 boot requests at ~52 MB/s, read, inflated and written one by one.
class RequestPool {
public:
    static unsigned threads() {
        static const unsigned n = [] {
            char v[8] = {};
            if (!pl6_env::GetA("PROJECTL6_DSTORAGE_PARALLEL", v, sizeof v)) return 4u;
            const unsigned long k = std::strtoul(v, nullptr, 10);
            return k <= 1 ? 0u : unsigned(std::min<unsigned long>(k, 16));
        }();
        return n;
    }
    static RequestPool& get() {
        static RequestPool* pool = new RequestPool(threads());  // never destroyed: its threads run to the end
        return *pool;
    }
    // Runs every job (the calling thread takes a share) and returns once all have finished. A helper that takes
    // its copy late finds no job left and only drops its reference to the batch.
    void run_all(std::vector<std::function<void()>> jobs) {
        if (jobs.empty()) return;
        auto batch = std::make_shared<Batch>();
        batch->jobs = std::move(jobs);
        batch->left = batch->jobs.size();
        const std::size_t helpers = std::min<std::size_t>(batch->jobs.size() - 1, threads_);
        {
            std::lock_guard lock(mutex_);
            for (std::size_t i = 0; i < helpers; ++i) tasks_.push_back(batch);
        }
        if (helpers) ready_.notify_all();
        work(*batch);
        std::unique_lock lock(batch->mutex);
        batch->done.wait(lock, [&] { return batch->left.load() == 0; });
    }

private:
    struct Batch {
        std::vector<std::function<void()>> jobs;
        std::atomic<std::size_t> next{0}, left{0};
        std::mutex mutex;
        std::condition_variable done;
    };
    static void work(Batch& b) {
        for (std::size_t i; (i = b.next.fetch_add(1)) < b.jobs.size();) {
            b.jobs[i]();
            if (b.left.fetch_sub(1) == 1) {
                std::lock_guard lock(b.mutex);
                b.done.notify_all();
            }
        }
    }
    explicit RequestPool(unsigned n) : threads_(n) {
        for (unsigned i = 0; i < n; ++i) std::thread([this] { loop(); }).detach();
    }
    void loop() {
        for (;;) {
            std::shared_ptr<Batch> batch;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [&] { return !tasks_.empty(); });
                batch = std::move(tasks_.front());
                tasks_.pop_front();
            }
            work(*batch);
        }
    }
    const unsigned threads_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::shared_ptr<Batch>> tasks_;
};

class Queue final : public IDStorageQueueX2 {
public:
    explicit Queue(const DSTORAGE_QUEUE_DESC1& desc) : desc_(desc) {
        error_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        clear_record_locked();
        std::lock_guard lock(stats().mutex);
        auto& p = priority_stats(stats().s, desc_.Priority);
        ++p.CurrentQueueCount;
        ++p.CumulativeQueueCount;
        p.MaxQueueCount = std::max(p.MaxQueueCount, p.CurrentQueueCount);
        ++stats().live_queues;
        std::lock_guard registry(queue_registry_mutex());
        queue_registry().insert(this);
    }
    // Separate from the constructor so a failure to start the thread can be reported.
    bool start() {
        if (!error_event_) return false;
        try {
            worker_ = std::thread([this] { run(); });
        } catch (...) {
            return false;
        }
        return true;
    }
    ~Queue() {
        {
            std::lock_guard registry(queue_registry_mutex());
            queue_registry().erase(this);
        }
        Close();
        if (error_event_) CloseHandle(error_event_);
        std::lock_guard lock(stats().mutex);
        --priority_stats(stats().s, desc_.Priority).CurrentQueueCount;
        --stats().live_queues;
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (!iid_policy().accept_query(riid, Kind::Queue, "IDStorageQueueX::QueryInterface")) return E_NOINTERFACE;
        AddRef();
        *ppv = static_cast<IDStorageQueueX2*>(this);
        return S_OK;
    }
    // The hang dump: what the queue holds and how far it got (the first entries not done yet, with the fences and
    // status entries the title may be waiting on).
    std::string debug_state() {
        std::lock_guard lock(mutex_);
        char line[320];
        std::snprintf(line, sizeof line,
                      "queue %p \"%s\" priority %d capacity %u: %zu entries, %zu submitted, in flight %d, closing %d\n",
                      static_cast<void*>(this), desc_.Name ? desc_.Name : "", int(desc_.Priority),
                      unsigned(desc_.Capacity), entries_.size(), submitted_, int(in_flight_), int(closing_));
        std::string out = line;
        std::size_t shown = 0;
        for (std::size_t i = 0; i < entries_.size() && shown < 6; ++i) {
            const Entry& e = entries_[i];
            const char* state = i < submitted_ ? "submitted" : "NOT SUBMITTED";
            switch (e.type) {
                case Entry::Type::Request:
                    std::snprintf(line, sizeof line, "    #%zu %s request opts 0x%llx %u -> %u bytes, file offset 0x%llx\n",
                                  i, state, static_cast<unsigned long long>(e.request.Options.AsUINT64),
                                  e.request.SourceSize, e.request.DestinationSize,
                                  static_cast<unsigned long long>(e.request.FileOffset));
                    break;
                case Entry::Type::Signal:
                    std::snprintf(line, sizeof line, "    #%zu %s fence signal %p value %llu (completed %llu)\n", i,
                                  state, static_cast<void*>(e.fence), static_cast<unsigned long long>(e.value),
                                  static_cast<unsigned long long>(e.fence ? e.fence->GetCompletedValue() : 0));
                    break;
                case Entry::Type::Status:
                    std::snprintf(line, sizeof line, "    #%zu %s status array %p index %u\n", i, state,
                                  static_cast<void*>(e.status_as_given), e.index);
                    break;
                case Entry::Type::Event:
                    std::snprintf(line, sizeof line, "    #%zu %s event %p\n", i, state, e.event);
                    break;
            }
            out += line;
            ++shown;
        }
        return out;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    // The last Release closes the queue, which runs everything enqueued first.
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG r = --refs_;
        if (r == 0) delete this;
        return r;
    }

    // Every 30 s: the Summary above and every live queue's held entries (queue_registry).
    static void maybe_summary() {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_DSTORAGE_SUMMARY", v, sizeof v) && v[0] == '0');
        }();
        if (!on) return;
        Summary& sm = summary();
        const unsigned long long now = GetTickCount64();
        unsigned long long last = sm.last_summary.load();
        if (now - last < 30000 || !sm.last_summary.compare_exchange_strong(last, now)) return;
        std::size_t held = 0, unsubmitted = 0, in_flight = 0, queues = 0;
        {
            std::lock_guard registry(queue_registry_mutex());
            for (Queue* q : queue_registry()) {
                ++queues;
                q->counts(held, unsubmitted, in_flight);
            }
        }
        std::string fails;
        {
            std::lock_guard lock(sm.mutex);
            char item[64];
            for (const auto& [hr, n] : sm.by_hr) {
                std::snprintf(item, sizeof item, " 0x%08lx x%llu", static_cast<unsigned long>(hr), n);
                fails += item;
            }
            for (const auto& [file, n] : sm.failed_files) {
                std::snprintf(item, sizeof item, " [%llu: ", n);
                fails += item;
                fails += std::string(file.begin(), file.end()) + "]";
            }
        }
        const unsigned long long done = sm.last_done.load();
        std::fprintf(stderr,
                     "[rt] dstorage summary: %llu enqueued, %llu ok, %llu failed, %llu cancelled; %llu status entries "
                     "(%llu with a failure), %llu fence signals, %llu events; %zu queues hold %zu entries (%zu not "
                     "submitted, %zu running); last request done %llu ms ago; failures:%s\n",
                     sm.enqueued.load(), sm.ok.load(), sm.failed.load(), sm.cancelled.load(), sm.statuses.load(),
                     sm.status_failed.load(), sm.signals.load(), sm.events.load(), queues, held, unsubmitted, in_flight,
                     done ? now - done : 0ull, fails.empty() ? " none" : fails.c_str());
    }
    void counts(std::size_t& held, std::size_t& unsubmitted, std::size_t& in_flight) {
        std::lock_guard lock(mutex_);
        held += entries_.size();
        unsubmitted += entries_.size() - submitted_;
        in_flight += in_flight_ ? 1 : 0;
    }

    void STDMETHODCALLTYPE EnqueueRequest(const DSTORAGE_REQUEST* request) override {
        ++summary().enqueued;
        maybe_summary();
        Entry e;
        e.type = Entry::Type::Request;
        if (!request) {
            e.enqueue_error = bad_call("IDStorageQueueX::EnqueueRequest", E_INVALIDARG, "null request");
        } else {
            e.request = *request;  // the title may reuse its structure as soon as this returns
            const uint64_t o = e.request.Options.AsUINT64;
            if (options::source_type(o) == DSTORAGE_REQUEST_SOURCE_FILE &&
                desc_.SourceType == DSTORAGE_REQUEST_SOURCE_FILE && e.request.File) {
                e.file = live_file(e.request.File);
                if (!e.file) e.enqueue_error = E_DSTORAGE_INVALID_FILE_HANDLE;
            }
            e.counted = true;  // TotalRequestCount is "submitted requests" (DSTORAGE_PRIORITY_STATS): see submit_locked
        }
        enqueue(std::move(e));
    }

    void STDMETHODCALLTYPE EnqueueStatus(IDStorageStatusArrayX* status_array, UINT32 index) override {
        Entry e;
        e.type = Entry::Type::Status;
        e.status_as_given = status_array;
        e.index = index;
        e.status = live_status_array(status_array);
        if (!e.status) {
            e.enqueue_error = E_DSTORAGE_INVALID_STATUS_ARRAY;
        } else if (index >= e.status->capacity()) {
            e.enqueue_error = E_DSTORAGE_INDEX_BOUND;
        } else {
            e.status->set_pending(index);  // polling after this call sees E_PENDING until the entry is reached
        }
        {
            std::lock_guard lock(stats().mutex);
            ++priority_stats(stats().s, desc_.Priority).TotalStatusCount;
        }
        enqueue(std::move(e));
    }

    void STDMETHODCALLTYPE EnqueueSignal(ID3D12Fence* fence, UINT64 value) override {
        Entry e;
        e.type = Entry::Type::Signal;
        e.fence = fence;
        e.value = value;
        if (fence) {
            fence->AddRef();
        } else {
            e.enqueue_error = E_DSTORAGE_INVALID_FENCE;
        }
        {
            std::lock_guard lock(stats().mutex);
            ++priority_stats(stats().s, desc_.Priority).TotalFenceCount;
        }
        enqueue(std::move(e));
    }

    // The handle is duplicated here and the duplicate closed once it has been set (or dropped), so an event the
    // title closes, and whose handle value is then reused for another object, is never the one set.
    void STDMETHODCALLTYPE EnqueueSetEvent(HANDLE handle) override {
        Entry e;
        e.type = Entry::Type::Event;
        if (!handle) {
            e.enqueue_error = bad_call("IDStorageQueueX1::EnqueueSetEvent", HRESULT_FROM_WIN32(ERROR_INVALID_HANDLE),
                                       "null event handle");
        } else if (!DuplicateHandle(GetCurrentProcess(), handle, GetCurrentProcess(), &e.event, 0, FALSE,
                                    DUPLICATE_SAME_ACCESS)) {
            e.event = nullptr;
            e.enqueue_error = HRESULT_FROM_WIN32(GetLastError());
        }
        enqueue(std::move(e));
    }

    void STDMETHODCALLTYPE Submit() override {
        std::lock_guard lock(mutex_);
        submit_locked();
    }

    // Marks the requests enqueued before this call that have not started. A cancelled request completes as a success
    // without being read (the overview: the title may no longer use its result).
    void STDMETHODCALLTYPE CancelRequestsWithTag(UINT64 mask, UINT64 value) override {
        std::lock_guard lock(mutex_);
        for (Entry& e : entries_)
            if (e.type == Entry::Type::Request && (e.request.CancellationTag & mask) == value) e.cancelled = true;
    }

    // Submits what is enqueued, waits until the worker has run all of it and stops the worker. Later enqueues are
    // dropped and recorded as E_DSTORAGE_QUEUE_CLOSED.
    void STDMETHODCALLTYPE Close() override {
        std::lock_guard close_lock(close_mutex_);
        {
            std::unique_lock lock(mutex_);
            if (closed_) return;
            closing_ = true;
            submit_locked();
            space_.notify_all();  // an enqueue waiting for space gives up (the queue is closing)
            idle_.wait(lock, [&] { return entries_.empty() && !in_flight_; });
            closed_ = true;
            work_.notify_all();
        }
        if (worker_.joinable()) worker_.join();
    }

    HANDLE STDMETHODCALLTYPE GetErrorEvent() override {
        HANDLE dup = nullptr;
        if (!error_event_ || !DuplicateHandle(GetCurrentProcess(), error_event_, GetCurrentProcess(), &dup, 0, FALSE,
                                              DUPLICATE_SAME_ACCESS))
            return nullptr;
        return dup;  // the reference says the title closes it
    }

    void STDMETHODCALLTYPE RetrieveErrorRecord(DSTORAGE_ERROR_RECORD* record) override {
        if (!record) {
            bad_call("IDStorageQueueX::RetrieveErrorRecord", E_POINTER, "null record");
            return;
        }
        std::lock_guard lock(error_mutex_);
        *record = record_;
        clear_record_locked();
        if (error_event_) ResetEvent(error_event_);
    }

    void STDMETHODCALLTYPE Query(DSTORAGE_QUEUE_INFO* info) override {
        if (!info) {
            bad_call("IDStorageQueueX::Query", E_POINTER, "null info");
            return;
        }
        DSTORAGE_QUEUE_INFO1 full{};
        Query1(&full);
        info->Desc.SourceType = full.Desc.SourceType;
        info->Desc.Capacity = full.Desc.Capacity;
        info->Desc.Priority = full.Desc.Priority;
        info->Desc.Name = full.Desc.Name;
        info->EmptySlotCount = full.EmptySlotCount;
        info->RequestCountUntilAutoSubmit = full.RequestCountUntilAutoSubmit;
    }

    // An empty queue has capacity - 1 empty slots (one slot tells empty from full). The automatic submit happens when
    // the entries enqueued since the last submit reach half the capacity; with it disabled the count is 0.
    void STDMETHODCALLTYPE Query1(DSTORAGE_QUEUE_INFO1* info) override {
        if (!info) {
            bad_call("IDStorageQueueX2::Query1", E_POINTER, "null info");
            return;
        }
        std::lock_guard lock(mutex_);
        info->Desc = desc_;
        info->EmptySlotCount = static_cast<UINT16>(usable() - used_locked());
        const size_t unsubmitted = entries_.size() - submitted_;
        info->RequestCountUntilAutoSubmit =
            auto_submit() ? static_cast<UINT16>(half() > unsubmitted ? half() - unsubmitted : 0) : 0;
    }

private:
    size_t usable() const { return desc_.Capacity - 1u; }
    size_t half() const { return desc_.Capacity / 2u; }
    bool auto_submit() const { return !desc_.Options.AutoSubmitDisabled; }
    size_t used_locked() const { return entries_.size() + (in_flight_ ? 1 : 0); }

    void enqueue(Entry&& e) {
        {
            std::unique_lock lock(mutex_);
            // A full queue waits for the worker to free a slot. With auto-submit on, half the queue is always
            // submitted by then; with it off, only a Submit from another thread frees one (as the reference warns).
            space_.wait(lock, [&] { return closing_ || used_locked() < usable(); });
            if (!closing_) {
                entries_.push_back(std::move(e));
                if (auto_submit() && entries_.size() - submitted_ >= half() && !hold_for_pages_locked())
                    submit_locked();
                return;
            }
        }
        DSTORAGE_ERROR_FIRST_FAILURE f{};
        f.HResult = E_DSTORAGE_QUEUE_CLOSED;
        describe(e, f);
        record_failure(f);
        log_once("closed", "an entry was enqueued on a closed queue (E_DSTORAGE_QUEUE_CLOSED); it never completes");
        release_references(e);
    }

    // A physical-page request (DestinationIsPhysicalPages) names the title's own page list, which it fills right
    // before its Submit: an auto-submit at half a queue would read pages not written yet. While such a request is
    // unsubmitted, the auto-submit waits for the explicit Submit (and so do the status entries behind it, in order),
    // unless the queue is about to be full, when waiting could deadlock a title that enqueues before it submits.
    // PROJECTL6_DSTORAGE_PAGE_HOLD=0 turns it off.
    bool hold_for_pages_locked() const {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_DSTORAGE_PAGE_HOLD", v, sizeof v) && v[0] == '0');
        }();
        if (!on || used_locked() + 1 >= usable()) return false;
        for (size_t i = submitted_; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.type == Entry::Type::Request && (e.request.Options.AsUINT64 & options::kDestinationPages)) {
                static std::atomic<unsigned> held{0};
                if (const unsigned n = held.fetch_add(1, std::memory_order_relaxed); (n & (n + 1)) == 0)
                    std::fprintf(stderr, "[rt] dstorage: auto-submit held for a physical-page request until Submit "
                                 "(%u times)\n", n + 1);
                return true;
            }
        }
        return false;
    }

    void submit_locked() {
        uint32_t requests = 0;
        uint64_t source_bytes = 0, destination_bytes = 0;
        for (size_t i = submitted_; i < entries_.size(); ++i) {
            Entry& e = entries_[i];
            if (e.file) e.file_counted = e.file->add_pending();
            if (e.counted) {
                ++requests;
                source_bytes += e.request.SourceSize;
                destination_bytes += e.request.DestinationSize;
            }
        }
        if (requests) {
            std::lock_guard stats_lock(stats().mutex);
            auto& p = priority_stats(stats().s, desc_.Priority);
            p.TotalRequestCount += requests;
            p.TotalRequestSourceByteCount += source_bytes;
            p.TotalRequestDestinationByteCount += destination_bytes;
        }
        if (entries_.size() > submitted_) {
            submitted_ = entries_.size();
            work_.notify_one();
        }
    }

    void run() {
        const bool parallel = RequestPool::threads() > 0;
        std::vector<Entry> batch;
        for (;;) {
            Entry e;
            batch.clear();
            {
                std::unique_lock lock(mutex_);
                work_.wait(lock, [&] { return submitted_ > 0 || closed_; });
                if (submitted_ == 0) return;  // closed and drained
                e = std::move(entries_.front());
                entries_.pop_front();
                --submitted_;
                in_flight_ = true;
                // PROJECTL6_DSTORAGE_PARALLEL: the requests right after it, up to a status, signal or event entry.
                const auto runnable = [](const Entry& x) {
                    return x.type == Entry::Type::Request && !x.cancelled && SUCCEEDED(x.enqueue_error);
                };
                if (parallel && runnable(e)) {
                    while (submitted_ > 0 && batch.size() < 15 && runnable(entries_.front())) {
                        batch.push_back(std::move(entries_.front()));
                        entries_.pop_front();
                        --submitted_;
                    }
                }
            }
            if (!batch.empty()) {
                batch.insert(batch.begin(), std::move(e));
                std::vector<std::function<void()>> jobs;
                jobs.reserve(batch.size());
                for (Entry& x : batch)
                    jobs.push_back([this, &x] {
                        x.result = run_request(x);
                        x.executed = true;
                    });
                RequestPool::get().run_all(std::move(jobs));
                for (std::size_t i = 0; i + 1 < batch.size(); ++i) {
                    process(batch[i]);
                    release_references(batch[i]);
                }
                e = std::move(batch.back());
            }
            process(e);
            release_references(e);
            {
                std::lock_guard lock(mutex_);
                in_flight_ = false;
                space_.notify_all();
                if (entries_.empty()) idle_.notify_all();
            }
        }
    }

    // Runs on the worker. since_notify_ is the first failure since the last status entry or fence signal: the
    // HRESULT a status entry reports.
    // A request's work: on the worker, or on the request pool (PROJECTL6_DSTORAGE_PARALLEL). Its phases are the
    // entry's (Entry::phases; not thread_local: the title's TLS template size is fixed).
    HRESULT run_request(Entry& e) {
        HRESULT hr = S_OK;
        {
            {
                {
                    // Pending: processing has started and not completed (DSTORAGE_PRIORITY_STATS).
                    set_pending(+1);
                    const ULONGLONG started = GetTickCount64();
                    e.phases = {};
                    // An exception (std::bad_alloc with the process at ~45 GB) must not leave the worker: an
                    // unhandled one ends the process (0xe06d7363). The request fails instead, loudly.
                    try {
                        hr = execute_request(e);
                    } catch (const std::exception& x) {
                        hr = E_OUTOFMEMORY;
                        static std::atomic<unsigned> thrown{0};
                        if (thrown.fetch_add(1, std::memory_order_relaxed) < 16)
                            std::fprintf(stderr, "[rt] dstorage: request threw (%s); it fails with E_OUTOFMEMORY\n",
                                         x.what());
                    }
                    set_pending(-1);
                    // A request that holds the queue's worker for seconds (a decoder that does not end) would
                    // stall every later entry of the queue, its status entries and fence signals included.
                    if (const ULONGLONG took = GetTickCount64() - started; took >= 2000) {
                        static std::atomic<unsigned> slow{0};
                        if (slow.fetch_add(1, std::memory_order_relaxed) < 16)
                            std::fprintf(stderr,
                                         "[rt] dstorage: SLOW request: %llu ms (read %llu, decode %llu, destination "
                                         "write %llu), options 0x%llx source %u -> dest %u, file offset 0x%llx "
                                         "(hr 0x%08lx)\n",
                                         static_cast<unsigned long long>(took),
                                         static_cast<unsigned long long>(e.phases.read),
                                         static_cast<unsigned long long>(e.phases.decode),
                                         static_cast<unsigned long long>(e.phases.write),
                                         static_cast<unsigned long long>(e.request.Options.AsUINT64),
                                         e.request.SourceSize, e.request.DestinationSize,
                                         static_cast<unsigned long long>(e.request.FileOffset),
                                         static_cast<unsigned long>(hr));
                    }
                }
            }
        }
        return hr;
    }

    void process(Entry& e) {
        HRESULT hr = e.enqueue_error;
        switch (e.type) {
            case Entry::Type::Request:
                // A cancelled request is a success whatever else is wrong with it (the GDK: not counted as a failure).
                if (e.cancelled) {
                    hr = S_OK;
                } else if (SUCCEEDED(hr)) {
                    hr = e.executed ? e.result : run_request(e);
                }
                if (e.file && e.file_counted) e.file->finish_pending();
                if (FAILED(hr) && SUCCEEDED(since_notify_)) since_notify_ = hr;
                {
                    Summary& sm = summary();
                    if (e.cancelled) ++sm.cancelled;
                    else if (SUCCEEDED(hr)) ++sm.ok;
                    else {
                        ++sm.failed;
                        std::lock_guard lock(sm.mutex);
                        ++sm.by_hr[long(hr)];
                        if (e.file && sm.failed_files.size() < 64) ++sm.failed_files[e.file->path()];
                    }
                    sm.last_done = GetTickCount64();
                }
                break;
            case Entry::Type::Status:
                if (SUCCEEDED(hr)) {
                    e.status->complete(e.index, since_notify_);
                    ++summary().statuses;
                    if (FAILED(since_notify_)) ++summary().status_failed;
                    since_notify_ = S_OK;
                }
                break;
            case Entry::Type::Signal:
                if (SUCCEEDED(hr)) hr = e.fence->Signal(e.value);
                ++summary().signals;
                since_notify_ = S_OK;
                break;
            case Entry::Type::Event:
                if (SUCCEEDED(hr) && !SetEvent(e.event)) hr = HRESULT_FROM_WIN32(GetLastError());
                ++summary().events;
                break;
        }
        maybe_summary();
        if (FAILED(hr)) {
            DSTORAGE_ERROR_FIRST_FAILURE f{};
            f.HResult = hr;
            describe(e, f);
            record_failure(f);
        }
    }

    // A zlib request (ZlibDecompress, no BCPack, swizzle or page options): the source is read whole and inflated
    // into the destination. The retail title (build A) reads its packages this way, in blocks of about 18 KiB that
    // inflate to 64 KiB. Xbox DirectStorage's zlib format is taken as RFC 1950 when the first two bytes are a valid
    // zlib header and as bare RFC 1951 deflate otherwise (ASSUMPTION: not measured against the console's
    // decompressor). Output past DestinationSize, or a stream that does not inflate, fails with E_FAIL; a shorter
    // output is accepted and the rest of the destination is zero-filled.
    // Scatters `out` into the request's destination pages (DestinationIsPhysicalPages): DestinationPageArray holds
    // page numbers and the data starts DestinationPageOffset bytes into the first. ASSUMPTION (no public layout):
    // an entry per 64 KiB page, unless the numbers show 4 KiB pages (one that is not a 64 KiB page's number, or two
    // consecutive frames); the first requests are logged so the choice can be checked.
    bool scatter_pages(const DSTORAGE_REQUEST& r, const std::vector<std::uint8_t>& out) {
        const std::size_t size = r.DestinationSize;
        const std::size_t offset = r.DestinationPageOffset;
        ULONG_PTR first[2] = {};
        // A page list still holding a 0 is one the title is filling: re-read it for up to 8 ms.
        // (as many entries as 64 KiB pages: present in either page size)
        const std::size_t entries = (std::size_t(r.DestinationPageOffset) + size + 0xFFFF) / 0x10000;
        for (int tries = 0; tries < 8; ++tries) {
            bool zero = false;
            for (std::size_t i = 0; i < entries && !zero; ++i) {
                ULONG_PTR number = 1;
                if (!guarded_move(&number, r.DestinationPageArray + i, sizeof number)) break;
                zero = number == 0;
            }
            if (!zero) break;
            static std::atomic<unsigned> waited{0};
            if (const unsigned n = waited.fetch_add(1, std::memory_order_relaxed); (n & (n + 1)) == 0)
                std::fprintf(stderr, "[rt] dstorage: a physical-page list still holds page 0; re-read in 1 ms (%u "
                             "times)\n", n + 1);
            Sleep(1);
        }
        if (!guarded_move(first, r.DestinationPageArray, sizeof(ULONG_PTR))) return false;
        const bool needs_two_64k = offset + size > 0x10000;
        if (needs_two_64k || offset + size > 0x1000)
            guarded_move(&first[1], r.DestinationPageArray + 1, sizeof(ULONG_PTR));
        // The entries are xmem frame numbers (4 KiB units), so a list of 64 KiB pages steps by 16 (VIctory
        // (Marvisak) documents one entry per 64 KiB page; run 22's lists did: 478224, 478240, ...). Only a number
        // inside a 64 KiB page or two consecutive frames select 4 KiB entries. PROJECTL6_DSTORAGE_PAGE_HEURISTIC=0
        // always takes 64 KiB entries; each 4 KiB choice is counted and the first 16 logged.
        static const bool heuristic = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_DSTORAGE_PAGE_HEURISTIC", v, sizeof v) && v[0] == '0');
        }();
        const bool four_k = heuristic && ((first[0] % 16) != 0 || (first[1] && first[1] == first[0] + 1));
        if (four_k) {
            static std::atomic<unsigned> chosen{0};
            const unsigned n = chosen.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] dstorage: 4 KiB page entries chosen (#%u): %zu bytes, pages %llu, %llu, "
                             "offset 0x%zx\n", n, size, static_cast<unsigned long long>(first[0]),
                             static_cast<unsigned long long>(first[1]), offset);
        }
        const std::size_t page = four_k ? 0x1000 : 0x10000;
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] dstorage: %zu bytes to physical pages %llu, %llu.. at offset 0x%zx (%s pages)\n",
                         size, static_cast<unsigned long long>(first[0]), static_cast<unsigned long long>(first[1]),
                         offset, four_k ? "4 KiB" : "64 KiB");
        rt::page_trace::note(rt::page_trace::dstorage, first[0], offset, size, r.Options.AsUINT64);
        std::size_t done = 0, at = offset;
        for (std::size_t i = 0; done < size; ++i) {
            ULONG_PTR number = 0;
            if (!guarded_move(&number, r.DestinationPageArray + i, sizeof number)) return false;
            const std::size_t inner = i == 0 ? at % page : 0;
            const std::size_t n = std::min(size - done, page - inner);
            if (!rt::xmem::write_physical_hook || !rt::xmem::write_physical_hook(number, inner, out.data() + done, n))
                return false;
            rt::dstorage_dest::note_page(number, GetTickCount64());  // PROJECTL6_ZERO_TEXTURES
            done += n;
        }
        return true;
    }

    // Decodes one compressed source (DEFLATE and/or BCPack, by the request's options) into at least DestinationSize
    // bytes of `out` (exactly DestinationSize when the stream holds more: a partial decompression). False, with `why`,
    // when the bytes are not such a stream. Never throws: an allocation failure is a failure.
    static bool decode_stream(const DSTORAGE_REQUEST& r, const std::vector<std::uint8_t>& source,
                              std::vector<std::uint8_t>& out, bool& zlib_header, std::string& why) noexcept {
        try {
            const unsigned bc = static_cast<unsigned>(options::bcpack(r.Options.AsUINT64));
            const bool inflate = options::zlib(r.Options.AsUINT64);
            out.clear();
            zlib_header = inflate && source.size() >= 2 && (source[0] & 0x0f) == 8 && (source[0] >> 4) <= 7 &&
                          ((unsigned(source[0]) << 8) | source[1]) % 31 == 0;
            // With BCPack after it, DEFLATE gives the intermediate stream (IntermediateSize, or up to 32 MiB).
            const std::size_t inflated_cap =
                bc ? (r.IntermediateSize ? r.IntermediateSize : kMax4kPageDestinationSize) : r.DestinationSize;
            std::vector<std::uint8_t> inflated;
            const std::vector<std::uint8_t>* stage = &source;
            if (inflate) {
                bool ok = pl6::zlib_inflate(source, inflated, inflated_cap, !zlib_header);
                if (!ok && zlib_header) ok = pl6::zlib_inflate(source, inflated, inflated_cap, true);
                if (!ok) {
                    // A stream that inflates past the destination (the title asks for the first 8 KiB of a 1.7 KiB
                    // stream, a header read; or 64 KiB of a 256 KiB texture stream) is a partial decompression: the
                    // stream is inflated whole (checksum included) and its first DestinationSize bytes delivered.
                    // ASSUMPTION: the console's decompressor stops at the destination's end instead of failing.
                    const std::size_t wide = static_cast<std::size_t>(
                        std::min<std::uint64_t>(kMaxRequestBytes, std::uint64_t(r.SourceSize) * 1100u + 65536u));
                    if (wide > inflated_cap) {
                        ok = pl6::zlib_inflate(source, inflated, wide, !zlib_header);
                        if (!ok && zlib_header) ok = pl6::zlib_inflate(source, inflated, wide, true);
                        if (ok && inflated.size() > inflated_cap) {
                            static std::atomic<unsigned> cut{0};
                            const unsigned n = cut.fetch_add(1, std::memory_order_relaxed) + 1;
                            if (n <= 8 || (n & (n - 1)) == 0)
                                std::fprintf(stderr,
                                             "[rt] dstorage: zlib stream #%u inflates to %zu bytes, past its %zu-byte "
                                             "destination; the first %zu are delivered (partial decompression)\n",
                                             n, inflated.size(), inflated_cap, inflated_cap);
                            rt::page_trace::note(rt::page_trace::partial, inflated.size(), inflated_cap, 0);
                            inflated.resize(inflated_cap);
                        }
                    }
                }
                if (!ok) {
                    why = "not a DEFLATE stream";
                    return false;
                }
                stage = &inflated;
            }
            if (!bc) {
                out = *stage;
                return true;
            }
            // BCPack: a stream decodes only at its own size. A smaller destination (4 KiB of a 12 KiB stream, 64 KiB
            // of 256 KiB, measured on 25.11) is a partial decompression too: the decoded size is tried at multiples
            // of the destination and the first DestinationSize bytes delivered.
            // Every multiple up to 16, then 24, 32, 48, 64: a BC1 stream of a texture package (0x65e06a00, 14398
            // bytes) is read as 4 KiB of 24 KiB (x6), which the old list {1, 2, 3, 4, 8, 16} missed ("fragment did not
            // end at its home state" at every size tried). A wrong size fails in the entropy layer, early.
            static const unsigned kTimes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64};
            for (const unsigned times : kTimes) {
                const std::uint64_t size = std::uint64_t(r.DestinationSize) * times;
                if (size > kMax4kPageDestinationSize && times > 1) break;
                std::vector<std::uint8_t> blocks;
                std::string error;
                if (!bcpack_decode(bc, *stage, static_cast<std::size_t>(size), blocks, error)) {
                    if (times == 1) why = error;
                    continue;
                }
                if (times > 1) {
                    static std::atomic<unsigned> cut{0};
                    const unsigned n = cut.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n <= 8 || (n & (n - 1)) == 0)
                        std::fprintf(stderr,
                                     "[rt] dstorage: BCPack mode %u stream #%u decodes to %llu bytes, past its %u-byte "
                                     "destination; the first %u are delivered (partial decompression)\n",
                                     bc, n, static_cast<unsigned long long>(size), r.DestinationSize,
                                     r.DestinationSize);
                    rt::page_trace::note(rt::page_trace::partial, size, r.DestinationSize, 1);
                    blocks.resize(r.DestinationSize);
                }
                static std::atomic<unsigned long long> decoded{0};
                const unsigned long long k = decoded.fetch_add(1, std::memory_order_relaxed) + 1;
                if (k == 1 || (k & (k - 1)) == 0)
                    std::fprintf(stderr, "[rt] dstorage: BCPack request #%llu mode %u decoded %zu -> %u bytes\n", k, bc,
                                 stage->size(), r.DestinationSize);
                out.swap(blocks);
                return true;
            }
            return false;
        } catch (const std::bad_alloc&) {
            why = "out of memory while decoding";
            return false;
        }
    }

    static bool mid_chunk_enabled() {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_DSTORAGE_MIDCHUNK", v, sizeof v) && v[0] == '0');
        }();
        return on;
    }

    // A whole compressed stream decoded (all of it, not DestinationSize of it), the last few kept: a texture's pieces
    // ask for the same stream two or three times in a row.
    static bool decode_whole(const DSTORAGE_REQUEST& like, const std::wstring& path, std::uint64_t offset,
                             const std::vector<std::uint8_t>& source, std::vector<std::uint8_t>& full) {
        struct Cached {
            std::wstring path;
            std::uint64_t offset;
            std::vector<std::uint8_t> data;
        };
        static auto* m = new std::mutex;
        static auto* cache = new std::deque<Cached>;
        {
            std::lock_guard lock(*m);
            for (const Cached& c : *cache)
                if (c.offset == offset && c.path == path) {
                    full = c.data;
                    return true;
                }
        }
        try {
            const unsigned bc = static_cast<unsigned>(options::bcpack(like.Options.AsUINT64));
            full.clear();
            if (!bc) {
                DSTORAGE_REQUEST whole = like;
                whole.DestinationSize = 0x100000u;  // zlib alone: the stream's own size, up to 1 MiB
                std::string why;
                bool header = false;
                if (!decode_stream(whole, source, full, header, why)) return false;
            } else {
                // BCPack decodes only at its own size: the sizes the title's chunks take, 256 KiB first.
                std::vector<std::uint8_t> stage;
                if (options::zlib(like.Options.AsUINT64)) {
                    const bool header = source.size() >= 2 && (source[0] & 0x0f) == 8 &&
                                        ((unsigned(source[0]) << 8) | source[1]) % 31 == 0;
                    const std::size_t cap = like.IntermediateSize ? like.IntermediateSize : kMax4kPageDestinationSize;
                    if (!pl6::zlib_inflate(source, stage, cap, !header) &&
                        !(header && pl6::zlib_inflate(source, stage, cap, true)))
                        return false;
                } else {
                    stage = source;
                }
                for (const std::size_t size : {0x40000u, 0x10000u, 0x20000u, 0x30000u, 0x80000u, 0x100000u}) {
                    std::string error;
                    if (bcpack_decode(bc, stage, size, full, error)) break;
                    full.clear();
                }
            }
        } catch (const std::bad_alloc&) {
            return false;
        }
        if (full.empty()) return false;
        std::lock_guard lock(*m);
        cache->push_back({path, offset, full});
        if (cache->size() > 6) cache->pop_front();
        return true;
    }

    // `skip` bytes into the stream at `at` (its compressed bytes `source`), then on into the next stream: exactly
    // DestinationSize bytes in `exact`. False when a stream does not decode (the caller keeps the old answer).
    static bool deliver_mid_chunk(const Entry& e, const DSTORAGE_REQUEST& r, std::uint64_t at, std::uint64_t skip,
                                  const std::vector<std::uint8_t>& source, std::vector<std::uint8_t>& exact) {
        std::vector<std::uint8_t> full;
        if (!decode_whole(r, e.file->path(), at, source, full) || full.size() <= skip) return false;
        const std::size_t want = r.DestinationSize;
        exact.assign(full.begin() + std::ptrdiff_t(skip),
                     full.begin() + std::ptrdiff_t(std::min<std::uint64_t>(full.size(), skip + want)));
        bool spilled = false;
        if (exact.size() < want) {
            LARGE_INTEGER length{};
            if (!GetFileSizeEx(e.file->handle(), &length)) return false;
            const std::uint64_t next = (at + r.SourceSize + 0xff) & ~std::uint64_t(0xff);
            const std::uint64_t size = static_cast<std::uint64_t>(length.QuadPart);
            if (next >= size) return false;
            std::vector<std::uint8_t> following(
                static_cast<std::size_t>(std::min<std::uint64_t>(size - next, 0x48000)));
            if (FAILED(read_file_range(e.file->handle(), next, following.data(), std::uint32_t(following.size()))))
                return false;
            std::vector<std::uint8_t> more;
            if (!decode_whole(r, e.file->path(), next, following, more)) return false;
            const std::size_t n = std::min(more.size(), want - exact.size());
            exact.insert(exact.end(), more.begin(), more.begin() + std::ptrdiff_t(n));
            spilled = true;
        }
        static std::atomic<unsigned> served{0};
        const unsigned n = served.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 16 || (n & (n - 1)) == 0)
            std::fprintf(stderr,
                         "[rt] dstorage: mid-chunk request #%u: %zu bytes from 0x%llx bytes into the stream at 0x%llx "
                         "(%zu decoded)%s\n",
                         n, exact.size(), static_cast<unsigned long long>(skip), static_cast<unsigned long long>(at),
                         full.size(), spilled ? ", the rest from the next stream" : "");
        return exact.size() == want;
    }

    HRESULT execute_zlib(const Entry& e) {
        DSTORAGE_REQUEST capped = e.request;
        const DSTORAGE_REQUEST& r = capped;
        const bool pages = (r.Options.AsUINT64 & options::kDestinationPages) != 0;
        if (r.IntermediateSize != 0) {
            log_once("intermediate", "zlib requests with an IntermediateSize take it as a hint and ignore it");
        }
        const bool memory = desc_.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY;
        // The retail title (build A) issues a zlib request from a texture package (file offset 0x8164100, 4 KiB to
        // physical pages) whose SourceSize is garbage above its low bits (Series S runs 7 and 8: 0x4dc0a2ec and
        // 0x6a0a2aec, 1.3 and 1.8 GB): refused as E_DSTORAGE_REQUEST_TOO_LARGE, the ped asset was never loaded. A
        // zlib stream ends by itself and the inflater ignores what follows it, so for a file source a SourceSize
        // past what DestinationSize can need (deflate expands at most ~1032:1) or past the file's end is cut to
        // that bound. Logged per request (first 16). PROJECTL6_DSTORAGE_CAP_SOURCE=0 refuses them as before.
        static const bool cap_source = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_DSTORAGE_CAP_SOURCE", v, sizeof v) && v[0] == '0');
        }();
        if (cap_source && !memory && e.file && r.DestinationSize) {
            std::uint64_t bound = std::uint64_t(r.DestinationSize) * 1100u + 65536u;
            LARGE_INTEGER size{};
            if (GetFileSizeEx(e.file->handle(), &size) && std::uint64_t(size.QuadPart) > r.FileOffset)
                bound = std::min<std::uint64_t>(bound, std::uint64_t(size.QuadPart) - r.FileOffset);
            if (r.SourceSize > bound) {
                static std::atomic<unsigned> shown{0};
                if (shown.fetch_add(1, std::memory_order_relaxed) < 16)
                    std::fprintf(stderr, "[rt] dstorage: zlib request SourceSize %u (0x%x) past any need for %u bytes; "
                                 "read as %llu bytes, file offset 0x%llx, file %ls\n", r.SourceSize, r.SourceSize,
                                 r.DestinationSize, static_cast<unsigned long long>(bound),
                                 static_cast<unsigned long long>(r.FileOffset), e.file->path().c_str());
                capped.SourceSize = static_cast<UINT32>(bound);
            }
        }
        const uint64_t total = static_cast<uint64_t>(r.DestinationSize) + r.SourceSize;
        if (total > kMaxRequestBytes) return E_DSTORAGE_REQUEST_TOO_LARGE;
        // No 32 MiB destination limit: see execute_request.
        if (!r.Destination) return E_INVALIDARG;
        if (memory) {
            if (!r.Source) return E_INVALIDARG;
        } else {
            if (!r.File) return E_INVALIDARG;
            if (!e.file_counted) return E_DSTORAGE_FILE_NOT_OPEN;
        }
        if (r.SourceSize == 0 || r.DestinationSize == 0) return r.SourceSize == r.DestinationSize ? S_OK : E_FAIL;
        std::vector<std::uint8_t> source;
        try {
            source.resize(r.SourceSize);
        } catch (const std::bad_alloc&) {
            log_once("oom-source", "a compressed request's source buffer could not be allocated (E_OUTOFMEMORY)");
            return E_OUTOFMEMORY;
        }
        const ULONGLONG read_from = GetTickCount64();
        if (memory) {
            if (!guarded_move(source.data(), r.Source, r.SourceSize)) return E_DSTORAGE_ACCESS_VIOLATION;
        } else {
            const HRESULT hr = read_file_range(e.file->handle(), r.FileOffset, source.data(), r.SourceSize);
            if (FAILED(hr)) return hr;
        }
        const ULONGLONG decode_from = GetTickCount64();
        e.phases.read = decode_from - read_from;
        std::vector<std::uint8_t> out;
        std::string why;
        bool zlib_header = false;
        bool ok = decode_stream(r, source, out, zlib_header, why);
        if (!ok && !memory) {
            // The retail title (build A) names some compressed streams of its texture packages at the stream's start plus
            // a multiple of 64 KiB, with the stream's exact compressed size (25.11, one package: the stream at
            // 0xa50600, 0x3fd3c bytes inflating to 256 KiB, requested at 0xa60600 -> 64 KiB and at 0xa70600 -> 256 KiB;
            // BCPack BC7 streams the same way, 0xcc8000 requested at 0xcd8000 and 0xce8000). The bytes at the given
            // offset are the middle of the stream and decode as nothing. Why the console accepts this is not known.
            // ASSUMPTION: the stream starts up to eight 64 KiB steps earlier; the first earlier offset whose bytes
            // decode as this request's codec (a zlib header and checksum, or a complete BCPack stream) is taken, and
            // the start of its output is delivered as for a partial decompression. Logged per request below.
            std::vector<std::uint8_t> moved;
            std::vector<std::uint8_t> moved_out;
            for (std::uint64_t j = 1; j <= 8 && !ok; ++j) {
                if (r.FileOffset < j * 0x10000) break;
                const std::uint64_t at = r.FileOffset - j * 0x10000;
                moved.resize(r.SourceSize);
                if (FAILED(read_file_range(e.file->handle(), at, moved.data(), r.SourceSize))) continue;
                // A zlib stream must start with a zlib header here: a bare deflate guess would match noise.
                if (options::zlib(r.Options.AsUINT64) &&
                    !(moved.size() >= 2 && moved[0] == 0x78 && ((unsigned(moved[0]) << 8) | moved[1]) % 31 == 0))
                    continue;
                std::string ignored;
                bool header = false;
                if (!decode_stream(r, moved, moved_out, header, ignored)) continue;
                ok = true;
                zlib_header = header;
                out.swap(moved_out);
                // The title counts the offset in the stream's decoded bytes (its 256 KiB chunks: 64 KiB then 256 KiB
                // pieces of one texture, contiguous across chunks; int3 at RVA 0x4ffd868/0x4ffd879 asserts the
                // pieces start a chunk). So the delivery starts j x 64 KiB into the decoded stream and goes on into
                // the next stream of the file (256-byte aligned after this one) when the piece runs past it.
                // PROJECTL6_DSTORAGE_MIDCHUNK=0 delivers the stream's start as before.
                if (mid_chunk_enabled()) {
                    std::vector<std::uint8_t> exact;
                    if (deliver_mid_chunk(e, r, at, j * 0x10000, moved, exact)) out.swap(exact);
                }
                static std::atomic<unsigned> relocated{0};
                const unsigned n = relocated.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 16 || (n & (n - 1)) == 0)
                    std::fprintf(stderr,
                                 "[rt] dstorage: RELOCATED compressed request #%u: offset 0x%llx is %llu x 64 KiB past "
                                 "the stream it names (0x%llx, %u bytes, options 0x%llx) -> %u bytes delivered, file "
                                 "%ls\n",
                                 n, static_cast<unsigned long long>(r.FileOffset), static_cast<unsigned long long>(j),
                                 static_cast<unsigned long long>(at), r.SourceSize,
                                 static_cast<unsigned long long>(r.Options.AsUINT64), r.DestinationSize,
                                 e.file->path().c_str());
            }
        }
        if (!ok) {
            static std::atomic<unsigned> bad{0};
            if (bad.fetch_add(1, std::memory_order_relaxed) < 16)
                std::fprintf(stderr,
                             "[rt] dstorage: compressed request not decoded: %u bytes (first %02x %02x) -> %u, file "
                             "offset 0x%llx, options 0x%llx, intermediate %u: %s\n",
                             r.SourceSize, source[0], source.size() > 1 ? source[1] : 0, r.DestinationSize,
                             static_cast<unsigned long long>(r.FileOffset),
                             static_cast<unsigned long long>(r.Options.AsUINT64), r.IntermediateSize, why.c_str());
            return E_FAIL;
        }
        if (out.size() < r.DestinationSize) {
            log_once("short", "a zlib request inflated to less than its DestinationSize; the rest is zero-filled");
            out.resize(r.DestinationSize, 0);
        }
        // Diagnostic: PROJECTL6_DSTORAGE_LOG=1 lists the zlib requests (file offset, sizes, destination, first output).
        static const bool log_zlib = [] {
            char v[4] = {};
            std::size_t len = 0;
            return pl6_env::getenv_s(&len, v, "PROJECTL6_DSTORAGE_LOG") == 0 && v[0] == '1';
        }();
        if (log_zlib) {
            static std::atomic<int> left{6000};
            if (left.fetch_sub(1) > 0)
                std::fprintf(stderr,
                             "[rt] dstorage: zlib offset 0x%llx src 0x%x -> dst %p size 0x%x inflated 0x%zx out %02x%02x%02x%02x%02x%02x%02x%02x file %ls\n",
                             static_cast<unsigned long long>(r.FileOffset), r.SourceSize, r.Destination,
                             r.DestinationSize, out.size(), out[0], out[1], out[2], out[3], out[4], out[5], out[6],
                             out[7], memory ? L"(memory)" : e.file->path().c_str());
        }
        static std::atomic<unsigned long long> done{0};
        const unsigned long long n = done.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 1 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] dstorage: zlib request #%llu inflated %u -> %u bytes (%s)\n", n, r.SourceSize,
                         r.DestinationSize, zlib_header ? "zlib header" : "raw deflate");
        const ULONGLONG write_from = GetTickCount64();
        e.phases.decode = write_from - decode_from;
        const bool written =
            pages ? scatter_pages(r, out) : guarded_move(r.Destination, out.data(), r.DestinationSize);
        if (written && !pages)  // PROJECTL6_ZERO_TEXTURES
            rt::dstorage_dest::note_va(reinterpret_cast<std::uintptr_t>(r.Destination), r.DestinationSize,
                                       GetTickCount64());
        e.phases.write = GetTickCount64() - write_from;
        return written ? S_OK : E_DSTORAGE_ACCESS_VIOLATION;
    }

    HRESULT execute_request(const Entry& e) {
        const DSTORAGE_REQUEST& r = e.request;
        PROJECTL6_STARTUP_ONCE("first DirectStorage request", nullptr);
        pl6::startup::Scope dstorage_timing(pl6::startup::dstorage, r.DestinationSize);
        const uint64_t o = r.Options.AsUINT64;
        if (o & options::kReservedMask) return E_DSTORAGE_RESERVED_FIELDS;
        if (options::source_type(o) != desc_.SourceType) return E_DSTORAGE_INVALID_SOURCE_TYPE;
        if (options::bcpack(o) > DSTORAGE_BCPACK_MODE_BC7) return E_DSTORAGE_INVALID_BCPACK_MODE;
        if (options::swizzle(o) > DSTORAGE_SWIZZLE_MODE_4K_12K_4K_12K) return E_DSTORAGE_INVALID_SWIZZLE_MODE;
        if ((options::zlib(o) || options::bcpack(o) != 0) && options::swizzle(o) == 0 && !(o & options::kSourcePages))
            return execute_zlib(e);  // DEFLATE and/or BCPack, into memory or scattered into destination pages
        if (options::zlib(o) || options::bcpack(o) != 0 || options::swizzle(o) != 0) {
            log_once("decompress", "BCPack and swizzle requests are not implemented yet (E_NOTIMPL)");
            static std::atomic<unsigned> shown{0};
            static std::atomic<unsigned long long> refused{0};
            const unsigned long long n = refused.fetch_add(1, std::memory_order_relaxed) + 1;
            if (shown.fetch_add(1, std::memory_order_relaxed) < 24 || (n & (n - 1)) == 0)
                std::fprintf(stderr,
                             "[rt] dstorage: refused #%llu options 0x%llx zlib %d bcpack %d swizzle %d source %u -> "
                             "dest %u (intermediate %u) file offset 0x%llx\n",
                             n, static_cast<unsigned long long>(o), int(options::zlib(o)), int(options::bcpack(o)),
                             int(options::swizzle(o)), r.SourceSize, r.DestinationSize, r.IntermediateSize,
                             static_cast<unsigned long long>(r.FileOffset));
            return E_NOTIMPL;
        }
        if (o & (options::kDestinationPages | options::kSourcePages)) {
            log_once("pages", "physical-page requests are not implemented yet (E_NOTIMPL)");
            return E_NOTIMPL;
        }
        if (r.IntermediateSize != 0) return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE;  // only zlib + BCPack use it
        if (r.DestinationSize != r.SourceSize) return E_DSTORAGE_INVALID_DESTINATION_SIZE;
        const bool memory = desc_.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY;
        const uint64_t total = static_cast<uint64_t>(r.DestinationSize) + (memory ? r.SourceSize : 0u);
        if (total > kMaxRequestBytes) return E_DSTORAGE_REQUEST_TOO_LARGE;
        // DSTORAGE_REQUEST: a destination over 32 MiB (kMax4kPageDestinationSize) is allowed only in 64 KiB or 2 MiB
        // pages. The title's memory is the console's large-page memory (xmem emulates 64 KiB and 2 MiB pages on 4 KiB
        // host pages), which the shim cannot tell from 4 KiB-page memory, so the limit is not applied: the retail
        // title issued such a request on entering the world (play.log of 25.11: "an entry failed with 0x89240008"),
        // and refusing it left that load undone. Only the 1 GiB request limit above stays.
        if (!r.Destination) return E_INVALIDARG;
        if (memory) {
            if (!r.Source) return E_INVALIDARG;
        } else {
            if (!r.File) return E_INVALIDARG;
            if (!e.file_counted) return E_DSTORAGE_FILE_NOT_OPEN;
        }
        if (r.SourceSize == 0) return S_OK;  // nothing to move; the reference does not say this fails
        if (memory) {
            if (!guarded_move(r.Destination, r.Source, r.SourceSize)) return E_DSTORAGE_ACCESS_VIOLATION;
            rt::dstorage_dest::note_va(reinterpret_cast<std::uintptr_t>(r.Destination), r.SourceSize, GetTickCount64());
            return S_OK;
        }
        // Diagnostic: PROJECTL6_DSTORAGE_LOG=1 lists the first plain file requests (offset, size, destination, file).
        static const bool log_requests = [] {
            char v[4] = {};
            std::size_t n = 0;
            return pl6_env::getenv_s(&n, v, "PROJECTL6_DSTORAGE_LOG") == 0 && v[0] == '1';
        }();
        if (log_requests) {
            static std::atomic<int> left{4000};
            if (left.fetch_sub(1) > 0)
                std::fprintf(stderr, "[rt] dstorage: plain #%llu offset 0x%llx size 0x%x -> %p opts 0x%llx file %ls\n",
                             static_cast<unsigned long long>(e.request.CancellationTag),
                             static_cast<unsigned long long>(r.FileOffset), r.SourceSize, r.Destination,
                             static_cast<unsigned long long>(o), e.file->path().c_str());
        }
        const ULONGLONG read_from = GetTickCount64();
        // The kernel writes the title's destination: no armed descriptor heap page may be in it.
        pl6::heap_track::guard_kernel_write("DirectStorage file read", r.Destination, r.SourceSize);
        const HRESULT read = read_file_range(e.file->handle(), r.FileOffset, r.Destination, r.SourceSize);
        e.phases.read = GetTickCount64() - read_from;  // the read is the destination write here
        if (SUCCEEDED(read))  // PROJECTL6_ZERO_TEXTURES
            rt::dstorage_dest::note_va(reinterpret_cast<std::uintptr_t>(r.Destination), r.SourceSize, GetTickCount64());
        return read;
    }

    void set_pending(int delta) {
        std::lock_guard lock(stats().mutex);
        priority_stats(stats().s, desc_.Priority).PendingRequestCount += static_cast<uint32_t>(delta);
    }

    void describe(const Entry& e, DSTORAGE_ERROR_FIRST_FAILURE& f) const {
        switch (e.type) {
            case Entry::Type::Request: {
                f.CommandType = DSTORAGE_COMMAND_TYPE_REQUEST;
                auto& q = f.Request;
                const DSTORAGE_REQUEST& r = e.request;
                q.Options = r.Options;
                q.Destination = r.Destination;
                q.DestinationSize = r.DestinationSize;
                q.SourceSize = r.SourceSize;
                q.CancellationTag = r.CancellationTag;
                if (options::source_type(r.Options.AsUINT64) == DSTORAGE_REQUEST_SOURCE_MEMORY) {
                    q.Source = r.Source;
                } else {
                    q.FileOffset = r.FileOffset;
                    if (e.file) wcsncpy_s(q.Filename, e.file->path().c_str(), _TRUNCATE);
                }
                // The reference says the name stays readable until the request completes.
                if (r.Name)
                    for (size_t i = 0; i + 1 < kRequestMaxName && r.Name[i]; ++i) q.Name[i] = r.Name[i];
                break;
            }
            case Entry::Type::Status:
                f.CommandType = DSTORAGE_COMMAND_TYPE_STATUS;
                f.Status.StatusArray = e.status_as_given;
                f.Status.Index = e.index;
                break;
            case Entry::Type::Signal:
                f.CommandType = DSTORAGE_COMMAND_TYPE_SIGNAL;
                f.Signal.Fence = e.fence;
                f.Signal.Value = e.value;
                break;
            case Entry::Type::Event:
                f.CommandType = kCommandTypeEvent;
                break;
        }
    }

    void record_failure(const DSTORAGE_ERROR_FIRST_FAILURE& f) {
        count_error();
        {
            std::lock_guard lock(error_mutex_);
            if (record_.FailureCount++ == 0) record_.FirstFailure = f;
            if (error_event_) SetEvent(error_event_);
        }
        log_once("fail" + hr_text(f.HResult) + std::to_string(f.CommandType),
                 "an entry failed with " + hr_text(f.HResult) + " (command type " + std::to_string(f.CommandType) +
                     "; logged once per code)");
        // Which request failed: the first 32 failed requests, then every power of two.
        if (f.CommandType == DSTORAGE_COMMAND_TYPE_REQUEST) {
            static std::atomic<unsigned long long> failed{0};
            const unsigned long long n = failed.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 32 || (n & (n - 1)) == 0) {
                const auto& q = f.Request;
                const uint64_t o = q.Options.AsUINT64;
                std::fprintf(stderr,
                             "[rt] dstorage: failed request #%llu hr 0x%08lx options 0x%llx (zlib %d bcpack %d swizzle %d "
                             "dest pages %d) source %u -> dest %u at %p, file offset 0x%llx, file %ls\n",
                             n, static_cast<unsigned long>(f.HResult), static_cast<unsigned long long>(o),
                             int(options::zlib(o)), int(options::bcpack(o)), int(options::swizzle(o)),
                             int((o & options::kDestinationPages) != 0), q.SourceSize, q.DestinationSize, q.Destination,
                             static_cast<unsigned long long>(q.FileOffset), q.Filename[0] ? q.Filename : L"(memory)");
            }
        }
    }

    void clear_record_locked() {
        record_ = DSTORAGE_ERROR_RECORD{};
        record_.FirstFailure.CommandType = DSTORAGE_COMMAND_TYPE_NONE;
    }

    static void release_references(Entry& e) {
        if (e.file) e.file->Release();
        if (e.status) e.status->Release();
        if (e.fence) e.fence->Release();
        if (e.event) CloseHandle(e.event);
        e.event = nullptr;
        e.file = nullptr;
        e.status = nullptr;
        e.fence = nullptr;
    }

    std::atomic<ULONG> refs_{1};
    const DSTORAGE_QUEUE_DESC1 desc_;
    std::mutex close_mutex_;  // one Close at a time
    std::mutex mutex_;        // entries_, submitted_, in_flight_, closing_, closed_
    std::condition_variable work_, space_, idle_;
    std::deque<Entry> entries_;
    size_t submitted_ = 0;  // the first submitted_ entries are submitted
    bool in_flight_ = false;
    bool closing_ = false;
    bool closed_ = false;
    std::thread worker_;
    HRESULT since_notify_ = S_OK;  // worker only
    std::mutex error_mutex_;
    DSTORAGE_ERROR_RECORD record_{};
    HANDLE error_event_ = nullptr;
};

// ---- The factory ----------------------------------------------------------------------------------------------------

HRESULT validate_queue_desc(const DSTORAGE_QUEUE_DESC1& d) {
    if (d.SourceType != DSTORAGE_REQUEST_SOURCE_FILE && d.SourceType != DSTORAGE_REQUEST_SOURCE_MEMORY)
        return E_DSTORAGE_INVALID_SOURCE_TYPE;
    if (d.Capacity < kMinQueueCapacity || d.Capacity > kMaxQueueCapacity) return E_DSTORAGE_INVALID_QUEUE_CAPACITY;
    if (d.Priority < DSTORAGE_PRIORITY_FIRST || d.Priority > DSTORAGE_PRIORITY_LAST)
        return E_DSTORAGE_INVALID_QUEUE_PRIORITY;
    if (d.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY && d.Priority != DSTORAGE_PRIORITY_REALTIME)
        return E_DSTORAGE_INVALID_MEMORY_QUEUE_PRIORITY;
    if (d.Options.Reserved) return E_DSTORAGE_RESERVED_FIELDS;
    return S_OK;
}

using CreateFileWFn = HANDLE(WINAPI*)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);

// The title's own CreateFileW: the GAME: mapping and overlay when file_system.cpp is linked, else the host's.
CreateFileWFn create_file_w() {
    if (void* fn = rt::shims::find("kernel32.dll", "CreateFileW")) return reinterpret_cast<CreateFileWFn>(fn);
    return &::CreateFileW;
}

class Factory final : public IDStorageFactoryX2 {
public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (!iid_policy().accept_query(riid, Kind::Factory, "IDStorageFactoryX::QueryInterface")) return E_NOINTERFACE;
        AddRef();
        *ppv = static_cast<IDStorageFactoryX2*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    // One factory for the process; its count never drops below one, so it is never freed.
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = refs_.load();
        while (r > 1 && !refs_.compare_exchange_weak(r, r - 1)) {}
        return r > 1 ? r - 1 : 1;
    }

    HRESULT STDMETHODCALLTYPE CreateQueue(const DSTORAGE_QUEUE_DESC* desc, REFIID riid, void** ppv) override {
        if (!ppv) return bad_call("IDStorageFactoryX::CreateQueue", E_POINTER, "null ppv");
        *ppv = nullptr;
        if (!desc) return bad_call("IDStorageFactoryX::CreateQueue", E_INVALIDARG, "null desc");
        DSTORAGE_QUEUE_DESC1 d{};
        d.SourceType = desc->SourceType;
        d.Capacity = desc->Capacity;
        d.Priority = desc->Priority;
        d.Name = desc->Name;
        return create_queue(d, riid, ppv, "IDStorageFactoryX::CreateQueue");
    }

    HRESULT STDMETHODCALLTYPE CreateQueue1(const DSTORAGE_QUEUE_DESC1* desc, REFIID riid, void** ppv) override {
        if (!ppv) return bad_call("IDStorageFactoryX2::CreateQueue1", E_POINTER, "null ppv");
        *ppv = nullptr;
        if (!desc) return bad_call("IDStorageFactoryX2::CreateQueue1", E_INVALIDARG, "null desc");
        return create_queue(*desc, riid, ppv, "IDStorageFactoryX2::CreateQueue1");
    }

    HRESULT STDMETHODCALLTYPE OpenFile(const WCHAR* path, REFIID riid, void** ppv) override {
        if (!ppv) return bad_call("IDStorageFactoryX::OpenFile", E_POINTER, "null ppv");
        *ppv = nullptr;
        if (!path || !*path) return bad_call("IDStorageFactoryX::OpenFile", E_INVALIDARG, "null or empty path");
        if (!iid_policy().accept_creating(riid, Kind::File, "IDStorageFactoryX::OpenFile")) return E_NOINTERFACE;
        const HANDLE h = create_file_w()(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                         FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD error = GetLastError();
            return HRESULT_FROM_WIN32(error ? error : ERROR_FILE_NOT_FOUND);
        }
        File* f = new (std::nothrow) File(h, path);
        if (!f) {
            CloseHandle(h);
            return E_OUTOFMEMORY;
        }
        *ppv = static_cast<IDStorageFileX*>(f);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE CreateStatusArray(UINT32 capacity, PCSTR, REFIID riid, void** ppv) override {
        if (!ppv) return bad_call("IDStorageFactoryX::CreateStatusArray", E_POINTER, "null ppv");
        *ppv = nullptr;
        if (capacity == 0) return bad_call("IDStorageFactoryX::CreateStatusArray", E_INVALIDARG, "capacity 0");
        if (!iid_policy().accept_creating(riid, Kind::StatusArray, "IDStorageFactoryX::CreateStatusArray"))
            return E_NOINTERFACE;
        std::unique_ptr<std::atomic<HRESULT>[]> entries(new (std::nothrow) std::atomic<HRESULT>[capacity]);
        if (!entries) return E_OUTOFMEMORY;
        auto* a = new (std::nothrow) StatusArray(capacity, std::move(entries));
        if (!a) return E_OUTOFMEMORY;
        *ppv = static_cast<IDStorageStatusArrayX*>(a);
        return S_OK;
    }

    // DirectStorage's own worker work would be pinned to these cores on the console. The mask names console cores,
    // so it is stored and not applied to the host's.
    HRESULT STDMETHODCALLTYPE SetCpuAffinity(UINT64 affinity) override {
        cpu_affinity_.store(affinity);
        return S_OK;
    }
    void STDMETHODCALLTYPE SetDebugFlags(UINT32 flags) override { debug_flags_.store(flags); }

    HRESULT STDMETHODCALLTYPE SetStagingBufferSize(UINT32 size) override {
        if (std::find(std::begin(kStagingBufferSizes), std::end(kStagingBufferSizes), size) ==
            std::end(kStagingBufferSizes))
            return bad_call("IDStorageFactoryX::SetStagingBufferSize", E_DSTORAGE_INVALID_STAGING_BUFFER_SIZE,
                            "not one of 0, 16, 20, 24, 28 or 32 MiB");
        std::lock_guard lock(stats().mutex);
        if (stats().live_queues || stats().s.CurrentOpenFileCount) return E_DSTORAGE_STAGING_BUFFER_LOCKED;
        staging_size_ = size;  // there is no staging buffer here; the size is only kept
        return S_OK;
    }

    void STDMETHODCALLTYPE GetStats(DSTORAGE_STATS* out) override {
        if (!out) {
            bad_call("IDStorageFactoryX1::GetStats", E_POINTER, "null stats");
            return;
        }
        std::lock_guard lock(stats().mutex);
        *out = stats().s;
    }

private:
    HRESULT create_queue(const DSTORAGE_QUEUE_DESC1& desc, REFIID riid, void** ppv, const char* caller) {
        if (const HRESULT hr = validate_queue_desc(desc); FAILED(hr)) return bad_call(caller, hr, "invalid queue desc");
        if (!iid_policy().accept_creating(riid, Kind::Queue, caller)) return E_NOINTERFACE;
        auto* q = new (std::nothrow) Queue(desc);
        if (!q) return E_OUTOFMEMORY;
        if (!q->start()) {
            q->Release();
            return E_OUTOFMEMORY;
        }
        *ppv = static_cast<IDStorageQueueX2*>(q);
        return S_OK;
    }

    std::atomic<ULONG> refs_{1};
    std::atomic<uint64_t> cpu_affinity_{~0ull};
    std::atomic<uint32_t> debug_flags_{0};
    uint32_t staging_size_ = 32u << 20;  // under stats().mutex
};

Factory& factory() {
    static auto* f = new Factory;
    return *f;
}

HRESULT WINAPI dstorage_get_factory(REFIID riid, void** ppv) {
    if (!ppv) return bad_call("DStorageGetFactory", E_POINTER, "null ppv");
    *ppv = nullptr;
    if (!iid_policy().accept_creating(riid, Kind::Factory, "DStorageGetFactory")) return E_NOINTERFACE;
    Factory& f = factory();
    f.AddRef();
    *ppv = static_cast<IDStorageFactoryX2*>(&f);
    return S_OK;
}

}  // namespace

namespace rt::dstorage_debug {
// The hang dump (PROJECTL6_HANG_DUMP / F10, d3d12/vk/device_vk.cpp): every live queue's state.
std::string state() {
    std::lock_guard registry(queue_registry_mutex());
    std::string out;
    for (Queue* q : queue_registry()) out += q->debug_state();
    if (out.empty()) out = "no live DirectStorage queues\n";
    return out;
}
}  // namespace rt::dstorage_debug

// For the hang dump in d3d12/vk/device_vk.cpp, which tests link without this file (a weak default there). The
// text lives in a static buffer (the hang dump runs one at a time): a thread_local std::string would give the
// runtime's EXE dynamic TLS initialisation and TLS callbacks, which the PE loader's TLS index scheme does not
// expect (loader/pe_loader.cpp, reserve_tls_index0) - the build that had one exited silently at startup.
extern "C" const char* pl6_dstorage_state() {
    static std::string text;
    text = rt::dstorage_debug::state();
    return text.c_str();
}

// The console module names; docs/directstorage.md has the evidence and the confidence for each.
SHIM_TABLE(dstorage,
    {"dstorage_xs.dll", "DStorageGetFactory", reinterpret_cast<void*>(&dstorage_get_factory)},
    {"xcrdapi.dll", "DStorageGetFactory", reinterpret_cast<void*>(&dstorage_get_factory)},
    {"dstorage.dll", "DStorageGetFactory", reinterpret_cast<void*>(&dstorage_get_factory)},
);

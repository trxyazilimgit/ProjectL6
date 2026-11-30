// audio_hal: the console's audio coprocessor (AcpHal.dll), Opus decoder (xapu.dll) and audio DSP (chad.dll).
//
// No public documentation of these exists (docs/audio_hal_exe_calls.md). The shapes below are read from how the
// retail executable (build A) calls them; nothing of the executable is quoted. The behaviour of the three libraries
// follows the hints in VIctory (Marvisak)'s module notes (GPL-3; read for behaviour only, no code taken): xapu
// decodes each command when it is queued and returns one result per command in command order; AcpHal completes
// every coprocessor command at once and acknowledges it in its message queue as the hardware would; chad completes a
// DSP command when it is submitted and reports it through the stream's status block.
//
// The title cannot run without them: when its audio start-up (RVA 0x43ad8b0) fails it stops at an int3 (RVA
// 0x43a657e). Mixed audio leaves through the host's WASAPI (the title creates MMDeviceEnumerator and an
// ISpatialAudioClient through the host's COM), which no shim here touches.
//
// What the call sites show, and what this file does:
//   AcpHalCreate(IAcpHal** out)                   an object with six methods: connect(commands, messages) (called
//                                                  (0x1000, 0x1000) at RVA 0x43aedba), disconnect, submit(command,
//                                                  id, frame, data, notification) (RVA 0x43aee2f registers message
//                                                  kinds 0xc0), pop_message, message_count, release.
//   AcpHalAllocateShapeContexts(Contexts*)        six counts (rate conversion, EQ, filter, DMA, XMA, PCM) at +0x00,
//                                                  six array pointers at +0x18 and their coprocessor addresses at
//                                                  +0x48; the title asks for 0x15e XMA contexts (+0x10) and clears
//                                                  count * 64 bytes at +0x38.
//   ApuCreateHeap / ApuAlloc(void**, u32* apu, size, align, flags) (RVA 0x43a6110 passes apu = null, align 0x800) /
//   ApuFree / ApuIsVirtualAddressValid / ApuMapVirtualAddress / ApuMapApuAddress: one reserved range whose 32-bit
//                                                  coprocessor addresses start at 0x10000.
//   XApuConnect(input*, output*, handle**)        RVA 0x43aee50: input at RVA 0x9ae9890, output {memory, event} at
//                                                  RVA 0x9ae98a8, the handle at RVA 0x9ae8960. The title copies its
//                                                  packets into that memory (RVA 0x4f20ad0) and decodes into it.
//   XApuEnqueueCommand / XApuGetResultCount / XApuDequeueResult: see the decoder section.
//   XDspConnectWithMaximumStreamLimit / XDspActivate / XDspSubmitCommand / XDspDeactivate / XDspDisconnect: see the
//                                                  DSP section.
// Up to commit 71d846df0 these were silent stand-ins with wrong shapes: XApuConnect wrote its handle over the title's
// input and never set the memory, so once decoders completed (run 19) the first decode, at the boot intro, copied a
// packet to address 0.
//
// Switches: PROJECTL6_AUDIO_PROGRESS=0 (no decoder results, the old stand-in's behaviour); PROJECTL6_AUDIO_DECODE=0
// (results come back but decodes are silence; also what happens when the runtime is built without libopus).
// PROJECTL6_WAIT_HOLD (xbox/wait_hold.h): every title entry point below that the audio engine drives (xapu commands and
// results, the coprocessor's submit and messages, DSP submits) first passes wait_hold::audio_gate(), which parks the
// thread, before any lock, while the title's render path waits in the runtime for pipelines.
// Not done: the SHAPE units. XMA contexts the title enables are counted and logged, not decoded; rate conversion,
// EQ, filters and mixing are not emulated; DSP outputs (reverb returns) are silence; the decoder ignores pitch.
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <intrin.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../loader/shims.h"
#include "wait_hold.h"

#if defined(PROJECTL6_HAVE_OPUS)
#include <opus.h>
#endif

namespace rt::audio_hal {
namespace {

std::uint64_t title_offset(void* return_address) {
    return reinterpret_cast<std::uint64_t>(return_address) - 0x140000000ull;
}

void note(const char* what) {
    static std::mutex mutex;
    static char seen[64][64];
    static int count = 0;
    const std::lock_guard lock(mutex);
    for (int i = 0; i < count; ++i)
        if (std::strcmp(seen[i], what) == 0) return;
    if (count < 64) strncpy_s(seen[count++], what, _TRUNCATE);
    std::fprintf(stderr, "[rt] audio: %s (logged once)\n", what);
}

bool env_off(const char* name) {
    char v[8] = {};
    return pl6_env::GetA(name, v, sizeof v) && v[0] == '0';
}
bool progress_enabled() {
    static const bool on = !env_off("PROJECTL6_AUDIO_PROGRESS");
    return on;
}
bool decode_enabled() {
#if defined(PROJECTL6_HAVE_OPUS)
    static const bool on = !env_off("PROJECTL6_AUDIO_DECODE");
    return on;
#else
    return false;
#endif
}

// ---- The coprocessor heap ------------------------------------------------------------------------------------------
// A bump allocator over one reservation: freed blocks are not reused (the title allocates at start-up).

constexpr std::uint64_t kHeapBytes = 1ull << 30;  // reserved once; committed as ApuAlloc hands it out
constexpr std::uint32_t kApuBase = 0x10000;       // coprocessor address of the heap's first byte (never 0)

struct Heap {
    std::mutex mutex;
    std::uint8_t* base = nullptr;
    std::uint64_t used = 0;
};

Heap& heap() {
    static Heap h;
    return h;
}

bool ensure_heap(Heap& h) {
    if (!h.base) h.base = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, kHeapBytes, MEM_RESERVE, PAGE_READWRITE));
    return h.base != nullptr;
}

// Zeroed memory from the heap and its coprocessor address.
void* heap_alloc(std::uint64_t size, std::uint32_t align, std::uint32_t* apu) {
    Heap& h = heap();
    const std::lock_guard lock(h.mutex);
    if (!ensure_heap(h)) return nullptr;
    if (align < 16 || (align & (align - 1))) align = 16;
    const std::uint64_t start = (h.used + align - 1) & ~std::uint64_t(align - 1);
    const std::uint64_t end = start + (size ? size : 1);
    if (end > kHeapBytes || end + kApuBase > 0xffffffffull) return nullptr;
    if (!VirtualAlloc(h.base + start, end - start, MEM_COMMIT, PAGE_READWRITE)) return nullptr;  // fresh pages: 0
    h.used = end;
    if (apu) *apu = kApuBase + static_cast<std::uint32_t>(start);
    return h.base + start;
}

bool in_heap(const void* p) {
    Heap& h = heap();
    const auto* b = static_cast<const std::uint8_t*>(p);
    return h.base && b >= h.base && b < h.base + h.used;
}

std::uint32_t heap_map(const void* p) {
    return in_heap(p) ? kApuBase + static_cast<std::uint32_t>(static_cast<const std::uint8_t*>(p) - heap().base) : 0;
}

void* heap_unmap(std::uint32_t a) {
    Heap& h = heap();
    if (!h.base || a < kApuBase || a - kApuBase >= h.used) return nullptr;
    return h.base + (a - kApuBase);
}

HRESULT WINAPI ApuCreateHeap(std::uint32_t /*cached*/, std::uint32_t /*non_cached*/) {
    note("ApuCreateHeap");
    Heap& h = heap();
    const std::lock_guard lock(h.mutex);
    return ensure_heap(h) ? S_OK : E_OUTOFMEMORY;
}

HRESULT WINAPI ApuAlloc(void** out, std::uint32_t* apu, std::uint32_t size, std::uint32_t align,
                        std::uint32_t /*flags*/) {
    note("ApuAlloc");
    if (!out) return E_INVALIDARG;
    *out = heap_alloc(size, align, apu);
    return *out ? S_OK : E_OUTOFMEMORY;
}

HRESULT WINAPI ApuFree(void* /*p*/) { return S_OK; }

BOOLEAN WINAPI ApuIsVirtualAddressValid(const void* p, std::uint32_t align) {
    const std::uint32_t a = heap_map(p);
    return a && (!align || a % align == 0) ? TRUE : FALSE;
}

std::uint32_t WINAPI ApuMapVirtualAddress(const void* p) { return heap_map(p); }

void* WINAPI ApuMapApuAddress(std::uint32_t a) { return heap_unmap(a); }

// ---- SHAPE contexts ------------------------------------------------------------------------------------------------

// Bytes per context for rate conversion, EQ, filter, DMA, XMA (16 words) and PCM.
constexpr std::uint32_t kContextBytes[6] = {32, 256, 256, 16, 64, 256};

HRESULT WINAPI AcpHalAllocateShapeContexts(std::uint8_t* contexts) {
    note("AcpHalAllocateShapeContexts");
    if (!contexts) return E_INVALIDARG;
    for (int i = 0; i < 6; ++i) {
        std::uint32_t count = 0, apu = 0;
        std::memcpy(&count, contexts + 4 * i, 4);
        void* array = nullptr;
        if (count && !(array = heap_alloc(std::uint64_t(count) * kContextBytes[i], 256, &apu))) return E_OUTOFMEMORY;
        std::memcpy(contexts + 0x18 + 8 * i, &array, 8);
        std::memcpy(contexts + 0x48 + 4 * i, &apu, 4);
        if (count)
            std::fprintf(stderr, "[rt] audio: SHAPE contexts kind %d: %u x %u bytes at %p (coprocessor 0x%x)\n", i,
                         count, kContextBytes[i], array, apu);
    }
    return S_OK;
}

HRESULT WINAPI AcpHalReleaseShapeContexts(void* /*contexts*/) { return S_OK; }

// ---- The audio coprocessor (IAcpHal) -------------------------------------------------------------------------------
// Every command completes when submitted: message registrations take effect, a flowgraph load is reported complete
// (unprocessed), a command with an id is acknowledged with a "command completed" message, and its notification word
// (a coprocessor address) is set to 1. XMA commands (enable 5, enable set 6, disable 7, disable set 8, advance read
// 18) are counted, not carried out.

constexpr std::uint32_t kLoadFlowgraph = 1, kRegisterMessages = 2, kUnregisterMessages = 3;
constexpr std::uint32_t kFlowgraphCompleted = 0x02, kCommandCompleted = 0x10, kDisconnected = 0x80;
constexpr std::uint64_t kFramesPerSecond = 375;  // 128-sample audio frames at 48 kHz

#pragma pack(push, 1)
struct Message {
    std::uint32_t kind, dropped, usec;
    std::uint8_t data[16];
};
#pragma pack(pop)
static_assert(sizeof(Message) == 28);

struct Acp;
struct AcpMethods {
    HRESULT(WINAPI* connect)(Acp*, std::uint32_t, std::uint32_t);
    HRESULT(WINAPI* disconnect)(Acp*);
    HRESULT(WINAPI* submit)(Acp*, std::uint32_t, std::uint64_t, std::uint32_t, const void*, std::uint32_t);
    BOOLEAN(WINAPI* pop_message)(Acp*, Message*);
    std::uint32_t(WINAPI* message_count)(Acp*);
    void(WINAPI* release)(Acp*);
};

struct Acp {
    const AcpMethods* vtable;
    std::mutex mutex;
    bool connected = false;
    std::uint32_t mask = 0, dropped = 0;
    std::size_t capacity = 0;
    std::deque<Message> messages;
    // The title's clock (PROJECTL6_WAIT_HOLD_CLOCK): message times do not run ahead of it through a hold.
    ULONGLONG since = pl6::wait_hold::title_tick();
    std::atomic<std::uint64_t> commands[64]{};

    std::uint64_t usec() const { return (pl6::wait_hold::title_tick() - since) * 1000; }
    void post(std::uint32_t kind, const void* data, std::size_t bytes) {
        if (!(mask & kind)) return;
        if (messages.size() >= capacity) {
            ++dropped;
            return;
        }
        Message m{kind, dropped, static_cast<std::uint32_t>(usec()), {}};
        dropped = 0;
        if (data) std::memcpy(m.data, data, bytes < sizeof m.data ? bytes : sizeof m.data);
        messages.push_back(m);
    }
};

HRESULT WINAPI acp_connect(Acp* self, std::uint32_t commands, std::uint32_t messages) {
    if (!commands) return E_INVALIDARG;
    const std::lock_guard lock(self->mutex);
    self->connected = true;
    self->capacity = messages;
    std::fprintf(stderr, "[rt] audio: coprocessor connected (%u commands, %u messages)\n", commands, messages);
    return S_OK;
}

HRESULT WINAPI acp_disconnect(Acp* self) {
    const std::lock_guard lock(self->mutex);
    if (!self->connected) return E_FAIL;
    self->post(kDisconnected, nullptr, 0);
    self->connected = false;
    return S_OK;
}

HRESULT WINAPI acp_submit(Acp* self, std::uint32_t command, std::uint64_t id, std::uint32_t /*frame*/,
                          const void* data, std::uint32_t notification) {
    pl6::wait_hold::audio_gate();  // PROJECTL6_WAIT_HOLD: parked while the title waits for pipelines
    const auto word = [&](int i) {
        std::uint32_t v = 0;
        if (data) std::memcpy(&v, static_cast<const std::uint8_t*>(data) + 4 * i, 4);
        return v;
    };
    const bool xma = (command >= 5 && command <= 8) || command == 18;
    if (self->commands[command < 64 ? command : 0].fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "[rt] audio: first coprocessor command %u (id 0x%llx, word0 0x%x) from title+0x%llx%s\n",
                     command, static_cast<unsigned long long>(id), word(0),
                     static_cast<unsigned long long>(title_offset(_ReturnAddress())),
                     xma ? " (XMA: counted, not decoded)" : "");
    const std::lock_guard lock(self->mutex);
    if (command == kRegisterMessages) {
        self->mask |= word(0);
    } else if (command == kUnregisterMessages) {
        self->mask &= ~word(0);
    } else if (command == kLoadFlowgraph) {
        const std::uint32_t flowgraph = word(1);
        self->post(kFlowgraphCompleted, &flowgraph, 4);
    }
    if (id) {
        std::uint8_t done[16];
        const auto frame = static_cast<std::uint32_t>(self->usec() * kFramesPerSecond / 1000000);
        std::memcpy(done, &command, 4);
        std::memcpy(done + 4, &id, 8);
        std::memcpy(done + 12, &frame, 4);
        self->post(kCommandCompleted, done, sizeof done);
    }
    if (notification)
        if (auto* w = static_cast<volatile std::uint32_t*>(heap_unmap(notification))) *w = 1;
    return S_OK;
}

BOOLEAN WINAPI acp_pop_message(Acp* self, Message* out) {
    pl6::wait_hold::audio_gate();
    const std::lock_guard lock(self->mutex);
    if (self->messages.empty()) return FALSE;
    if (out) std::memcpy(out, &self->messages.front(), sizeof(Message));
    self->messages.pop_front();
    return TRUE;
}

std::uint32_t WINAPI acp_message_count(Acp* self) {
    pl6::wait_hold::audio_gate();
    const std::lock_guard lock(self->mutex);
    return static_cast<std::uint32_t>(self->messages.size());
}

void WINAPI acp_release(Acp*) {}  // the object lives for the process (the APU summary reads its counts)

const AcpMethods kAcpMethods{&acp_connect, &acp_disconnect, &acp_submit, &acp_pop_message, &acp_message_count,
                             &acp_release};
std::atomic<Acp*> g_acp{nullptr};

HRESULT WINAPI AcpHalCreate(void** out) {
    note("AcpHalCreate");
    if (!out) return E_INVALIDARG;
    auto* acp = new Acp{&kAcpMethods};
    g_acp.store(acp);
    *out = acp;
    return S_OK;
}

// ---- The Opus decoder (xapu) ---------------------------------------------------------------------------------------
// Commands start with {u32 kind, u32 stream, u32 sequence, u32 options, u64 context}; a result echoes that and adds
// state, timing, error, frames, output and input. The title's commands:
//   activate (1, RVA 0x4ee9920): +0x18 channels; the title sets the stream's state to 1 and waits for its result
//   process (3, RVA 0x4f20ad0): +0x20 first frame, +0x24 frame count (960), +0x28 packet bytes, +0x2c packet,
//            +0x34 output bytes (channels * 0xf00), +0x38 output; the result's +0x34 is the bytes written (RVA
//            0x4e64b10 reads it as floats)
//   reset (5, RVA 0x483a0); deactivate (2)
// Output is 48 kHz float PCM, interleaved unless the connection asked for planar stereo (option 4).

constexpr std::uint32_t kActivate = 1, kDeactivate = 2, kProcess = 3, kNotify = 4, kReset = 5;
constexpr std::uint32_t kSignalOption = 1, kDeinterleavedOutput = 4, kResultEvent = 8;
constexpr HRESULT kQueueFull = static_cast<HRESULT>(0x8AC81000u);
constexpr HRESULT kPendingResults = static_cast<HRESULT>(0x8AC81001u);
constexpr HRESULT kInvalidCommand = static_cast<HRESULT>(0x8AC81002u);
constexpr HRESULT kInvalidStream = static_cast<HRESULT>(0x8AC81003u);
constexpr HRESULT kAlreadyActive = static_cast<HRESULT>(0x8AC81005u);
constexpr HRESULT kBadPacket = static_cast<HRESULT>(0x8AC81008u);
constexpr int kMaxFrames = 5760;  // 120 ms at 48 kHz, the longest Opus packet

#pragma pack(push, 1)
struct ConnectInput {
    std::uint32_t process, streams, commands_per_stream, memory, frames_per_output, options;
};
struct ConnectOutput {
    void* memory;
    HANDLE result_event;
};
struct CommandId {
    std::uint32_t kind, stream, sequence, options;
    std::uint64_t context;
};
struct Activate {
    CommandId id;
    std::uint32_t channels, init_length;
    const void* init;
    float start_pitch;
    std::uint32_t processing_length;
    void* processing;
};
struct Process {
    CommandId id;
    float pitch_ramp, target_pitch;
    std::uint32_t first_frame, frame_count, input_length;
    const std::uint8_t* input;
    std::uint32_t output_length;
    std::uint8_t* output;
};
struct ApuResult {
    CommandId id;
    std::uint32_t state;
    std::uint64_t state_data, usec;
    HRESULT error;
    std::uint32_t frames, output_length;
    std::uint8_t* output;
    float pitch;
    std::uint32_t input_length;
    const std::uint8_t* input;
};
#pragma pack(pop)
static_assert(sizeof(CommandId) == 0x18 && sizeof(ApuResult) == 0x50);
static_assert(offsetof(Activate, channels) == 0x18);
static_assert(offsetof(Process, first_frame) == 0x20 && offsetof(Process, frame_count) == 0x24 &&
              offsetof(Process, input) == 0x2c && offsetof(Process, output_length) == 0x34 &&
              offsetof(Process, output) == 0x38);
static_assert(offsetof(ApuResult, output_length) == 0x34);

struct OpusStream {
    std::uint32_t channels = 0;
#if defined(PROJECTL6_HAVE_OPUS)
    OpusDecoder* decoder = nullptr;
    ~OpusStream() {
        if (decoder) opus_decoder_destroy(decoder);
    }
#endif
};

struct Connection {
    std::uint8_t* memory = nullptr;
    HANDLE event = nullptr;
    std::uint32_t options = 0, per_stream = 0;
    std::mutex mutex;
    std::vector<std::unique_ptr<OpusStream>> streams;
    std::vector<std::uint32_t> queued;
    std::deque<ApuResult> results;
    std::uint32_t commands = 0, dequeued = 0;
    std::vector<float> pcm = std::vector<float>(std::size_t(kMaxFrames) * 2);
    // Counts for the summary.
    std::uint64_t kinds[8]{}, polls = 0, errors = 0, frames = 0;
    ULONGLONG next_summary = 0;
};

std::atomic<std::uint64_t> g_dsp_submits{0};

void apu_summary(Connection& c) {
    const ULONGLONG now = GetTickCount64();
    if (now < c.next_summary) return;
    c.next_summary = now + 30000;
    std::string acp;
    if (Acp* a = g_acp.load())
        for (int i = 0; i < 64; ++i)
            if (const std::uint64_t n = a->commands[i].load(std::memory_order_relaxed))
                acp += " " + std::to_string(i) + ":" + std::to_string(n);
    const auto u = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr,
                 "[rt] audio: APU summary at %llu ms: activate %llu process %llu reset %llu deactivate %llu, %llu "
                 "errors, %llu frames decoded%s, %llu polls, %u results returned, %zu pending; %llu DSP submits; "
                 "coprocessor command:count%s%s\n",
                 u(now), u(c.kinds[kActivate]), u(c.kinds[kProcess]), u(c.kinds[kReset]), u(c.kinds[kDeactivate]),
                 u(c.errors), u(c.frames), decode_enabled() ? "" : " (silence)", u(c.polls), c.dequeued,
                 c.results.size(), u(g_dsp_submits.load()), acp.empty() ? " none" : acp.c_str(),
                 progress_enabled() ? "" : " (PROJECTL6_AUDIO_PROGRESS=0: no results)");
}

HRESULT WINAPI XApuConnect(const ConnectInput* input, ConnectOutput* output, Connection** handle) {
    note("XApuConnect");
    if (!input || !output || !handle) return E_INVALIDARG;
    std::fprintf(stderr,
                 "[rt] audio: XApuConnect: process %u, %u streams, %u commands per stream, 0x%x bytes, %u frames per "
                 "output, options 0x%x; decode: %s\n",
                 input->process, input->streams, input->commands_per_stream, input->memory, input->frames_per_output,
                 input->options,
                 decode_enabled()     ? "Opus"
                 : progress_enabled() ? "silence (PROJECTL6_AUDIO_DECODE=0 or no libopus)"
                                      : "off (PROJECTL6_AUDIO_PROGRESS=0)");
    if (!input->streams || input->streams > 500 || !input->commands_per_stream || input->commands_per_stream > 16 ||
        !input->memory)
        return E_INVALIDARG;
    // Only plain decoding (process 1) is known; another kind is decoded alike (and logged above).
    auto* c = new Connection;
    c->memory =
        static_cast<std::uint8_t*>(VirtualAlloc(nullptr, input->memory, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!c->memory) {
        delete c;
        return E_OUTOFMEMORY;
    }
    if (input->options & kResultEvent) c->event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    c->options = input->options;
    c->per_stream = input->commands_per_stream;
    c->streams.resize(input->streams);
    c->queued.assign(input->streams, 0);
    output->memory = c->memory;
    output->result_event = c->event;
    *handle = c;
    return S_OK;
}

HRESULT WINAPI XApuDisconnect(Connection* c) {
    if (!c) return E_INVALIDARG;
    // The connection is kept (a title thread may still poll it); its decoders are released.
    const std::lock_guard lock(c->mutex);
    for (auto& s : c->streams) s.reset();
    return S_OK;
}

// One packet into the command's output: frames [first_frame, first_frame + frame_count) of it.
void process(Connection& c, OpusStream& s, const Process& p, ApuResult& r) {
    r.input = p.input;
    r.input_length = p.input_length;
    r.output = p.output;
    if (!p.input || !p.output || !p.input_length) {
        r.error = E_INVALIDARG;
        return;
    }
    const std::uint32_t channels = s.channels;
    int decoded = 0;
#if defined(PROJECTL6_HAVE_OPUS)
    if (decode_enabled() && s.decoder) {
        decoded = opus_decode_float(s.decoder, p.input, static_cast<opus_int32>(p.input_length), c.pcm.data(),
                                    kMaxFrames, 0);
        if (decoded < 0) {
            r.error = kBadPacket;
            return;
        }
    }
#endif
    if (!decode_enabled()) {  // silence of the length asked for
        const std::uint64_t want = std::uint64_t(p.first_frame) + p.frame_count;
        decoded = want > kMaxFrames ? kMaxFrames : static_cast<int>(want);
        std::memset(c.pcm.data(), 0, std::size_t(decoded) * channels * sizeof(float));
    }
    const std::uint32_t first = p.first_frame < std::uint32_t(decoded) ? p.first_frame : std::uint32_t(decoded);
    std::uint32_t frames = std::uint32_t(decoded) - first;
    if (frames > p.frame_count) frames = p.frame_count;
    if (frames > p.output_length / (4 * channels)) frames = p.output_length / (4 * channels);
    const float* kept = c.pcm.data() + std::size_t(first) * channels;
    auto* out = reinterpret_cast<float*>(p.output);
    if ((c.options & kDeinterleavedOutput) && channels == 2) {
        for (std::uint32_t i = 0; i < frames; ++i) {
            out[i] = kept[2 * i];
            out[frames + i] = kept[2 * i + 1];
        }
    } else {
        std::memcpy(out, kept, std::size_t(frames) * channels * sizeof(float));
    }
    r.frames = frames;
    r.output_length = frames * channels * 4;
    c.frames += frames;
}

HRESULT WINAPI XApuEnqueueCommand(Connection* c, const CommandId* command, std::uint32_t* total) {
    note("XApuEnqueueCommand");
    pl6::wait_hold::audio_gate();  // PROJECTL6_WAIT_HOLD: before the connection's lock
    if (!c || !command) return E_INVALIDARG;
    CommandId id;
    std::memcpy(&id, command, sizeof id);
    const std::lock_guard lock(c->mutex);
    const std::uint64_t n = c->kinds[id.kind < 8 ? id.kind : 0]++;
    if (n < 2 || (id.kind != kProcess && n < 8))
        std::fprintf(stderr, "[rt] audio: XApuEnqueueCommand kind %u stream %u (#%llu of the kind) from title+0x%llx\n",
                     id.kind, id.stream, static_cast<unsigned long long>(n + 1),
                     static_cast<unsigned long long>(title_offset(_ReturnAddress())));
    if (id.stream >= c->streams.size()) return kInvalidStream;
    if (!progress_enabled()) return S_OK;
    if (c->queued[id.stream] >= c->per_stream) return kQueueFull;
    ApuResult r{};
    r.id = id;
    r.pitch = 1.0f;
    r.error = S_OK;
    auto& stream = c->streams[id.stream];
    switch (id.kind) {
    case kActivate: {
        Activate a;
        std::memcpy(&a, command, sizeof a);
        if (stream) {
            r.error = kAlreadyActive;
        } else if (a.channels < 1 || a.channels > 2) {
            r.error = E_INVALIDARG;
        } else {
            auto s = std::make_unique<OpusStream>();
            s->channels = a.channels;
#if defined(PROJECTL6_HAVE_OPUS)
            int err = 0;
            s->decoder = opus_decoder_create(48000, static_cast<int>(a.channels), &err);
            if (!s->decoder) r.error = E_OUTOFMEMORY;
#endif
            if (r.error == S_OK) stream = std::move(s);
        }
        break;
    }
    case kDeactivate:
        stream.reset();
        break;
    case kReset:
#if defined(PROJECTL6_HAVE_OPUS)
        if (stream && stream->decoder) opus_decoder_ctl(stream->decoder, OPUS_RESET_STATE);
#endif
        break;
    case kNotify:
        break;
    case kProcess: {
        Process p;
        std::memcpy(&p, command, sizeof p);
        if (stream) process(*c, *stream, p, r);
        else r.error = kInvalidStream;
        break;
    }
    default:
        return kInvalidCommand;
    }
    if (r.error != S_OK && c->errors++ < 8)
        std::fprintf(stderr, "[rt] audio: XApu command kind %u stream %u failed: 0x%08lx\n", id.kind, id.stream,
                     static_cast<unsigned long>(r.error));
    ++c->queued[id.stream];
    ++c->commands;
    c->results.push_back(r);
    if (total) *total = c->commands;
    if ((id.options & kSignalOption) && c->event) SetEvent(c->event);
    return S_OK;
}

std::uint32_t WINAPI XApuGetResultCount(Connection* c, std::uint32_t* total) {
    pl6::wait_hold::audio_gate();
    if (!c) return 0;
    const std::lock_guard lock(c->mutex);
    ++c->polls;
    apu_summary(*c);
    if (total) *total = c->dequeued;
    return static_cast<std::uint32_t>(c->results.size());
}

HRESULT WINAPI XApuDequeueResult(Connection* c, ApuResult* out) {
    pl6::wait_hold::audio_gate();
    if (!c || !out) return E_INVALIDARG;
    const std::lock_guard lock(c->mutex);
    if (c->results.empty()) return kPendingResults;
    const ApuResult r = c->results.front();
    c->results.pop_front();
    if (r.id.stream < c->queued.size() && c->queued[r.id.stream]) --c->queued[r.id.stream];
    ++c->dequeued;
    std::memcpy(out, &r, sizeof r);
    return S_OK;
}

// ---- The audio DSP (chad) ------------------------------------------------------------------------------------------
// Activation hands back a status block {submitted, completed, reserved, result}; the title reads it one block later
// and counts a command not completed by then as an overrun. Each command completes when submitted; its output block
// (frames * channels floats) is silence, so reverb returns are dry.

#pragma pack(push, 1)
struct DspStreamDesc {
    std::uint32_t kind, options, frames, channels, ir_floats;
    const float* ir;
};
#pragma pack(pop)
struct DspStatus {
    volatile std::uint32_t submitted, completed, reserved;
    volatile HRESULT result;
};
struct DspCommand {
    float gains[2];
    const float* input;
    float* output;
    std::uint64_t reserved;
};
struct Dsp {
    std::uint32_t max_streams;
    std::atomic<std::uint32_t> active{0};
};
struct DspStream {
    Dsp* dsp;
    std::uint32_t frames, channels;
    DspStatus status{};
};

HRESULT WINAPI XDspConnectWithMaximumStreamLimit(void* base, std::uint32_t length, std::uint32_t ir_seconds,
                                                 std::uint32_t max_streams, std::uint32_t max_channels, Dsp** out) {
    note("XDspConnectWithMaximumStreamLimit");
    std::fprintf(stderr, "[rt] audio: DSP connect: %p 0x%x bytes, %u s impulse responses, %u streams, %u channels\n",
                 base, length, ir_seconds, max_streams, max_channels);
    if (!out) return E_POINTER;
    *out = new Dsp{max_streams};
    return S_OK;
}

HRESULT WINAPI XDspDisconnect(Dsp*) { return S_OK; }  // kept: streams may outlive it in the title's shut-down order

HRESULT WINAPI XDspActivate(Dsp* dsp, const DspStreamDesc* desc, const DspStatus** status, DspStream** stream) {
    if (!status || !stream) return E_POINTER;
    if (!dsp || !desc) return E_INVALIDARG;
    DspStreamDesc d;
    std::memcpy(&d, desc, sizeof d);
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1) < 8)
        std::fprintf(stderr, "[rt] audio: DSP stream: kind %u options 0x%x, %u frames, %u channels, %u IR floats\n",
                     d.kind, d.options, d.frames, d.channels, d.ir_floats);
    if (d.channels < 1 || d.channels > 2 || !d.frames || d.frames > 0x800) return E_INVALIDARG;
    if (dsp->max_streams && dsp->active.fetch_add(1) >= dsp->max_streams) {
        dsp->active.fetch_sub(1);
        return E_OUTOFMEMORY;
    }
    auto* s = new DspStream{dsp, d.frames, d.channels};
    *status = &s->status;
    *stream = s;
    return S_OK;
}

HRESULT WINAPI XDspDeactivate(DspStream* s) {
    if (!s) return E_INVALIDARG;
    if (s->dsp->max_streams) s->dsp->active.fetch_sub(1);
    delete s;
    return S_OK;
}

HRESULT WINAPI XDspSubmitCommand(DspStream* s, const DspCommand* command, std::uint32_t* ticket) {
    pl6::wait_hold::audio_gate();
    if (!s || !command) return E_INVALIDARG;
    g_dsp_submits.fetch_add(1, std::memory_order_relaxed);
    if (command->output) std::memset(command->output, 0, std::size_t(s->frames) * s->channels * sizeof(float));
    const std::uint32_t next = s->status.submitted + 1;
    s->status.submitted = next;
    s->status.result = S_OK;
    s->status.completed = next;
    if (ticket) *ticket = next;
    return S_OK;
}

#define ENTRY(dll, fn) {dll, #fn, reinterpret_cast<void*>(&fn)}
SHIM_TABLE(audio_hal,
    ENTRY("acphal.dll", AcpHalCreate),
    ENTRY("acphal.dll", AcpHalAllocateShapeContexts),
    ENTRY("acphal.dll", AcpHalReleaseShapeContexts),
    ENTRY("acphal.dll", ApuCreateHeap),
    ENTRY("acphal.dll", ApuAlloc),
    ENTRY("acphal.dll", ApuFree),
    ENTRY("acphal.dll", ApuIsVirtualAddressValid),
    ENTRY("acphal.dll", ApuMapVirtualAddress),
    ENTRY("acphal.dll", ApuMapApuAddress),
    ENTRY("xapu.dll", XApuConnect),
    ENTRY("xapu.dll", XApuDisconnect),
    ENTRY("xapu.dll", XApuEnqueueCommand),
    ENTRY("xapu.dll", XApuGetResultCount),
    ENTRY("xapu.dll", XApuDequeueResult),
    ENTRY("chad.dll", XDspConnectWithMaximumStreamLimit),
    ENTRY("chad.dll", XDspActivate),
    ENTRY("chad.dll", XDspSubmitCommand),
    ENTRY("chad.dll", XDspDeactivate),
    ENTRY("chad.dll", XDspDisconnect));
#undef ENTRY

}  // namespace
}  // namespace rt::audio_hal

// Checks the registered xapu.dll shim as the title drives it (xbox/audio_hal.cpp): connect with an input, an
// output {memory, event} and a handle; activate a stereo stream; decode a real Opus packet (a 440 Hz tone encoded here
// with libopus) into the connection memory; dequeue one result per command in command order; a full per-stream queue;
// a process on a stream never activated fails in its result. Also chad.dll's status block after a submit.
#include <windows.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <opus.h>

#include "../loader/shims.h"

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

template <class F>
F get(const char* dll, const char* name) {
    return reinterpret_cast<F>(rt::shims::find(dll, name));
}

#pragma pack(push, 1)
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
struct Result {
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
static_assert(sizeof(Result) == 0x50);

}  // namespace

int main() {
    using Connect = HRESULT(WINAPI*)(const void*, void*, void**);
    using Enqueue = HRESULT(WINAPI*)(void*, const void*, std::uint32_t*);
    using Count = std::uint32_t(WINAPI*)(void*, std::uint32_t*);
    using Dequeue = HRESULT(WINAPI*)(void*, Result*);
    const auto connect = get<Connect>("xapu.dll", "XApuConnect");
    const auto enqueue = get<Enqueue>("xapu.dll", "XApuEnqueueCommand");
    const auto count = get<Count>("xapu.dll", "XApuGetResultCount");
    const auto dequeue = get<Dequeue>("xapu.dll", "XApuDequeueResult");
    check(connect && enqueue && count && dequeue, "xapu.dll exports are registered");
    if (!connect || !enqueue || !count || !dequeue) return 1;

    // As the title connects: process 1, 256 streams, two commands each, 0x104000 bytes.
    const std::uint32_t input[6] = {1, 256, 2, 0x104000, 0, 1};
    struct {
        std::uint8_t* memory;
        HANDLE event;
    } output{};
    void* handle = nullptr;
    check(connect(input, &output, &handle) == S_OK && handle && output.memory, "connect gives memory and a handle");
    check(input[0] == 1 && input[1] == 256, "connect leaves the input alone");

    Activate activate{{1, 3, 7, 0, 0x1234}, 2, 0, nullptr, 1.0f, 0, nullptr};
    check(enqueue(handle, &activate, nullptr) == S_OK, "activate is queued");

    std::vector<float> tone(960 * 2);
    for (int i = 0; i < 960; ++i)
        tone[2 * i] = tone[2 * i + 1] = 0.5f * std::sin(float(i) * 440.0f * 6.2831853f / 48000.0f);
    int err = 0;
    OpusEncoder* encoder = opus_encoder_create(48000, 2, OPUS_APPLICATION_AUDIO, &err);
    // Four consecutive packets of the tone: the decoder reaches full level after its start-up (pre-skip).
    std::uint8_t packets[4][1500];
    opus_int32 sizes[4] = {};
    for (int k = 0; k < 4; ++k) sizes[k] = opus_encode_float(encoder, tone.data(), 960, packets[k], sizeof packets[k]);
    opus_encoder_destroy(encoder);
    const opus_int32 n = sizes[0];
    check(sizes[0] > 0 && sizes[3] > 0, "libopus encodes the test packets");
    std::memcpy(output.memory, packets[0], std::size_t(n));

    std::uint8_t* out = output.memory + 0x14000;
    Process process{{3, 3, 8, 0, 0x5678}, 0.0f, 1.0f, 0, 960, std::uint32_t(n), output.memory, 0xf00 * 2, out};
    std::uint32_t total = 0;
    check(enqueue(handle, &process, &total) == S_OK && total == 2, "process is queued (2 commands)");
    check(enqueue(handle, &process, &total) == static_cast<HRESULT>(0x8AC81000u), "a third command: queue full");
    check(count(handle, nullptr) == 2, "two results ready");

    Result r{};
    check(dequeue(handle, &r) == S_OK && r.id.kind == 1 && r.error == S_OK && r.id.context == 0x1234,
          "first result: the activate, in order");
    std::memset(&r, 0, sizeof r);
    check(dequeue(handle, &r) == S_OK && r.id.kind == 3 && r.error == S_OK && r.frames == 960 &&
              r.output_length == 960 * 8 && r.output == out,
          "second result: 960 stereo float frames");
    for (int k = 1; k < 4; ++k) {  // the rest of the stream, one command at a time
        std::memcpy(output.memory, packets[k], std::size_t(sizes[k]));
        Process next = process;
        next.input_length = std::uint32_t(sizes[k]);
        check(enqueue(handle, &next, nullptr) == S_OK && dequeue(handle, &r) == S_OK && r.frames == 960,
              "next packet decodes");
    }
    double energy = 0;
    const auto* pcm = reinterpret_cast<const float*>(out);
    for (int i = 0; i < 1920; ++i) energy += double(pcm[i]) * pcm[i];
    energy /= 1920;
    std::printf("decoded energy %.4f (a 0.5 sine: 0.125)\n", energy);
    check(energy > 0.05, "the decoded stream holds the tone");
    check(dequeue(handle, &r) == static_cast<HRESULT>(0x8AC81001u), "no more results");
    std::uint32_t dequeued = 0;
    check(count(handle, &dequeued) == 0 && dequeued == 5, "five results dequeued");

    Process stray = process;
    stray.id.stream = 4;
    check(enqueue(handle, &stray, nullptr) == S_OK && dequeue(handle, &r) == S_OK &&
              r.error == static_cast<HRESULT>(0x8AC81003u),
          "a process on a stream never activated fails in its result");

    // chad.dll: a submit completes at once in the status block.
    using DspConnect = HRESULT(WINAPI*)(void*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, void**);
    using DspActivate = HRESULT(WINAPI*)(void*, const void*, const std::uint32_t**, void**);
    using DspSubmit = HRESULT(WINAPI*)(void*, const void*, std::uint32_t*);
    const auto dsp_connect = get<DspConnect>("chad.dll", "XDspConnectWithMaximumStreamLimit");
    const auto dsp_activate = get<DspActivate>("chad.dll", "XDspActivate");
    const auto dsp_submit = get<DspSubmit>("chad.dll", "XDspSubmitCommand");
    std::vector<std::uint8_t> base(0x100000);
    void* dsp = nullptr;
    check(dsp_connect && dsp_connect(base.data(), 0x100000, 4, 8, 2, &dsp) == S_OK && dsp, "DSP connects");
#pragma pack(push, 1)
    struct {
        std::uint32_t kind, options, frames, channels, ir_floats;
        const float* ir;
    } desc{1, 0, 0x400, 2, 0, nullptr};
#pragma pack(pop)
    const std::uint32_t* status = nullptr;
    void* stream = nullptr;
    check(dsp_activate(dsp, &desc, &status, &stream) == S_OK && status && stream, "DSP stream activates");
    std::vector<float> block(0x400 * 2, 1.0f);
    struct {
        float gains[2];
        const float* input;
        float* output;
        std::uint64_t reserved;
    } command{{1, 1}, block.data(), block.data(), 0};
    std::uint32_t ticket = 0;
    check(dsp_submit(stream, &command, &ticket) == S_OK && ticket == 1 && status[1] == 1 && status[3] == 0 &&
              block[0] == 0.0f && block[0x7ff] == 0.0f,
          "DSP submit: ticket 1 completed with S_OK, output silence");

    std::printf("%s\n", failures ? "audio_hal_test: FAILED" : "audio_hal_test: all passed");
    return failures ? 1 : 0;
}

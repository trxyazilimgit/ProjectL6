// Native BCPack decoder (runtime/xbox/bcpack/bcpack.h) against the Python reference decoder (tools/bcpack.py).
//
// Always: the synthetic vectors of bcpack_vectors.inc (tests/gen_bcpack_cpp_vectors.py: test-encoder streams on
// seeded random symbols, no game data) must give the Python status, message and output bytes, decoded once on one
// thread and then again from 8 threads at once with one shared History.
//
// Opt-in corpus: `bcpack_test <corpus folder>` or PROJECTL6_BCPACK_CORPUS=<folder> also decodes every captured request
// in that folder (*.bcpk, written by the runtime with PROJECTL6_BCPACK_DUMP or by tools/bcpack_corpus.py) and compares
// it with the Python answer next to it (*.ref, tools/bcpack_corpus.py reference), with the runtime service's options
// (provisional entries allowed, best-effort budget 0.5, the history tables for BC6H/BC7). It prints the per-request
// and total decode times of both. A missing folder skips this part. Options after the folder:
//   --verbose     one line per request
//   --native      write each native output as <name>.native next to the request (for tools/bcpack_corpus.py dds)
// The corpus is game data: keep it outside the repository.

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "../xbox/bcpack/bcpack.h"

namespace {

struct Vector {
    const char* name;
    const char* hex;
    std::size_t size;
    unsigned codec;
    std::size_t out_size;
    bool provisional;
    double fraction;
    bool history;
    const char* status;
    const char* message;
    std::size_t out_length;
    std::uint64_t out_hash;
};

#include "bcpack_vectors.inc"

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& data) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (const std::uint8_t b : data) h = (h ^ b) * 0x100000001b3ull;
    return h;
}

std::vector<std::uint8_t> from_hex(const char* hex, std::size_t n) {
    std::vector<std::uint8_t> out(n);
    const auto nib = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::uint8_t>(nib(hex[2 * i]) * 16 + nib(hex[2 * i + 1]));
    return out;
}

using pl6::bcpack::History;
using pl6::bcpack::Options;
using pl6::bcpack::Result;

std::string check_vector(const Vector& v, const std::vector<std::uint8_t>& raw, const History* history) {
    Options o;
    o.allow_provisional = v.provisional;
    o.best_effort_fraction = v.fraction;
    o.history = v.history ? history : nullptr;
    std::vector<std::uint8_t> out;
    const Result r = pl6::bcpack::decode(raw.data(), raw.size(), v.codec, v.out_size, o, out);
    const std::string status = pl6::bcpack::status_name(r.status);
    if (status != v.status) return "status " + status + " (" + r.message + "), Python " + v.status + " (" + v.message + ")";
    if (r.message != v.message) return "message \"" + r.message + "\", Python \"" + v.message + "\"";
    if (r.status == pl6::bcpack::Status::ok && (out.size() != v.out_length || fnv1a64(out) != v.out_hash))
        return "output differs (" + std::to_string(out.size()) + " bytes)";
    return {};
}

std::string env(const char* name) {
    char* value = nullptr;
    std::size_t len = 0;
    std::string s;
    if (pl6_env::dupenv_s(&value, &len, name) == 0 && value) s = value;
    std::free(value);
    return s;
}

int synthetic() {
    // The synthetic history goes through a file, as the runtime loads it.
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "pl6_bcpack_test_history.json";
    {
        std::ofstream out(file, std::ios::binary);
        for (const char* piece : kSyntheticHistoryJson) out << piece;
    }
    std::string error;
    const auto history = pl6::bcpack::load_history(file.string(), error);
    std::filesystem::remove(file);
    if (!history || !history->has_bc7 || !history->has_bc6h) {
        std::printf("FAIL: synthetic history did not load: %s\n", error.c_str());
        return 1;
    }
    std::vector<std::vector<std::uint8_t>> raws;
    for (const Vector& v : kVectors) raws.push_back(from_hex(v.hex, v.size));

    int failures = 0;
    for (std::size_t i = 0; i < std::size(kVectors); ++i) {
        const std::string why = check_vector(kVectors[i], raws[i], history.get());
        if (!why.empty()) {
            std::printf("FAIL %s: %s\n", kVectors[i].name, why.c_str());
            ++failures;
        }
    }
    // The same vectors from 8 threads at once, 20 rounds each, one shared History.
    std::atomic<int> threaded{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            for (int round = 0; round < 20; ++round)
                for (std::size_t k = 0; k < std::size(kVectors); ++k) {
                    const std::size_t i = (k + static_cast<std::size_t>(t) * 7) % std::size(kVectors);
                    if (!check_vector(kVectors[i], raws[i], history.get()).empty()) threaded.fetch_add(1);
                }
        });
    for (std::thread& t : threads) t.join();
    if (threaded) std::printf("FAIL: %d threaded decodes differ\n", threaded.load());

    // A missing history file is an error, a folder without tables is not.
    if (pl6::bcpack::load_history((std::filesystem::temp_directory_path() / "no_such_bcpack_history.json").string(),
                                      error)) {
        std::printf("FAIL: a missing history file loaded\n");
        ++failures;
    }
    std::printf("%zu synthetic vectors: %d differ from tools/bcpack.py\n", std::size(kVectors), failures);
    return failures || threaded ? 1 : 0;
}

// ---- corpus ---------------------------------------------------------------------------------------------------

struct Request {
    std::filesystem::path path;
    unsigned codec = 0;
    std::uint32_t out_size = 0;
    std::vector<std::uint8_t> source;
    bool has_ref = false;
    std::uint32_t ref_status = 0;  // 0 ok, 1 BcpackError, 2 BcpackProvisionalError, 3 BcpackUnsupportedCodec, 4 other
    std::uint32_t ref_micros = 0;
    std::string ref_message;
    std::vector<std::uint8_t> ref_out;
};

bool read_file(const std::filesystem::path& p, std::vector<std::uint8_t>& data) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    data.assign(std::istreambuf_iterator<char>(in), {});
    return true;
}

std::uint32_t u32(const std::vector<std::uint8_t>& d, std::size_t at) {
    return d[at] | (d[at + 1] << 8) | (d[at + 2] << 16) | (std::uint32_t(d[at + 3]) << 24);
}

bool load_request(const std::filesystem::path& p, Request& r) {
    std::vector<std::uint8_t> d;
    if (!read_file(p, d) || d.size() < 20 || std::memcmp(d.data(), "BCPK", 4) != 0 || u32(d, 4) != 1) return false;
    r.path = p;
    r.codec = u32(d, 8);
    r.out_size = u32(d, 12);
    const std::uint32_t n = u32(d, 16);
    if (d.size() != 20 + std::size_t{n}) return false;
    r.source.assign(d.begin() + 20, d.end());
    std::filesystem::path ref = p;
    ref.replace_extension(".ref");
    std::vector<std::uint8_t> f;
    if (read_file(ref, f) && f.size() >= 24 && std::memcmp(f.data(), "BCPR", 4) == 0 && u32(f, 4) == 1) {
        r.ref_status = u32(f, 8);
        r.ref_micros = u32(f, 12);
        const std::uint32_t mlen = u32(f, 16);
        if (f.size() >= 24 + std::size_t{mlen}) {
            r.ref_message.assign(f.begin() + 20, f.begin() + 20 + mlen);
            const std::uint32_t olen = u32(f, 20 + mlen);
            if (f.size() == 24 + std::size_t{mlen} + olen) {
                r.ref_out.assign(f.begin() + 24 + mlen, f.end());
                r.has_ref = true;
            }
        }
    }
    return true;
}

std::uint32_t status_code(pl6::bcpack::Status s) {
    switch (s) {
        case pl6::bcpack::Status::ok: return 0;
        case pl6::bcpack::Status::error: return 1;
        case pl6::bcpack::Status::provisional: return 2;
        case pl6::bcpack::Status::unsupported: return 3;
    }
    return 4;
}

int corpus(const std::filesystem::path& dir, bool verbose, bool write_native) {
    std::vector<Request> requests;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec))
        if (entry.path().extension() == ".bcpk") {
            Request r;
            if (load_request(entry.path(), r)) requests.push_back(std::move(r));
            else std::printf("skipped %s (not a version-1 .bcpk file)\n", entry.path().filename().string().c_str());
        }
    std::sort(requests.begin(), requests.end(), [](const Request& a, const Request& b) { return a.path < b.path; });
    if (requests.empty()) {
        std::printf("corpus %s: no requests\n", dir.string().c_str());
        return 0;
    }
    const std::string history_path = pl6::bcpack::find_history_path();
    std::shared_ptr<const History> history;
    if (!history_path.empty()) {
        std::string error;
        history = pl6::bcpack::load_history(history_path, error);
        if (!history) std::printf("history %s did not load: %s\n", history_path.c_str(), error.c_str());
    }
    std::printf("corpus %s: %zu requests, history %s\n", dir.string().c_str(), requests.size(),
                history ? history_path.c_str() : "(none)");
    const Options base = pl6::bcpack::service_options(history.get());

    std::size_t same = 0, differ = 0, no_ref = 0, decoded = 0;
    double native_s = 0, python_s = 0;
    std::uint64_t in_bytes = 0, out_bytes = 0;
    for (const Request& r : requests) {
        Options o = base;
        if (r.codec != 6 && r.codec != 7) o.history = nullptr;  // as tools/bcpack_pipe.py
        std::vector<std::uint8_t> out;
        const auto t0 = std::chrono::steady_clock::now();
        const Result res = pl6::bcpack::decode(r.source.data(), r.source.size(), r.codec, r.out_size, o, out);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        native_s += s;
        in_bytes += r.source.size();
        out_bytes += r.out_size;
        if (res.status == pl6::bcpack::Status::ok) ++decoded;
        if (write_native && res.status == pl6::bcpack::Status::ok) {
            std::filesystem::path n = r.path;
            n.replace_extension(".native");
            std::ofstream(n, std::ios::binary).write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
        }
        std::string verdict;
        if (!r.has_ref) {
            ++no_ref;
            verdict = "no Python answer";
        } else {
            python_s += r.ref_micros / 1e6;
            const bool ok_same = res.status == pl6::bcpack::Status::ok ? (r.ref_status == 0 && out == r.ref_out)
                                                                            : status_code(res.status) == r.ref_status;
            if (ok_same) ++same, verdict = "same";
            else ++differ, verdict = "DIFFERENT";
            if (!ok_same || verbose)
                if (!ok_same && r.ref_status != 0) verdict += " (Python: " + r.ref_message + ")";
        }
        if (verbose || verdict.rfind("DIFFERENT", 0) == 0)
            std::printf("  %s mode %u %zu -> %u: %s, native %.1f ms, Python %.1f ms: %s%s%s\n",
                        r.path.filename().string().c_str(), r.codec, r.source.size(), r.out_size,
                        res.status == pl6::bcpack::Status::ok ? "decoded" : "failed", s * 1e3, r.ref_micros / 1e3,
                        verdict.c_str(), res.message.empty() ? "" : "; native: ", res.message.c_str());
    }

    // The same corpus on 8 threads (the runtime decodes requests in parallel): wall time and agreement.
    std::atomic<std::size_t> next{0}, parallel_mismatch{0};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&] {
            for (std::size_t i; (i = next.fetch_add(1)) < requests.size();) {
                const Request& r = requests[i];
                Options o = base;
                if (r.codec != 6 && r.codec != 7) o.history = nullptr;
                std::vector<std::uint8_t> out;
                const Result res = pl6::bcpack::decode(r.source.data(), r.source.size(), r.codec, r.out_size, o, out);
                if (r.has_ref && (status_code(res.status) != r.ref_status || (r.ref_status == 0 && out != r.ref_out)))
                    parallel_mismatch.fetch_add(1);
            }
        });
    for (std::thread& t : threads) t.join();
    const double wall8 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("corpus: %zu requests (%.1f MB in, %.1f MB out), %zu decoded natively; vs Python: %zu identical, %zu "
                "different, %zu without an answer\n",
                requests.size(), in_bytes / 1e6, out_bytes / 1e6, decoded, same, differ, no_ref);
    std::printf("time: native %.3f s on one thread (%.2f ms per request), %.3f s on 8 threads; Python %.1f s "
                "(%.0f ms per request)%s\n",
                native_s, native_s * 1e3 / requests.size(), wall8, python_s,
                requests.size() > no_ref ? python_s * 1e3 / (requests.size() - no_ref) : 0.0,
                native_s > 0 && python_s > 0 ? (" = " + std::to_string(static_cast<long long>(python_s / native_s)) + "x").c_str() : "");
    if (parallel_mismatch) std::printf("FAIL: %zu requests differ when decoded on 8 threads\n", parallel_mismatch.load());
    return differ || parallel_mismatch ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    int rc = synthetic();
    std::string dir = argc > 1 && argv[1][0] != '-' ? argv[1] : env("PROJECTL6_BCPACK_CORPUS");
    bool verbose = false, native = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verbose") == 0) verbose = true;
        if (std::strcmp(argv[i], "--native") == 0) native = true;
    }
    if (!dir.empty()) {
        if (std::filesystem::is_directory(dir)) rc |= corpus(dir, verbose, native);
        else std::printf("corpus folder %s not found; skipped\n", dir.c_str());
    }
    std::puts(rc ? "bcpack_test: FAILED" : "bcpack_test: ok");
    return rc;
}

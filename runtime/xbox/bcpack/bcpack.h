#pragma once

// Native BCPack decoder: the Xbox Series DirectStorage texture codec (DSTORAGE_BCPACK_MODE 1, 3, 4, 5, 6, 7 = BC1,
// BC3, BC4, BC5, BC6H, BC7). A line-by-line port of tools/bcpack.py, the clean-room reference decoder from the
// earlier BCPack work (entropy layer: interleaved 12/16-lane 16-bit rANS with 8-byte/cycle prefetch scheduling and
// exponential frequency tables, after US patent 11,234,023; block rebuilders for the public BCn formats). Given the
// same input, codec, size, options and history tables it returns the same bytes, or fails with the same error kind
// (the message text matches too, except which bad BC7 signature pair is named first). runtime/test/bcpack_test.cpp
// checks synthetic streams, and with PROJECTL6_BCPACK_CORPUS it compares a folder of captured requests against the
// Python decoder's answers.
//
// The constant tables are generated from the Python ones (tools/bcpack_cpp_tables.py -> bcpack_tables.inc). BC6H
// and BC7 chunks that reference the built-in initial history also need the locally calibrated tables of
// tools/bcpack_history_calib.py (bc7.json / bc6h.json); they are not part of the repository, and load_history reads
// them. The BC1/BC3/BC4/BC5 built-in history is in the tables; external overrides for those codecs
// (bcpack_tables_bptc.load_bc_history) are not ported, as the runtime's DirectStorage service never passed them.
//
// Thread safety: decode() keeps no state between calls, and a loaded History is read-only, so any number of threads
// can decode at once with one shared History.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace pl6::bcpack {

// The Python exception a failure corresponds to (tools/bcpack.py).
enum class Status {
    ok,
    error,        // BcpackError: the stream fails structural, rANS or consistency validation
    provisional,  // BcpackProvisionalError: needs history entries that are unconfirmed, unknown, or over budget
    unsupported,  // BcpackUnsupportedCodec: no block rebuilder for this codec (BC2)
};

const char* status_name(Status status);  // "ok", "BcpackError", ...

// Calibrated BC6H / BC7 initial history (tools/bcpack_history_calib.py --out). An entry the file does not give
// keeps depth 0 (unknown), as in bcpack_tables_bptc.load_bc6h / load_bc7.
struct History {
    bool has_bc7 = false;
    bool has_bc6h = false;
    // BC7, flattened as in load_bc7: endpoints [subset 3][endpoint 2][channel 4], indices [set 2][pixel 16].
    std::int32_t bc7_endpoints[256][24] = {};  // left-aligned bytes, after the mid-range fill of partly known bits
    std::int32_t bc7_endpoint_bits[256][24] = {};
    std::int32_t bc7_endpoint_confirmed_bits[256][24] = {};
    std::int32_t bc7_indices[256][32] = {};
    std::int32_t bc7_index_bits[256][32] = {};
    std::int32_t bc7_index_confirmed_bits[256][32] = {};
    std::set<std::pair<int, int>> bc7_last_resort;  // (entry, sub * 8 + endpoint * 4 + channel)
    // BC6H: endpoints [channel 3][w, x, y, z], indices [pixel 16], classes (0 unknown .. 3 confirmed).
    std::int32_t bc6h_endpoints[256][3][4] = {};
    std::int32_t bc6h_indices[256][16] = {};
    std::int32_t bc6h_endpoint_class[256] = {};
    std::int32_t bc6h_index_class[256] = {};
    std::int32_t bc6h_endpoint_confirmed_bits[256][3][4] = {};
    std::int32_t bc6h_index_confirmed_bits[256][16] = {};
    std::string source;  // where it was read from
};

// Reads a history folder (bc7.json and/or bc6h.json in it) or one JSON file (with "bc7"/"bc6h" sections, or one
// codec's section at the top level), following bcpack_tables_bptc._read_history_section. A missing codec file is not
// an error (that codec keeps unknown entries). Returns null with `error` set when a file does not parse or a table
// has the wrong shape. `path` is UTF-8.
std::shared_ptr<const History> load_history(const std::string& path, std::string& error);

struct Options {
    bool allow_provisional = false;      // decode(..., allow_provisional=True)
    double best_effort_fraction = -1.0;  // bcpack.BEST_EFFORT_FRACTION; negative = None (the 1-in-1,024 budget)
    // The history tables (bcpack.decode's `history`), or null for None. Non-null also drops the "(pass --history
    // <path>)" hint from messages, as a path given to Python does even when it holds no table for the codec.
    const History* history = nullptr;
};

struct Result {
    Status status = Status::ok;
    std::string message;                  // "BcpackError: lane 3 (...)" as tools/bcpack_pipe.py reports it
    std::set<std::string> provisional;    // decode_with_info's provisional labels (allow_provisional only)
};

// Decodes one BCPack chunk of `out_size` bytes of BCn blocks. `out` is resized to out_size on success.
Result decode(const std::uint8_t* raw, std::size_t raw_size, unsigned codec, std::size_t out_size,
              const Options& options, std::vector<std::uint8_t>& out);

// The history location tools/bcpack_pipe.py uses: PROJECTL6_BCPACK_HISTORY when that path exists, else the first
// non-empty folder of %USERPROFILE%/Documents/ProjectL6/bcpack_history and .../ProjectL6/work/bcpack_history. Empty
// when there is none (UTF-8).
std::string find_history_path();

// The options of the runtime's DirectStorage service (tools/bcpack_pipe.py): provisional entries allowed, and a
// best-effort budget of half the chunk's blocks unless PROJECTL6_BCPACK_BEST_EFFORT=0. The service passes the history
// for BC6H and BC7 only.
Options service_options(const History* history);

// The entropy layer alone (bcpack.decode_lanes): one symbol list per lane and the bytes consumed. For tests.
Result decode_lanes(const std::uint8_t* raw, std::size_t raw_size, unsigned codec, std::size_t out_size,
                    std::vector<std::vector<std::uint16_t>>& lanes, std::size_t& used);

}  // namespace pl6::bcpack

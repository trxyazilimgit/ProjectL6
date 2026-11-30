#pragma once

// PROJECTL6_DUAL_SOURCE: a library pixel shader whose pipeline blends render target 0 with SRC1 factors (the console's
// CB_BLEND0_CONTROL 0xf1010f01: ONE + dst * SRC1_COLOR / SRC1_ALPHA, the tile-classified deferred lighting) exports
// its second colour as the second blend source of target 0, not as render target 1. The translated module declares
// that export as an Output with Location 1; Vulkan's second blend source is Location 0, Index 1. This edit moves the
// Location 1 output there: its Location decoration becomes 0 and an Index 1 decoration follows it. Plain word
// editing; nothing else changes. Returns the new words, or empty with `why` set (no Location 0 / 1 output pair, an
// Index or Component already present, several fragment entry points). `note` says whether the two outputs' types
// differ (D3D and Vulkan want the same type for both sources; the edit is made all the same).

#include <cstdint>
#include <string>
#include <vector>

namespace pl6 {

inline std::vector<std::uint32_t> dual_source_patch_fragment(const std::vector<std::uint32_t>& words,
                                                             std::string& why, std::string& note) {
    enum : std::uint32_t {
        op_entry_point = 15, op_type_int = 21, op_type_float = 22, op_type_vector = 23, op_type_pointer = 32,
        op_variable = 59, op_decorate = 71, op_function = 54, decoration_location = 30, decoration_component = 31,
        decoration_index = 32, storage_output = 3, model_fragment = 4,
    };
    note.clear();
    if (words.size() < 5 || words[0] != 0x07230203u) {
        why = "not a SPIR-V module";
        return {};
    }
    struct Var {
        std::uint32_t id = 0, type = 0;
    };
    std::vector<Var> outputs;
    std::vector<std::pair<std::uint32_t, std::size_t>> locations;  // var id, word index of the Location literal
    std::vector<std::uint32_t> indexed;
    std::vector<std::pair<std::uint32_t, std::size_t>> types;  // type id, word index of its instruction
    unsigned fragment_entries = 0;
    for (std::size_t at = 5; at < words.size();) {
        const std::uint32_t count = words[at] >> 16, op = words[at] & 0xffff;
        if (!count || at + count > words.size()) {
            why = "a malformed instruction";
            return {};
        }
        if (op == op_function) break;
        if (op == op_entry_point && count > 2 && words[at + 1] == model_fragment) ++fragment_entries;
        if (op == op_decorate && count == 4 && words[at + 2] == decoration_location)
            locations.push_back({words[at + 1], at + 3});
        if (op == op_decorate && count >= 3 &&
            (words[at + 2] == decoration_index || words[at + 2] == decoration_component))
            indexed.push_back(words[at + 1]);
        if ((op == op_type_vector || op == op_type_float || op == op_type_int || op == op_type_pointer) && count > 1)
            types.push_back({words[at + 1], at});
        if (op == op_variable && count >= 4 && words[at + 3] == storage_output) outputs.push_back({words[at + 2], words[at + 1]});
        at += count;
    }
    if (fragment_entries != 1) {
        why = fragment_entries ? "more than one fragment entry point" : "no fragment entry point";
        return {};
    }
    const auto output = [&](std::uint32_t id) -> const Var* {
        for (const Var& v : outputs)
            if (v.id == id) return &v;
        return nullptr;
    };
    const Var* zero = nullptr;
    const Var* one = nullptr;
    std::size_t one_at = 0;
    for (const auto& [id, at] : locations) {
        const Var* v = output(id);
        if (!v) continue;
        if (words[at] == 0) zero = v;
        if (words[at] == 1) {
            one = v;
            one_at = at;
        }
    }
    if (!zero || !one) {
        why = !zero ? "no colour output at Location 0" : "no colour output at Location 1 (the second source)";
        return {};
    }
    for (std::uint32_t id : indexed)
        if (id == zero->id || id == one->id) {
            why = "an output already has an Index or Component decoration";
            return {};
        }
    // The pointee types: the same id, or vectors of the same component type and count.
    const auto pointee = [&](std::uint32_t pointer) -> std::uint32_t {
        for (const auto& [id, at] : types)
            if (id == pointer && (words[at] & 0xffff) == op_type_pointer && (words[at] >> 16) == 4) return words[at + 3];
        return 0;
    };
    const auto shape = [&](std::uint32_t type) -> std::string {
        for (const auto& [id, at] : types) {
            if (id != type) continue;
            const std::uint32_t op = words[at] & 0xffff;
            if (op == op_type_vector) return "vec" + std::to_string(words[at + 3]) + "<" + std::to_string(words[at + 2]) + ">";
            return "scalar<" + std::to_string(type) + ">";
        }
        return "?";
    };
    const std::uint32_t t0 = pointee(zero->type), t1 = pointee(one->type);
    if (t0 != t1) {
        const std::string s0 = shape(t0), s1 = shape(t1);
        if (s0 != s1) note = "the two outputs differ in type: Location 0 " + s0 + ", Location 1 " + s1;
    }
    std::vector<std::uint32_t> out;
    out.reserve(words.size() + 4);
    out.insert(out.end(), words.begin(), words.begin() + std::ptrdiff_t(one_at + 1));
    out[one_at] = 0;  // Location 1 -> 0
    out.push_back((4u << 16) | op_decorate);
    out.push_back(one->id);
    out.push_back(decoration_index);
    out.push_back(1);
    out.insert(out.end(), words.begin() + std::ptrdiff_t(one_at + 1), words.end());
    return out;
}

}  // namespace pl6

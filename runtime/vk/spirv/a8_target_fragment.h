#pragma once

// A8_UNORM render targets are stored as R8_UNORM images (Vulkan has no A8 colour attachment everywhere), so the value
// the image keeps is the fragment output's first component. D3D stores the shader's .w in an A8 target. This edit
// makes a pixel shader deliver .w in .x for the outputs whose Location is an A8 target: at each return of the entry
// point the output vector is loaded and stored back as (.w, .y, .z, .w). The alpha stays .w, so SRC_ALPHA blend
// factors and alpha-to-coverage read what they read before.
//
// Plain word editing on the parsed module (spirv24 in depth24_fragment.h); no globals are added.

#include <cstdint>
#include <string>
#include <vector>

#include "depth24_fragment.h"

namespace pl6 {

// `locations` has bit i set for each colour output Location i whose target is A8. Returns the new words, or an empty
// vector with `why` set when nothing could be edited (no matching four-component float output, several fragment
// entry points, ...). `patched` receives the bits of the locations actually edited.
inline std::vector<std::uint32_t> a8_target_patch_fragment(const std::vector<std::uint32_t>& words,
                                                           std::uint32_t locations, std::uint32_t& patched,
                                                           std::string& why) {
    using namespace spirv24;
    enum : std::uint32_t {
        decoration_location = 30, decoration_component = 31, op_vector_shuffle = 79,
    };
    patched = 0;
    Module m;
    if (!m.parse(words, why)) return {};
    std::uint32_t entry = 0;
    for (const Inst& i : m.insts()) {
        if (opcode(i) == op_function) break;
        if (opcode(i) == op_entry_point && i.size() > 2 && i[1] == model_fragment) {
            if (entry) {
                why = "more than one fragment entry point";
                return {};
            }
            entry = i[2];
        }
    }
    if (!entry) {
        why = "no fragment entry point";
        return {};
    }

    // Declarations, looked up by result id.
    struct Out {
        std::uint32_t var, vec, location;
    };
    std::vector<Out> outs;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> location_of;  // var, location
    std::vector<std::uint32_t> has_component;
    for (const Inst& i : m.insts()) {
        if (opcode(i) == op_function) break;
        if (opcode(i) == op_decorate && i.size() == 4 && i[2] == decoration_location) location_of.push_back({i[1], i[3]});
        if (opcode(i) == op_decorate && i.size() >= 3 && i[2] == decoration_component) has_component.push_back(i[1]);
    }
    const auto find = [&](std::uint32_t id) -> const Inst* {
        for (const Inst& i : m.insts()) {
            if (opcode(i) == op_function) break;
            const std::uint32_t op = opcode(i);
            // Types carry their id in word 1; constants (43..52) and variables (59) in word 2. Other instructions
            // (OpName, OpDecorate, OpEntryPoint, ...) have no result id: their word 2 is a literal or an operand
            // that can equal `id` by chance, which made the lookup return a decoration instead of the variable.
            if (op >= op_type_void && op <= 39) {
                if (i.size() > 1 && i[1] == id) return &i;
            } else if (((op >= 43 && op <= 52) || op == op_variable) && i.size() > 2 && i[2] == id) {
                return &i;
            }
        }
        return nullptr;
    };
    for (const auto& [var, location] : location_of) {
        if (location >= 32 || !(locations >> location & 1u)) continue;
        bool component = false;
        for (std::uint32_t c : has_component) component |= c == var;
        if (component) {
            why = "an A8 output carries a Component decoration";
            continue;
        }
        const Inst* v = find(var);
        if (!v || opcode(*v) != op_variable || v->size() < 4 || (*v)[3] != storage_output) continue;
        const Inst* ptr = find((*v)[1]);
        if (!ptr || opcode(*ptr) != op_type_pointer || ptr->size() != 4) continue;
        const Inst* vec = find((*ptr)[3]);
        if (!vec || opcode(*vec) != op_type_vector || vec->size() != 4 || (*vec)[3] != 4) {
            why = "an A8 output is not a four-component vector";
            continue;
        }
        const Inst* scalar = find((*vec)[2]);
        if (!scalar || opcode(*scalar) != op_type_float) {
            why = "an A8 output is not a float vector";
            continue;
        }
        outs.push_back({var, (*vec)[1], location});
    }
    if (outs.empty()) {
        if (why.empty()) why = "no colour output decorated with an A8 target's location";
        return {};
    }
    for (const Out& o : outs) patched |= 1u << o.location;

    Patch p(m, entry);
    for (const Out& o : outs) p.ensure_interface(o.var);  // a load references it even if the shader never did
    p.apply({}, [](Patch& patch, void* c) {
        std::vector<Inst> code;
        for (const Out& o : *static_cast<std::vector<Out>*>(c)) {
            const std::uint32_t written = patch.emit(code, op_load, o.vec, {o.var});
            const std::uint32_t moved = patch.emit(code, op_vector_shuffle, o.vec, {written, written, 3, 1, 2, 3});
            code.push_back(make(op_store, {o.var, moved}));
        }
        return code;
    }, &outs, false);
    return m.words();
}

}  // namespace pl6

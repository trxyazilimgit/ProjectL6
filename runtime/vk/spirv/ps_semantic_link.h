#pragma once

// Link-time pixel shader input Locations by semantic (PROJECTL6_PS_SEMANTIC_LINK, on by default; =0 turns it off).
//
// The translator gives a pixel shader's `v_interp attr<n>` input Location n and a vertex shader's `exp param<p>`
// output Location p. On the console the driver links the two by semantic when the pipeline is made: PS attribute n
// reads the VS parameter that carries the same semantic. When a VS/PS pair orders its interpolants differently the
// identity link reads the wrong varying (PS_BlitCalibration with VS_Blit read COLOR as its TEXCOORD; the impostor
// PS_OctaOrtho / PS_OctaOrthoVSplit skip TEXCOORD1 that their VS exports first, so every input was off by one).
//
// What the semantics are read from (the bytecode the title passes to CreateGraphicsPipelineState):
//   - PS: the FSSM pixel-input table at 0x138 (tools/fssm_header.py): record n (8 bytes, kind 6) is `attr<n>`, its
//     byte 1 the ISG1 register it reads; the ISG1 elements on that register give the semantics.
//   - VS: the FSSM parameter-export table at 0x1DC: 6-byte records {6, OSG1 register, param, r3, r4, mode}, params
//     in order from 0 (on the 2,236 local VS blobs every table present has sequential params whose registers are
//     non-system OSG1 registers). mode != 0 (or r3 != 0) marks an f16-packed parameter holding more than the
//     register it names; such a parameter is never a remap target.
// An attribute links to the one VS parameter whose register carries every ISG1 element of the attribute's register
// (same semantic name and index, same first component). A pair is remapped only when every attribute links
// uniquely, the links are distinct and at least one differs from the identity; the PS's input `OpDecorate Location`
// literals are then rewritten in place (nothing else in the module changes: interpolation decorations stay on their
// variables). Anything unknown (no container or FSSM, no table, a system value, an f16-packed parameter, a
// Component decoration, a VS without an output at the target Location, a type mismatch) leaves the pair as
// translated. Identity links never touch the words.
//
// Pure C++20 stdlib.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace pl6::ps_link {

struct SigElement {
    std::string semantic;  // upper case
    std::uint32_t index = 0;
    std::uint32_t system_value = 0;
    std::uint32_t reg = 0;
    std::uint8_t mask = 0;
};

// The elements of a DXBC container's `tag` part (ISG1 / OSG1). `found` is false when the bytes are not a container
// or the part is missing or malformed.
inline std::vector<SigElement> signature(std::span<const std::uint8_t> c, const char (&tag)[5], bool& found) {
    found = false;
    std::vector<SigElement> out;
    const auto u32 = [](std::span<const std::uint8_t> d, std::size_t at) -> std::uint32_t {
        if (at + 4 > d.size()) return 0;
        std::uint32_t v;
        std::memcpy(&v, d.data() + at, 4);
        return v;
    };
    if (c.size() < 32 || std::memcmp(c.data(), "DXBC", 4) != 0) return out;
    const std::uint32_t parts = u32(c, 28);
    if (parts > (c.size() - 32) / 4) return out;
    for (std::uint32_t i = 0; i < parts; ++i) {
        const std::uint32_t at = u32(c, 32 + 4 * std::size_t(i));
        if (std::size_t(at) + 8 > c.size()) return out;
        const std::uint32_t size = u32(c, std::size_t(at) + 4);
        if (std::size_t(at) + 8 + size > c.size()) return out;
        if (std::memcmp(c.data() + at, tag, 4) != 0) continue;
        const auto d = c.subspan(std::size_t(at) + 8, size);
        const std::uint32_t count = u32(d, 0);
        if (d.size() < 8 || count > (d.size() - 8) / 32) return out;
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::size_t e = 8 + 32 * std::size_t(k);
            // stream, name offset, semantic index, system value, component type, register, mask, rw mask, ...
            const std::uint32_t name_at = u32(d, e + 4);
            if (name_at >= d.size()) return {};
            SigElement s;
            for (std::size_t n = name_at; n < d.size() && d[n]; ++n)
                s.semantic.push_back(char(std::toupper(static_cast<unsigned char>(d[n]))));
            s.index = u32(d, e + 8);
            s.system_value = u32(d, e + 12);
            s.reg = u32(d, e + 20);
            s.mask = d[e + 24];
            out.push_back(std::move(s));
        }
        found = true;
        return out;
    }
    return out;
}

inline bool is_fssm(std::span<const std::uint8_t> b) { return b.size() >= 0x140 && std::memcmp(b.data(), "FSSM", 4) == 0; }

struct PsRecord {
    std::uint32_t reg = 0;
    std::uint8_t flags = 0;
};
// FSSM pixel-input table (tools/fssm_header.py): record position = attr number.
inline std::vector<PsRecord> ps_records(std::span<const std::uint8_t> fssm) {
    std::vector<PsRecord> out;
    for (std::size_t off = 0x138; off + 8 <= fssm.size() && fssm[off] == 6; off += 8)
        out.push_back({fssm[off + 1], fssm[off + 7]});
    return out;
}

struct VsRecord {
    std::uint32_t reg = 0;
    bool packed = false;
};
// FSSM parameter-export table, indexed by param. `ok` is false when a record's param is out of order.
inline std::vector<VsRecord> vs_records(std::span<const std::uint8_t> fssm, bool& ok) {
    ok = true;
    std::vector<VsRecord> out;
    for (std::size_t off = 0x1dc; off + 6 <= fssm.size() && fssm[off] == 6; off += 6) {
        if (fssm[off + 2] != out.size()) {
            ok = false;
            return {};
        }
        out.push_back({fssm[off + 1], fssm[off + 3] != 0 || fssm[off + 4] != 0 || fssm[off + 5] != 0});
    }
    return out;
}

struct Plan {
    enum class Kind { identity, remap, unknown } kind = Kind::unknown;
    std::vector<std::uint32_t> location;  // attr n -> VS param (= Location)
    std::string why;                      // for unknown
};

inline std::uint32_t first_component(std::uint8_t mask) {
    for (std::uint32_t c = 0; c < 4; ++c)
        if (mask & (1u << c)) return c;
    return 4;
}

// How PS attribute n links to the VS parameters, from the two stages' bytecode and FSSM blobs.
inline Plan plan(std::span<const std::uint8_t> vs_bytecode, std::span<const std::uint8_t> vs_fssm,
                 std::span<const std::uint8_t> ps_bytecode, std::span<const std::uint8_t> ps_fssm) {
    Plan p;
    const auto unknown = [&](std::string why) {
        p.kind = Plan::Kind::unknown;
        p.location.clear();
        p.why = std::move(why);
        return p;
    };
    if (!is_fssm(ps_fssm)) return unknown("PS has no FSSM blob");
    const std::vector<PsRecord> ps = ps_records(ps_fssm);
    if (ps.empty()) {
        p.kind = Plan::Kind::identity;  // no interpolated inputs
        return p;
    }
    if (!is_fssm(vs_fssm)) return unknown("VS has no FSSM blob");
    bool found_osg = false, found_isg = false;
    const std::vector<SigElement> osg = signature(vs_bytecode, "OSG1", found_osg);
    const std::vector<SigElement> isg = signature(ps_bytecode, "ISG1", found_isg);
    if (!found_osg) return unknown("VS has no OSG1 signature");
    if (!found_isg) return unknown("PS has no ISG1 signature");
    bool vs_ok = false;
    const std::vector<VsRecord> vs = vs_records(vs_fssm, vs_ok);
    if (!vs_ok) return unknown("VS export table out of order");
    if (vs.empty()) return unknown("VS has no export table");
    using Key = std::tuple<std::string, std::uint32_t, std::uint32_t>;  // semantic, index, first component
    std::vector<std::set<Key>> vs_keys(vs.size());
    for (std::size_t k = 0; k < vs.size(); ++k) {
        bool any = false;
        for (const SigElement& e : osg) {
            if (e.reg != vs[k].reg) continue;
            if (e.system_value != 0) return unknown("VS param " + std::to_string(k) + " carries a system value");
            vs_keys[k].insert({e.semantic, e.index, first_component(e.mask)});
            any = true;
        }
        if (!any) return unknown("VS param " + std::to_string(k) + " has no OSG1 element");
    }
    p.location.resize(ps.size());
    std::set<std::uint32_t> used;
    bool identity = true;
    for (std::size_t n = 0; n < ps.size(); ++n) {
        std::vector<Key> want;
        for (const SigElement& e : isg) {
            if (e.reg != ps[n].reg) continue;
            if (e.system_value != 0) return unknown("PS attr " + std::to_string(n) + " reads a system value");
            want.push_back({e.semantic, e.index, first_component(e.mask)});
        }
        if (want.empty()) return unknown("PS attr " + std::to_string(n) + " has no ISG1 element");
        std::uint32_t match = 0, matches = 0;
        for (std::size_t k = 0; k < vs.size(); ++k) {
            if (std::all_of(want.begin(), want.end(), [&](const Key& key) { return vs_keys[k].count(key) != 0; })) {
                match = std::uint32_t(k);
                ++matches;
            }
        }
        if (matches != 1)
            return unknown("PS attr " + std::to_string(n) + " (" + std::get<0>(want[0]) +
                           std::to_string(std::get<1>(want[0])) + ") matches " + std::to_string(matches) +
                           " VS params");
        if (match != n && (vs[match].packed || (ps[n].flags & 0x10)))
            return unknown("PS attr " + std::to_string(n) + " links to an f16-packed parameter");
        if (!used.insert(match).second) return unknown("two PS attrs link to VS param " + std::to_string(match));
        p.location[n] = match;
        identity = identity && match == n;
    }
    p.kind = identity ? Plan::Kind::identity : Plan::Kind::remap;
    return p;
}

namespace detail {

enum : std::uint32_t {
    op_entry_point = 15, op_type_int = 21, op_type_float = 22, op_type_vector = 23, op_type_array = 28,
    op_type_pointer = 32, op_function = 54, op_variable = 59, op_decorate = 71, op_decoration_group = 73,
    decoration_location = 30, decoration_component = 31, storage_input = 1, storage_output = 3,
};

struct Interface {
    std::map<std::uint32_t, std::vector<std::size_t>> location_words;  // var -> word index of its Location literal
    std::map<std::uint32_t, std::uint32_t> location;                    // var -> Location
    std::set<std::uint32_t> component;                                  // vars with a Component decoration
    std::map<std::uint32_t, std::uint32_t> var_type;                    // var -> pointer type
    std::map<std::uint32_t, std::uint32_t> var_storage;
    std::map<std::uint32_t, std::vector<std::uint32_t>> types;          // type id -> its instruction words
    bool decoration_groups = false;
    std::uint32_t entry_points = 0;
};

inline bool scan(const std::vector<std::uint32_t>& w, Interface& out) {
    if (w.size() < 5 || w[0] != 0x07230203u) return false;
    for (std::size_t at = 5; at < w.size();) {
        const std::uint32_t count = w[at] >> 16, op = w[at] & 0xffffu;
        if (count == 0 || at + count > w.size()) return false;
        if (op == op_function) break;
        if (op == op_entry_point) ++out.entry_points;
        if (op == op_decoration_group) out.decoration_groups = true;
        if (op == op_decorate && count >= 4 && w[at + 2] == decoration_location) {
            out.location_words[w[at + 1]].push_back(at + 3);
            out.location[w[at + 1]] = w[at + 3];
        }
        if (op == op_decorate && count >= 3 && w[at + 2] == decoration_component) out.component.insert(w[at + 1]);
        if ((op == op_type_int || op == op_type_float || op == op_type_vector || op == op_type_array ||
             op == op_type_pointer) &&
            count >= 2)
            out.types[w[at + 1]].assign(w.begin() + std::ptrdiff_t(at), w.begin() + std::ptrdiff_t(at + count));
        if (op == op_variable && count >= 4) {
            out.var_type[w[at + 2]] = w[at + 1];
            out.var_storage[w[at + 2]] = w[at + 3];
        }
        at += count;
    }
    return true;
}

// {scalar opcode, width, signedness, component count} of a variable's pointee, arrays stripped (PerVertexKHR).
inline std::array<std::uint32_t, 4> shape(const Interface& m, std::uint32_t var) {
    const auto type = [&](std::uint32_t id) -> const std::vector<std::uint32_t>* {
        const auto it = m.types.find(id);
        return it == m.types.end() ? nullptr : &it->second;
    };
    const auto vt = m.var_type.find(var);
    if (vt == m.var_type.end()) return {};
    const std::vector<std::uint32_t>* t = type(vt->second);
    if (!t || (t->at(0) & 0xffffu) != op_type_pointer || t->size() < 4) return {};
    t = type((*t)[3]);
    while (t && (t->at(0) & 0xffffu) == op_type_array && t->size() >= 3) t = type((*t)[2]);
    std::uint32_t n = 1;
    if (t && (t->at(0) & 0xffffu) == op_type_vector && t->size() >= 4) {
        n = (*t)[3];
        t = type((*t)[2]);
    }
    if (!t) return {};
    const std::uint32_t op = t->at(0) & 0xffffu;
    if (op == op_type_float && t->size() >= 3) return {op, (*t)[2], 0, n};
    if (op == op_type_int && t->size() >= 4) return {op, (*t)[2], (*t)[3], n};
    return {};
}

}  // namespace detail

// Rewrites the PS input Location literals of `ps_words` by `p` (a remap plan), checked against the VS outputs of
// `vs_words`. Returns false with `why` set, `ps_words` untouched, when the edit cannot be made safely. `changed`
// receives the number of input variables whose Location changed.
inline bool apply(std::vector<std::uint32_t>& ps_words, const std::vector<std::uint32_t>& vs_words, const Plan& p,
                  std::uint32_t& changed, std::string& why) {
    using namespace detail;
    changed = 0;
    if (p.kind != Plan::Kind::remap) {
        why = "not a remap plan";
        return false;
    }
    Interface ps, vs;
    if (!scan(ps_words, ps) || !scan(vs_words, vs)) {
        why = "malformed SPIR-V";
        return false;
    }
    if (ps.entry_points != 1 || vs.entry_points != 1) {
        why = "more than one entry point";
        return false;
    }
    if (ps.decoration_groups) {
        why = "PS uses decoration groups";
        return false;
    }
    std::map<std::uint32_t, std::uint32_t> vs_by_location;  // VS output Location -> var
    for (const auto& [var, loc] : vs.location) {
        const auto s = vs.var_storage.find(var);
        if (s != vs.var_storage.end() && s->second == storage_output) {
            if (vs.component.count(var) || vs.location_words[var].size() != 1) {
                why = "VS output with a Component decoration";
                return false;
            }
            if (!vs_by_location.emplace(loc, var).second) {
                why = "two VS outputs share a Location";
                return false;
            }
        }
    }
    std::vector<std::pair<std::size_t, std::uint32_t>> edits;  // word index, new Location
    std::set<std::uint32_t> taken;
    for (const auto& [var, loc] : ps.location) {
        const auto s = ps.var_storage.find(var);
        if (s == ps.var_storage.end() || s->second != storage_input) continue;
        if (ps.component.count(var)) {
            why = "PS input with a Component decoration";
            return false;
        }
        if (loc >= p.location.size()) {
            why = "PS input Location " + std::to_string(loc) + " beyond its attribute table";
            return false;
        }
        const std::uint32_t to = p.location[loc];
        const auto out = vs_by_location.find(to);
        if (out == vs_by_location.end()) {
            why = "VS writes no output at Location " + std::to_string(to);
            return false;
        }
        const auto a = shape(ps, var), b = shape(vs, out->second);
        if (a[0] == 0 || a[0] != b[0] || a[1] != b[1] || a[2] != b[2] || b[3] < a[3]) {
            why = "PS input " + std::to_string(loc) + " and VS output " + std::to_string(to) + " differ in type";
            return false;
        }
        if (!taken.insert(to).second) {
            why = "two PS inputs at Location " + std::to_string(to);
            return false;
        }
        for (std::size_t at : ps.location_words[var]) edits.push_back({at, to});
        if (to != loc) ++changed;
    }
    for (const auto& [at, to] : edits) ps_words[at] = to;
    return true;
}

}  // namespace pl6::ps_link

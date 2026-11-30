#pragma once

// Rectangle lists (the console's primitive type 0x11, AMD's DI_PT_RECTLIST): each three vertices are three corners of
// an axis-aligned rectangle, and the hardware rasterizes the whole rectangle. Vulkan has no such primitive, so a draw
// with that topology runs its pipeline with a geometry stage built here: it takes the triangle, finds the corner
// opposite the longest edge in screen space (the right angle; the longest edge is the diagonal), and emits the
// rectangle as a two-triangle strip whose fourth vertex is the other two corners minus that one, for the position
// and every output the vertex shader writes (the parallelogram completion, as Xenia's rectangle-list geometry
// shader does). The strip keeps the triangle's own winding for its first half.
//
// Only vertex shaders whose outputs are Position plus Location-decorated float scalars or vectors are taken (the
// translator's form, tools/rdna2spirv.py); anything else (clip or cull distances, layer, blocks, Component
// decorations) leaves the draw a plain triangle list, as before.

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace pl6::rect_list {

struct Output {
    std::uint32_t location = 0;
    std::uint32_t components = 4;  // 1 (a float) to 4
};

// The vertex shader's user outputs in `outputs`; false when its interface is not one the geometry stage can copy.
inline bool vertex_outputs(const std::vector<std::uint32_t>& words, std::vector<Output>& outputs) {
    outputs.clear();
    if (words.size() < 5 || words[0] != 0x07230203) return false;
    std::map<std::uint32_t, std::uint32_t> floats;    // 32-bit float type id -> components (1 for the scalar)
    std::map<std::uint32_t, std::uint32_t> pointers;  // Output pointer type id -> pointee
    std::map<std::uint32_t, std::uint32_t> locations, builtins;
    std::set<std::uint32_t> components;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> variables;  // Output variable id, its pointer type
    bool member_builtin = false;
    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t count = words[i] >> 16, op = words[i] & 0xffff;
        if (!count || i + count > words.size()) return false;
        const std::uint32_t* a = &words[i + 1];
        switch (op) {
        case 22:  // OpTypeFloat
            if (count >= 3 && a[1] == 32) floats[a[0]] = 1;
            break;
        case 23:  // OpTypeVector
            if (count >= 4) {
                const auto it = floats.find(a[1]);
                if (it != floats.end() && it->second == 1 && a[2] >= 2 && a[2] <= 4) floats[a[0]] = a[2];
            }
            break;
        case 32:  // OpTypePointer
            if (count >= 4 && a[1] == 3) pointers[a[0]] = a[2];
            break;
        case 59:  // OpVariable
            if (count >= 4 && a[2] == 3) variables.emplace_back(a[1], a[0]);
            break;
        case 71:  // OpDecorate
            if (count >= 4 && a[1] == 30) locations[a[0]] = a[2];
            else if (count >= 4 && a[1] == 11) builtins[a[0]] = a[2];
            else if (count >= 3 && a[1] == 31) components.insert(a[0]);
            break;
        case 72:  // OpMemberDecorate
            if (count >= 4 && a[2] == 11) member_builtin = true;
            break;
        default: break;
        }
        i += count;
    }
    if (member_builtin) return false;
    bool position = false;
    std::set<std::uint32_t> used;
    for (const auto& [variable, pointer] : variables) {
        if (const auto b = builtins.find(variable); b != builtins.end()) {
            if (b->second != 0) return false;  // only Position
            position = true;
            continue;
        }
        const auto l = locations.find(variable);
        const auto p = pointers.find(pointer);
        if (l == locations.end() || p == pointers.end() || components.count(variable)) return false;
        const auto f = floats.find(p->second);
        if (f == floats.end() || !used.insert(l->second).second) return false;
        outputs.push_back({l->second, f->second});
    }
    return position;
}

// The geometry shader for a vertex shader with `outputs` (and Position).
inline std::vector<std::uint32_t> geometry_shader(const std::vector<Output>& outputs) {
    std::vector<std::uint32_t> head, decorations, globals, body;
    std::uint32_t next = 1;
    const auto id = [&] { return next++; };
    const auto op = [](std::vector<std::uint32_t>& to, std::uint32_t code, std::initializer_list<std::uint32_t> args) {
        to.push_back((std::uint32_t(args.size() + 1) << 16) | code);
        to.insert(to.end(), args);
    };

    const std::uint32_t t_void = id(), t_fn = id(), t_bool = id(), t_float = id(), t_uint = id();
    const std::uint32_t c_three = id();
    op(globals, 19, {t_void});
    op(globals, 33, {t_fn, t_void});
    op(globals, 20, {t_bool});
    op(globals, 22, {t_float, 32});
    op(globals, 21, {t_uint, 32, 0});
    op(globals, 43, {t_uint, c_three, 3});
    std::uint32_t index[3];
    for (std::uint32_t k = 0; k < 3; ++k) {
        index[k] = id();
        op(globals, 43, {t_uint, index[k], k});
    }
    // Per component count: the value type, its bool vector, the Input array and pointers.
    struct Types {
        std::uint32_t value = 0, bools = 0, array = 0, in_array = 0, in_value = 0, out_value = 0;
    };
    std::map<std::uint32_t, Types> types;
    const auto types_for = [&](std::uint32_t n) -> Types& {
        Types& t = types[n];
        if (t.value) return t;
        if (n == 1) {
            t.value = t_float;
            t.bools = t_bool;
        } else {
            t.value = id();
            op(globals, 23, {t.value, t_float, n});
            t.bools = id();
            op(globals, 23, {t.bools, t_bool, n});
        }
        t.array = id();
        op(globals, 28, {t.array, t.value, c_three});
        t.in_array = id();
        op(globals, 32, {t.in_array, 1, t.array});
        t.in_value = id();
        op(globals, 32, {t.in_value, 1, t.value});
        t.out_value = id();
        op(globals, 32, {t.out_value, 3, t.value});
        return t;
    };

    struct Attribute {
        std::uint32_t n, in, out;
    };
    std::vector<Attribute> attributes;  // [0] is Position
    attributes.push_back({4, id(), id()});
    for (const Output& o : outputs) attributes.push_back({o.components, id(), id()});
    for (const Attribute& a : attributes) {
        const Types& t = types_for(a.n);
        op(globals, 59, {t.in_array, a.in, 1});
        op(globals, 59, {t.out_value, a.out, 3});
    }
    op(decorations, 71, {attributes[0].in, 11, 0});
    op(decorations, 71, {attributes[0].out, 11, 0});
    for (std::size_t k = 0; k < outputs.size(); ++k) {
        op(decorations, 71, {attributes[k + 1].in, 30, outputs[k].location});
        op(decorations, 71, {attributes[k + 1].out, 30, outputs[k].location});
    }

    const std::uint32_t main = id(), label = id();
    op(body, 54, {t_void, main, 0, t_fn});
    op(body, 248, {label});
    // Every attribute's three values.
    std::vector<std::array<std::uint32_t, 3>> values(attributes.size());
    for (std::size_t k = 0; k < attributes.size(); ++k) {
        const Types& t = types[attributes[k].n];
        for (std::uint32_t v = 0; v < 3; ++v) {
            const std::uint32_t pointer = id(), value = id();
            op(body, 65, {t.in_value, pointer, attributes[k].in, index[v]});
            op(body, 61, {t.value, value, pointer});
            values[k][v] = value;
        }
    }
    // Screen-space corners and the squared edge lengths.
    std::uint32_t sx[3], sy[3];
    for (std::uint32_t v = 0; v < 3; ++v) {
        const std::uint32_t x = id(), y = id(), w = id();
        op(body, 81, {t_float, x, values[0][v], 0});
        op(body, 81, {t_float, y, values[0][v], 1});
        op(body, 81, {t_float, w, values[0][v], 3});
        sx[v] = id();
        sy[v] = id();
        op(body, 136, {t_float, sx[v], x, w});
        op(body, 136, {t_float, sy[v], y, w});
    }
    const auto edge = [&](std::uint32_t a, std::uint32_t b) {
        const std::uint32_t dx = id(), dy = id(), xx = id(), yy = id(), sum = id();
        op(body, 131, {t_float, dx, sx[a], sx[b]});
        op(body, 131, {t_float, dy, sy[a], sy[b]});
        op(body, 133, {t_float, xx, dx, dx});
        op(body, 133, {t_float, yy, dy, dy});
        op(body, 129, {t_float, sum, xx, yy});
        return sum;
    };
    const std::uint32_t e01 = edge(0, 1), e12 = edge(1, 2), e20 = edge(2, 0);
    // corner 0 when 1-2 is the longest edge, else corner 1 when 2-0 is, else corner 2.
    const std::uint32_t ge_a = id(), ge_b = id(), c0 = id(), ge_c = id(), not_c0 = id(), c1 = id();
    op(body, 190, {t_bool, ge_a, e12, e20});
    op(body, 190, {t_bool, ge_b, e12, e01});
    op(body, 167, {t_bool, c0, ge_a, ge_b});
    op(body, 190, {t_bool, ge_c, e20, e01});
    op(body, 168, {t_bool, not_c0, c0});
    op(body, 167, {t_bool, c1, not_c0, ge_c});
    std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> conditions;  // per component count
    const auto condition = [&](std::uint32_t n) {
        if (n == 1) return std::pair{c0, c1};
        auto it = conditions.find(n);
        if (it != conditions.end()) return it->second;
        const Types& t = types[n];
        const std::uint32_t b0 = id(), b1 = id();
        body.push_back((std::uint32_t(3 + n) << 16) | 80);  // OpCompositeConstruct
        body.insert(body.end(), {t.bools, b0});
        for (std::uint32_t k = 0; k < n; ++k) body.push_back(c0);
        body.push_back((std::uint32_t(3 + n) << 16) | 80);
        body.insert(body.end(), {t.bools, b1});
        for (std::uint32_t k = 0; k < n; ++k) body.push_back(c1);
        return conditions[n] = {b0, b1};
    };
    // The corner C, the two after it in the triangle's order (A, B) and the fourth corner D = A + B - C.
    std::vector<std::array<std::uint32_t, 4>> strip(attributes.size());
    for (std::size_t k = 0; k < attributes.size(); ++k) {
        const Types& t = types[attributes[k].n];
        const auto [b0, b1] = condition(attributes[k].n);
        const auto& x = values[k];
        const auto pick = [&](std::uint32_t if0, std::uint32_t if1, std::uint32_t if2) {
            const std::uint32_t inner = id(), outer = id();
            op(body, 169, {t.value, inner, b1, x[if1], x[if2]});
            op(body, 169, {t.value, outer, b0, x[if0], inner});
            return outer;
        };
        const std::uint32_t c = pick(0, 1, 2), a = pick(1, 2, 0), b = pick(2, 0, 1);
        const std::uint32_t sum = id(), d = id();
        op(body, 129, {t.value, sum, a, b});
        op(body, 131, {t.value, d, sum, c});
        strip[k] = {c, a, b, d};
    }
    for (std::uint32_t v = 0; v < 4; ++v) {
        for (std::size_t k = 0; k < attributes.size(); ++k) op(body, 62, {attributes[k].out, strip[k][v]});
        op(body, 218, {});  // OpEmitVertex
    }
    op(body, 219, {});  // OpEndPrimitive
    op(body, 253, {});  // OpReturn
    op(body, 56, {});   // OpFunctionEnd

    op(head, 17, {2});     // OpCapability Geometry
    op(head, 14, {0, 1});  // OpMemoryModel Logical GLSL450
    head.push_back((std::uint32_t(5 + 2 * attributes.size()) << 16) | 15);  // OpEntryPoint Geometry %main "main" ...
    head.insert(head.end(), {3, main, 0x6e69616d, 0});
    for (const Attribute& a : attributes) head.insert(head.end(), {a.in, a.out});
    op(head, 16, {main, 22});     // Triangles
    op(head, 16, {main, 0, 1});   // Invocations 1
    op(head, 16, {main, 29});     // OutputTriangleStrip
    op(head, 16, {main, 26, 4});  // OutputVertices 4

    std::vector<std::uint32_t> words{0x07230203, 0x00010000, 0, next, 0};
    words.insert(words.end(), head.begin(), head.end());
    words.insert(words.end(), decorations.begin(), decorations.end());
    words.insert(words.end(), globals.begin(), globals.end());
    words.insert(words.end(), body.begin(), body.end());
    return words;
}

}  // namespace pl6::rect_list

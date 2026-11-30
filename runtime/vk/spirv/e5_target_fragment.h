#pragma once

// PROJECTL6_E5_RENDER_TARGET: an R9G9B9E5_SHAREDEXP render target whose GPU has no E5B9G9R9 colour attachment is an R32_UINT
// image (texture_format, r9g9b9e5_as_r32_uint). This edit makes a pixel shader write that image's bits: the vec4
// output at each such Location becomes a Private variable (every access the shader makes keeps working), and a new
// uint Output at the same Location receives, at each return of the entry point, the RGB9E5 packing of the private
// value's .xyz (d3d12/model/rgb9e5.h has the same steps on the CPU, for clears). Blending is not possible on the packed bits;
// the pipeline refuses the edit when the target blends.
//
// Plain word editing on the parsed module (spirv24 in depth24_fragment.h).

#include <cstdint>
#include <string>
#include <vector>

#include "depth24_fragment.h"

namespace pl6 {

// `locations` has bit i set for each colour output Location i whose target is an R9G9B9E5 target stored as R32_UINT.
// Returns the new words, or an empty vector with `why` set when nothing could be edited. `patched` receives the bits
// of the locations actually edited.
inline std::vector<std::uint32_t> e5_target_patch_fragment(const std::vector<std::uint32_t>& words,
                                                           std::uint32_t locations, std::uint32_t& patched,
                                                           std::string& why) {
    using namespace spirv24;
    enum : std::uint32_t {
        decoration_location = 30, decoration_component = 31, decoration_index = 32, storage_private = 6,
        op_function_call = 57, op_copy_memory = 63, op_copy_memory_sized = 64, op_access_chain = 65,
        op_in_bounds_access_chain = 66, op_ptr_access_chain = 67, op_copy_object = 83, op_phi = 245,
        op_shift_right_logical = 194, op_bitwise_or = 197, op_decorate_id = 332,
        glsl_floor = 8, glsl_umax = 41, glsl_nmin = 79, glsl_nmax = 80,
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
    std::vector<Inst>& in = m.insts();
    std::size_t first_function = in.size();
    for (std::size_t k = 0; k < in.size(); ++k)
        if (opcode(in[k]) == op_function) {
            first_function = k;
            break;
        }
    const auto find = [&](std::uint32_t id) -> const Inst* {  // a type, constant or variable by result id
        for (std::size_t k = 0; k < first_function; ++k) {
            const Inst& i = in[k];
            const std::uint32_t op = opcode(i);
            if (op >= op_type_void && op <= 39) {
                if (i.size() > 1 && i[1] == id) return &i;
            } else if (((op >= 43 && op <= 52) || op == op_variable) && i.size() > 2 && i[2] == id) {
                return &i;
            }
        }
        return nullptr;
    };
    const auto find_type = [&](std::uint32_t op, std::uint32_t a, std::uint32_t b, bool two) -> std::uint32_t {
        for (std::size_t k = 0; k < first_function; ++k) {
            const Inst& i = in[k];
            if (opcode(i) == op && i.size() == (two ? 4u : 3u) && i[2] == a && (!two || i[3] == b)) return i[1];
        }
        return 0;
    };

    struct Out {
        std::uint32_t var, vec, location, out = 0;
    };
    std::vector<Out> outs;
    for (std::size_t k = 0; k < first_function; ++k) {
        const Inst& d = in[k];
        if (opcode(d) != op_decorate || d.size() != 4 || d[2] != decoration_location || d[3] >= 32 ||
            !(locations >> d[3] & 1u))
            continue;
        const std::uint32_t var = d[1];
        bool refused = false;
        for (std::size_t j = 0; j < first_function; ++j)
            if (opcode(in[j]) == op_decorate && in[j].size() >= 3 && in[j][1] == var &&
                (in[j][2] == decoration_component || in[j][2] == decoration_index))
                refused = true;
        if (refused) {
            why = "an E5 output carries a Component or Index decoration";
            continue;
        }
        const Inst* v = find(var);
        if (!v || opcode(*v) != op_variable || v->size() != 4 || (*v)[3] != storage_output) continue;
        const Inst* ptr = find((*v)[1]);
        if (!ptr || opcode(*ptr) != op_type_pointer || ptr->size() != 4) continue;
        const Inst* vec = find((*ptr)[3]);
        if (!vec || opcode(*vec) != op_type_vector || vec->size() != 4 || (*vec)[3] < 3) {
            why = "an E5 output is not a three- or four-component vector";
            continue;
        }
        const Inst* scalar = find((*vec)[2]);
        if (!scalar || opcode(*scalar) != op_type_float || scalar->size() != 3 || (*scalar)[2] != 32) {
            why = "an E5 output is not a 32-bit float vector";
            continue;
        }
        outs.push_back({var, (*vec)[1], d[3]});
    }
    if (outs.empty()) {
        if (why.empty()) why = "no colour output decorated with an E5 target's location";
        return {};
    }

    // Every pointer derived from an output (access chains, in program order: definitions dominate their uses), and
    // a refusal when one reaches an instruction that would need its storage class (a call, a copy, a phi, ...).
    std::vector<std::uint32_t> derived;
    for (const Out& o : outs) derived.push_back(o.var);
    const auto is_derived = [&](std::uint32_t id) {
        for (std::uint32_t d : derived)
            if (d == id) return true;
        return false;
    };
    std::vector<std::size_t> chains;  // indices of access chains to retype
    for (std::size_t k = first_function; k < in.size(); ++k) {
        const Inst& i = in[k];
        const std::uint32_t op = opcode(i);
        if ((op == op_access_chain || op == op_in_bounds_access_chain) && i.size() > 3 && is_derived(i[3])) {
            derived.push_back(i[2]);
            chains.push_back(k);
            continue;
        }
        if (op == op_function_call || op == op_copy_memory || op == op_copy_memory_sized || op == op_copy_object ||
            op == op_phi || op == op_ptr_access_chain || op == op_select || (op >= 227 && op <= 242)) {
            for (std::size_t w = 1; w < i.size(); ++w)
                if (is_derived(i[w])) {
                    why = "an E5 output's pointer is passed to an instruction other than a load, store or access chain";
                    return {};
                }
        }
    }

    // The types the edit needs, declared at the end of the global section (after anything they name); the edited
    // variables move there too. Pointer types may repeat in SPIR-V, other non-aggregate types may not.
    std::vector<Inst> added;
    std::uint32_t t_uint = find_type(op_type_int, 32, 0, true);
    if (!t_uint) {
        t_uint = m.fresh();
        added.push_back(make(op_type_int, {t_uint, 32, 0}));
    }
    const auto private_pointer = [&](std::uint32_t pointee) {
        std::uint32_t id = find_type(op_type_pointer, storage_private, pointee, true);
        for (const Inst& a : added)
            if (!id && opcode(a) == op_type_pointer && a[2] == storage_private && a[3] == pointee) id = a[1];
        if (!id) {
            id = m.fresh();
            added.push_back(make(op_type_pointer, {id, storage_private, pointee}));
        }
        return id;
    };
    std::uint32_t out_uint = find_type(op_type_pointer, storage_output, t_uint, true);
    if (!out_uint) {
        out_uint = m.fresh();
        added.push_back(make(op_type_pointer, {out_uint, storage_output, t_uint}));
    }
    for (std::size_t k : chains) {
        const Inst* ptr = find(in[k][1]);
        if (!ptr || opcode(*ptr) != op_type_pointer || ptr->size() != 4) {
            why = "an access chain into an E5 output has no pointer type";
            return {};
        }
        in[k][1] = private_pointer((*ptr)[3]);
    }
    std::vector<Inst> moved;
    for (Out& o : outs) {
        const std::uint32_t priv = private_pointer(o.vec);
        for (std::size_t k = 0; k < first_function; ++k)
            if (opcode(in[k]) == op_variable && in[k].size() == 4 && in[k][2] == o.var) {
                Inst v = make(op_variable, {priv, o.var, storage_private});
                moved.push_back(std::move(v));
                in[k].clear();  // removed below
            }
        o.out = m.fresh();
        moved.push_back(make(op_variable, {out_uint, o.out, storage_output}));
    }
    // Decorations: the Location goes to the new output; the old variable's other decorations (BuiltIn-free output
    // ones: Invariant, Flat, ...) are dropped, as a Private variable takes none of them.
    for (std::size_t k = 0; k < first_function; ++k) {
        Inst& d = in[k];
        if ((opcode(d) != op_decorate && opcode(d) != op_decorate_id) || d.size() < 3) continue;
        for (const Out& o : outs) {
            if (d[1] != o.var) continue;
            if (opcode(d) == op_decorate && d[2] == decoration_location) d[1] = o.out;
            else d.clear();
            break;
        }
    }
    // The entry point lists the new output in place of the old one; from SPIR-V 1.4 on a Private variable it uses is
    // listed too.
    for (std::size_t k = 0; k < first_function; ++k) {
        Inst& e = in[k];
        if (opcode(e) != op_entry_point || e.size() < 3 || e[2] != entry) continue;
        const std::size_t names = 3 + string_words(e, 3);
        for (const Out& o : outs) {
            for (std::size_t w = names; w < e.size(); ++w)
                if (e[w] == o.var) e[w] = o.out;
            bool listed = false;
            for (std::size_t w = names; w < e.size(); ++w) listed |= e[w] == o.out;
            if (!listed) e.push_back(o.out);
            if (m.version() >= 0x10400u) e.push_back(o.var);
        }
        fix_length(e);
    }
    {
        std::vector<Inst> out;
        out.reserve(in.size() + added.size() + moved.size());
        for (std::size_t k = 0; k < in.size(); ++k) {
            if (k == first_function) {
                for (Inst& a : added) out.push_back(std::move(a));
                for (Inst& v : moved) out.push_back(std::move(v));
            }
            if (!in[k].empty()) out.push_back(std::move(in[k]));
        }
        in = std::move(out);
    }

    // The packing at each return. Its types and constants are declared before apply() writes the globals out.
    Patch p(m, entry);
    struct Ctx {
        std::vector<Out> outs;
        std::uint32_t tf, tu, tb, c_zero, c_max, c_half, u23, u111, u151, u512, u1, u9, u18, u27;
    } c;
    c.outs = outs;
    c.tf = p.t_float();
    c.tu = t_uint;
    c.tb = p.t_bool();
    c.c_zero = p.f32(0.0f);
    c.c_max = p.f32(65408.0f);
    c.c_half = p.f32(0.5f);
    c.u23 = p.u32(23);
    c.u111 = p.u32(111);
    c.u151 = p.u32(151);
    c.u512 = p.u32(512);
    c.u1 = p.u32(1);
    c.u9 = p.u32(9);
    c.u18 = p.u32(18);
    c.u27 = p.u32(27);
    p.glsl();
    for (const Out& o : outs) p.ensure_interface(o.out);
    p.apply({}, [](Patch& patch, void* ctx) {
        const Ctx& x = *static_cast<const Ctx*>(ctx);
        std::vector<Inst> code;
        for (const Out& o : x.outs) {
            const std::uint32_t v = patch.emit(code, op_load, o.vec, {o.var});
            std::uint32_t ch[3];
            for (std::uint32_t k = 0; k < 3; ++k) {
                const std::uint32_t e = patch.emit(code, op_composite_extract, x.tf, {v, k});
                // NMax/NMin return the other operand for a NaN: NaN becomes 0, infinities clamp.
                ch[k] = patch.ext(code, x.tf, glsl_nmin, {patch.ext(code, x.tf, glsl_nmax, {e, x.c_zero}), x.c_max});
            }
            const std::uint32_t maxc =
                patch.ext(code, x.tf, glsl_fmax, {patch.ext(code, x.tf, glsl_fmax, {ch[0], ch[1]}), ch[2]});
            const std::uint32_t biased =
                patch.emit(code, op_shift_right_logical, x.tu, {patch.emit(code, op_bitcast, x.tu, {maxc}), x.u23});
            const std::uint32_t exp_p =
                patch.emit(code, op_i_sub, x.tu, {patch.ext(code, x.tu, glsl_umax, {biased, x.u111}), x.u111});
            const std::uint32_t mult = patch.emit(
                code, op_bitcast, x.tf,
                {patch.emit(code, op_shift_left_logical, x.tu, {patch.emit(code, op_i_sub, x.tu, {x.u151, exp_p}), x.u23})});
            const auto rounded = [&](std::uint32_t value, std::uint32_t scale) {
                const std::uint32_t scaled = patch.emit(code, op_f_mul, x.tf, {value, scale});
                const std::uint32_t f = patch.ext(code, x.tf, glsl_floor,
                                                  {patch.emit(code, op_f_add, x.tf, {scaled, x.c_half})});
                return patch.emit(code, op_convert_f_to_u, x.tu, {f});
            };
            const std::uint32_t over = patch.emit(code, op_i_equal, x.tb, {rounded(maxc, mult), x.u512});
            const std::uint32_t exp_s =
                patch.emit(code, op_select, x.tu, {over, patch.emit(code, op_i_add, x.tu, {exp_p, x.u1}), exp_p});
            const std::uint32_t mult_s =
                patch.emit(code, op_select, x.tf, {over, patch.emit(code, op_f_mul, x.tf, {mult, x.c_half}), mult});
            std::uint32_t packed = rounded(ch[0], mult_s);
            const std::uint32_t shifts[3] = {x.u9, x.u18, x.u27};
            const std::uint32_t parts[3] = {rounded(ch[1], mult_s), rounded(ch[2], mult_s), exp_s};
            for (int k = 0; k < 3; ++k)
                packed = patch.emit(code, op_bitwise_or, x.tu,
                                    {packed, patch.emit(code, op_shift_left_logical, x.tu, {parts[k], shifts[k]})});
            code.push_back(make(op_store, {o.out, packed}));
        }
        return code;
    }, &c, false);
    for (const Out& o : outs) patched |= 1u << o.location;
    return m.words();
}

}  // namespace pl6

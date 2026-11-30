// Offline test for runtime/vk/spirv/ps_semantic_link.h (PROJECTL6_PS_SEMANTIC_LINK).
//
// Skips (77) unless PROJECTL6_SHADERS names the translated work folder's shaders directory (<work>/shaders, holding
// dxbc/<name>.dxbc, the title's containers, and spirv/<name>.spv). For the VS/PS pairs the PSO journal names whose
// containers are on hand it checks, exactly as the pipeline build runs the pass:
//   - pairs whose semantics already line up plan as the identity and keep their PS words byte-identical (this
//     includes the GradientMask pairs an OSG1-element count flagged: their packed registers link one to one);
//   - the mismatched pairs (Blit/BlitCalibration, the two impostor Octa pairs) remap to the expected Locations, every
//     remapped PS input lands on a VS output carrying its ISG1 semantics, and nothing but Location literals changes;
//   - a pipeline-library pair (native program bytes, no container) is left as translated.
// PROJECTL6_PS_LINK_OUT=<dir> writes each patched PS module there for spirv-val.
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "../vk/spirv/ps_semantic_link.h"
#include "../d3d12/pso/shader_library.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond, what)                                                                     \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #cond, (what).c_str()); \
            ++failures;                                                                       \
        }                                                                                     \
    } while (0)

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

std::vector<std::uint32_t> read_words(const std::filesystem::path& p) {
    const std::vector<std::uint8_t> b = read_bytes(p);
    std::vector<std::uint32_t> w(b.size() / 4);
    if (!w.empty()) std::memcpy(w.data(), b.data(), w.size() * 4);
    return w;
}

// Input (storage 1) or Output (3) variable Locations of a module, var -> Location.
std::map<std::uint32_t, std::uint32_t> located(const std::vector<std::uint32_t>& w, std::uint32_t storage) {
    std::map<std::uint32_t, std::uint32_t> loc, out;
    std::map<std::uint32_t, std::uint32_t> st;
    for (std::size_t at = 5; at < w.size();) {
        const std::uint32_t n = w[at] >> 16, op = w[at] & 0xffff;
        if (n == 0) break;
        if (op == 71 && n >= 4 && w[at + 2] == 30) loc[w[at + 1]] = w[at + 3];
        if (op == 59 && n >= 4) st[w[at + 2]] = w[at + 3];
        at += n;
    }
    for (const auto& [v, l] : loc)
        if (st.count(v) && st[v] == storage) out[v] = l;
    return out;
}

struct Pair {
    const char* vs;
    const char* ps;
    std::vector<std::uint32_t> expect;  // empty: identity
};

}  // namespace

int main() {
    const char* root = pl6_env::getenv("PROJECTL6_SHADERS");
    if (!root || !*root) {
        std::puts("skip: PROJECTL6_SHADERS not set");
        return 77;
    }
    const std::filesystem::path dir(root);
    if (!std::filesystem::is_directory(dir / "dxbc") || !std::filesystem::is_directory(dir / "spirv")) {
        std::puts("skip: no dxbc/ or spirv/ under PROJECTL6_SHADERS");
        return 77;
    }
    const char* out_env = pl6_env::getenv("PROJECTL6_PS_LINK_OUT");
    const std::vector<Pair> pairs = {
        // Mismatched by semantic.
        {"VS_Blit_6e5520d1_Wrapped", "$PS_BlitCalibration_f8e5001d_Wrapped", {1}},
        {"(VS_OctaVsplitWindOrtho_e9795e82_Wrapped", "$PS_OctaOrthoVSplit_e9795e82_Wrapped", {1, 2, 3, 4, 5, 6, 7, 8}},
        {"_VS_OctaWindOrtho_e9795e82_Wrapped", "PS_OctaOrtho_e9795e82_Wrapped", {1, 2, 3, 4, 5, 6, 7, 8}},
        // Matching (GradientMask / TextGradientMask share registers between two elements; still one to one).
        {"0VTexTGCxformEAlphaGradientMask_09253485_Wrapped", "0FTexTGCxformEAlphaGradientMask_09253485_Wrapped", {}},
        {"5VBatchTexTGCxformEAlphaGradientMask_5c07e34d_Wrapped", "0FTexTGCxformEAlphaGradientMask_09253485_Wrapped",
         {}},
        {"(VBatchTextGradientMask_683a4240_Wrapped", "#FTextGradientMask_683a4240_Wrapped", {}},
        {"$VS_DistantLights3d_bb09b021_Wrapped", "_PS_DistantLights_bb09b021_Wrapped", {}},
        {"$VTexTGCxformDither_62a02128_Wrapped", "_FTexTGCxformEAlphaDither_62a02128_Wrapped", {}},
        {"%VVertexCxformEAlpha_dc4780ad_Wrapped", "%FVertexCxformEAlpha_dc4780ad_Wrapped", {}},
        {"%sga_dr_vs_pos_color_feff6b5f_Wrapped", "sga_dr_ps_feff6b5f_Wrapped", {}},
        {"(VS_HorizonVehicleLight_dd3865b7_Wrapped", "(PS_HorizonVehicleLight_dd3865b7_Wrapped", {}},
        {"VSCapsuleLight_cc280b19_Wrapped", "PSCapsuleLight_280504c2_Wrapped", {}},
        {"VSPointLight_cc280b19_Wrapped", "PSPointLight_280504c2_Wrapped", {}},
        {"VSQuadLight_cc280b19_Wrapped", "PSQuadLight_280504c2_Wrapped", {}},
        {"VSSpotLight_cc280b19_Wrapped", "PSSpotLight_280504c2_Wrapped", {}},
        {"VS_Blit_6e5520d1_Wrapped", "PS_BlitColour_6e5520d1_Wrapped", {}},
        {"VS_Blit_f8e5001d_Wrapped", "PS_BlitColour_6e5520d1_Wrapped", {}},
        {"VTexTGDither_a43f54bc_Wrapped", "FTexTGEAlpha_a43f54bc_Wrapped", {}},
        {"VVertexEAlpha_d036ec92_Wrapped", "FVertexEAlpha_d036ec92_Wrapped", {}},
        {"_VBatchVertexCxformEAlpha_564c4dbc_Wrapped", "9FVertexCxformEAlphaDepthStencilOccluded_564c4dbc_Wrapped",
         {}},
    };
    int remapped = 0, identity = 0, checked = 0;
    for (const Pair& pr : pairs) {
        const std::string tag = std::string(pr.vs) + " / " + pr.ps;
        const auto vs_bc = read_bytes(dir / "dxbc" / (std::string(pr.vs) + ".dxbc"));
        const auto ps_bc = read_bytes(dir / "dxbc" / (std::string(pr.ps) + ".dxbc"));
        const auto vs_w = read_words(dir / "spirv" / (std::string(pr.vs) + ".spv"));
        const auto ps_w = read_words(dir / "spirv" / (std::string(pr.ps) + ".spv"));
        if (vs_bc.empty() || ps_bc.empty() || vs_w.empty() || ps_w.empty()) {
            std::printf("missing files for %s\n", tag.c_str());
            ++failures;
            continue;
        }
        ++checked;
        // As the pipeline build has them: FSSM from the container (fssm_program).
        const auto vs_fssm = pl6::fssm_program(vs_bc);
        const auto ps_fssm = pl6::fssm_program(ps_bc);
        const pl6::ps_link::Plan plan = pl6::ps_link::plan(vs_bc, vs_fssm, ps_bc, ps_fssm);
        if (pr.expect.empty()) {
            CHECK(plan.kind == pl6::ps_link::Plan::Kind::identity, tag + ": " + plan.why);
            ++identity;
            // The pipeline build edits words only for a remap plan: identity stays byte-identical.
            std::vector<std::uint32_t> words = ps_w;
            if (plan.kind == pl6::ps_link::Plan::Kind::remap) {
                std::uint32_t changed = 0;
                std::string why;
                pl6::ps_link::apply(words, vs_w, plan, changed, why);
            }
            CHECK(words == ps_w, tag);
            continue;
        }
        CHECK(plan.kind == pl6::ps_link::Plan::Kind::remap, tag + ": " + plan.why);
        CHECK(plan.location == pr.expect, tag);
        std::vector<std::uint32_t> words = ps_w;
        std::uint32_t changed = 0;
        std::string why;
        const bool ok = pl6::ps_link::apply(words, vs_w, plan, changed, why);
        CHECK(ok, tag + ": " + why);
        if (!ok) continue;
        ++remapped;
        CHECK(changed == pr.expect.size(), tag + ": changed " + std::to_string(changed));
        CHECK(words.size() == ps_w.size(), tag);
        // Only Location literals of PS inputs changed.
        const auto before = located(ps_w, 1), after = located(words, 1);
        std::size_t diffs = 0;
        for (std::size_t i = 0; i < words.size(); ++i) diffs += words[i] != ps_w[i];
        CHECK(diffs == changed, tag + ": " + std::to_string(diffs) + " words differ");
        CHECK(located(ps_w, 3) == located(words, 3), tag + ": outputs changed");
        // Consistent by semantic: each input now at Location L reads attr n (old Location); attr n's ISG1 elements
        // are all on the OSG1 register the VS exports as param L.
        bool f1 = false, f2 = false;
        const auto osg = pl6::ps_link::signature(vs_bc, "OSG1", f1);
        const auto isg = pl6::ps_link::signature(ps_bc, "ISG1", f2);
        bool table_ok = false;
        const auto vs_tab = pl6::ps_link::vs_records(vs_fssm, table_ok);
        const auto ps_tab = pl6::ps_link::ps_records(ps_fssm);
        const auto vs_out = located(vs_w, 3);
        for (const auto& [var, old_loc] : before) {
            const std::uint32_t new_loc = after.at(var);
            CHECK(old_loc < ps_tab.size() && new_loc < vs_tab.size(), tag);
            if (old_loc >= ps_tab.size() || new_loc >= vs_tab.size()) continue;
            bool vs_has = false;
            for (const auto& [v, l] : vs_out) vs_has = vs_has || l == new_loc;
            CHECK(vs_has, tag + ": no VS output at " + std::to_string(new_loc));
            for (const auto& e : isg) {
                if (e.reg != ps_tab[old_loc].reg) continue;
                bool found = false;
                for (const auto& o : osg)
                    found = found || (o.reg == vs_tab[new_loc].reg && o.semantic == e.semantic &&
                                      o.index == e.index && (o.mask & e.mask) == e.mask);
                CHECK(found, tag + ": " + e.semantic + std::to_string(e.index) + " not at VS param " +
                                 std::to_string(new_loc));
                std::printf("  %s: attr%u %s%u -> Location %u (VS OSG1 reg %u)\n", pr.ps, old_loc,
                            e.semantic.c_str(), e.index, new_loc, vs_tab[new_loc].reg);
            }
        }
        if (out_env && *out_env) {
            std::filesystem::create_directories(out_env);
            std::ofstream f(std::filesystem::path(out_env) / (std::string(pr.ps) + ".patched.spv"),
                            std::ios::binary);
            f.write(reinterpret_cast<const char*>(words.data()), std::streamsize(words.size() * 4));
        }
        std::printf("remap %s: %u inputs\n", tag.c_str(), changed);
    }
    // The calibration pair reads TEXCOORD from the VS's TEXCOORD output (param 1, OSG1 register 2).
    {
        const auto vs_bc = read_bytes(dir / "dxbc" / "VS_Blit_6e5520d1_Wrapped.dxbc");
        bool ok = false, f = false;
        const auto tab = pl6::ps_link::vs_records(pl6::fssm_program(vs_bc), ok);
        const auto osg = pl6::ps_link::signature(vs_bc, "OSG1", f);
        bool texcoord_at_1 = false;
        for (const auto& o : osg) texcoord_at_1 = texcoord_at_1 || (tab.size() > 1 && o.reg == tab[1].reg &&
                                                                    o.semantic == "TEXCOORD" && o.index == 0);
        CHECK(ok && texcoord_at_1, std::string("VS_Blit param 1 is TEXCOORD0"));
    }
    // A pipeline-library program: native bytes, no container or FSSM. Left as translated.
    {
        const std::vector<std::uint8_t> native(512, 0x7f);
        const pl6::ps_link::Plan plan = pl6::ps_link::plan(native, native, native, native);
        CHECK(plan.kind == pl6::ps_link::Plan::Kind::unknown, std::string("library pair"));
        std::printf("library pair: %s\n", plan.why.c_str());
    }
    std::printf("%d pairs checked: %d identity, %d remapped; %d failures\n", checked, identity, remapped, failures);
    return failures ? 1 : 0;
}

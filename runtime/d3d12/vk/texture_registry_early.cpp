// Translation unit of the device_vk.cpp split (phase 2a; old shims/d3d12_vulkan_device.cpp lines 1241-1320): image owners and released images.
// Moved unchanged from device_vk.cpp's anonymous namespace into rt::d3d12::vk_tu (declared in vk_tu.h, taken in by
// device_vk.cpp's anonymous namespace with a using-directive); the only edit: "static" dropped from the
// definitions vk_tu.h declares.
#include "device_vk_includes.h"
#include "vk_tu.h"

namespace rt::d3d12::vk_tu {

// PROJECTL6_FRAME_DUMP (console_texture_probe): the resource a T# image address belongs to.
std::mutex& image_owner_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<std::uint64_t, ID3D12Resource*>& image_owners() {
    static std::unordered_map<std::uint64_t, ID3D12Resource*> m;
    return m;
}
struct ReleasedImages {
    static constexpr std::size_t kSlots = 65536;  // 2.5 MiB
    std::mutex mutex;  // leaf
    ReleasedImage slot[kSlots];
};
static ReleasedImages& released_images() {
    static ReleasedImages* r = new ReleasedImages;
    return *r;
}
void note_released_image(const ReleasedImage& image) {
    ReleasedImages& r = released_images();
    std::lock_guard lock(r.mutex);
    r.slot[std::size_t((image.address >> 8) & (ReleasedImages::kSlots - 1))] = image;
}
// PROJECTL6_TEXTURE_LOOKUP (default 10 s; =0 off; =<seconds>), see texture_lookup_census.
unsigned pl6_texture_lookup_period() {
    static const unsigned seconds = [] {
        char v[16] = {};
        if (!pl6_env::GetA("PROJECTL6_TEXTURE_LOOKUP", v, sizeof v)) return 10u;
        if (v[0] == '0' && !v[1]) return 0u;
        const unsigned long n = std::strtoul(v, nullptr, 10);
        return n ? unsigned(std::clamp<unsigned long>(n, 1, 3600)) : 10u;
    }();
    return seconds;
}
bool find_released_image(std::uint64_t address, ReleasedImage& out) {
    ReleasedImages& r = released_images();
    std::lock_guard lock(r.mutex);
    const ReleasedImage& s = r.slot[std::size_t((address >> 8) & (ReleasedImages::kSlots - 1))];
    if (s.address != address) return false;
    out = s;
    return true;
}

}  // namespace rt::d3d12::vk_tu

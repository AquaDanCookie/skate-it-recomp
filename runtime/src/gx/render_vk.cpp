// Native Vulkan renderer for the GX command stream.
//
// GX state decoded by the command processor (gx::state) is translated into
// pipelines, generated shaders and dynamic state per draw. The EFB is an
// off-screen image at a configurable multiple of 640x528, stored top row first
// like EFB memory. EFB copies become textures that later texture binds at the
// same address pick up; display (XFB) copies are presented on VI retrace.

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cmath>
#include <cstring>
#include <memory>
#include <thread>
#include <string>
#include <unordered_map>
#include <vector>

#include "../config.h"
#include "../cpu.h"
#include "../hw/hw.h"
#include "../overlay.h"
#include "../input.h"
#include "../log.h"
#include "../memory.h"
#include "gx.h"
#include "render.h"
#include "prompts.h"
#include "shadergen.h"
#include "texdecode.h"
#include "vk.h"
#include "vtxload.h"

namespace host_input {
void handle_event(const SDL_Event& e);
void update(SDL_Window* win);
void init();
}  // namespace host_input

namespace app_icon {
void set_metadata();
void apply(SDL_Window* window);
}
namespace audio {
extern std::atomic<uint64_t> g_underruns, g_blocks;
extern uint64_t g_late_blocks, g_max_late_us, g_stale_blocks;
int queue_ms();
}
namespace ax {
extern uint64_t g_frames, g_voices, g_assert_count, g_aux_repeats, g_out_repeats;
}
namespace cpu {
extern std::atomic<uint64_t> g_idle_ns;
}
extern volatile int g_dump_request;

uint64_t sim_step();  // game_hooks.cpp

namespace profiler {
void snapshot_maps();
}

namespace render {

int g_scale = 2;
bool g_widescreen = true;
std::string g_dump_dir;
std::string g_shader_cache = "shaders.cache";
int g_dump_every = 60;

namespace {

SDL_Window* g_window = nullptr;
bool g_ready = false;
std::atomic<bool> g_efb_dirty{false};  // resolution / MSAA change pending
bool g_dbg_nodepth = getenv("SKATEIT_DEBUG_NODEPTH") != nullptr;
bool g_dbg_flat = getenv("SKATEIT_DEBUG_FLAT") != nullptr;
bool g_dbg_nocull = getenv("SKATEIT_DEBUG_NOCULL") != nullptr;

constexpr int kEfbW = 640, kEfbH = 528;

// ---------------------------------------------------------------- helpers
float f32(uint32_t v) {
    float f;
    memcpy(&f, &v, 4);
    return f;
}

void rgba8888(uint32_t v, float out[4]) {
    out[0] = ((v >> 24) & 255) / 255.0f;
    out[1] = ((v >> 16) & 255) / 255.0f;
    out[2] = ((v >> 8) & 255) / 255.0f;
    out[3] = (v & 255) / 255.0f;
}

uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        h = (h ^ v) * 0x100000001B3ull;
        h ^= h >> 29;
    }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

// Faster change check for larger blocks (four independent lanes).
uint64_t hash_fast(const uint8_t* p, size_t n) {
    uint64_t h[4] = {n, 0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull};
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t v[4];
        memcpy(v, p + i, 32);
        for (int k = 0; k < 4; k++) {
            h[k] = (h[k] ^ v[k]) * 0x9FB21C651E98DF25ull;
            h[k] ^= h[k] >> 32;
        }
    }
    uint64_t t = hash_bytes(p + i, n - i);
    for (uint64_t x : h) t = (t ^ x) * 0x100000001B3ull, t ^= t >> 29;
    return t;
}

// ---------------------------------------------------------------- images and passes
constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;

// Keeps its address while its image may be replaced (new contents or size).
struct Texture {
    Image im;
};
Texture g_no_texture;  // opaque black, for maps without a valid texture

// What the commands recorded so far have set, to skip redundant ones. Starts
// over with every submission and whenever a fixed pipeline was used.
struct CmdState {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkBuffer vertices = VK_NULL_HANDLE;
    bool indices = false;
    size_t ubo = ~(size_t)0;
    VkDescriptorSet textures = VK_NULL_HANDLE;
    int sc[4] = {-1, -1, -1, -1}, vp[4] = {-1, -1, -1, -1};
    int depth_test = -1, depth_write = -1, depth_op = -1, cull = -1, topology = -1;
} g_cs;
std::unordered_map<uint64_t, VkDescriptorSet> g_sets;  // texture sets of this submission

enum class Pass { None, Efb, Other };
Pass g_pass = Pass::None;
uint32_t g_ops_recorded = 0;  // draws since the last submission

void end_pass() {
    if (g_pass == Pass::None) return;
    vkCmdEndRendering(vk::cmd());
    g_pass = Pass::None;
}

// Hands the recorded commands to the GPU; returns their timeline value.
uint64_t submit() {
    end_pass();
    uint64_t v = vk::submit();
    g_cs = CmdState{};
    g_sets.clear();
    g_ops_recorded = 0;
    return v;
}

void begin_pass(Pass kind, Image* color, Image* depth, VkAttachmentLoadOp load) {
    end_pass();
    VkCommandBuffer c = vk::cmd();
    bool discard = load != VK_ATTACHMENT_LOAD_OP_LOAD;
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}, da = ca;
    transition(c, *color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, discard);
    ca.imageView = color->view;
    ca.imageLayout = color->layout;
    ca.loadOp = load;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0, 0, 0, 1}};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea.extent = {color->w, color->h};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    if (depth) {
        transition(c, *depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, discard);
        da.imageView = depth->view;
        da.imageLayout = depth->layout;
        da.loadOp = load;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {1.0f, 0};
        ri.pDepthAttachment = &da;
    }
    vkCmdBeginRendering(c, &ri);
    g_pass = kind;
}

// ---------------------------------------------------------------- EFB
struct Efb {
    Image color, depth;            // render target (multisampled if samples > 1)
    Image read_color, read_depth;  // single-sample view for copies, with MSAA
    int w = 0, h = 0, samples = 1;
    bool fresh = true;             // nothing drawn yet
} g_efb;

int usable_samples(int want) {
    int n = 1;
    while (n * 2 <= std::min(want, 8) && (vk::sample_counts & (VkSampleCountFlags)(n * 2))) n *= 2;
    return n;
}

void destroy_efb() {
    for (Image* im : {&g_efb.color, &g_efb.depth, &g_efb.read_color, &g_efb.read_depth}) vk::retire(*im);
    g_efb = Efb{};
}

void create_efb() {
    g_efb.w = kEfbW * g_scale;
    g_efb.h = kEfbH * g_scale;
    g_efb.samples = usable_samples(config::s.msaa);
    constexpr VkImageUsageFlags kColorUse = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    constexpr VkImageUsageFlags kDepthUse = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    uint32_t w = (uint32_t)g_efb.w, h = (uint32_t)g_efb.h;
    auto n = (VkSampleCountFlagBits)g_efb.samples;
    if (g_efb.samples > 1) {
        g_efb.color = make_image(w, h, 1, n, kColorFormat, kColorUse);
        g_efb.depth = make_image(w, h, 1, n, vk::depth_format, kDepthUse);
        g_efb.read_color = make_image(w, h, 1, VK_SAMPLE_COUNT_1_BIT, kColorFormat,
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        g_efb.read_depth = make_image(w, h, 1, VK_SAMPLE_COUNT_1_BIT, vk::depth_format, kDepthUse | VK_IMAGE_USAGE_SAMPLED_BIT);
    } else {
        g_efb.color = make_image(w, h, 1, n, kColorFormat, kColorUse | VK_IMAGE_USAGE_SAMPLED_BIT);
        g_efb.depth = make_image(w, h, 1, n, vk::depth_format, kDepthUse | VK_IMAGE_USAGE_SAMPLED_BIT);
    }
    LOG_INFO("render: EFB %dx%d, %dx MSAA", g_efb.w, g_efb.h, g_efb.samples);
}

void efb_pass() {
    if (g_pass == Pass::Efb) return;
    begin_pass(Pass::Efb, &g_efb.color, &g_efb.depth, g_efb.fresh ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD);
    g_efb.fresh = false;
}

// The single-sample color or depth of a part of the EFB (resolves MSAA). Ends
// the pass.
Image& efb_color(const VkRect2D& a) {
    efb_pass();  // (so that it has contents)
    end_pass();
    if (g_efb.samples <= 1) return g_efb.color;
    VkCommandBuffer c = vk::cmd();
    transition(c, g_efb.color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(c, g_efb.read_color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageResolve r{};
    r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.srcOffset = r.dstOffset = {a.offset.x, a.offset.y, 0};
    r.extent = {a.extent.width, a.extent.height, 1};
    vkCmdResolveImage(c, g_efb.color.image, g_efb.color.layout, g_efb.read_color.image, g_efb.read_color.layout, 1, &r);
    return g_efb.read_color;
}

Image& efb_depth(const VkRect2D& a) {
    efb_pass();
    end_pass();
    if (g_efb.samples <= 1) return g_efb.depth;
    VkCommandBuffer c = vk::cmd();
    transition(c, g_efb.depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    transition(c, g_efb.read_depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    da.imageView = g_efb.depth.view;
    da.imageLayout = g_efb.depth.layout;
    da.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    da.resolveImageView = g_efb.read_depth.view;
    da.resolveImageLayout = g_efb.read_depth.layout;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = a;
    ri.layerCount = 1;
    ri.pDepthAttachment = &da;
    vkCmdBeginRendering(c, &ri);
    vkCmdEndRendering(c);
    return g_efb.read_depth;
}

// A rectangle in GX texels as pixels inside the EFB.
VkRect2D efb_rect(int x, int y, int w, int h) {
    int x0 = std::clamp(x, 0, kEfbW), y0 = std::clamp(y, 0, kEfbH);
    int x1 = std::clamp(x + w, x0, kEfbW), y1 = std::clamp(y + h, y0, kEfbH);
    return {{x0 * g_scale, y0 * g_scale}, {(uint32_t)((x1 - x0) * g_scale), (uint32_t)((y1 - y0) * g_scale)}};
}

void copy_image(VkCommandBuffer c, Image& from, Image& to, const VkRect2D& a, bool whole) {
    transition(c, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(c, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, whole);
    VkImageCopy r{};
    r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.srcOffset = {a.offset.x, a.offset.y, 0};
    r.extent = {a.extent.width, a.extent.height, 1};
    if (a.extent.width && a.extent.height) vkCmdCopyImage(c, from.image, from.layout, to.image, to.layout, 1, &r);
    transition(c, to, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

// ---------------------------------------------------------------- copies
struct CopyTex {
    Texture* tex = nullptr;
    int w = 0, h = 0;       // GX texels
    int pw = 0, ph = 0;     // host pixels
    uint64_t serial = 0;
    uint64_t frame = 0;     // XFB copies: g_xfb_count when copied
};
// Gives a copy an image of the right size.
void size_copy(CopyTex& c, int pw, int ph) {
    if (c.tex && c.pw == pw && c.ph == ph) return;
    if (!c.tex) c.tex = new Texture;
    vk::retire(c.tex->im);
    c.tex->im = make_image((uint32_t)pw, (uint32_t)ph, 1, VK_SAMPLE_COUNT_1_BIT, kColorFormat,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    c.pw = pw;
    c.ph = ph;
}
std::unordered_map<uint32_t, CopyTex> g_tex_copies;  // by dest address
std::unordered_map<uint32_t, CopyTex> g_xfb_copies;   // by dest address
uint64_t g_copy_serial = 0;
uint32_t g_last_xfb = 0;
uint64_t g_last_xfb_serial = 0, g_presented_serial = 0;
uint64_t g_xfb_count = 0;  // display copies (game frames)
std::atomic<uint64_t> g_frames_done{0};  // the same, for the game thread

// Passes with a fixed shader: EFB copies, partial clears, the final picture.
// One texture (binding 0) and up to 64 bytes of parameters.
struct CopyParams {
    float rect[4];
    int32_t soft[4];  // skater shadow map: size of a GX texel in pixels, source size in pixels (0 = off)
    int32_t src[2];   // its position in the EFB, pixels
    int32_t mode, quant;
};
constexpr uint32_t kFixedParams = 64;
VkDescriptorSetLayout g_fixed_set = VK_NULL_HANDLE;
VkPipelineLayout g_fixed_layout = VK_NULL_HANDLE;
VkPipeline g_copy_color = VK_NULL_HANDLE, g_copy_depth = VK_NULL_HANDLE;

const char* kCopyVS = R"(#version 450
layout(push_constant) uniform P { vec4 rect; } u;
layout(location = 0) out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    v_uv = u.rect.xy + p * u.rect.zw;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

// Conversion modes produce the RGBA a texture decode of the copied bytes
// would yield for the matching texture format.
const char* kCopyFS = R"(#version 450
layout(push_constant) uniform P { vec4 rect; ivec4 soft; ivec2 src; int mode; int quant; } u;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o;
#define u_mode u.mode
#define u_quant u.quant  // target format precision: 0 8-bit, 1 4-bit, 2 RGB565, 3 RGB5A3
#define u_soft u.soft
void main() {
#ifdef DEPTH
    float z = round(texture(u_tex, v_uv).r * 16777215.0);
    float hi = floor(z / 65536.0), mid = mod(floor(z / 256.0), 256.0), lo = mod(z, 256.0);
    vec3 b = vec3(hi, mid, lo) / 255.0;
    if (u_mode == 1) o = vec4(b.x);                  // Z8 (high)
    else if (u_mode == 2) o = vec4(b.y);             // Z8M
    else if (u_mode == 3) o = vec4(b.z);             // Z8L
    else if (u_mode == 4) o = vec4(b.yyy, b.x);      // Z16 as IA8
    else if (u_mode == 5) o = vec4(b.zzz, b.y);      // Z16L
    else if (u_mode == 6) o = vec4(b.xxx, b.y);      // Z16 reversed
    else o = vec4(b, 1.0);                           // Z24X8
#else
    vec4 c = texture(u_tex, v_uv);
    if (u_soft.x > 1) {
        // The game softens the skater's shadow by drawing the map six times,
        // a texel apart. At a higher resolution that left six hard edges side
        // by side. Averaging over one texel around each pixel fills the gaps.
        ivec2 p = ivec2(gl_FragCoord.xy);
        c = vec4(0.0);
        for (int y = 0; y < u_soft.x; y++)
            for (int x = 0; x < u_soft.x; x++)
                c += texelFetch(u_tex, u.src + clamp(p + ivec2(x, y) - u_soft.x / 2, ivec2(0), u_soft.yz - 1), 0);
        c /= float(u_soft.x * u_soft.x);
    }
    // Intensity (YUV) conversion as the hardware does it: integer
    // coefficients, divided by 256 with .5 rounded up.
    uvec3 raw = uvec3(round(clamp(c.rgb, 0.0, 1.0) * 255.0));
    uint yi = 66u * raw.r + 129u * raw.g + 25u * raw.b + 16u * 256u;
    yi = (yi >> 8) + ((yi >> 7) & 1u);
    float y = float(min(yi, 255u)) / 255.0;
    if (u_mode == 1) o = vec4(y);                // I4/I8
    else if (u_mode == 2) o = vec4(vec3(y), c.a);  // IA4/IA8
    else if (u_mode == 3) o = vec4(c.r);         // R4/R8
    else if (u_mode == 4) o = vec4(c.rrr, c.a);  // RA4/RA8
    else if (u_mode == 5) o = vec4(c.a);         // A8
    else if (u_mode == 6) o = vec4(c.g);         // G8
    else if (u_mode == 7) o = vec4(c.b);         // B8
    else if (u_mode == 8) o = vec4(c.ggg, c.r);  // RG8 read as IA8
    else if (u_mode == 9) o = vec4(c.bbb, c.g);  // GB8 read as IA8
    else if (u_mode == 10) o = vec4(c.rgb, 1.0); // RGB565
    else o = c;                                  // RGB5A3 / RGBA8
    // The copy is stored in the target format: drop the precision it lacks.
    // (Repeated copies, such as the blur passes of the skater's shadow,
    // otherwise drift: the +16 intensity offset kept accumulating and left a
    // faint shadow edge across the ground around the skater.)
    uvec4 q = uvec4(round(clamp(o, 0.0, 1.0) * 255.0));
    // The shadow map keeps smooth steps: only its lowest level, the constant
    // offset, is made exact.
    if (u_quant == 1 && u_soft.x > 1) o = max(vec4(17.0), 17.0 + (o * 255.0 - 31.0) * 1.0625) / 255.0;
    else if (u_quant == 1) o = vec4(q & 0xF0u) / 240.0;
    else if (u_quant == 2) o = vec4(vec3(q.rgb & uvec3(0xF8u, 0xFCu, 0xF8u)) / vec3(248.0, 252.0, 248.0), 1.0);
    else if (u_quant == 3) o = vec4(vec3(q.rgb & 0xF8u) / 248.0, float(q.a & 0xE0u) / 224.0);
#endif
}
)";

// Clears that leave some channels alone.
const char* kFillFS = R"(#version 450
layout(push_constant) uniform P { vec4 rect; vec4 color; } u;
layout(location = 0) out vec4 o;
void main() { o = u.color; }
)";

VkPipeline fixed_pipeline(const char* vs_src, const std::string& fs_src, VkFormat color, bool efb, VkColorComponentFlags mask) {
    VkShaderModule vs = make_module(vk::compile(VK_SHADER_STAGE_VERTEX_BIT, vs_src));
    VkShaderModule fs = make_module(vk::compile(VK_SHADER_STAGE_FRAGMENT_BIT, fs_src));
    if (!vs || !fs) return VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[0].pName = st[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = efb ? (VkSampleCountFlagBits)g_efb.samples : VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState ba{};
    ba.colorWriteMask = mask;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &ba;
    const VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &color;
    if (efb) ri.depthAttachmentFormat = vk::depth_format;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &ri;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dy;
    ci.layout = g_fixed_layout;
    VkPipeline p = VK_NULL_HANDLE;
    vk::check(vkCreateGraphicsPipelines(vk::device, VK_NULL_HANDLE, 1, &ci, nullptr, &p), "creating a pipeline");
    vkDestroyShaderModule(vk::device, vs, nullptr);
    vkDestroyShaderModule(vk::device, fs, nullptr);
    return p;
}

void set_view(VkCommandBuffer c, int x, int y, int w, int h) {
    VkViewport v{(float)x, (float)y, (float)w, (float)h, 0.0f, 1.0f};
    VkRect2D sc{{x, y}, {(uint32_t)w, (uint32_t)h}};
    vkCmdSetViewport(c, 0, 1, &v);
    vkCmdSetScissor(c, 0, 1, &sc);
}

// Samplers by GX mode bits (0-16), minification filter (20: linear, 21-22:
// mipmaps none / nearest / linear) and anisotropy (40-). Bit 63: valid.
constexpr uint64_t kSampLinear = 1ull << 63 | 0x10 | 1ull << 20, kSampLinearMips = kSampLinear | 2ull << 21;
VkSampler sampler(uint64_t key) {
    static std::unordered_map<uint64_t, VkSampler> all;
    auto [it, fresh] = all.try_emplace(key);
    if (!fresh) return it->second;
    static const VkSamplerAddressMode wrap[4] = {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                                 VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT};
    uint32_t mode0 = (uint32_t)(key & 0x1FFFF), mip = (uint32_t)(key >> 21) & 3;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.addressModeU = wrap[mode0 & 3];
    si.addressModeV = wrap[(mode0 >> 2) & 3];
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.magFilter = mode0 & 0x10 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.minFilter = key >> 20 & 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.mipmapMode = mip == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.maxLod = mip ? VK_LOD_CLAMP_NONE : 0.25f;  // (0.25: still tells minification from magnification)
    si.mipLodBias = std::clamp((float)(int8_t)((mode0 >> 9) & 0xFF) / 32.0f, -vk::limits.maxSamplerLodBias, vk::limits.maxSamplerLodBias);
    float aniso = std::min((float)(key >> 40 & 0xFF), vk::limits.maxSamplerAnisotropy);
    si.anisotropyEnable = vk::has_anisotropy && aniso > 1.0f;
    si.maxAnisotropy = std::max(1.0f, aniso);
    vk::check(vkCreateSampler(vk::device, &si, nullptr, &it->second), "creating a sampler");
    return it->second;
}

VkDescriptorSet fixed_set(const Image& im) {
    VkDescriptorSet set = vk::make_set(g_fixed_set);
    VkDescriptorImageInfo ii{sampler(kSampLinear), im.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(vk::device, 1, &w, 0, nullptr);
    return set;
}

// ---------------------------------------------------------------- textures
struct TexEntry {
    Texture* tex = nullptr;
    uint64_t hash = 0, quick = 0;  // content hash; quick change check
    uint64_t checked_frame = ~0ull;
    int levels = 1;
};
std::unordered_map<uint64_t, TexEntry> g_textures;
uint64_t g_tex_bytes = 0;  // video memory they take
bool g_uni_dirty = true;  // XF/BP state changed since the last uniform upload
bool g_bp_dirty = true;   // BP-derived part of the uniforms needs recomputing
uint64_t g_frame = 0;
std::vector<uint8_t> g_tmem(1 << 20);
std::vector<uint8_t> g_decode_buf;

// ---------------------------------------------------------------- programs
struct ProgKey {
    shadergen::VSKey vs;
    shadergen::FSKey fs;
    bool operator==(const ProgKey&) const = default;
};
struct ProgKeyHash {
    size_t operator()(const ProgKey& k) const {
        return (size_t)hash_bytes(reinterpret_cast<const uint8_t*>(&k), sizeof(k));
    }
};
Buffer g_quad_indices, g_geo_buf;  // g_geo_buf: cached level geometry, in video memory
shadergen::UniformData g_uni;
int32_t g_tev_reg[4][4], g_tev_konst[4][4];

// Decoded vertices of the current draw (not zero-initialized storage).
struct VertBuf {
    std::unique_ptr<vtxload::HostVertex[]> p;
    size_t cap = 0, n = 0;
    void reserve(size_t want) {
        if (want <= cap) return;
        cap = std::max(want, cap * 2);
        p.reset(new vtxload::HostVertex[cap]);
    }
    bool empty() const { return n == 0; }
    vtxload::HostVertex* begin() { return p.get(); }
    vtxload::HostVertex* end() { return p.get() + n; }
    vtxload::HostVertex* data() { return p.get(); }
    vtxload::HostVertex& operator[](size_t i) { return p[i]; }
} g_verts;

// Streaming buffer for per-draw data (vertices, uniform blocks, uploads). Draws
// take consecutive ranges of one large, permanently mapped buffer. It is
// divided into segments; one is entered again only once the GPU is done with
// what was recorded while it was last in use.
struct Stream {
    static constexpr int kSeg = 4;
    Buffer b;
    size_t size = 0, pos = 0;
    uint64_t written = 0;  // total bytes
    int seg = 0;
    uint64_t used[kSeg] = {};  // timeline values

    bool init(VkBufferUsageFlags usage, size_t sz) {
        size = sz;
        b = make_buffer(sz, usage, Memory::Upload);
        return b.map != nullptr;
    }
    void enter(int s) {
        while (seg != s) {
            used[seg] = vk::drawn.next;
            seg = (seg + 1) % kSeg;
            if (used[seg] >= vk::drawn.next) submit();
            if (used[seg]) vk::drawn.wait(used[seg], UINT64_MAX);
            used[seg] = 0;
        }
    }
    // Space for n bytes at a multiple of align. May submit what was recorded.
    uint8_t* take(size_t n, size_t align, size_t& at) {
        at = (pos + align - 1) / align * align;
        if (at + n > size) at = 0;
        if (at == 0 && pos != 0) enter(0);
        enter((int)((at + n - 1) / (size / kSeg)));
        pos = at + n;
        written += n;
        return b.map + at;
    }
    // Copies n bytes in; returns their offset.
    size_t put(const void* data, size_t n, size_t align) {
        size_t at;
        uint8_t* to = take(n, align, at);
        memcpy(to, data, n);
        return at;
    }
};
Stream g_vstream, g_ustream, g_staging;
constexpr size_t kVertRing = 192u << 20, kGeoSpace = 128u << 20, kUniRing = 64u << 20, kStagingRing = 96u << 20;

// Level geometry is drawn from the same indexed arrays every frame. Once a
// draw's stream and arrays were found unchanged, its decoded vertices stay in
// video memory and only the source data is compared (hashed) per frame.
struct GeoEntry {
    uint64_t arrays = 0;     // hash of the array contents
    vtxload::Range range[12];
    int ranges = 0;
    int changes = 0;         // contents differed (skinned meshes): give up for a while
    uint32_t retry = 0;
    int64_t first = -1;      // in g_geo_buf, -1 = not stored yet
    vtxload::Present present{};
    float sample[6][3];      // see blend::Op
    uint8_t row = 0;
};
std::unordered_map<uint64_t, GeoEntry> g_geo;
size_t g_geo_used = 0;
uint64_t g_geo_hits = 0, g_geo_draws = 0;
size_t g_ubo_align = 256;

// ---------------------------------------------------------------- state helpers
uint32_t bp(uint32_t r) { return gx::state.bp[r]; }
uint32_t xf(uint32_t a) { return gx::state.xf[a]; }

uint32_t texreg(uint32_t base_lo, uint32_t base_hi, int map) {
    return map < 4 ? bp(base_lo + map) : bp(base_hi + map - 4);
}

// Pipelines (shaders plus blending) are built by background threads, so a new
// material doesn't stall the game. The keys of all pipelines used so far are
// kept in shaders.cache (made on this PC from the game's own rendering state)
// and built when the game starts.
enum BlendMode : uint32_t { BLEND_NONE, BLEND_MIX, BLEND_SUBTRACT, BLEND_LOGIC };
enum Target : uint32_t { TO_EFB, TO_PICTURE };  // the EFB, or a finished picture (menu cursor)
struct PipeKey {
    ProgKey prog;
    uint32_t blend = 0, src = 0, dst = 0, logic = 0;  // BlendMode, GX factors, GX logic operation
    uint32_t channels = 0;                            // written: 1 color, 2 alpha
    uint32_t shape = 0;                               // 0 triangles, 1 lines, 2 points
    uint32_t target = TO_EFB;
    bool operator==(const PipeKey&) const = default;
};
struct PipeKeyHash {
    size_t operator()(const PipeKey& k) const { return (size_t)hash_bytes(reinterpret_cast<const uint8_t*>(&k), sizeof(k)); }
};
struct Pipeline {
    VkPipeline pipe = VK_NULL_HANDLE;
    bool ready = false;
    uint32_t id = 0;
    uint32_t maps = 0;  // texture maps its shader reads
    const PipeKey* key = nullptr;
};
std::unordered_map<PipeKey, Pipeline, PipeKeyHash> g_pipelines;
uint64_t g_wait_until_frame = 0;  // no draw is left out before this frame (after an MSAA change)
constexpr uint32_t kShaderCacheMagic = 0x31505653u ^ (uint32_t)sizeof(PipeKey) << 8;
VkDescriptorSetLayout g_uni_set = VK_NULL_HANDLE, g_tex_set = VK_NULL_HANDLE;
VkDescriptorSet g_uni_desc = VK_NULL_HANDLE;
VkPipelineLayout g_gx_layout = VK_NULL_HANDLE;
VkPipelineCache g_driver_cache = VK_NULL_HANDLE;

struct Builders {
    struct Done {
        PipeKey key;
        uint32_t round;
        VkPipeline pipe;
    };
    std::vector<std::thread> threads;
    std::mutex m;
    std::condition_variable work, done;
    std::deque<PipeKey> queue;
    std::vector<Done> finished;
    std::atomic<int> num_finished{0};
    uint32_t round = 0;  // counts MSAA changes: results of an earlier round are dropped
    int samples = 1;
    bool quit = false;
    // Shaders, shared by all pipelines that use them.
    std::mutex sm;
    std::unordered_map<uint64_t, VkShaderModule> shaders;
} g_builders;

template <class Key, class Make>
VkShaderModule shader_for(const Key& key, VkShaderStageFlagBits stage, Make make) {
    Builders& b = g_builders;
    uint64_t h = hash_bytes(reinterpret_cast<const uint8_t*>(&key), sizeof(key)) ^ (uint64_t)stage << 56;
    {
        std::lock_guard<std::mutex> lk(b.sm);
        if (auto it = b.shaders.find(h); it != b.shaders.end()) return it->second;
    }
    VkShaderModule m = make_module(vk::compile(stage, make(key)));
    std::lock_guard<std::mutex> lk(b.sm);
    auto [it, fresh] = b.shaders.try_emplace(h, m);
    if (!fresh && m) vkDestroyShaderModule(vk::device, m, nullptr);  // another thread was faster
    return it->second;
}

std::string fragment_source(const shadergen::FSKey& k) {
    std::string src = shadergen::fragment_shader(k);
    if (g_dbg_flat) {
        // Debug: shade by depth so geometry coverage is visible.
        size_t m = src.rfind("  o_col = outc;");
        if (m != std::string::npos) src.replace(m, 15, "  o_col = vec4(vec3(1.0 - gl_FragCoord.z) * 4.0, 1.0);");
    }
    return src;
}

VkBlendFactor blend_factor(uint32_t f, bool dst) {
    static const VkBlendFactor t[8] = {VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
                                       VK_BLEND_FACTOR_SRC1_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA, VK_BLEND_FACTOR_DST_ALPHA,
                                       VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA};
    if (dst && f == 2) return VK_BLEND_FACTOR_SRC_COLOR;
    if (dst && f == 3) return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    return t[f & 7];
}

VkPipeline build_pipeline(const PipeKey& k, int samples) {
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = shader_for(k.prog.vs, VK_SHADER_STAGE_VERTEX_BIT, shadergen::vertex_shader);
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = shader_for(k.prog.fs, VK_SHADER_STAGE_FRAGMENT_BIT, fragment_source);
    st[0].pName = st[1].pName = "main";
    if (!st[0].module || !st[1].module) return VK_NULL_HANDLE;

    using namespace shadergen;
    using HV = vtxload::HostVertex;
    VkVertexInputBindingDescription bind{0, sizeof(HV), VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> at;
    auto add = [&](uint32_t loc, VkFormat f, size_t ofs) { at.push_back({loc, 0, f, (uint32_t)ofs}); };
    add(A_POS, VK_FORMAT_R32G32B32_SFLOAT, offsetof(HV, pos));
    add(A_NRM, VK_FORMAT_R32G32B32_SFLOAT, offsetof(HV, nrm));
    add(A_BINRM, VK_FORMAT_R32G32B32_SFLOAT, offsetof(HV, binrm));
    add(A_TANGENT, VK_FORMAT_R32G32B32_SFLOAT, offsetof(HV, tangent));
    add(A_COL0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(HV, col));
    add(A_COL1, VK_FORMAT_R8G8B8A8_UNORM, offsetof(HV, col) + 4);
    for (uint32_t i = 0; i < 3; i++) add(A_MTX0 + i, VK_FORMAT_R8G8B8A8_UINT, offsetof(HV, mtx) + i * 4);
    for (uint32_t i = 0; i < 4; i++) add(A_TEX0 + i, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(HV, tex) + i * 16);
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = (uint32_t)at.size();
    vi.pVertexAttributeDescriptions = at.data();

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = k.shape == 0 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST : k.shape == 1 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = k.target == TO_EFB ? (VkSampleCountFlagBits)samples : VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState ba{};
    if (k.channels & 1) ba.colorWriteMask |= VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    if (k.channels & 2) ba.colorWriteMask |= VK_COLOR_COMPONENT_A_BIT;
    if (k.blend == BLEND_MIX || k.blend == BLEND_SUBTRACT) {
        bool sub = k.blend == BLEND_SUBTRACT;  // destination - source
        ba.blendEnable = VK_TRUE;
        ba.colorBlendOp = ba.alphaBlendOp = sub ? VK_BLEND_OP_REVERSE_SUBTRACT : VK_BLEND_OP_ADD;
        ba.srcColorBlendFactor = ba.srcAlphaBlendFactor = sub ? VK_BLEND_FACTOR_ONE : blend_factor(k.src, false);
        ba.dstColorBlendFactor = ba.dstAlphaBlendFactor = sub ? VK_BLEND_FACTOR_ONE : blend_factor(k.dst, true);
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &ba;
    cb.logicOpEnable = k.blend == BLEND_LOGIC;
    cb.logicOp = (VkLogicOp)k.logic;  // (GX numbers them the same way)
    const VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_CULL_MODE,
                                  VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
                                  VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = (uint32_t)std::size(dyn);
    dy.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &kColorFormat;
    if (k.target == TO_EFB) ri.depthAttachmentFormat = vk::depth_format;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &ri;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dy;
    ci.layout = g_gx_layout;
    VkPipeline p = VK_NULL_HANDLE;
    vk::check(vkCreateGraphicsPipelines(vk::device, g_driver_cache, 1, &ci, nullptr, &p), "creating a pipeline");
    return p;
}

void builder_main() {
    Builders& b = g_builders;
    for (;;) {
        PipeKey key;
        uint32_t round;
        int samples;
        {
            std::unique_lock<std::mutex> lk(b.m);
            b.work.wait(lk, [&] { return b.quit || !b.queue.empty(); });
            if (b.quit) break;
            key = b.queue.front();
            b.queue.pop_front();
            round = b.round;
            samples = b.samples;
        }
        VkPipeline p = build_pipeline(key, samples);
        std::lock_guard<std::mutex> lk(b.m);
        b.finished.push_back({key, round, p});
        b.num_finished++;
        b.done.notify_all();
    }
}

void start_builders() {
    g_builders.samples = g_efb.samples;
    int n = std::clamp((int)std::thread::hardware_concurrency() / 3, 1, 4);
    for (int i = 0; i < n; i++) g_builders.threads.emplace_back(builder_main);
}

void stop_builders() {
    Builders& b = g_builders;
    {
        std::lock_guard<std::mutex> lk(b.m);
        b.quit = true;
        b.work.notify_all();
    }
    for (std::thread& t : b.threads)
        if (t.joinable()) t.join();
    b.threads.clear();
}

// The entry of a key, made on first use.
Pipeline& pipeline_entry(const PipeKey& key, bool& fresh) {
    auto [it, added] = g_pipelines.try_emplace(key);  // (entries never move)
    fresh = added;
    Pipeline& p = it->second;
    if (!added) return p;
    p.id = (uint32_t)g_pipelines.size();
    p.key = &it->first;
    const shadergen::FSKey& fs = key.prog.fs;
    for (uint32_t s = 0; s < fs.num_stages; s++) {
        uint32_t tref = (fs.tref[s / 2] >> ((s & 1) * 12)) & 0xFFF;
        if (tref & 0x40) p.maps |= 1u << (tref & 7);
    }
    for (uint32_t i = 0; i < fs.num_ind; i++) p.maps |= 1u << ((fs.ind_ref >> (6 * i)) & 7);  // indirect maps
    return p;
}

void remember_pipeline(const PipeKey& key) {
    FILE* f = fopen(g_shader_cache.c_str(), "ab");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) fwrite(&kShaderCacheMagic, 4, 1, f);
    fwrite(&key, sizeof(key), 1, f);
    fclose(f);
}

void load_shader_cache() {
    FILE* f = fopen(g_shader_cache.c_str(), "rb");
    if (!f) return;
    uint32_t magic = 0;
    PipeKey key;
    size_t n = 0;
    bool good = fread(&magic, 4, 1, f) == 1 && magic == kShaderCacheMagic;
    while (good && n < 8000 && fread(&key, sizeof(key), 1, f) == 1) {
        bool fresh;
        pipeline_entry(key, fresh);
        if (!fresh) continue;
        n++;
        std::lock_guard<std::mutex> lk(g_builders.m);
        g_builders.queue.push_back(key);
        g_builders.work.notify_one();
    }
    fclose(f);
    if (!good) remove(g_shader_cache.c_str());  // from another version
    LOG_INFO("render: %zu pipelines from earlier sessions, building in the background (%zu threads)", n, g_builders.threads.size());
}

void take_finished_pipelines() {
    Builders& b = g_builders;
    if (!b.num_finished.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(b.m);
    for (const Builders::Done& d : b.finished) {
        Pipeline& p = g_pipelines[d.key];
        if (d.round != b.round) {  // built for another MSAA setting
            vk::retire(d.pipe);
            continue;
        }
        p.pipe = d.pipe;
        p.ready = true;
    }
    b.finished.clear();
    b.num_finished = 0;
}

// The MSAA setting changed: everything is built again, and for a moment draws
// wait for their pipeline instead of being left out.
void rebuild_pipelines() {
    Builders& b = g_builders;
    std::lock_guard<std::mutex> lk(b.m);
    b.round++;
    b.samples = g_efb.samples;
    b.queue.clear();
    for (auto& [key, p] : g_pipelines) {
        vk::retire(p.pipe);
        p.pipe = VK_NULL_HANDLE;
        p.ready = false;
        b.queue.push_back(key);
    }
    b.work.notify_all();
    g_wait_until_frame = g_xfb_count + 120;
}

// The pipeline for a draw, or null if it can't be drawn (yet). `may_skip`:
// leave the draw out for the few frames its pipeline takes to build.
Pipeline* get_pipeline(const PipeKey& key, bool may_skip, int max_wait_ms) {
    bool fresh;
    Pipeline& p = pipeline_entry(key, fresh);
    auto result = [&] { return p.pipe ? &p : nullptr; };
    if (p.ready) return result();
    cpu::ScopedTime st(cpu::T_SHADER);
    if (fresh) remember_pipeline(key);
    if (g_xfb_count < g_wait_until_frame) may_skip = false, max_wait_ms = 0;
    Builders& b = g_builders;
    take_finished_pipelines();
    if (p.ready) return result();
    if (fresh || !may_skip) {  // needed now: goes first
        std::lock_guard<std::mutex> lk(b.m);
        auto q = std::find(b.queue.begin(), b.queue.end(), key);
        bool queued = q != b.queue.end();
        if (queued) b.queue.erase(q);
        if (fresh || queued) b.queue.push_front(key);  // (otherwise it is being built right now)
        b.work.notify_one();
    }
    if (may_skip) {
        return nullptr;
    }
    // In gameplay a 2D effect waits only briefly (once per frame) before it is
    // left out, too.
    static uint64_t waited_frame = ~0ull;
    if (max_wait_ms && waited_frame == g_xfb_count) {
        return nullptr;
    }
    waited_frame = g_xfb_count;
    auto until = std::chrono::steady_clock::now() + (max_wait_ms ? std::chrono::milliseconds(max_wait_ms) : std::chrono::hours(1));
    while (!p.ready) {
        {
            std::unique_lock<std::mutex> lk(b.m);
            if (!b.done.wait_until(lk, until, [&] { return !b.finished.empty(); })) {
                        return nullptr;
            }
        }
        take_finished_pipelines();
    }
    return result();
}

// XF-derived uniforms are updated as the registers are written (most draws
// change only a matrix or two); BP-derived ones are recomputed when any BP
// register changed (fill_bp_uniforms).
void xf_uniform(uint32_t a, uint32_t v) {
    shadergen::UniformData& u = g_uni;
    if (a < 0x100) { u.xf_mtx[a / 4][a % 4] = f32(v); return; }
    if (a >= 0x400 && a < 0x460) { uint32_t i = a - 0x400; u.xf_nrm[i / 3][i % 3] = f32(v); return; }
    if (a >= 0x500 && a < 0x600) { uint32_t i = a - 0x500; u.xf_post[i / 4][i % 4] = f32(v); return; }
    if (a >= 0x600 && a < 0x680) {
        uint32_t l = (a - 0x600) / 16, o = (a - 0x600) % 16;
        if (o == 3) rgba8888(v, u.light_col[l]);
        else if (o >= 4 && o < 7) u.light_cosatt[l][o - 4] = f32(v);
        else if (o >= 7 && o < 10) u.light_distatt[l][o - 7] = f32(v);
        else if (o >= 10 && o < 13) u.light_pos[l][o - 10] = f32(v);
        else if (o >= 13) u.light_dir[l][o - 13] = f32(v);
        return;
    }
    switch (a) {
    case 0x100A: rgba8888(v, u.amb_col[0]); return;
    case 0x100B: rgba8888(v, u.amb_col[1]); return;
    case 0x100C: rgba8888(v, u.mat_col[0]); return;
    case 0x100D: rgba8888(v, u.mat_col[1]); return;
    case 0x101C: u.depth[0] = f32(v); return;
    case 0x101F: u.depth[1] = f32(v); return;
    case 0x1026: u.proj[1][2] = (float)(v & 1); return;
    }
    if (a >= 0x1020 && a < 0x1024) { u.proj[0][a - 0x1020] = f32(v); return; }
    if (a == 0x1024 || a == 0x1025) { u.proj[1][a - 0x1024] = f32(v); return; }
    if (a >= 0x1050 && a < 0x1058) { u.post_idx[a - 0x1050][0] = (int32_t)(v & 63); return; }
}

void fill_bp_uniforms() {
    using namespace shadergen;
    UniformData& u = g_uni;
    memcpy(u.tev_reg, g_tev_reg, sizeof(g_tev_reg));
    memcpy(u.tev_konst, g_tev_konst, sizeof(g_tev_konst));
    u.alpha_ref[0] = (int32_t)(bp(0xF3) & 255);
    u.alpha_ref[1] = (int32_t)((bp(0xF3) >> 8) & 255);
    for (int i = 0; i < 8; i++) {
        u.tex_scale[i][0] = (float)((bp(0x30 + i * 2) & 0xFFFF) + 1);
        u.tex_scale[i][1] = (float)((bp(0x31 + i * 2) & 0xFFFF) + 1);
        uint32_t img0 = texreg(0x88, 0xA8, i);
        u.tex_size[i][0] = (float)((img0 & 0x3FF) + 1);
        u.tex_size[i][1] = (float)(((img0 >> 10) & 0x3FF) + 1);
    }
    // Fog: A and C are floats with an 11-bit mantissa.
    auto fogf = [](uint32_t v) { return f32(((v >> 19) & 1) << 31 | ((v >> 11) & 0xFF) << 23 | (v & 0x7FF) << 12); };
    u.fog[0][0] = fogf(bp(0xEE));
    u.fog[0][1] = (float)(bp(0xEF) & 0xFFFFFF);
    u.fog[0][2] = (float)(bp(0xF0) & 31);
    u.fog[0][3] = fogf(bp(0xF1));
    u.fog[1][0] = ((bp(0xF2) >> 16) & 255) / 255.0f;
    u.fog[1][1] = ((bp(0xF2) >> 8) & 255) / 255.0f;
    u.fog[1][2] = (bp(0xF2) & 255) / 255.0f;
    u.const_alpha[0] = (int32_t)((bp(0x42) >> 8) & 1);
    u.const_alpha[1] = (int32_t)(bp(0x42) & 255);
    // Indirect matrices (IND_MTXA/B/C 0-2): 11-bit signed entries (1.0 =
    // 1024), exponent split over the three registers. Row 0 = (ma, mc, me),
    // row 1 = (mb, md, mf); w = right shift applied after the multiply.
    auto s11 = [](uint32_t x) { return (float)((int32_t)((x & 0x7FF) ^ 0x400) - 0x400); };
    for (int m = 0; m < 3; m++) {
        uint32_t a = bp(0x06 + m * 3), b = bp(0x07 + m * 3), c = bp(0x08 + m * 3);
        int scale = (int)(((a >> 22) & 3) | ((b >> 22) & 3) << 2 | ((c >> 22) & 3) << 4);
        u.ind_mtx[m][0][0] = s11(a); u.ind_mtx[m][0][1] = s11(b); u.ind_mtx[m][0][2] = s11(c);
        u.ind_mtx[m][1][0] = s11(a >> 11); u.ind_mtx[m][1][1] = s11(b >> 11); u.ind_mtx[m][1][2] = s11(c >> 11);
        u.ind_mtx[m][0][3] = u.ind_mtx[m][1][3] = (float)(17 - scale);
    }
    // Indirect coordinate scales (RAS1_SS0/1): right shifts per stage.
    for (int i = 0; i < 4; i++) {
        uint32_t ss = bp(i < 2 ? 0x25 : 0x26) >> ((i & 1) * 8);
        u.ind_scale[i][0] = (int32_t)(ss & 15);
        u.ind_scale[i][1] = (int32_t)((ss >> 4) & 15);
    }
}

bool efb_has_alpha() { return (bp(0x43) & 7) == 1; }

// Viewport and scissor of the current BP/XF state. False: nothing is visible.
bool apply_scissor_viewport(VkCommandBuffer c, const Image* whole) {
    int off_x = (int)(bp(0x59) & 0x3FF) * 2, off_y = (int)((bp(0x59) >> 10) & 0x3FF) * 2;
    int top = (int)(bp(0x20) & 0x7FF) - off_y, left = (int)((bp(0x20) >> 12) & 0x7FF) - off_x;
    int bottom = (int)(bp(0x21) & 0x7FF) - off_y + 1, right = (int)((bp(0x21) >> 12) & 0x7FF) - off_x + 1;
    left = std::clamp(left, 0, kEfbW); right = std::clamp(right, 0, kEfbW);
    top = std::clamp(top, 0, kEfbH); bottom = std::clamp(bottom, 0, kEfbH);
    int sc[4] = {left * g_scale, top * g_scale, std::max(0, right - left) * g_scale, std::max(0, bottom - top) * g_scale};
    if (whole) sc[0] = sc[1] = 0, sc[2] = (int)whole->w, sc[3] = (int)whole->h;
    if (!sc[2] || !sc[3]) return false;

    float xs = f32(xf(0x101A)), ys = f32(xf(0x101B));
    float xo = f32(xf(0x101D)), yo = f32(xf(0x101E));
    float vx = xo - std::fabs(xs) - (float)off_x, vy = yo - std::fabs(ys) - (float)off_y;
    float vw = 2 * std::fabs(xs), vh = 2 * std::fabs(ys);
    int vp[4] = {(int)std::lround(vx * g_scale), (int)std::lround(vy * g_scale), (int)std::lround(vw * g_scale),
                 (int)std::lround(vh * g_scale)};
    if (vp[2] <= 0 || vp[3] <= 0 || vp[2] > (int)vk::limits.maxViewportDimensions[0] || vp[3] > (int)vk::limits.maxViewportDimensions[1]) return false;

    if (memcmp(sc, g_cs.sc, sizeof(sc))) {
        memcpy(g_cs.sc, sc, sizeof(sc));
        VkRect2D a{{sc[0], sc[1]}, {(uint32_t)sc[2], (uint32_t)sc[3]}};
        vkCmdSetScissor(c, 0, 1, &a);
    }
    if (memcmp(vp, g_cs.vp, sizeof(vp))) {
        memcpy(g_cs.vp, vp, sizeof(vp));
        VkViewport v{(float)vp[0], (float)vp[1], (float)vp[2], (float)vp[3], 0.0f, 1.0f};
        vkCmdSetViewport(c, 0, 1, &v);
    }
    return true;
}

// Blending and written channels of the current BP state.
void blend_key(PipeKey& k, uint32_t prim) {
    uint32_t cm = bp(0x41);
    bool alpha = efb_has_alpha();
    k.channels = (cm & 8 ? 1u : 0u) | ((cm & 16) && alpha ? 2u : 0u);
    k.shape = prim <= 4 ? 0 : prim <= 6 ? 1 : 2;
    if (cm & 2) {
        if (!vk::has_logic_op) return;
        k.blend = BLEND_LOGIC;
        k.logic = (cm >> 12) & 15;
    } else if (cm & 1) {
        if (cm & 0x800) {  // subtract: dst - src
            k.blend = BLEND_SUBTRACT;
            return;
        }
        k.blend = BLEND_MIX;
        k.src = (cm >> 8) & 7;
        k.dst = (cm >> 5) & 7;
        if (!alpha) {  // destination alpha reads as 1
            for (uint32_t* f : {&k.src, &k.dst}) *f = *f == 6 ? 1 : *f == 7 ? 0 : *f;
        }
    }
}

// Depth test, culling and primitive type.
void apply_dynamic_state(VkCommandBuffer c, uint32_t prim, bool depth) {
    uint32_t zm = bp(0x40);
    int test = depth && (zm & 1) && !g_dbg_nodepth, write = test && (zm & 0x10), op = (int)(zm >> 1) & 7;
    if (g_cs.depth_test != test) vkCmdSetDepthTestEnable(c, (VkBool32)(g_cs.depth_test = test));
    if (g_cs.depth_write != write) vkCmdSetDepthWriteEnable(c, (VkBool32)(g_cs.depth_write = write));
    if (g_cs.depth_op != op) vkCmdSetDepthCompareOp(c, (VkCompareOp)(g_cs.depth_op = op));  // (GX numbers them the same way)
    // GX treats clockwise (screen space, y down) as front-facing and its
    // setting names the side to reject. Our clip-space y flip reverses the
    // winding, so GX front = back side of the pipeline's clockwise rule.
    // Verified against the game: single-sided ground disappears otherwise.
    uint32_t cull = g_dbg_nocull ? 0 : (bp(0x00) >> 14) & 3;
    static const VkCullModeFlags kCull[4] = {VK_CULL_MODE_NONE, VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_FRONT_AND_BACK};
    if (g_cs.cull != (int)cull) {
        g_cs.cull = (int)cull;
        vkCmdSetCullMode(c, kCull[cull]);
    }
    static const VkPrimitiveTopology kTopo[8] = {
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
    if (g_cs.topology != (int)kTopo[prim & 7]) vkCmdSetPrimitiveTopology(c, (VkPrimitiveTopology)(g_cs.topology = (int)kTopo[prim & 7]));
}

void dump_texture(uint64_t hash, uint32_t fmt, uint32_t w, uint32_t h, const uint8_t* rgba);

uint64_t g_map_hash[8] = {};  // content hash of the texture bound to each map (0 = EFB copy)
Texture* g_map_tex[8] = {};   // its texture and EFB copy address (if one)
uint32_t g_map_copy[8] = {};
// What the next draw samples: g_map_tex, or a button prompt in its place.
struct Unit {
    Texture* tex = nullptr;
    uint64_t samp = 0;
} g_unit[8];

// Gives `t` a new image with these contents (levels back to back in `px`).
void upload(Texture& t, uint32_t w, uint32_t h, uint32_t levels, const uint8_t* px, size_t bytes) {
    size_t at;
    uint8_t* to = g_staging.take(bytes, 16, at);
    memcpy(to, px, bytes);
    g_tex_bytes -= t.im.image ? vk::image_bytes(t.im) : 0;
    vk::retire(t.im);
    t.im = make_image(w, h, levels, VK_SAMPLE_COUNT_1_BIT, kColorFormat, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    if (!t.im.image) return;
    g_tex_bytes += vk::image_bytes(t.im);
    VkCommandBuffer c = vk::setup_cmd();
    transition(c, t.im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy r[12]{};
    size_t ofs = at;
    for (uint32_t l = 0; l < levels; l++) {
        uint32_t lw = std::max(1u, w >> l), lh = std::max(1u, h >> l);
        r[l].bufferOffset = ofs;
        r[l].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
        r[l].imageExtent = {lw, lh, 1};
        ofs += (size_t)lw * lh * 4;
    }
    vkCmdCopyBufferToImage(c, g_staging.b.buf, t.im.image, t.im.layout, levels, r);
    transition(c, t.im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void bind_texture(int map) {
    g_map_hash[map] = 0;
    g_map_tex[map] = nullptr;
    g_map_copy[map] = 0;
    g_unit[map] = {};
    uint32_t img0 = texreg(0x88, 0xA8, map), img3 = texreg(0x94, 0xB4, map);
    uint32_t mode0 = texreg(0x80, 0xA0, map), mode1 = texreg(0x84, 0xA4, map);
    uint32_t tlut = texreg(0x98, 0xB8, map);
    uint32_t w = (img0 & 0x3FF) + 1, h = ((img0 >> 10) & 0x3FF) + 1, fmt = (img0 >> 20) & 15;
    uint32_t addr = (img3 & 0xFFFFFF) << 5;

    Texture* tex = nullptr;
    bool mips = false;
    auto cit = g_tex_copies.find(addr);
    if (cit != g_tex_copies.end() && cit->second.w == (int)w && cit->second.h == (int)h) {
        tex = cit->second.tex;
        g_map_copy[map] = addr;
    } else {
        uint32_t min_f = (mode0 >> 5) & 7;
        uint32_t max_lod = (mode1 >> 8) & 255;
        int levels = 1;
        if (min_f & 3) {
            levels = (int)(max_lod / 16) + 1;
            int maxdim = (int)std::max(w, h), cap = 1;
            while ((1 << cap) <= maxdim) cap++;
            levels = std::clamp(levels, 1, cap);
        }
        uint32_t total = 0;
        for (int l = 0; l < levels; l++)
            total += texdecode::level_size(fmt, std::max(1u, w >> l), std::max(1u, h >> l));
        if (!mem::valid_phys(addr, total)) return;
        const uint8_t* src = mem::phys(addr);
        uint32_t tlut_ofs = (tlut & 0x3FF) << 9, tlut_fmt = (tlut >> 10) & 3;
        const uint8_t* pal = texdecode::is_palette(fmt) ? g_tmem.data() + (tlut_ofs & 0xFFFFF) : nullptr;
        uint64_t key = (uint64_t)addr << 32 ^ (uint64_t)fmt << 28 ^ (uint64_t)w << 14 ^ h ^ (uint64_t)levels << 60;
        uint64_t pal_hash = 0;
        if (pal) {
            uint32_t entries = fmt == texdecode::C4 ? 16 : fmt == texdecode::C8 ? 256 : 16384;
            pal_hash = hash_bytes(pal, std::min<uint32_t>(entries * 2, (uint32_t)g_tmem.size() - (tlut_ofs & 0xFFFFF)));
            key ^= pal_hash * 31 + tlut_fmt;
        }
        TexEntry& e = g_textures[key];
        if (e.checked_frame != g_frame) {
            e.checked_frame = g_frame;
            uint64_t quick = hash_fast(src, total) ^ pal_hash;
            if (!e.tex || !e.tex->im.image || quick != e.quick) {
                e.quick = quick;
                cpu::ScopedTime st(cpu::T_TEXTURE);
                uint64_t hsh = hash_bytes(src, total) ^ pal_hash;
                e.hash = hsh;
                if (!e.tex) e.tex = new Texture;
                const uint8_t* p = src;
                size_t bytes = 0;
                for (int l = 0; l < levels; l++) bytes += (size_t)std::max(1u, w >> l) * std::max(1u, h >> l) * 4;
                g_decode_buf.resize(bytes);
                uint8_t* to = g_decode_buf.data();
                for (int l = 0; l < levels; l++) {
                    uint32_t lw = std::max(1u, w >> l), lh = std::max(1u, h >> l);
                    texdecode::decode(to, p, fmt, lw, lh, pal, tlut_fmt);
                    if (l == 0) dump_texture(hsh, fmt, lw, lh, to);
                    p += texdecode::level_size(fmt, lw, lh);
                    to += (size_t)lw * lh * 4;
                }
                upload(*e.tex, w, h, (uint32_t)levels, g_decode_buf.data(), bytes);
                e.levels = levels;
            }
        }
        tex = e.tex;
        mips = e.levels > 1;
        g_map_hash[map] = e.hash;
    }
    uint32_t min_f = (mode0 >> 5) & 7;
    uint64_t lin = min_f >> 2 & 1, mip = mips && (min_f & 3) != 3 ? min_f & 3 : 0;
    uint64_t aniso = mips ? (uint64_t)config::s.anisotropy : 1;
    g_map_tex[map] = tex;
    g_unit[map] = {tex, (uint64_t)(mode0 & 0x1FFFF) | lin << 20 | mip << 21 | aniso << 40 | 1ull << 63};
}

// Textures the game hasn't used for a minute give their memory back when there
// are many; they are decoded again when needed.
void trim_textures() {
    static uint64_t last = 0;
    if (g_frame - last < 300 || g_tex_bytes < (768ull << 20)) return;
    last = g_frame;
    uint64_t before = g_tex_bytes;
    for (auto& [key, e] : g_textures) {
        if (!e.tex || !e.tex->im.image || g_frame - e.checked_frame < 3600) continue;
        g_tex_bytes -= vk::image_bytes(e.tex->im);
        vk::retire(e.tex->im);
    }
    LOG_DBG("render: textures trimmed from %llu to %llu MB", (unsigned long long)(before >> 20), (unsigned long long)(g_tex_bytes >> 20));
}

// Profile icon screen detection: distinct badge textures drawn per frame.
uint64_t g_badges[8] = {};
int g_badge_count = 0;
std::atomic<uint64_t> g_icon_screen_until_ns{0};  // read by the input code (game thread)

void note_badge(uint64_t h) {
    for (int i = 0; i < g_badge_count; i++)
        if (g_badges[i] == h) return;
    if (g_badge_count < 8) g_badges[g_badge_count++] = h;
}

// Called per displayed game frame (XFB copy).
void end_badge_frame() {
    if (g_badge_count >= 4) g_icon_screen_until_ns = SDL_GetTicksNS() + 300000000ull;
    g_badge_count = 0;
}

// Controller button prompts (prompts.cpp): a draw that samples one of the
// game's Wii button icons gets the controller icon instead, and its other
// maps (the menu's separate alpha mask) get the icon's own mask.
Texture* g_prompt_tex[prompts::ICON_COUNT][2] = {};

Unit prompt_texture(prompts::Icon icon, int which) {
    const prompts::Image& im = which ? prompts::mask(icon) : prompts::color(icon);
    bool detailed = im.w > 64;  // (the small icons are filtered like the game's own)
    Texture*& t = g_prompt_tex[icon][which];
    if (!t) {
        t = new Texture;
        std::vector<uint8_t> px(im.rgba.begin(), im.rgba.end());
        uint32_t w = (uint32_t)im.w, h = (uint32_t)im.h, levels = 1;
        size_t from = 0;
        while (detailed && (w > 1 || h > 1) && levels < 12) {  // each level: averages of 2x2 pixels
            uint32_t nw = std::max(1u, w / 2), nh = std::max(1u, h / 2);
            size_t to = px.size();
            px.resize(to + (size_t)nw * nh * 4);
            for (uint32_t y = 0; y < nh; y++)
                for (uint32_t x = 0; x < nw; x++)
                    for (uint32_t ch = 0; ch < 4; ch++) {
                        uint32_t x1 = std::min(x * 2 + 1, w - 1), y1 = std::min(y * 2 + 1, h - 1);
                        auto at = [&](uint32_t px_x, uint32_t px_y) { return (uint32_t)px[from + ((size_t)px_y * w + px_x) * 4 + ch]; };
                        px[to + ((size_t)y * nw + x) * 4 + ch] = (uint8_t)((at(x * 2, y * 2) + at(x1, y * 2) + at(x * 2, y1) + at(x1, y1) + 2) / 4);
                    }
            from = to;
            w = nw;
            h = nh;
            levels++;
        }
        upload(*t, (uint32_t)im.w, (uint32_t)im.h, levels, px.data(), px.size());
    }
    return {t, detailed ? kSampLinearMips : kSampLinear};
}

void apply_prompt_icons(uint32_t used) {
    prompts::Icon icon = prompts::NONE;
    int icon_map = -1;
    for (int m = 0; m < 8 && icon == prompts::NONE; m++)
        if ((used & (1u << m)) && g_map_hash[m]) {
            icon = prompts::icon_for(g_map_hash[m]);
            icon_map = m;
        }
    if (icon == prompts::NONE) return;
    for (int m = 0; m < 8; m++) {
        if (!(used & (1u << m))) continue;
        g_unit[m] = prompt_texture(icon, m == icon_map ? 0 : 1);
    }
}

// Control-scheme screen with controller prompts: the Remote + Nunchuk option
// becomes a gamepad. The Nunchuk quad is widened to cover the option and gets
// the gamepad drawing; its cable and the Remote next to it are hidden. (The
// Remote texture is shared with the Remote-only option, so the center one is
// picked by its position just right of the Nunchuk.)
struct SchemeQuad {
    uint64_t frame = ~0ull;
    float x0 = 0, x1 = 0, y0 = 0, y1 = 0;  // view space
} g_nunchuk;

void view_pos(const vtxload::HostVertex& v, float& x, float& y) {
    auto f = [](uint32_t i) {
        float r;
        uint32_t u = gx::state.xf[i & 0x7FF];
        memcpy(&r, &u, 4);
        return r;
    };
    uint32_t pi = v.mtx[0];
    x = f(pi * 4) * v.pos[0] + f(pi * 4 + 1) * v.pos[1] + f(pi * 4 + 2) * v.pos[2] + f(pi * 4 + 3);
    y = f(pi * 4 + 4) * v.pos[0] + f(pi * 4 + 5) * v.pos[1] + f(pi * 4 + 6) * v.pos[2] + f(pi * 4 + 7);
}

void bind_all(uint32_t used, prompts::Icon icon, int color_map) {
    for (int m = 0; m < 8; m++) {
        if (!(used & (1u << m))) continue;
        g_unit[m] = prompt_texture(icon, m == color_map ? 0 : 1);
    }
}

void apply_scheme_art(uint32_t used) {
    prompts::SchemePart part = prompts::PART_NONE;
    int map = -1;
    for (int m = 0; m < 8 && part == prompts::PART_NONE; m++)
        if ((used & (1u << m)) && g_map_hash[m]) {
            part = prompts::scheme_part(g_map_hash[m]);
            map = m;
        }
    if (part == prompts::PART_NONE || g_verts.empty()) return;
    float vx0 = 1e30f, vx1 = -1e30f, vy0 = 1e30f, vy1 = -1e30f;
    float mx0 = 1e30f, mx1 = -1e30f, my0 = 1e30f, my1 = -1e30f;
    for (auto& v : g_verts) {
        float x, y;
        view_pos(v, x, y);
        vx0 = std::min(vx0, x); vx1 = std::max(vx1, x);
        vy0 = std::min(vy0, y); vy1 = std::max(vy1, y);
        mx0 = std::min(mx0, v.pos[0]); mx1 = std::max(mx1, v.pos[0]);
        my0 = std::min(my0, v.pos[1]); my1 = std::max(my1, v.pos[1]);
    }
    if (part == prompts::PART_CABLE) {
        bind_all(used, prompts::HIDDEN, -1);
    } else if (part == prompts::PART_REMOTE) {
        float w = g_nunchuk.x1 - g_nunchuk.x0, cx = (vx0 + vx1) / 2;
        bool recent = g_nunchuk.frame != ~0ull && g_frame - g_nunchuk.frame <= 2;
        if (recent && cx > g_nunchuk.x0 && cx < g_nunchuk.x1 + 2.2f * w) bind_all(used, prompts::HIDDEN, -1);
    } else if (part == prompts::PART_NUNCHUK) {
        g_nunchuk = {g_frame, vx0, vx1, vy0, vy1};
        float w = mx1 - mx0, h = my1 - my0;
        if (w <= 0 || h <= 0) return;
        // Same on-screen aspect as the drawing (3:2), width ~2.5 Nunchuks.
        float sx = (vx1 - vx0) / w, sy = (vy1 - vy0) / h;
        float W = 2.5f * w, H = (W * sx / 1.5f) / std::max(1e-6f, sy);
        float nx0 = mx0 - 0.15f * w, ny0 = (my0 + my1) / 2 - H / 2;
        for (auto& v : g_verts) {
            float u = (v.pos[0] - mx0) / w, t = (v.pos[1] - my0) / h;
            v.pos[0] = nx0 + u * W;
            v.pos[1] = ny0 + t * H;
        }
        bind_all(used, prompts::CONTROLLER, map);
    }
}

// Debug: SKATEIT_DUMP_TEXTURES=<dir> saves each distinct texture (level 0)
// as <dir>/<hash>_<w>x<h>_f<fmt>.png.
void dump_texture(uint64_t hash, uint32_t fmt, uint32_t w, uint32_t h, const uint8_t* rgba) {
    static const char* dir = getenv("SKATEIT_DUMP_TEXTURES");
    static std::unordered_map<uint64_t, bool> done;
    if (!dir || done[hash]) return;
    done[hash] = true;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%016llx_%ux%u_f%u.png", dir, (unsigned long long)hash, w, h, fmt);
    if (SDL_Surface* surf = SDL_CreateSurfaceFrom((int)w, (int)h, SDL_PIXELFORMAT_ABGR8888, (void*)rgba, (int)w * 4)) {
        SDL_SavePNG(surf, path);
        SDL_DestroySurface(surf);
    }
}

void make_keys(PipeKey& key, const vtxload::Present& pr, uint32_t prim) {
    memset(&key, 0, sizeof(key));
    blend_key(key, prim);
    ProgKey& k = key.prog;
    k.vs.num_chans = xf(0x1009) & 3;
    for (int i = 0; i < 4; i++) k.vs.chan_ctrl[i] = xf(0x100E + i) & 0x7FFF;
    k.vs.num_texgens = std::min<uint32_t>(xf(0x103F) & 15, 8);
    for (uint32_t i = 0; i < k.vs.num_texgens; i++) k.vs.texgen[i] = xf(0x1040 + i) & 0x3FFFE;
    k.vs.dual_tex = xf(0x1012) & 1;
    if (k.vs.dual_tex)
        for (uint32_t i = 0; i < k.vs.num_texgens; i++)
            if (xf(0x1050 + i) & 0x100) k.vs.post_normalize |= 1u << i;
    k.vs.has_nrm = pr.nrm;
    k.vs.has_col = (pr.col[0] ? 1 : 0) | (pr.col[1] ? 2 : 0);

    uint32_t gen = bp(0x00);
    k.fs.num_stages = ((gen >> 10) & 15) + 1;
    k.fs.num_texgens = gen & 15;
    for (uint32_t s = 0; s < k.fs.num_stages; s++) {
        k.fs.color_env[s] = bp(0xC0 + s * 2) & 0xFFFFFF;
        k.fs.alpha_env[s] = bp(0xC1 + s * 2) & 0xFFFFFF;
    }
    for (int i = 0; i < 8; i++) k.fs.tref[i] = bp(0x28 + i) & 0xFFFFFF;
    for (int i = 0; i < 8; i++) k.fs.ksel[i] = bp(0xF6 + i) & 0xFFFFFF;
    k.fs.alpha_cmp = (bp(0xF3) >> 16) & 0xFF;
    k.fs.fog_type = (bp(0xF1) >> 20) & 15;
    for (uint32_t i = 0; i < k.vs.num_texgens; i++)
        if (xf(0x1040 + i) & 2) k.fs.tex_proj |= 1u << i;
    k.fs.dst_alpha = (bp(0x42) >> 8) & 1;
    // Indirect texturing: stages (GENMODE bits 16-18), their map/coord
    // (RAS1_IREF) and each TEV stage's indirect command (IND_CMD0-15).
    k.fs.num_ind = (gen >> 16) & 7;
    if (k.fs.num_ind) {
        k.fs.ind_ref = bp(0x27) & 0xFFFFFF;
        for (uint32_t s = 0; s < k.fs.num_stages; s++) k.fs.ind_cmd[s] = bp(0x10 + s) & 0x1FFFFF;
    }
}

// Buffers, descriptor layouts and fixed pipelines.
bool setup_resources() {
    g_ubo_align = std::max<size_t>(16, (size_t)vk::limits.minUniformBufferOffsetAlignment);
    if (!g_vstream.init(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kVertRing) || !g_ustream.init(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, kUniRing) ||
        !g_staging.init(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kStagingRing))
        return false;
    g_geo_buf = make_buffer(kGeoSpace, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu);
    // Quads: one static index pattern covering the largest GX draw (65535).
    std::vector<uint32_t> quad;
    quad.reserve(65536 / 4 * 6);
    for (uint32_t q = 0; q + 3 < 65536; q += 4) {
        uint32_t i[6] = {q, q + 1, q + 2, q, q + 2, q + 3};
        quad.insert(quad.end(), i, i + 6);
    }
    VkDeviceSize bytes = quad.size() * 4;
    g_quad_indices = make_buffer(bytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu);
    if (!g_geo_buf.buf || !g_quad_indices.buf) return false;
    VkBufferCopy bc{g_staging.put(quad.data(), bytes, 16), 0, bytes};
    vkCmdCopyBuffer(vk::setup_cmd(), g_staging.b.buf, g_quad_indices.buf, 1, &bc);
    const uint8_t black[4] = {0, 0, 0, 255};
    upload(g_no_texture, 1, 1, 1, black, 4);

    auto set_layout = [](uint32_t n, VkDescriptorType type, VkShaderStageFlags stages) {
        VkDescriptorSetLayoutBinding b[8]{};
        for (uint32_t i = 0; i < n; i++) b[i] = {i, type, 1, stages, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = n;
        ci.pBindings = b;
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        vk::check(vkCreateDescriptorSetLayout(vk::device, &ci, nullptr, &l), "creating a descriptor layout");
        return l;
    };
    auto pipe_layout = [](std::initializer_list<VkDescriptorSetLayout> sets, uint32_t params) {
        VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, params};
        VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        ci.setLayoutCount = (uint32_t)sets.size();
        ci.pSetLayouts = sets.begin();
        ci.pushConstantRangeCount = params ? 1 : 0;
        ci.pPushConstantRanges = &pr;
        VkPipelineLayout l = VK_NULL_HANDLE;
        vk::check(vkCreatePipelineLayout(vk::device, &ci, nullptr, &l), "creating a pipeline layout");
        return l;
    };
    g_uni_set = set_layout(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
    g_tex_set = set_layout(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    g_fixed_set = set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    g_gx_layout = pipe_layout({g_uni_set, g_tex_set}, 0);
    g_fixed_layout = pipe_layout({g_fixed_set}, kFixedParams);

    // All draws share one uniform block descriptor; the offset differs.
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &sz;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    vk::check(vkCreateDescriptorPool(vk::device, &pi, nullptr, &pool), "creating a descriptor pool");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &g_uni_set;
    vk::check(vkAllocateDescriptorSets(vk::device, &ai, &g_uni_desc), "allocating a descriptor set");
    VkDescriptorBufferInfo bi{g_ustream.b.buf, 0, sizeof(shadergen::UniformData)};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = g_uni_desc;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(vk::device, 1, &w, 0, nullptr);

    VkPipelineCacheCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    vk::check(vkCreatePipelineCache(vk::device, &pc, nullptr, &g_driver_cache), "creating a pipeline cache");
    std::string fs = kCopyFS, depth = fs;
    depth.insert(depth.find('\n') + 1, "#define DEPTH\n");
    constexpr VkColorComponentFlags kAll = 15;
    g_copy_color = fixed_pipeline(kCopyVS, fs, kColorFormat, false, kAll);
    g_copy_depth = fixed_pipeline(kCopyVS, depth, kColorFormat, false, kAll);
    return g_copy_color && g_copy_depth;
}

// Reads an image back (RGBA or BGRA, 4 bytes a pixel). Submits and waits.
std::vector<uint8_t> read_image(Image& im, const VkRect2D& a) {
    size_t n = (size_t)a.extent.width * a.extent.height * 4;
    Buffer b = make_buffer(n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback);
    std::vector<uint8_t> px(n);
    if (!b.map) return px;
    end_pass();
    VkCommandBuffer c = vk::cmd();
    transition(c, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageOffset = {a.offset.x, a.offset.y, 0};
    r.imageExtent = {a.extent.width, a.extent.height, 1};
    vkCmdCopyImageToBuffer(c, im.image, im.layout, b.buf, 1, &r);
    vk::drawn.wait(submit(), UINT64_MAX);
    vk::invalidate(b);
    memcpy(px.data(), b.map, n);
    free_buffer(b);
    return px;
}

// ---------------------------------------------------------------- frame capture (debug)
// One frame (between two display copies) is logged draw by draw, with EFB
// snapshots every few draws and after each EFB copy.
enum CapState { CAP_OFF, CAP_ARMED, CAP_ON };
CapState g_cap = CAP_OFF;
std::string g_cap_dir;
FILE* g_cap_log = nullptr;
int g_cap_draw = 0, g_cap_shot = 0;

void cap_snapshot(const char* tag) {
    VkRect2D all{{0, 0}, {(uint32_t)g_efb.w, (uint32_t)g_efb.h}};
    std::vector<uint8_t> px = read_image(efb_color(all), all);
    for (size_t i = 3; i < px.size(); i += 4) px[i] = 255;
    char path[1024];
    snprintf(path, sizeof(path), "%s/efb_%03d_%s.png", g_cap_dir.c_str(), g_cap_shot++, tag);
    if (SDL_Surface* surf = SDL_CreateSurfaceFrom(g_efb.w, g_efb.h, SDL_PIXELFORMAT_ABGR8888, px.data(), g_efb.w * 4)) {
        SDL_SavePNG(surf, path);
        SDL_DestroySurface(surf);
    }
    if (g_cap_log) fprintf(g_cap_log, "  -> snapshot %s\n", path);
}

void cap_draw(uint32_t prim, int vat, uint32_t count, const ProgKey& k, const vtxload::HostVertex* v0) {
    if (g_cap != CAP_ON || !g_cap_log) return;
    FILE* f = g_cap_log;
    fprintf(f, "draw %d prim %u n %u vat %d vcd %06X/%04X chans %u texgens %u stages %u | z %06X blend %06X cull %u acmp %06X fog %u dstA %06X\n",
            g_cap_draw, prim, count, vat, gx::state.cp[0x50], gx::state.cp[0x60], k.vs.num_chans, k.vs.num_texgens,
            k.fs.num_stages, bp(0x40), bp(0x41), (bp(0x00) >> 14) & 3, bp(0xF3), k.fs.fog_type, bp(0x42));
    for (uint32_t s = 0; s < k.fs.num_stages; s++) {
        uint32_t tref = (k.fs.tref[s / 2] >> ((s & 1) * 12)) & 0xFFF;
        fprintf(f, "   st%u tref map%u coord%u en%u chan%u  C %06X  A %06X", s, tref & 7, (tref >> 3) & 7, (tref >> 6) & 1,
                (tref >> 7) & 7, k.fs.color_env[s], k.fs.alpha_env[s]);
        if (tref & 0x40) {
            int m = tref & 7;
            uint32_t img0 = texreg(0x88, 0xA8, m), img3 = texreg(0x94, 0xB4, m), tl = texreg(0x98, 0xB8, m);
            uint32_t addr = (img3 & 0xFFFFFF) << 5;
            fprintf(f, "  tex %ux%u fmt %u @%08X tlut %06X%s mode %06X/%06X", (img0 & 0x3FF) + 1, ((img0 >> 10) & 0x3FF) + 1,
                    (img0 >> 20) & 15, addr, tl, g_tex_copies.count(addr) ? " [efb copy]" : "", texreg(0x80, 0xA0, m),
                    texreg(0x84, 0xA4, m));
            int c = (tref >> 3) & 7;
            fprintf(f, " cscale %u,%u", (bp(0x30 + c * 2) & 0xFFFF) + 1, (bp(0x31 + c * 2) & 0xFFFF) + 1);
            // Small lookup textures: their texels (once per address).
            static std::unordered_map<uint32_t, bool> shown;
            uint32_t tw = (img0 & 0x3FF) + 1, th = ((img0 >> 10) & 0x3FF) + 1, tf = (img0 >> 20) & 15;
            if (tw * th <= 4096 && !shown[addr] && !g_tex_copies.count(addr) && !texdecode::is_palette(tf) &&
                mem::valid_phys(addr, texdecode::level_size(tf, tw, th))) {
                shown[addr] = true;
                std::vector<uint8_t> px((size_t)tw * th * 4);
                texdecode::decode(px.data(), mem::phys(addr), tf, tw, th, nullptr, 0);
                for (uint32_t y = 0; y < th; y++) {
                    fprintf(f, "\n      texels row %u:", y);
                    uint32_t step = tw > 64 ? tw / 64 : 1;
                    for (uint32_t x = 0; x < tw; x += step)
                        fprintf(f, " %02x%02x%02x%02x", px[(y * tw + x) * 4], px[(y * tw + x) * 4 + 1],
                                px[(y * tw + x) * 4 + 2], px[(y * tw + x) * 4 + 3]);
                }
            }
        }
        fprintf(f, "\n");
    }
    if (k.fs.num_ind) {
        fprintf(f, "   indirect: %u stages, iref %06X, ss %06X/%06X, cmd", k.fs.num_ind, k.fs.ind_ref, bp(0x25), bp(0x26));
        for (uint32_t s = 0; s < k.fs.num_stages; s++) fprintf(f, " %06X", k.fs.ind_cmd[s]);
        for (uint32_t i = 0; i < k.fs.num_ind; i++) {
            int m = (k.fs.ind_ref >> (6 * i)) & 7, c = (k.fs.ind_ref >> (6 * i + 3)) & 7;
            uint32_t img0 = texreg(0x88, 0xA8, m), img3 = texreg(0x94, 0xB4, m);
            fprintf(f, "\n   ind%u map%d coord%d tex %ux%u fmt %u @%08X mode %06X cscale %u,%u", i, m, c, (img0 & 0x3FF) + 1,
                    ((img0 >> 10) & 0x3FF) + 1, (img0 >> 20) & 15, (img3 & 0xFFFFFF) << 5, texreg(0x80, 0xA0, m),
                    (bp(0x30 + c * 2) & 0xFFFF) + 1, (bp(0x31 + c * 2) & 0xFFFF) + 1);
        }
        fprintf(f, "\n   ind mtx0 %.0f %.0f %.0f / %.0f %.0f %.0f shift %.0f\n", g_uni.ind_mtx[0][0][0], g_uni.ind_mtx[0][0][1],
                g_uni.ind_mtx[0][0][2], g_uni.ind_mtx[0][1][0], g_uni.ind_mtx[0][1][1], g_uni.ind_mtx[0][1][2], g_uni.ind_mtx[0][0][3]);
    }
    for (uint32_t i = 0; i < k.vs.num_texgens; i++) fprintf(f, "   texgen%u %08X\n", i, k.vs.texgen[i]);
    for (int c = 0; c < 4; c++) fprintf(f, "   chan%d %04X", c, k.vs.chan_ctrl[c]);
    fprintf(f, "\n   regs C0 %d,%d,%d,%d K0 %d,%d,%d,%d  mat0 %08X amb0 %08X  v0 pos %.2f,%.2f,%.2f col %02X%02X%02X%02X tex0 %.3f,%.3f\n",
            g_tev_reg[1][0], g_tev_reg[1][1], g_tev_reg[1][2], g_tev_reg[1][3], g_tev_konst[0][0], g_tev_konst[0][1],
            g_tev_konst[0][2], g_tev_konst[0][3], xf(0x100C), xf(0x100A), v0->pos[0], v0->pos[1], v0->pos[2],
            v0->col[0][0], v0->col[0][1], v0->col[0][2], v0->col[0][3], v0->tex[0][0], v0->tex[0][1]);
    fprintf(f, "   konst");
    for (int i = 0; i < 4; i++)
        fprintf(f, " K%d %d,%d,%d,%d", i, g_tev_konst[i][0], g_tev_konst[i][1], g_tev_konst[i][2], g_tev_konst[i][3]);
    fprintf(f, "  sel (color/alpha)");
    for (uint32_t s = 0; s < k.fs.num_stages; s++) {
        uint32_t ks = k.fs.ksel[s / 2] >> ((s & 1) ? 14 : 4);
        fprintf(f, " %02X/%02X", ks & 31, (ks >> 5) & 31);
    }
    fprintf(f, "\n");
    for (int t = 0; t < 2; t++) {
        float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
        for (uint32_t i = 0; i < count; i++)
            for (int a = 0; a < 2; a++) {
                lo[a] = std::min(lo[a], v0[i].tex[t][a]);
                hi[a] = std::max(hi[a], v0[i].tex[t][a]);
            }
        fprintf(f, "   attr tex%d s %.4f..%.4f t %.4f..%.4f\n", t, lo[0], hi[0], lo[1], hi[1]);
    }
    if (g_cap_draw % 8 == 7) cap_snapshot("draw");
    g_cap_draw++;
}

// ---------------------------------------------------------------- EFB copy
// With SKATEIT_TIMING: what the time of an unusually long game frame went to.
void log_slow_frame() {
    if (!cpu::g_timing) return;
    static uint64_t last = 0, idle0 = 0, ns0[cpu::T_COUNT] = {}, n0[cpu::T_COUNT] = {};
    static size_t geo0 = 0;
    uint64_t t = SDL_GetTicksNS(), idle = gx::gpu_idle_ns();
    double gap = last ? (double)(t - last) / 1e6 : 0, ms[cpu::T_COUNT];
    unsigned n[cpu::T_COUNT];
    for (int i = 0; i < cpu::T_COUNT; i++) {
        uint64_t v = cpu::g_time_ns[i], c = cpu::g_count[i];
        ms[i] = (double)(v - ns0[i]) / 1e6;
        n[i] = (unsigned)(c - n0[i]);
        ns0[i] = v;
        n0[i] = c;
    }
    if (gap > 24 && gap < 2000)
        LOG_INFO("slow frame: %.1f ms | game: sim %.1f (%u) presentation %.1f (%u) disc %.1f (%u) waiting for render %.1f | "
                 "render: idle %.1f shaders %.1f (%u) textures %.1f (%u) blended %.1f (%u) swap %.1f (%u) new geometry %d",
                 gap, ms[cpu::T_SIM], n[cpu::T_SIM], ms[cpu::T_PRES], n[cpu::T_PRES], ms[cpu::T_DISC], n[cpu::T_DISC],
                 ms[cpu::T_RINGWAIT], (double)(idle - idle0) / 1e6, ms[cpu::T_SHADER], n[cpu::T_SHADER], ms[cpu::T_TEXTURE],
                 n[cpu::T_TEXTURE], ms[cpu::T_REPLAY], n[cpu::T_REPLAY], ms[cpu::T_SWAP], n[cpu::T_SWAP], (int)(g_geo.size() - geo0));
    geo0 = g_geo.size();
    idle0 = idle;
    last = t;
}

CopyTex* g_xfb_override = nullptr;  // blended frames: display copies go here
namespace blend {
void drop_recording();
}

// Clears a part of the EFB with the clear color and depth, respecting the
// channels that may be written.
void clear_efb(const VkRect2D& area) {
    uint32_t cm = bp(0x41), ar = bp(0x4F), gb = bp(0x50);
    bool has_alpha = efb_has_alpha(), color = cm & 8, alpha = (cm & 16) || ((cm & 8) && !has_alpha), depth = bp(0x40) & 16;
    if (!area.extent.width || !area.extent.height) return;
    float rgba[4] = {(ar & 255) / 255.0f, ((gb >> 8) & 255) / 255.0f, (gb & 255) / 255.0f, has_alpha ? ((ar >> 8) & 255) / 255.0f : 1.0f};
    efb_pass();
    VkCommandBuffer c = vk::cmd();
    VkClearAttachment at[2]{};
    uint32_t n = 0;
    if (color && alpha) {
        at[n].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        memcpy(at[n++].clearValue.color.float32, rgba, sizeof(rgba));
    }
    if (depth) {
        at[n].aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        at[n++].clearValue.depthStencil.depth = (float)((bp(0x51) & 0xFFFFFF) / 16777215.0);
    }
    VkClearRect rect{area, 0, 1};
    if (n) vkCmdClearAttachments(c, n, at, 1, &rect);
    if (color == alpha) return;
    static VkPipeline fill[2] = {};
    static int made_for[2] = {};
    VkPipeline& p = fill[alpha];
    if (!p || made_for[alpha] != g_efb.samples) {
        vk::retire(p);
        p = fixed_pipeline(kCopyVS, kFillFS, kColorFormat, true, alpha ? VK_COLOR_COMPONENT_A_BIT
                                                                       : VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT);
        made_for[alpha] = g_efb.samples;
        if (!p) return;
    }
    g_cs = CmdState{};
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    set_view(c, area.offset.x, area.offset.y, (int)area.extent.width, (int)area.extent.height);
    float params[8] = {0, 0, 1, 1, rgba[0], rgba[1], rgba[2], rgba[3]};
    vkCmdPushConstants(c, g_fixed_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(params), params);
    vkCmdDraw(c, 3, 1, 0, 0);
}

void efb_copy(uint32_t ctrl) {
    uint32_t src = bp(0x49), size = bp(0x4A);
    int sx = (int)(src & 0x3FF), sy = (int)((src >> 10) & 0x3FF);
    int sw = (int)(size & 0x3FF) + 1, sh = (int)((size >> 10) & 0x3FF) + 1;
    uint32_t dest = (bp(0x4B) & 0xFFFFFF) << 5;
    bool to_xfb = ctrl & (1u << 14);
    gx::stats.efb_copies++;

    VkRect2D area = efb_rect(sx, sy, sw, sh);

    if (g_cap == CAP_ON && g_cap_log)
        fprintf(g_cap_log, "COPY %s src %d,%d %dx%d -> %08X ctrl %06X pixfmt %u clear %u\n", to_xfb ? "XFB" : "TEX", sx, sy, sw,
                sh, dest, ctrl, bp(0x43) & 7, (ctrl >> 11) & 1);
    if (g_cap == CAP_ON && g_cap_log) cap_snapshot(to_xfb ? "before_xfb" : "before_copy");
    if (to_xfb && g_cap == CAP_ON && !g_xfb_override) {
        g_cap = CAP_OFF;
        fclose(g_cap_log);
        g_cap_log = nullptr;
        LOG_INFO("render: frame capture done (%d draws)", g_cap_draw);
    }
    if (to_xfb && g_cap == CAP_ARMED && !g_xfb_override) {
        g_cap = CAP_ON;
        g_cap_draw = g_cap_shot = 0;
        g_cap_log = fopen((g_cap_dir + "/frame.txt").c_str(), "w");
    }
    if (to_xfb) {
        CopyTex& c = g_xfb_override ? *g_xfb_override : g_xfb_copies[dest];
        int pw = sw * g_scale, ph = sh * g_scale;
        size_copy(c, pw, ph);
        c.w = sw; c.h = sh;
        Image& from = efb_color(area);
        bool whole = (int)area.extent.width == pw && (int)area.extent.height == ph;
        copy_image(vk::cmd(), from, c.tex->im, area, whole);
        if (!g_xfb_override) {
            c.serial = ++g_copy_serial;
            end_badge_frame();
            g_last_xfb = dest;
            g_last_xfb_serial = c.serial;
            g_xfb_count++;
            c.frame = g_xfb_count;
            g_frames_done.store(g_xfb_count, std::memory_order_relaxed);
            log_slow_frame();
        }
    } else {
        uint32_t v = (ctrl >> 3) & 15;
        uint32_t fmt = (v >> 1) | ((v & 1) << 3);
        bool half = ctrl & (1u << 9);
        bool intensity = ctrl & (1u << 15);
        bool depth = (bp(0x43) & 7) == 3;
        int mode = 0;
        if (depth) {
            switch (fmt) {
            case 0: case 1: case 8: mode = 1; break;  // Z4 / Z8 (high byte)
            case 9: mode = 2; break;                  // Z8M
            case 10: mode = 3; break;                 // Z8L
            case 2: case 3: mode = 4; break;          // Z16 (A = high, I = mid)
            case 11: mode = 6; break;                 // Z16 reversed (A = mid, I = high)
            case 12: mode = 5; break;                 // Z16L (A = mid, I = low)
            default: mode = 0; break;                 // Z24X8
            }
        } else if (intensity && fmt <= 3) {
            mode = (fmt == 0 || fmt == 1) ? 1 : 2;
        } else {
            switch (fmt) {
            case 0: case 1: mode = 3; break;  // R4, R8
            case 2: case 3: mode = 4; break;  // RA4, RA8
            case 4: mode = 10; break;         // RGB565
            case 7: mode = 5; break;          // A8
            case 9: mode = 6; break;          // G8
            case 10: mode = 7; break;         // B8
            case 11: mode = 8; break;         // RG8
            case 12: mode = 9; break;         // GB8
            default: mode = 0; break;         // RGB5A3, RGBA8
            }
        }
        int tw = half ? std::max(1, sw / 2) : sw, th = half ? std::max(1, sh / 2) : sh;
        int pw = tw * g_scale, ph = th * g_scale;
        CopyTex& c = g_tex_copies[dest];
        size_copy(c, pw, ph);
        c.w = tw; c.h = th;
        Image& from = depth ? efb_depth(area) : efb_color(area);
        transition(vk::cmd(), from, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        begin_pass(Pass::Other, &c.tex->im, nullptr, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        VkCommandBuffer cb = vk::cmd();
        g_cs = CmdState{};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, depth ? g_copy_depth : g_copy_color);
        set_view(cb, 0, 0, pw, ph);
        CopyParams p{{(float)sx / kEfbW, (float)sy / kEfbH, (float)sw / kEfbW, (float)sh / kEfbH}, {}, {sx * g_scale, sy * g_scale}, mode, 0};
        // Precision of the target format: R4/I4 (0), RA4/IA4 (2), RGB565 (4), RGB5A3 (5).
        if (!depth) p.quant = (fmt == 0 || fmt == 2) ? 1 : fmt == 4 ? 2 : fmt == 5 ? 3 : 0;
        if (p.quant == 1 && fmt == 0 && intensity && !half) {  // the skater's shadow map
            p.soft[0] = g_scale;
            p.soft[1] = pw;
            p.soft[2] = ph;
        }
        vkCmdPushConstants(cb, g_fixed_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(p), &p);
        VkDescriptorSet set = fixed_set(from);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_fixed_layout, 0, 1, &set, 0, nullptr);
        vkCmdDraw(cb, 3, 1, 0, 0);
        end_pass();
        transition(cb, c.tex->im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        c.serial = ++g_copy_serial;
    }

    if (ctrl & (1u << 11)) clear_efb(area);
    if (to_xfb && g_efb_dirty && !g_xfb_override) {
        g_efb_dirty = false;
        end_pass();
        int samples = g_efb.samples;
        destroy_efb();
        g_scale = config::s.render_scale;
        create_efb();
        if (g_efb.samples != samples) rebuild_pipelines();
        blend::drop_recording();  // (its draws were set up for the old one)
    }
    // Lets the GPU start early; it would otherwise wait for the whole frame.
    if (to_xfb || g_ops_recorded >= 100) submit();
}

void load_tlut(uint32_t v) {
    uint32_t src = (bp(0x64) & 0xFFFFFF) << 5;
    uint32_t tmem = (v & 0x3FF) << 9;
    uint32_t bytes = ((v >> 10) & 0x7FF) * 32;
    if (!mem::valid_phys(src, bytes) || tmem + bytes > g_tmem.size()) return;
    memcpy(g_tmem.data() + tmem, mem::phys(src), bytes);
}

// A draw with everything it needs besides the BP/XF state of its depth test,
// culling, viewport and scissor.
struct DrawCall {
    const Pipeline* pipe = nullptr;
    size_t ubo = 0;              // in g_ustream
    const Unit* unit = nullptr;  // [8]
    bool geo = false;            // vertices are in g_geo_buf, not g_vstream
    uint32_t prim = 0, first = 0, count = 0;
};

VkDescriptorSet texture_set(const Unit* unit, uint32_t maps) {
    VkDescriptorImageInfo ii[8];
    VkWriteDescriptorSet w[8];
    uint32_t n = 0;
    uint64_t h = maps;
    for (uint32_t m = 0; m < 8; m++) {
        if (!(maps & (1u << m))) continue;
        const Image& im = unit[m].tex && unit[m].tex->im.view ? unit[m].tex->im : g_no_texture.im;
        ii[n] = {sampler(unit[m].samp ? unit[m].samp : kSampLinear), im.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[n].dstBinding = m;
        w[n].descriptorCount = 1;
        w[n].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[n].pImageInfo = &ii[n];
        h = (h ^ (uint64_t)im.view) * 0x9FB21C651E98DF25ull;
        h = (h ^ h >> 29 ^ (uint64_t)ii[n].sampler) * 0x9FB21C651E98DF25ull;
        h ^= h >> 32;
        n++;
    }
    VkDescriptorSet& set = g_sets[h];
    if (set) return set;
    set = vk::make_set(g_tex_set);
    for (uint32_t i = 0; i < n; i++) w[i].dstSet = set;
    vkUpdateDescriptorSets(vk::device, n, w, 0, nullptr);
    return set;
}

// Records a draw into the open pass. `whole`: into this picture, without
// scissor and depth.
void emit(const DrawCall& d, const Image* whole = nullptr) {
    if (!d.pipe || !d.pipe->pipe || !d.count) return;
    VkCommandBuffer c = vk::cmd();
    if (!apply_scissor_viewport(c, whole)) return;
    if (g_cs.pipe != d.pipe->pipe) vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, g_cs.pipe = d.pipe->pipe);
    apply_dynamic_state(c, d.prim, !whole);
    if (g_cs.ubo != d.ubo) {
        g_cs.ubo = d.ubo;
        uint32_t ofs = (uint32_t)d.ubo;
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, g_gx_layout, 0, 1, &g_uni_desc, 1, &ofs);
    }
    if (d.pipe->maps) {
        VkDescriptorSet set = texture_set(d.unit, d.pipe->maps);
        if (g_cs.textures != set) {
            g_cs.textures = set;
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, g_gx_layout, 1, 1, &set, 0, nullptr);
        }
    }
    VkBuffer vb = d.geo ? g_geo_buf.buf : g_vstream.b.buf;
    if (g_cs.vertices != vb) {
        g_cs.vertices = vb;
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(c, 0, 1, &vb, &zero);
    }
    g_ops_recorded++;
    if (d.prim > 1) {
        vkCmdDraw(c, d.count, 1, d.first, 0);
        return;
    }
    if (!g_cs.indices) {  // quads (static index pattern, see setup_resources)
        g_cs.indices = true;
        vkCmdBindIndexBuffer(c, g_quad_indices.buf, 0, VK_INDEX_TYPE_UINT32);
    }
    vkCmdDrawIndexed(c, d.count / 4 * 6, 1, 0, (int32_t)d.first, 0);
}

// SKATEIT_LOG_CAMERA=file: time, camera position and view direction of every
// gameplay frame shown, to check game speed and smoothness.
FILE* camera_log() {
    static FILE* f = getenv("SKATEIT_LOG_CAMERA") ? fopen(getenv("SKATEIT_LOG_CAMERA"), "w") : nullptr;
    return f;
}
void log_blend_camera(double at_ns, const float (*v0)[4], const float (*v1)[4], float a) {
    FILE* f = camera_log();
    if (!f) return;
    fprintf(f, "%.6f", at_ns / 1e9);
    auto eye = [](const float (*m)[4], int c) {
        return -((double)m[0][c] * m[0][3] + (double)m[1][c] * m[1][3] + (double)m[2][c] * m[2][3]);
    };
    for (int c = 0; c < 3; c++) fprintf(f, " %.5f", eye(v0, c) + (eye(v1, c) - eye(v0, c)) * a);
    for (int c = 0; c < 3; c++) fprintf(f, " %.6f", v0[2][c] + (v1[2][c] - v0[2][c]) * a);
    fprintf(f, "\n");
}

CopyTex* g_shown = nullptr;  // menus: the picture last shown

// Screenshots: requested by the game thread, taken by the output thread.
std::string g_shot_request;
std::mutex g_shot_mutex;
std::atomic<int> g_shots_in_flight{0};

#include "output.inl"

#include "interp.inl"
#include "cursor.inl"

}  // namespace

// ---------------------------------------------------------------- interface

void init() {}

void cp_written(uint8_t, uint32_t) {}
void xf_written(uint32_t addr, uint32_t v) {
    g_uni_dirty = true;
    xf_uniform(addr, v);
}

void bp_written(uint8_t reg, uint32_t, uint32_t v) {
    g_uni_dirty = true;
    g_bp_dirty = true;
    if (!g_ready) return;
    if (reg >= 0xE0 && reg <= 0xE7) {
        int idx = (reg - 0xE0) / 2;
        bool konst = v & (1u << 23);
        auto s11 = [](uint32_t x) { return (int32_t)((x & 0x7FF) ^ 0x400) - 0x400; };
        int32_t(*dst)[4] = konst ? g_tev_konst : g_tev_reg;
        if (!(reg & 1)) {
            dst[idx][0] = s11(v);
            dst[idx][3] = s11(v >> 12);
        } else {
            dst[idx][2] = s11(v);
            dst[idx][1] = s11(v >> 12);
        }
        return;
    }
    switch (reg) {
    case 0x52:
        efb_copy(v);
        if (v & (1u << 14)) late_cursor::picture_done(&g_xfb_copies[g_last_xfb]);
        blend::record_copy(v);
        break;
    case 0x65: load_tlut(v); break;
    default: break;
    }
}

// The cache entry of a draw, or null if it isn't cacheable. `store`: found
// unchanged for the first time, decode it and keep the result.
static GeoEntry* geo_lookup(const uint8_t* data, uint32_t count, int vat, uint32_t stride, bool& store) {
    uint64_t key = hash_fast(data, (size_t)count * stride) ^ vtxload::format_key(vat) * 31 ^ (uint64_t)count << 48;
    if (g_geo.size() > 20000) {
        blend::g_recording = false;  // (this frame's recorded draws refer to it)
        g_geo.clear();
        g_geo_used = 0;
        submit();  // (space is written before the draws recorded with it)
    }
    auto [it, fresh] = g_geo.try_emplace(key);
    GeoEntry& e = it->second;
    if (fresh) e.ranges = vtxload::array_ranges(data, count, vat, e.range);
    if (e.ranges < 0) return nullptr;
    if (e.changes >= 3) {  // changes all the time; look again later
        if (++e.retry < 200) return nullptr;
        e.retry = 0;
        e.changes = 2;
    }
    uint64_t h = 1;
    for (int i = 0; i < e.ranges; i++) h = h * 0x100000001B3ull ^ hash_fast(mem::phys(e.range[i].addr), e.range[i].len);
    if (fresh || h != e.arrays) {
        if (!fresh) e.changes++;
        e.arrays = h;
        e.first = -1;  // (its old space is reclaimed when the cache is reset)
        return nullptr;
    }
    if (e.first >= 0) return &e;
    size_t need = (size_t)count * sizeof(vtxload::HostVertex);
    if (g_geo_used + need > kGeoSpace) {
        LOG_DBG("render: geometry cache reset (%zu draws)", g_geo.size());
        blend::g_recording = false;
        g_geo.clear();
        g_geo_used = 0;
        submit();
        return nullptr;
    }
    e.first = (int64_t)(g_geo_used / sizeof(vtxload::HostVertex));
    g_geo_used += need;
    e.changes = 0;
    store = true;
    return &e;
}

void draw(uint32_t prim, int vat, uint32_t count, const uint8_t* data, uint32_t stride) {
    if (!g_ready || count == 0) return;
    vtxload::Present pr{};
    GeoEntry* geo = nullptr;
    bool geo_store = false;
    if (count >= 48 && g_cap == CAP_OFF && !(xf(0x1026) & 1)) {
        g_geo_draws++;
        geo = geo_lookup(data, count, vat, stride, geo_store);
    }
    bool cached = geo && geo->first >= 0 && !geo_store;
    if (cached) {
        pr = geo->present;
        g_verts.n = 0;
        g_geo_hits++;
    } else {
        g_verts.reserve(count);
        g_verts.n = count;
        vtxload::load(data, count, vat, g_verts.data(), pr);
    }

    PipeKey key;
    make_keys(key, pr, prim);
    // While a new pipeline is built, the object keeps the one it had (its light
    // or shadow setup changed); leaving it out made it flicker. One seen for the
    // first time is left out for those frames, except characters: they are waited for.
    static std::unordered_map<uint64_t, Pipeline*> last_pipe;
    uint64_t object = (uint64_t)(texreg(0x94, 0xB4, 0) & 0xFFFFFF) << 32 ^ (uint64_t)count << 8 ^ (uint64_t)pr.nrm << 1 ^ (xf(0x1026) & 1);
    Pipeline* before = nullptr;
    if (auto it = last_pipe.find(object); it != last_pipe.end() && it->second->pipe && it->second->key->shape == key.shape) before = it->second;
    bool in_game = blend::wanted(), character = pr.nrm && !geo;
    Pipeline* pipe = get_pipeline(key, in_game && (before || (!(xf(0x1026) & 1) && !character)), in_game ? (character ? 60 : 3) : 0);
    if (pipe) {
        if (pipe != before) {
            if (last_pipe.size() > 20000) last_pipe.clear();
            last_pipe[object] = pipe;
        }
    } else {
        pipe = before;
    }
    if (!pipe) {
        if (geo_store) geo->first = -1;  // (its vertices were not stored)
        return;
    }

    if (g_uni_dirty) {
        g_uni_dirty = false;
        if (g_bp_dirty) {
            g_bp_dirty = false;
            fill_bp_uniforms();
        }
        blend::g_uni_off = g_ustream.put(&g_uni, sizeof(g_uni), g_ubo_align);
        blend::g_uni_serial++;
    }

    // Textures referenced by enabled TEV stages.
    const uint32_t used = pipe->maps;
    for (int m = 0; m < 8; m++)
        if (used & (1u << m)) bind_texture(m);
    if (prompts::enabled()) {
        apply_prompt_icons(used);
        apply_scheme_art(used);
    }
    for (int m = 0; m < 8; m++)
        if ((used & (1u << m)) && g_map_hash[m] && prompts::is_profile_badge(g_map_hash[m])) note_badge(g_map_hash[m]);

    if (!geo && late_cursor::take(*pipe, prim, count, used)) return;

    VkQueryPool cap_query = VK_NULL_HANDLE;
    if (g_cap == CAP_ON) {
        cap_draw(prim, vat, count, key.prog, g_verts.data());
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_OCCLUSION;
        qi.queryCount = 1;
        static VkQueryPool pool = VK_NULL_HANDLE;
        if (!pool) vk::check(vkCreateQueryPool(vk::device, &qi, nullptr, &pool), "creating a query pool");
        cap_query = pool;
    }

    static uint64_t cam_frame = ~0ull;
    if (camera_log() && !cached && !blend::wanted() && cam_frame != g_xfb_count && count > 5000 && !(xf(0x1026) & 1)) {
        cam_frame = g_xfb_count;
        const float(*m)[4] = &g_uni.xf_mtx[g_verts[0].mtx[0]];
        log_blend_camera((double)SDL_GetTicksNS(), m, m, 1.0f);
    }
    constexpr size_t kVs = sizeof(vtxload::HostVertex);
    if (geo && geo_store) {
        size_t bytes = count * kVs;
        VkBufferCopy bc{g_staging.put(g_verts.data(), bytes, 16), (VkDeviceSize)geo->first * kVs, bytes};
        vkCmdCopyBuffer(vk::setup_cmd(), g_staging.b.buf, g_geo_buf.buf, 1, &bc);
        geo->present = pr;
        geo->row = g_verts[0].mtx[0];
        for (int i = 0; i < blend::kSamples; i++) memcpy(geo->sample[i], g_verts[(size_t)i * (count - 1) / (blend::kSamples - 1)].pos, 12);
    }
    uint32_t first = geo ? (uint32_t)geo->first : (uint32_t)(g_vstream.put(g_verts.data(), count * kVs, kVs) / kVs);
    efb_pass();
    if (cap_query) {
        vkResetQueryPool(vk::device, cap_query, 0, 1);
        vkCmdBeginQuery(vk::cmd(), cap_query, 0, 0);
    }
    emit({pipe, blend::g_uni_off, g_unit, geo != nullptr, prim, first, count});
    blend::record_draw(*pipe, prim, count, first, pr.nrm, geo, key.prog.vs);
    if (cap_query) {
        vkCmdEndQuery(vk::cmd(), cap_query, 0);
        vk::drawn.wait(submit(), UINT64_MAX);
        uint32_t samples = 0;  // (without the precise query feature: just zero or not)
        vkGetQueryPoolResults(vk::device, cap_query, 0, 1, 4, &samples, 4, VK_QUERY_RESULT_WAIT_BIT);
        // First vertex in view space via its position matrix.
        const vtxload::HostVertex& v = g_verts[0];
        int pi = v.mtx[0];
        float vp[3];
        for (int r = 0; r < 3; r++)
            vp[r] = f32(xf(pi * 4 + r * 4)) * v.pos[0] + f32(xf(pi * 4 + r * 4 + 1)) * v.pos[1] +
                    f32(xf(pi * 4 + r * 4 + 2)) * v.pos[2] + f32(xf(pi * 4 + r * 4 + 3));
        if (g_cap_log)
            fprintf(g_cap_log, "   => samples %u  mtx %d view %.1f,%.1f,%.1f  proj %s %.3f %.3f %.3f %.3f %.3f %.3f\n", samples,
                    pi, vp[0], vp[1], vp[2], (xf(0x1026) & 1) ? "ortho" : "persp", f32(xf(0x1020)), f32(xf(0x1021)),
                    f32(xf(0x1022)), f32(xf(0x1023)), f32(xf(0x1024)), f32(xf(0x1025)));
    }
}

void invalidate_vertex_cache() {}
void flush() {}

// The game stopped drawing although interrupts still arrive (this runs in one):
// log where it is stuck, once per hang, so the log of a freeze is useful.
static void watch_for_hang() {
    static uint64_t frames = 0, since = 0;
    static int dumps = 0;
    uint64_t f = g_frames_done.load(std::memory_order_relaxed), t = SDL_GetTicksNS();
    if (f != frames || !since) {
        frames = f;
        since = t;
        dumps = 0;
        return;
    }
    if (f < 300 || dumps >= 3 || t - since < 3000000000ull + (uint64_t)dumps * 700000000ull) return;
    if (!dumps) LOG_ERR("game: no new frame for 3 s, logging what the game is doing");
    dumps++;
    g_dump_request = 1;
    g_irq_pending = 1;
}

// Game thread, per retrace: window/input events here (SDL wants them on the
// thread that created the window), the frame itself on the render thread.
static void on_vblank() {
    poll_events();
    watch_for_hang();
    gx::submit_present(hw::vi::xfb_address());
}

void gpu_thread_begin() {}
void gpu_thread_end() {
    submit();
    stop_builders();
    output::stop();
}
double display_hz() {
    if (!g_window) return 60.0;
    const SDL_DisplayMode* m = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_window));
    return m && m->refresh_rate > 1.0f ? (double)m->refresh_rate : 60.0;
}
void stop() {
    gx::stop_gpu_thread();
    stop_builders();  // (still running without a render thread)
    output::stop();
}

namespace {
uint64_t g_last_swap_ns = 0;
uint64_t now_ns() { return SDL_GetTicksNS(); }
}  // namespace

// Lets pending screenshot writes finish before the process exits.
void wait_screenshots() {
    auto pending = [] {
        std::lock_guard<std::mutex> lk(g_shot_mutex);
        return !g_shot_request.empty();
    };
    // Called on the game thread, which also queues the presentations: queue
    // one so a pending request is taken.
    if (pending()) gx::submit_present(hw::vi::xfb_address());
    for (int i = 0; i < 500 && (pending() || g_shots_in_flight.load() > 0); i++) SDL_Delay(10);
}

void request_screenshot(const std::string& path) {
    std::lock_guard<std::mutex> lk(g_shot_mutex);
    g_shot_request = path;
}
bool profile_icon_screen() { return SDL_GetTicksNS() < g_icon_screen_until_ns.load(std::memory_order_relaxed); }
void request_capture(const std::string& dir) { g_cap_dir = dir; g_cap = CAP_ARMED; }

void apply_settings() {
    if (!g_ready) return;
    g_widescreen = config::s.aspect != config::ASPECT_4_3;
    if (config::s.render_scale != g_scale || usable_samples(config::s.msaa) != g_efb.samples) g_efb_dirty = true;
}

bool create_window(int width, int height, bool fullscreen) {
    app_icon::set_metadata();
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        // e.g. Wayland with no active output: try the other video drivers.
        LOG_WARN("SDL video init failed: %s; trying other video drivers", SDL_GetError());
        bool ok = false;
        for (int i = 0; i < SDL_GetNumVideoDrivers() && !ok; i++) {
            const char* drv = SDL_GetVideoDriver(i);
            if (!strcmp(drv, "offscreen") || !strcmp(drv, "dummy")) continue;
            SDL_SetHint(SDL_HINT_VIDEO_DRIVER, drv);
            ok = SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD);
            if (ok) LOG_INFO("render: using video driver '%s'", drv);
        }
        if (!ok) {
            LOG_ERR("SDL video init failed: %s", SDL_GetError());
            return false;
        }
    }
    auto fail = [](const std::string& why) {
        LOG_ERR("render: %s", why.c_str());
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Skate It Recomp", why.c_str(), g_window);
        return false;
    };
    if (!SDL_Vulkan_LoadLibrary(nullptr)) return fail(std::string("Skate It Recomp needs a graphics driver with Vulkan 1.3.\n\n") + SDL_GetError());
    Uint64 flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY |
                   (fullscreen ? SDL_WINDOW_FULLSCREEN : 0);
    g_window = SDL_CreateWindow("Skate It", width, height, flags);
    if (!g_window) {
        LOG_ERR("window creation failed: %s", SDL_GetError());
        return false;
    }
    app_icon::apply(g_window);
    std::string error;
    if (!vk::create(g_window, error)) return fail(error);
    g_scale = config::s.render_scale;

    create_efb();
    memset(g_tev_reg, 0, sizeof(g_tev_reg));
    memset(g_tev_konst, 0, sizeof(g_tev_konst));
    if (!setup_resources()) return fail("The graphics card doesn't have enough free memory for the game.");

    // Debug: SKATEIT_DUMP_PROMPTS=<dir> writes the generated prompt icons as PNGs.
    if (const char* dir = getenv("SKATEIT_DUMP_PROMPTS")) {
        for (int i = 1; i < prompts::ICON_COUNT; i++) {
            for (int which = 0; which < 2; which++) {
                const prompts::Image& im = which ? prompts::mask((prompts::Icon)i) : prompts::color((prompts::Icon)i);
                if (SDL_Surface* sf = SDL_CreateSurfaceFrom(im.w, im.h, SDL_PIXELFORMAT_ABGR8888, (void*)im.rgba.data(), im.w * 4)) {
                    std::string path = std::string(dir) + "/" + prompts::name((prompts::Icon)i) + (which ? "_mask.png" : ".png");
                    SDL_SavePNG(sf, path.c_str());
                    SDL_DestroySurface(sf);
                }
            }
        }
    }
    start_builders();
    load_shader_cache();
    if (!output::start()) return fail("The window can't be drawn to with Vulkan.");
    host_input::init();
    hw::on_vblank = on_vblank;
    profiler::snapshot_maps();
    g_ready = true;
    apply_settings();
    submit();
    gx::start_gpu_thread();
    return true;
}

static void log_stats() {
    static uint64_t t0 = 0, xfb0 = 0, pres0 = 0, ax0 = 0, under0 = 0, draws0 = 0, idle0 = 0, late0 = 0, stale0 = 0, axlate0 = 0, auxrep0 = 0, outrep0 = 0;
    uint64_t presented = output::g_shown_count.load(std::memory_order_relaxed);
    uint64_t t = SDL_GetTicksNS();
    if (!t0) t0 = t;
    if (t - t0 < 5000000000ull) return;
    double sec = (t - t0) / 1e9;
    uint64_t xfb = g_xfb_count, ax_frames = ax::g_frames, under = audio::g_underruns, draws = gx::stats.draws;
    uint64_t idle = cpu::g_idle_ns;
    LOG_INFO("perf: game %.1f fps (cpu idle %.0f%%), shown %.1f fps, %.0f draws/frame, %zu shaders | audio %.0f%% speed, "
             "queue %d ms, %llu underruns, %llu late (max %.1f ms), %llu stale (aux %llu, ax %llu), %llu ax late, %llu voices",
             (xfb - xfb0) / sec, (idle - idle0) / 1e9 / sec * 100, (presented - pres0) / sec,
             (xfb - xfb0) ? (double)(draws - draws0) / (xfb - xfb0) : 0.0,
             g_pipelines.size(), (ax_frames - ax0) / sec / (32000.0 / 96) * 100, audio::queue_ms(),
             (unsigned long long)(under - under0), (unsigned long long)(audio::g_late_blocks - late0),
             audio::g_max_late_us / 1000.0, (unsigned long long)(audio::g_stale_blocks - stale0),
             (unsigned long long)(ax::g_aux_repeats - auxrep0), (unsigned long long)(ax::g_out_repeats - outrep0),
             (unsigned long long)(ax::g_assert_count - axlate0), (unsigned long long)ax::g_voices);
    if (cpu::g_timing) {
        LOG_INFO("timing: geometry cache: %.0f%% of draws, %zu entries, %.0f MB", 100.0 * (double)g_geo_hits / (double)std::max<uint64_t>(1, g_geo_draws),
                 g_geo.size(), (double)g_geo_used / 1048576.0);
        g_geo_hits = g_geo_draws = 0;
        LOG_INFO("timing: blending: commands %.1f ms, blended frame %.2f ms, GPU %.1f + %.1f ms, delay %.1f ms, %.0f fps wanted, "
                 "%llu blended, %llu skipped, %llu cuts, %llu repeated and %llu double steps",
                 blend::g_parse_ns / 1e6, blend::g_replay_ns / 1e6, blend::g_gpu_main.ns / 1e6, blend::g_gpu_blend.ns / 1e6,
                 blend::g_delay / 1e6, blend::g_load.rate > 0 ? blend::g_load.rate : blend::g_rate.load(),
                 (unsigned long long)blend::g_blended, (unsigned long long)output::g_skipped.load(),
                 (unsigned long long)blend::g_cuts, (unsigned long long)blend::g_repeats, (unsigned long long)blend::g_doubles);
        static uint64_t prev[cpu::T_COUNT] = {}, prevc[cpu::T_COUNT] = {};
        double ms[cpu::T_COUNT], n[cpu::T_COUNT];
        for (int i = 0; i < cpu::T_COUNT; i++) {
            ms[i] = (cpu::g_time_ns[i] - prev[i]) / 1e6 / sec; prev[i] = cpu::g_time_ns[i];
            n[i] = (cpu::g_count[i] - prevc[i]) / sec; prevc[i] = cpu::g_count[i];
        }
        LOG_INFO("timing (ms per second): sim %.0f (%.0f steps), presentation %.0f (%.0f calls; gx %.0f inside), present %.0f, idle %.0f",
                 ms[cpu::T_SIM], n[cpu::T_SIM], ms[cpu::T_PRES], n[cpu::T_PRES], ms[cpu::T_GX], ms[cpu::T_PRESENT], (idle - idle0) / 1e6 / sec);
        static uint64_t d0 = 0, e0 = 0, c0 = 0;
        LOG_INFO("timing: irq checks %.0f/s, decrementer %.0f/s, external %.0f/s", (cpu::g_irq_checks - c0) / sec,
                 (cpu::g_irq_dec - d0) / sec, (cpu::g_irq_ext - e0) / sec);
        d0 = cpu::g_irq_dec; e0 = cpu::g_irq_ext; c0 = cpu::g_irq_checks;
    }
    axlate0 = ax::g_assert_count;
    auxrep0 = ax::g_aux_repeats;
    outrep0 = ax::g_out_repeats;
    late0 = audio::g_late_blocks;
    stale0 = audio::g_stale_blocks;
    audio::g_max_late_us = 0;
    idle0 = idle;
    t0 = t; xfb0 = xfb; pres0 = presented; ax0 = ax_frames; under0 = under; draws0 = draws;
}

// Between game frames: read the mouse / stick and show the picture again if
// the cursor moved, up to the FPS cap.
void menu_poll() {
    static uint64_t last = 0;
    if (!g_ready || !gx::threaded() || !late_cursor::g_visible.load(std::memory_order_relaxed)) return;
    double hz = config::s.fps_cap > 0 ? std::min(config::s.fps_cap, 240) : 240;
    if (config::s.vsync) hz = std::min(hz, display_hz());
    if (hz < 70) return;  // the game's own frames are enough
    uint64_t t = SDL_GetTicksNS();
    if (t - last < (uint64_t)(1e9 / hz)) return;
    last = t;
    poll_events();
    gx::submit_present(hw::vi::xfb_address());
}
void set_blend_rate(double hz) { blend::g_rate.store(hz, std::memory_order_relaxed); }

void present(uint32_t xfb_phys) {
    if (!g_ready) return;
    cpu::ScopedTime st(cpu::T_PRESENT);
    if (!gx::threaded()) poll_events();
    log_stats();
    if (blend::active()) return;  // blended frames are on their way
    // Prefer the XFB the VI scans out; fall back to the latest display copy.
    CopyTex* c = nullptr;
    auto it = g_xfb_copies.find(xfb_phys & 0x1FFFFFE0);
    // A copy at the scanned-out address that is several frames older than
    // the newest one is stale (the game copied elsewhere, e.g. with another
    // buffer layout): showing it flashed old frames such as the title screen.
    if (it != g_xfb_copies.end() && it->second.frame + 4 >= g_xfb_count) c = &it->second;
    else if (g_last_xfb_serial) c = &g_xfb_copies[g_last_xfb];
    bool fresh = c && c->tex && c->serial != g_presented_serial;
    bool cursor_moved = !fresh && g_shown && late_cursor::moved(g_shown);
    if (!fresh && !cursor_moved) return;  // (the output thread keeps the settings menu alive)
    if (!fresh) c = g_shown;

    // FPS cap: frames are shown on a steady schedule of 1/cap; one arriving
    // a little early (timing jitter) still counts for its slot, so a game
    // rate at or just under the cap never loses frames.
    uint64_t t = now_ns();
    int cap = config::s.fps_cap;
    if (cap > 0) {
        uint64_t period = 1000000000ull / (uint64_t)cap;
        if (g_last_swap_ns && t + period / 4 < g_last_swap_ns + period) return;
        g_last_swap_ns = (g_last_swap_ns && t < g_last_swap_ns + 2 * period) ? std::max(t - period / 4, g_last_swap_ns + period) : t;
    } else {
        g_last_swap_ns = t;
    }
    if (fresh) {
        g_presented_serial = c->serial;
        g_shown = c;
        g_frame++;
        trim_textures();
    }

    CopyTex* out = output::acquire();
    if (!out) return;
    late_cursor::compose(c, *out);
    output::queue(out, SDL_GetTicksNS(), 0, 0);
}

bool poll_events() {
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        if (e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
            LOG_INFO("window closed");
            config::save();
            begin_exit();
            gx::stop_gpu_thread();
            shutdown();
            finish_exit();
        }
        if (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_F11 && !e.key.repeat) {
            config::s.fullscreen = !(SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN);
            SDL_SetWindowFullscreen(g_window, config::s.fullscreen);
            config::save();
        }
        if (e.type == SDL_EVENT_WINDOW_RESIZED && e.window.windowID == SDL_GetWindowID(g_window) && !(SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN)) {
            config::s.window_width = e.window.data1;
            config::s.window_height = e.window.data2;
        }
        if (overlay::process_event(e)) continue;
        host_input::handle_event(e);
    }
    overlay::pump();
    host_input::update(g_window);
    return true;
}

void shutdown() {
    stop_builders();
    output::stop();
    output::destroy();
    vk::destroy();
    if (g_window) SDL_DestroyWindow(g_window);
    g_window = nullptr;
}

}  // namespace render

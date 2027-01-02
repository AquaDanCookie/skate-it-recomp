#include "vk.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cstring>
#include <deque>
#include <memory>

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <SPIRV/GlslangToSpv.h>

#include "../log.h"

#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#endif
#include <vk_mem_alloc.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace vk {

#define X(name) PFN_##name name = nullptr;
SKATEIT_VK_INSTANCE_FUNCS(X)
SKATEIT_VK_SURFACE_FUNCS(X)
SKATEIT_VK_DEVICE_FUNCS(X)
#undef X

VkInstance instance = VK_NULL_HANDLE;
VkPhysicalDevice gpu = VK_NULL_HANDLE;
VkDevice device = VK_NULL_HANDLE;
VkSurfaceKHR surface = VK_NULL_HANDLE;
uint32_t family = 0;
Queue draw_queue, show_queue;
VkPhysicalDeviceLimits limits{};
VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
VkSampleCountFlags sample_counts = VK_SAMPLE_COUNT_1_BIT;
bool has_logic_op = false, has_anisotropy = false;
Timeline drawn;

namespace {

const char* const kNeeded = "Skate It Recomp needs a graphics card and driver with Vulkan 1.3.";

VmaAllocator g_alloc = nullptr;
PFN_vkGetInstanceProcAddr g_get_proc = nullptr;
VkDebugUtilsMessengerEXT g_messenger = VK_NULL_HANDLE;
std::mutex g_queue_mutex[2];

VKAPI_ATTR VkBool32 VKAPI_CALL on_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                          const VkDebugUtilsMessengerCallbackDataEXT* d, void*) {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) LOG_ERR("vulkan: %s", d->pMessage);
    else LOG_WARN("vulkan: %s", d->pMessage);
    return VK_FALSE;
}

std::string with_detail(const std::string& detail) { return std::string(kNeeded) + "\n\n" + detail; }

// SKATEIT_VK_VALIDATE=1 loads the validation layer and logs what it reports.
bool make_instance(std::string& error) {
    if (!SDL_Vulkan_LoadLibrary(nullptr)) {
        error = with_detail(std::string("No Vulkan driver was found: ") + SDL_GetError());
        return false;
    }
    g_get_proc = (PFN_vkGetInstanceProcAddr)SDL_Vulkan_GetVkGetInstanceProcAddr();
    auto version_of = (PFN_vkEnumerateInstanceVersion)g_get_proc(nullptr, "vkEnumerateInstanceVersion");
    auto create_instance = (PFN_vkCreateInstance)g_get_proc(nullptr, "vkCreateInstance");
    uint32_t version = VK_API_VERSION_1_0;
    if (version_of) version_of(&version);
    if (version < VK_API_VERSION_1_3) {
        error = with_detail("The installed Vulkan runtime is older. Updating the graphics driver usually helps.");
        return false;
    }
    Uint32 n = 0;
    const char* const* need = SDL_Vulkan_GetInstanceExtensions(&n);
    std::vector<const char*> exts(need, need + n), layers;
    const bool validate = getenv("SKATEIT_VK_VALIDATE") != nullptr;
    if (validate) {
        layers.push_back("VK_LAYER_KHRONOS_validation");
        exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Skate It Recomp";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = (uint32_t)exts.size();
    ci.ppEnabledExtensionNames = exts.data();
    ci.enabledLayerCount = (uint32_t)layers.size();
    ci.ppEnabledLayerNames = layers.data();
    VkResult r = create_instance(&ci, nullptr, &instance);
    if (r != VK_SUCCESS) {
        error = with_detail("Vulkan could not be started (error " + std::to_string((int)r) + ").");
        return false;
    }
#define X(name) name = (PFN_##name)g_get_proc(instance, #name);
    SKATEIT_VK_INSTANCE_FUNCS(X)
    SKATEIT_VK_SURFACE_FUNCS(X)
#undef X
    if (validate) {
        auto make = (PFN_vkCreateDebugUtilsMessengerEXT)g_get_proc(instance, "vkCreateDebugUtilsMessengerEXT");
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        mi.pfnUserCallback = on_message;
        if (make) make(instance, &mi, nullptr, &g_messenger);
        LOG_INFO("render: Vulkan validation on");
    }
    return true;
}

void drop_instance() {
    if (g_messenger) {
        auto drop = (PFN_vkDestroyDebugUtilsMessengerEXT)g_get_proc(instance, "vkDestroyDebugUtilsMessengerEXT");
        if (drop) drop(instance, g_messenger, nullptr);
        g_messenger = VK_NULL_HANDLE;
    }
    if (instance) vkDestroyInstance(instance, nullptr);
    instance = VK_NULL_HANDLE;
}

struct Candidate {
    VkPhysicalDevice dev = VK_NULL_HANDLE;
    std::string name;
    uint32_t family = 0, queues = 0;
    int score = 0;
    bool logic_op = false, anisotropy = false, global_priority = false;
};

// What a GPU lacks (empty = usable).
std::string examine(VkPhysicalDevice dev, Candidate& c) {
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    vkGetPhysicalDeviceProperties2(dev, &p);
    c.dev = dev;
    c.name = p.properties.deviceName;
    if (p.properties.apiVersion < VK_API_VERSION_1_3)
        return "its driver supports Vulkan " + std::to_string(VK_API_VERSION_MAJOR(p.properties.apiVersion)) + "." +
               std::to_string(VK_API_VERSION_MINOR(p.properties.apiVersion)) + " only";
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    vkGetPhysicalDeviceFeatures2(dev, &f);
    if (!f.features.dualSrcBlend) return "it can't blend with two sources";
    c.logic_op = f.features.logicOp;
    c.anisotropy = f.features.samplerAnisotropy;
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(dev, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(dev, nullptr, &n, ext.data());
    bool swapchain = false;
    for (const auto& e : ext) {
        if (!strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) swapchain = true;
        if (!strcmp(e.extensionName, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME)) c.global_priority = true;
    }
    if (!swapchain) return "it can't show pictures in a window";
    vkGetPhysicalDeviceQueueFamilyProperties(dev, &n, nullptr);
    std::vector<VkQueueFamilyProperties> fam(n);
    vkGetPhysicalDeviceQueueFamilyProperties(dev, &n, fam.data());
    for (uint32_t i = 0; i < n; i++) {
        if (!(fam[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
        VkBool32 shows = surface == VK_NULL_HANDLE;
        if (surface) vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, surface, &shows);
        if (!shows) continue;
        c.family = i;
        c.queues = fam[i].queueCount;
        switch (p.properties.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: c.score = 4; break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: c.score = 3; break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: c.score = 2; break;
        default: c.score = 1; break;
        }
        return "";
    }
    return "it can't draw to this screen";
}

// The best usable GPU; SKATEIT_GPU=<part of its name> picks another one.
bool pick_gpu(Candidate& best, std::string& error) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance, &n, devs.data());
    const char* want = getenv("SKATEIT_GPU");
    std::string why;
    for (VkPhysicalDevice d : devs) {
        Candidate c;
        std::string lacks = examine(d, c);
        if (!lacks.empty()) {
            why += c.name + ": " + lacks + ".\n";
            LOG_INFO("render: %s can't be used: %s", c.name.c_str(), lacks.c_str());
            continue;
        }
        if (want && c.name.find(want) != std::string::npos) c.score += 10;
        if (c.score > best.score) best = c;
    }
    if (best.dev) return true;
    error = with_detail(devs.empty() ? "No graphics card with a Vulkan driver was found." : why + "\nUpdating the graphics driver may help.");
    return false;
}

bool make_device(Candidate c, std::string& error) {
    gpu = c.dev;
    family = c.family;
    // SKATEIT_VK_BASIC=1: as on a GPU that has only what is required.
    const bool basic = getenv("SKATEIT_VK_BASIC") != nullptr;
    if (basic) c.queues = 1, c.logic_op = c.global_priority = false;
    has_logic_op = c.logic_op;
    has_anisotropy = c.anisotropy;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = f13.synchronization2 = f13.shaderDemoteToHelperInvocation = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.timelineSemaphore = f12.hostQueryReset = VK_TRUE;
    f12.pNext = &f13;
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f.pNext = &f12;
    f.features.dualSrcBlend = VK_TRUE;
    f.features.logicOp = has_logic_op;
    f.features.samplerAnisotropy = has_anisotropy;

    // Two queues where possible: showing a picture may wait for the screen and
    // must not hold up the drawing of the next ones.
    const float prio[2] = {1.0f, 1.0f};
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family;
    qi.queueCount = std::min(c.queues, 2u);
    qi.pQueuePriorities = prio;
    // The GPU serves the game before background programs, where that is allowed.
    VkDeviceQueueGlobalPriorityCreateInfoKHR high{VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR};
    high.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
    std::vector<const char*> ext = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (c.global_priority) {
        ext.push_back(VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME);
        qi.pNext = &high;
    }
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.pNext = &f;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.enabledExtensionCount = (uint32_t)ext.size();
    di.ppEnabledExtensionNames = ext.data();
    VkResult r = vkCreateDevice(gpu, &di, nullptr, &device);
    bool is_high = qi.pNext && r == VK_SUCCESS;
    if (r != VK_SUCCESS && qi.pNext) {
        qi.pNext = nullptr;
        r = vkCreateDevice(gpu, &di, nullptr, &device);
    }
    if (r != VK_SUCCESS) {
        error = with_detail(c.name + " could not be started (error " + std::to_string((int)r) + ").");
        return false;
    }
#define X(fn)                                                                    \
    fn = (PFN_##fn)vkGetDeviceProcAddr(device, #fn);                             \
    if (!fn) {                                                                   \
        error = with_detail(c.name + "'s driver lacks the function " #fn "."); \
        return false;                                                            \
    }
    SKATEIT_VK_DEVICE_FUNCS(X)
#undef X
    vkGetDeviceQueue(device, family, 0, &draw_queue.q);
    vkGetDeviceQueue(device, family, qi.queueCount - 1, &show_queue.q);
    draw_queue.m = &g_queue_mutex[0];
    show_queue.m = &g_queue_mutex[qi.queueCount - 1];

    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p.pNext = &p12;
    vkGetPhysicalDeviceProperties2(gpu, &p);
    limits = p.properties.limits;
    sample_counts = limits.framebufferColorSampleCounts & limits.framebufferDepthSampleCounts;
    // The Wii's depth buffer has 24 bits; not every GPU has that format.
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(gpu, VK_FORMAT_X8_D24_UNORM_PACK32, &fp);
    constexpr VkFormatFeatureFlags kDepth = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    depth_format = (fp.optimalTilingFeatures & kDepth) == kDepth && !basic ? VK_FORMAT_X8_D24_UNORM_PACK32 : VK_FORMAT_D32_SFLOAT;
    LOG_INFO("render: Vulkan on %s (%s %s), GPU priority %s, %u queue%s", c.name.c_str(), p12.driverName, p12.driverInfo,
             is_high ? "high" : "normal", qi.queueCount, qi.queueCount > 1 ? "s" : "");

    VmaVulkanFunctions vf{};
    vf.vkGetInstanceProcAddr = g_get_proc;
    vf.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    VmaAllocatorCreateInfo ai{};
    ai.physicalDevice = gpu;
    ai.device = device;
    ai.instance = instance;
    ai.vulkanApiVersion = VK_API_VERSION_1_3;
    ai.pVulkanFunctions = &vf;
    if (vmaCreateAllocator(&ai, &g_alloc) != VK_SUCCESS) {
        error = with_detail("The graphics memory could not be set up.");
        return false;
    }
    return true;
}

}  // namespace

bool check(VkResult r, const char* what) {
    if (r >= 0) return true;
    LOG_ERR("render: %s failed (Vulkan error %d)", what, (int)r);
    if (r == VK_ERROR_DEVICE_LOST) {
        LOG_ERR("render: the graphics driver stopped; ending the game");
        begin_exit();
        finish_exit();
    }
    return false;
}

std::string probe() {
    std::string error;
    Candidate c;
    if (make_instance(error)) pick_gpu(c, error);
    drop_instance();
    SDL_Vulkan_UnloadLibrary();
    return error;
}

bool create(SDL_Window* window, std::string& error) {
    if (!make_instance(error)) return false;
    if (!SDL_Vulkan_CreateSurface(window, instance, nullptr, &surface)) {
        error = with_detail(std::string("The window can't be drawn to: ") + SDL_GetError());
        return false;
    }
    Candidate c;
    if (!pick_gpu(c, error) || !make_device(c, error)) return false;
    drawn.create();
    return true;
}

// ---------------------------------------------------------------- timeline

void Timeline::create() {
    VkSemaphoreTypeCreateInfo t{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    t.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    ci.pNext = &t;
    check(vkCreateSemaphore(device, &ci, nullptr, &sem), "creating a semaphore");
}

bool Timeline::done(uint64_t v) {
    if (v <= seen.load(std::memory_order_acquire)) return true;
    uint64_t now = 0;
    if (!check(vkGetSemaphoreCounterValue(device, sem, &now), "reading a semaphore")) return true;
    uint64_t old = seen.load(std::memory_order_relaxed);
    while (now > old && !seen.compare_exchange_weak(old, now, std::memory_order_release)) {}
    return v <= now;
}

bool Timeline::wait(uint64_t v, uint64_t timeout_ns) {
    if (done(v)) return true;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &v;
    VkResult r = vkWaitSemaphores(device, &wi, timeout_ns);
    if (r == VK_TIMEOUT) return false;
    check(r, "waiting for the GPU");
    return true;
}

// ---------------------------------------------------------------- memory

Buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, Memory where) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    if (where == Memory::Upload) {
        ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        // Video memory the CPU can write to is best for data drawn from, if all
        // of it is reachable and not just the classic 256 MB window.
        const VkPhysicalDeviceMemoryProperties* mp = nullptr;
        vmaGetMemoryProperties(g_alloc, &mp);
        VkDeviceSize open = 0;
        constexpr VkMemoryPropertyFlags kOpen = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
            if ((mp->memoryTypes[i].propertyFlags & kOpen) == kOpen)
                open = std::max(open, mp->memoryHeaps[mp->memoryTypes[i].heapIndex].size);
        bool staging = !(usage & ~(VkBufferUsageFlags)VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        ai.usage = !staging && open > (2ull << 30) ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE : VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    } else if (where == Memory::Readback) {
        ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    }
    VmaAllocationInfo info{};
    if (!check(vmaCreateBuffer(g_alloc, &bi, &ai, &b.buf, &b.mem, &info), "allocating a buffer")) return {};
    b.map = (uint8_t*)info.pMappedData;
    return b;
}

void free_buffer(Buffer& b) {
    if (b.buf) vmaDestroyBuffer(g_alloc, b.buf, b.mem);
    b = {};
}

void invalidate(const Buffer& b) { vmaInvalidateAllocation(g_alloc, b.mem, 0, VK_WHOLE_SIZE); }

static bool is_depth(VkFormat f) { return f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D32_SFLOAT; }

Image make_image(uint32_t w, uint32_t h, uint32_t levels, VkSampleCountFlagBits samples, VkFormat format, VkImageUsageFlags usage) {
    Image im;
    im.w = w;
    im.h = h;
    im.levels = levels;
    im.samples = samples;
    im.format = format;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {w, h, 1};
    ci.mipLevels = levels;
    ci.arrayLayers = 1;
    ci.samples = samples;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    if (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) ai.priority = 1.0f;
    if (!check(vmaCreateImage(g_alloc, &ci, &ai, &im.image, &im.mem, nullptr), "allocating an image")) return {};
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {(VkImageAspectFlags)(is_depth(format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, levels, 0, 1};
    check(vkCreateImageView(device, &vi, nullptr, &im.view), "creating an image view");
    return im;
}

uint64_t image_bytes(const Image& im) {
    uint64_t n = (uint64_t)im.w * im.h * 4 * (uint64_t)im.samples;
    return im.levels > 1 ? n * 4 / 3 : n;
}

void transition(VkCommandBuffer c, Image& im, VkImageLayout to, bool discard) {
    struct Use {
        VkPipelineStageFlags2 stage;
        VkAccessFlags2 write, read;
    };
    auto use = [](VkImageLayout l) -> Use {
        constexpr VkPipelineStageFlags2 kDepthTests = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        switch (l) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT};
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
            // (a depth resolve counts as color attachment output)
            return {kDepthTests | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT};
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, 0, VK_ACCESS_2_TRANSFER_READ_BIT};
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, 0};
        // (chains with the wait for the window's image)
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0};
        default: return {VK_PIPELINE_STAGE_2_NONE, 0, 0};
        }
    };
    Use a = use(im.layout), b = use(to);
    if (im.layout == to && !a.write) return;  // reading again
    VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    ib.srcStageMask = a.stage;
    ib.srcAccessMask = a.write;
    ib.dstStageMask = b.stage;
    ib.dstAccessMask = b.write | b.read;
    ib.oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : im.layout;
    ib.newLayout = to;
    ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = im.image;
    ib.subresourceRange = {(VkImageAspectFlags)(is_depth(im.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0,
                           VK_REMAINING_MIP_LEVELS, 0, 1};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 1;
    d.pImageMemoryBarriers = &ib;
    vkCmdPipelineBarrier2(c, &d);
    im.layout = to;
}

// ---------------------------------------------------------------- recording

namespace {

struct Batch {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer main = VK_NULL_HANDLE, setup = VK_NULL_HANDLE;
    bool has_setup = false;
    std::vector<VkDescriptorPool> sets;
    size_t set_pool = 0;
    uint64_t value = 0;
};
std::deque<std::unique_ptr<Batch>> g_batches;  // submitted, oldest first
std::unique_ptr<Batch> g_now;                  // being recorded
constexpr size_t kMaxBatches = 48;

struct Retired {
    Image image;
    VkPipeline pipe = VK_NULL_HANDLE;
    uint64_t value = 0;
};
std::deque<Retired> g_retired;

void destroy_image(Image& im) {
    if (im.view) vkDestroyImageView(device, im.view, nullptr);
    if (im.image) vmaDestroyImage(g_alloc, im.image, im.mem);
    im = {};
}

void collect() {
    while (!g_retired.empty() && drawn.done(g_retired.front().value)) {
        Retired& r = g_retired.front();
        destroy_image(r.image);
        if (r.pipe) vkDestroyPipeline(device, r.pipe, nullptr);
        g_retired.pop_front();
    }
}

void begin(VkCommandBuffer c) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(c, &bi), "recording commands");
}

Batch& current() {
    if (g_now) return *g_now;
    collect();
    if (!g_batches.empty() && (drawn.done(g_batches.front()->value) || g_batches.size() >= kMaxBatches)) {
        drawn.wait(g_batches.front()->value, UINT64_MAX);
        g_now = std::move(g_batches.front());
        g_batches.pop_front();
        vkResetCommandPool(device, g_now->pool, 0);
        for (VkDescriptorPool p : g_now->sets) vkResetDescriptorPool(device, p, 0);
    } else {
        g_now = std::make_unique<Batch>();
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pi.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &pi, nullptr, &g_now->pool), "creating a command pool");
        VkCommandBuffer c[2];
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = g_now->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 2;
        check(vkAllocateCommandBuffers(device, &ai, c), "allocating command buffers");
        g_now->main = c[0];
        g_now->setup = c[1];
    }
    g_now->has_setup = false;
    g_now->set_pool = 0;
    begin(g_now->main);
    return *g_now;
}

void memory_barrier(VkCommandBuffer c, VkPipelineStageFlags2 from, VkAccessFlags2 wrote, VkPipelineStageFlags2 to, VkAccessFlags2 uses) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = from;
    mb.srcAccessMask = wrote;
    mb.dstStageMask = to;
    mb.dstAccessMask = uses;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(c, &d);
}

}  // namespace

VkCommandBuffer cmd() { return current().main; }

VkCommandBuffer setup_cmd() {
    Batch& b = current();
    if (!b.has_setup) {
        b.has_setup = true;
        begin(b.setup);
        // Space in the geometry cache may have been read by earlier frames.
        memory_barrier(b.setup, VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT, 0, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    return b.setup;
}

bool recording() { return g_now != nullptr; }
uint64_t batch() { return drawn.next; }

uint64_t submit() {
    if (!g_now) return drawn.next - 1;
    Batch& b = *g_now;
    VkCommandBufferSubmitInfo ci[2];
    uint32_t n = 0;
    auto add = [&](VkCommandBuffer c) {
        check(vkEndCommandBuffer(c), "recording commands");
        ci[n] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        ci[n++].commandBuffer = c;
    };
    if (b.has_setup) {
        memory_barrier(b.setup, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT, VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT);
        add(b.setup);
    }
    add(b.main);
    b.value = drawn.next++;
    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    sig.semaphore = drawn.sem;
    sig.value = b.value;
    sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = n;
    si.pCommandBufferInfos = ci;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &sig;
    {
        std::lock_guard<std::mutex> lk(*draw_queue.m);
        check(vkQueueSubmit2(draw_queue.q, 1, &si, VK_NULL_HANDLE), "submitting work");
    }
    uint64_t v = b.value;
    g_batches.push_back(std::move(g_now));
    return v;
}

VkDescriptorSet make_set(VkDescriptorSetLayout layout) {
    Batch& b = current();
    for (;;) {
        if (b.set_pool == b.sets.size()) {
            VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8 * 512};
            VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pi.maxSets = 512;
            pi.poolSizeCount = 1;
            pi.pPoolSizes = &sz;
            VkDescriptorPool p = VK_NULL_HANDLE;
            if (!check(vkCreateDescriptorPool(device, &pi, nullptr, &p), "creating a descriptor pool")) return VK_NULL_HANDLE;
            b.sets.push_back(p);
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = b.sets[b.set_pool];
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VkDescriptorSet s = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device, &ai, &s) == VK_SUCCESS) return s;
        b.set_pool++;  // full
    }
}

void retire(Image& im) {
    if (!im.image) return;
    Retired r;
    r.image = im;
    r.value = drawn.next;
    g_retired.push_back(r);
    im = {};
}

void retire(VkPipeline p) {
    if (!p) return;
    Retired r;
    r.pipe = p;
    r.value = drawn.next;
    g_retired.push_back(r);
}

// ---------------------------------------------------------------- shaders

std::vector<uint32_t> compile(VkShaderStageFlagBits stage, const std::string& source) {
    static const bool started = glslang::InitializeProcess();
    (void)started;
    EShLanguage lang = stage == VK_SHADER_STAGE_VERTEX_BIT ? EShLangVertex : EShLangFragment;
    glslang::TShader sh(lang);
    const char* src = source.c_str();
    sh.setStrings(&src, 1);
    sh.setEnvInput(glslang::EShSourceGlsl, lang, glslang::EShClientVulkan, 100);
    sh.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
    sh.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);
    constexpr auto kMessages = (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules);
    glslang::TProgram prog;
    bool ok = sh.parse(GetDefaultResources(), 450, false, kMessages);
    if (ok) {
        prog.addShader(&sh);
        ok = prog.link(kMessages);
    }
    std::vector<uint32_t> code;
    if (!ok) {
        LOG_ERR("shader compile failed:\n%s%s\n--- source ---\n%s", sh.getInfoLog(), prog.getInfoLog(), source.c_str());
        return code;
    }
    glslang::GlslangToSpv(*prog.getIntermediate(lang), code);
    return code;
}

VkShaderModule make_module(const std::vector<uint32_t>& code) {
    if (code.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size() * 4;
    ci.pCode = code.data();
    VkShaderModule m = VK_NULL_HANDLE;
    check(vkCreateShaderModule(device, &ci, nullptr, &m), "creating a shader");
    return m;
}

// Only for the end of the program: the driver frees what belongs to the
// device, so just the device and what outlives it are destroyed.
void destroy() {
    if (device) {
        vkDeviceWaitIdle(device);
        // (the allocator and its memory go with the process)
    }
    device = VK_NULL_HANDLE;
}

}  // namespace vk

// Putting finished pictures on screen (included by render_vk.cpp, inside its
// anonymous namespace).
//
// A thread of its own, with its own GPU queue where there are two, does nothing
// but show pictures at the time they are due. The render thread draws them into
// textures of a pool and queues them with the timeline value of their last
// commands; it can be busy with the next game frame, or wait for the driver,
// without delaying the picture on screen.
namespace output {

struct Item {
    CopyTex* tex = nullptr;
    uint64_t value = 0;    // vk::drawn reaches it when the GPU has drawn the picture
    bool checked = false;  // ... and it has
    uint64_t at = 0;       // when to show it (SDL_GetTicksNS)
    uint64_t sched = 0;    // blended frames: `at` without the safety delay (0 = show at once)
    double content = 0;    // game time shown, in simulation steps (log)
    uint64_t ready_ns = 0; // when the GPU had drawn it (log)
};

constexpr int kPool = 18;
CopyTex g_pool[kPool];
std::atomic<bool> g_taken[kPool] = {};

std::mutex g_mutex;
std::condition_variable g_cv;
std::deque<Item> g_queue;
bool g_quit = false;
std::thread g_thread;
std::atomic<uint64_t> g_shown_count{0}, g_skipped{0};

// How long after its undelayed time each recent blended frame was finished.
constexpr int kNeeds = 256;
std::atomic<int32_t> g_need_us[kNeeds] = {};
std::atomic<uint32_t> g_need_n{0};

bool threaded() { return g_thread.joinable(); }

// ---- render thread ----
CopyTex* acquire() {
    for (int i = 0; i < kPool; i++)
        if (!g_taken[i].load(std::memory_order_acquire)) {
            g_taken[i].store(true, std::memory_order_relaxed);
            return &g_pool[i];
        }
    return nullptr;
}
int free_count() {
    int n = 0;
    for (auto& t : g_taken) n += !t.load(std::memory_order_relaxed);
    return n;
}
void release(CopyTex* c) { g_taken[c - g_pool].store(false, std::memory_order_release); }

void queue(CopyTex* tex, uint64_t at, uint64_t sched, double content) {
    Item it;
    it.tex = tex;
    it.at = at;
    it.sched = sched;
    it.content = content;
    it.value = submit();
    std::lock_guard<std::mutex> lk(g_mutex);
    g_queue.push_back(it);
    g_cv.notify_one();
}
bool idle() {
    std::lock_guard<std::mutex> lk(g_mutex);
    return g_queue.empty();
}

// ---- window ----

// The finished picture, with optional edge smoothing in the spirit of FXAA:
// blend along the local edge direction where luma contrast is high.
const char* kPresentFS = R"(#version 450
layout(push_constant) uniform P { vec4 rect; vec2 texel; int aa; } u;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    if (u.aa == 0) { o = vec4(c, 1.0); return; }
    float lnw = luma(texture(u_tex, v_uv + vec2(-1.0, -1.0) * u.texel).rgb);
    float lne = luma(texture(u_tex, v_uv + vec2( 1.0, -1.0) * u.texel).rgb);
    float lsw = luma(texture(u_tex, v_uv + vec2(-1.0,  1.0) * u.texel).rgb);
    float lse = luma(texture(u_tex, v_uv + vec2( 1.0,  1.0) * u.texel).rgb);
    float lm = luma(c);
    float lo = min(lm, min(min(lnw, lne), min(lsw, lse)));
    float hi = max(lm, max(max(lnw, lne), max(lsw, lse)));
    if (hi - lo < max(0.04, hi * 0.12)) { o = vec4(c, 1.0); return; }
    vec2 dir = vec2(-((lnw + lne) - (lsw + lse)), (lnw + lsw) - (lne + lse));
    float reduce = max((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
    float scale = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * scale, vec2(-8.0), vec2(8.0)) * u.texel;
    vec3 a = 0.5 * (texture(u_tex, v_uv + dir * (1.0 / 3.0 - 0.5)).rgb +
                    texture(u_tex, v_uv + dir * (2.0 / 3.0 - 0.5)).rgb);
    vec3 b = a * 0.5 + 0.25 * (texture(u_tex, v_uv - dir * 0.5).rgb + texture(u_tex, v_uv + dir * 0.5).rgb);
    float lb = luma(b);
    o = vec4((lb < lo || lb > hi) ? a : b, 1.0);
}
)";

struct Swapchain {
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D size{};
    std::vector<Image> images;
    std::vector<VkSemaphore> presentable;  // per image: drawn, may be shown
    int win_w = 0, win_h = 0;              // window size it was made for
    bool vsync = false, readable = false, stale = true;
    uint64_t made_ns = 0;
} g_sc;

// Frames handed to the GPU but not finished.
constexpr int kSlots = 3;
struct Slot {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore acquired = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    uint64_t value = 0;
} g_slots[kSlots];
int g_slot = 0;
vk::Timeline g_shown;  // submissions of the output thread
VkPipeline g_present_pipe = VK_NULL_HANDLE;
VkSampler g_present_sampler = VK_NULL_HANDLE;
bool g_ui = false;

void drop_swapchain_images() {
    for (Image& im : g_sc.images) vkDestroyImageView(vk::device, im.view, nullptr);
    for (VkSemaphore s : g_sc.presentable) vkDestroySemaphore(vk::device, s, nullptr);
    g_sc.images.clear();
    g_sc.presentable.clear();
}

void wait_shown() {
    g_shown.wait(g_shown.next - 1, UINT64_MAX);
    std::lock_guard<std::mutex> lk(*vk::show_queue.m);
    vkQueueWaitIdle(vk::show_queue.q);
}

// (Re)creates the swapchain for the window's size and the VSync setting. False
// while there is nothing to draw to (minimized).
bool make_swapchain() {
    SDL_GetWindowSizeInPixels(g_window, &g_sc.win_w, &g_sc.win_h);
    VkSurfaceCapabilitiesKHR caps{};
    if (!vk::check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk::gpu, vk::surface, &caps), "reading the window's size")) return false;
    VkExtent2D size = caps.currentExtent;
    if (size.width == UINT32_MAX) {  // the window takes the picture's size (Wayland)
        size.width = std::clamp((uint32_t)g_sc.win_w, caps.minImageExtent.width, caps.maxImageExtent.width);
        size.height = std::clamp((uint32_t)g_sc.win_h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (!size.width || !size.height) return false;

    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(vk::gpu, vk::surface, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(vk::gpu, vk::surface, &n, formats.data());
    if (formats.empty()) return false;
    VkSurfaceFormatKHR fmt = formats[0];
    for (const auto& f : formats)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            fmt = f;
            break;
        }
    vkGetPhysicalDeviceSurfacePresentModesKHR(vk::gpu, vk::surface, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(vk::gpu, vk::surface, &n, modes.data());
    g_sc.vsync = config::s.vsync;
    // With VSync: a late picture is still shown at once (relaxed) where
    // possible. Without: at once; Wayland shows whole pictures either way, so
    // the newest one wins there.
    const char* driver = SDL_GetCurrentVideoDriver();
    bool wayland = driver && !strcmp(driver, "wayland");
    std::vector<VkPresentModeKHR> wish;
    if (g_sc.vsync) wish = {VK_PRESENT_MODE_FIFO_RELAXED_KHR};
    else if (wayland) wish = {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR};
    else wish = {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR};
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    for (VkPresentModeKHR m : wish)
        if (std::find(modes.begin(), modes.end(), m) != modes.end()) {
            mode = m;
            break;
        }

    if (g_sc.sc) wait_shown();
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = vk::surface;
    ci.minImageCount = std::max(caps.minImageCount, 3u);
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = fmt.format;
    ci.imageColorSpace = fmt.colorSpace;
    ci.imageExtent = size;
    ci.imageArrayLayers = 1;
    g_sc.readable = caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (g_sc.readable ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                                                                                         : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    ci.presentMode = mode;
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = g_sc.sc;
    VkSwapchainKHR made = VK_NULL_HANDLE;
    bool ok = vk::check(vkCreateSwapchainKHR(vk::device, &ci, nullptr, &made), "creating the swapchain");
    drop_swapchain_images();
    if (g_sc.sc) vkDestroySwapchainKHR(vk::device, g_sc.sc, nullptr);
    g_sc.sc = made;
    if (!ok) return false;
    vkGetSwapchainImagesKHR(vk::device, made, &n, nullptr);
    std::vector<VkImage> img(n);
    vkGetSwapchainImagesKHR(vk::device, made, &n, img.data());
    for (VkImage i : img) {
        Image im;
        im.image = i;
        im.w = size.width;
        im.h = size.height;
        im.format = fmt.format;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = i;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk::check(vkCreateImageView(vk::device, &vi, nullptr, &im.view), "creating an image view");
        g_sc.images.push_back(im);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        vk::check(vkCreateSemaphore(vk::device, &si, nullptr, &s), "creating a semaphore");
        g_sc.presentable.push_back(s);
    }
    if (g_sc.format != fmt.format) {
        if (g_present_pipe) vkDestroyPipeline(vk::device, g_present_pipe, nullptr);
        g_present_pipe = fixed_pipeline(kCopyVS, kPresentFS, fmt.format, false, 15);
        if (g_ui) overlay::set_format(fmt.format);
    }
    g_sc.format = fmt.format;
    g_sc.size = size;
    g_sc.stale = false;
    g_sc.made_ns = SDL_GetTicksNS();
    const char* name = mode == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate" : mode == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox"
                       : mode == VK_PRESENT_MODE_FIFO_KHR    ? "fifo"      : "fifo relaxed";
    LOG_INFO("render: window %ux%u, %u images, %s", size.width, size.height, n, name);
    return g_present_pipe != VK_NULL_HANDLE;
}

// ---- output thread ----
void take_shot_request(std::string& path) {
    std::lock_guard<std::mutex> lk(g_shot_mutex);
    path.swap(g_shot_request);
}
bool shot_wanted() {
    std::lock_guard<std::mutex> lk(g_shot_mutex);
    return !g_shot_request.empty();
}

// Screenshots: pixels of a window picture, written to a file by a worker
// thread; showing pictures must not stall.
void save_png(const Buffer& b, uint32_t w, uint32_t h, VkFormat format, const std::string& path) {
    auto px = std::make_shared<std::vector<uint8_t>>(b.map, b.map + (size_t)w * h * 4);
    g_shots_in_flight++;
    std::thread([px, w, h, format, path] {
        SDL_PixelFormat f = format == VK_FORMAT_B8G8R8A8_UNORM ? SDL_PIXELFORMAT_XRGB8888 : SDL_PIXELFORMAT_XBGR8888;
        if (SDL_Surface* surf = SDL_CreateSurfaceFrom((int)w, (int)h, f, px->data(), (int)w * 4)) {
            if (!SDL_SavePNG(surf, path.c_str())) LOG_WARN("render: screenshot failed: %s", SDL_GetError());
            SDL_DestroySurface(surf);
        }
        g_shots_in_flight--;
    }).detach();
}

uint32_t g_ready_image = UINT32_MAX;  // drawn by draw_window, for present

// Draws the picture, scaled to fit, and the settings menu into the window's
// next image. False: the window can't be drawn to right now.
bool draw_window(const Item& it) {
    int ww = 0, wh = 0;
    SDL_GetWindowSizeInPixels(g_window, &ww, &wh);
    if (ww != g_sc.win_w || wh != g_sc.win_h || g_sc.vsync != config::s.vsync) g_sc.stale = true;
    if ((g_sc.stale || !g_sc.sc) && !make_swapchain()) return false;

    Slot& sl = g_slots[g_slot];
    g_shown.wait(sl.value, UINT64_MAX);
    uint32_t i = 0;
    VkResult r = vkAcquireNextImageKHR(vk::device, g_sc.sc, 250000000ull, sl.acquired, VK_NULL_HANDLE, &i);
    if (r == VK_TIMEOUT || r == VK_NOT_READY) return false;  // e.g. hidden
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        g_sc.stale = true;
        return false;
    }
    if (!vk::check(r, "getting the window's next image")) {
        g_sc.stale = true;
        return false;
    }
    if (r == VK_SUBOPTIMAL_KHR && SDL_GetTicksNS() - g_sc.made_ns > 1000000000ull) g_sc.stale = true;  // (after this one)
    g_slot = (g_slot + 1) % kSlots;

    vkResetCommandPool(vk::device, sl.pool, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(sl.cmd, &bi);
    Image& im = g_sc.images[i];
    im.layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    transition(sl.cmd, im, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true);
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = im.view;
    ca.imageLayout = im.layout;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0, 0, 0, 1}};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea.extent = g_sc.size;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(sl.cmd, &ri);

    int w = (int)g_sc.size.width, h = (int)g_sc.size.height, dx = 0, dy = 0, dw = w, dh = h;
    if (config::s.aspect != config::ASPECT_STRETCH) {
        float aspect = config::s.aspect == config::ASPECT_4_3 ? 4.0f / 3.0f : 16.0f / 9.0f;
        dh = (int)((float)w / aspect);
        if (dh > h) { dh = h; dw = (int)((float)h * aspect); }
        dx = (w - dw) / 2;
        dy = (h - dh) / 2;
    }
    const Image& pic = it.tex->tex->im;
    if (pic.view && dw > 0 && dh > 0) {
        VkDescriptorImageInfo ii{g_present_sampler, pic.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr.dstSet = sl.set;
        wr.descriptorCount = 1;
        wr.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wr.pImageInfo = &ii;
        vkUpdateDescriptorSets(vk::device, 1, &wr, 0, nullptr);
        vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_present_pipe);
        vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_fixed_layout, 0, 1, &sl.set, 0, nullptr);
        set_view(sl.cmd, dx, dy, dw, dh);
        struct {
            float rect[4], texel[2];
            int32_t aa, unused;
        } p{{0, 0, 1, 1}, {1.0f / (float)pic.w, 1.0f / (float)pic.h}, config::s.fxaa ? 1 : 0, 0};
        vkCmdPushConstants(sl.cmd, g_fixed_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(p), &p);
        vkCmdDraw(sl.cmd, 3, 1, 0, 0);
    }
    {
        // (ImGui uploads its font through the queue)
        std::unique_lock<std::mutex> lk(*vk::show_queue.m, std::defer_lock);
        if (overlay::is_visible()) lk.lock();
        overlay::render(sl.cmd);
    }
    vkCmdEndRendering(sl.cmd);

    std::vector<std::string> shots;
    std::string shot;
    take_shot_request(shot);
    if (!shot.empty()) {
        shots.push_back(shot);
        LOG_INFO("render: screenshot %s", shot.c_str());
    }
    uint64_t n = g_shown_count.fetch_add(1, std::memory_order_relaxed);
    if (!g_dump_dir.empty() && n % (uint64_t)g_dump_every == 0) {  // debug (--dump-frames)
        char path[1024];
        snprintf(path, sizeof(path), "%s/frame_%06llu.png", g_dump_dir.c_str(), (unsigned long long)n);
        shots.push_back(path);
    }
    Buffer read;
    if (!shots.empty() && g_sc.readable) {
        read = make_buffer((VkDeviceSize)im.w * im.h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback);
        transition(sl.cmd, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {im.w, im.h, 1};
        if (read.map) vkCmdCopyImageToBuffer(sl.cmd, im.image, im.layout, read.buf, 1, &c);
    }
    transition(sl.cmd, im, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    vk::check(vkEndCommandBuffer(sl.cmd), "recording commands");

    VkSemaphoreSubmitInfo wait[2] = {{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO}, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO}}, sig[2] = {wait[0], wait[0]};
    wait[0].semaphore = sl.acquired;
    wait[0].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    wait[1].semaphore = vk::drawn.sem;
    wait[1].value = it.value;
    wait[1].stageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    sl.value = g_shown.next++;
    sig[0].semaphore = g_sc.presentable[i];
    sig[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    sig[1].semaphore = g_shown.sem;
    sig[1].value = sl.value;
    sig[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    ci.commandBuffer = sl.cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = 2;
    si.pWaitSemaphoreInfos = wait;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &ci;
    si.signalSemaphoreInfoCount = 2;
    si.pSignalSemaphoreInfos = sig;
    {
        std::lock_guard<std::mutex> lk(*vk::show_queue.m);
        vk::check(vkQueueSubmit2(vk::show_queue.q, 1, &si, VK_NULL_HANDLE), "submitting a picture");
    }
    if (read.map) {
        g_shown.wait(sl.value, UINT64_MAX);
        vk::invalidate(read);
        for (const std::string& path : shots) save_png(read, im.w, im.h, im.format, path);
    }
    free_buffer(read);
    g_ready_image = i;
    return true;
}

void present_window(const Item& it) {
    uint64_t swap0 = SDL_GetTicksNS();
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &g_sc.presentable[g_ready_image];
    pi.swapchainCount = 1;
    pi.pSwapchains = &g_sc.sc;
    pi.pImageIndices = &g_ready_image;
    VkResult r;
    {
        cpu::ScopedTime st(cpu::T_SWAP);
        std::lock_guard<std::mutex> lk(*vk::show_queue.m);
        r = vkQueuePresentKHR(vk::show_queue.q, &pi);
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR) g_sc.stale = true;
    else if (!vk::check(r, "showing a picture")) g_sc.stale = true;
    // SKATEIT_LOG_SHOWN=file: when each blended frame really went to the screen,
    // when it was due, the game time it shows (simulation steps), frames skipped so
    // far, how long presenting took and how late the GPU was done (ms).
    static FILE* lg = getenv("SKATEIT_LOG_SHOWN") ? fopen(getenv("SKATEIT_LOG_SHOWN"), "w") : nullptr;
    if (lg && it.sched)
        fprintf(lg, "%.6f %.6f %.4f %llu %.2f %.2f\n", (double)SDL_GetTicksNS() / 1e9, (double)it.at / 1e9, it.content,
                (unsigned long long)g_skipped.load(std::memory_order_relaxed), (double)(SDL_GetTicksNS() - swap0) / 1e6,
                (double)it.ready_ns / 1e6 - (double)it.at / 1e6);
}

// True once the GPU has drawn the picture.
bool ready(Item& it, uint64_t timeout_ns) {
    if (it.checked) return true;
    if (!vk::drawn.wait(it.value, timeout_ns)) return false;
    it.checked = true;
    it.ready_ns = SDL_GetTicksNS();
    if (it.sched) {
        double us = ((double)SDL_GetTicksNS() - (double)it.sched) / 1e3;
        uint32_t n = g_need_n.load(std::memory_order_relaxed);
        g_need_us[n % kNeeds].store((int32_t)std::clamp(us, -1e6, 1e6), std::memory_order_relaxed);
        g_need_n.store(n + 1, std::memory_order_release);
    }
    return true;
}

void thread_main() {
    SDL_SetCurrentThreadPriority(SDL_THREAD_PRIORITY_HIGH);
    Item last;                                          // on screen
    std::deque<std::pair<CopyTex*, uint64_t>> retired;  // replaced; free once the GPU no longer reads them
    uint64_t last_ns = 0;
    auto retire = [&](CopyTex* c) {
        if (c) retired.push_back({c, g_shown.next - 1});
    };
    for (;;) {
        while (!retired.empty() && g_shown.done(retired.front().second)) {
            release(retired.front().first);
            retired.pop_front();
        }
        Item it;
        {
            std::unique_lock<std::mutex> lk(g_mutex);
            if (g_queue.empty() && !g_quit) g_cv.wait_for(lk, std::chrono::milliseconds(4));
            if (g_quit) break;
            if (!g_queue.empty()) {
                it = g_queue.front();
                g_queue.pop_front();
            }
        }
        if (!it.tex) {
            // Nothing new: keep the settings menu alive, take screenshots.
            uint64_t t = SDL_GetTicksNS();
            double hz = config::s.fps_cap > 0 ? std::clamp(config::s.fps_cap, 30, 240) : 120;
            bool menu = overlay::is_visible() && (double)(t - last_ns) > 1e9 / hz;
            bool shot = shot_wanted() && t - last_ns > 40000000ull;
            if (last.tex && (menu || shot)) {
                last.sched = 0;
                if (draw_window(last)) present_window(last);
                last_ns = t;
            }
            continue;
        }
        while (!ready(it, 4000000ull)) {
            std::lock_guard<std::mutex> lk(g_mutex);
            if (g_quit) break;
        }
        // Late: go straight to the newest picture that is due and finished.
        for (;;) {
            std::unique_lock<std::mutex> lk(g_mutex);
            if (g_queue.empty() || g_queue.front().at > SDL_GetTicksNS()) break;
            if (!ready(g_queue.front(), 0)) break;
            CopyTex* old = it.tex;
            it = g_queue.front();
            g_queue.pop_front();
            lk.unlock();
            g_skipped.fetch_add(1, std::memory_order_relaxed);
            release(old);  // (never shown)
        }
        bool drawn = draw_window(it);
        uint64_t t = SDL_GetTicksNS();
        if (it.at > t) SDL_DelayPrecise(std::min<uint64_t>(it.at - t, 100000000ull));
        if (drawn) present_window(it);
        last_ns = SDL_GetTicksNS();
        retire(last.tex);
        last = it;
    }
}

// Main thread: the window's first swapchain, the settings menu and the thread.
bool start() {
    g_shown.create();
    g_present_sampler = sampler(kSampLinear);
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlots};
    VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    di.maxSets = kSlots;
    di.poolSizeCount = 1;
    di.pPoolSizes = &sz;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    vk::check(vkCreateDescriptorPool(vk::device, &di, nullptr, &pool), "creating a descriptor pool");
    for (Slot& s : g_slots) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = vk::family;
        vk::check(vkCreateCommandPool(vk::device, &pi, nullptr, &s.pool), "creating a command pool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = s.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vk::check(vkAllocateCommandBuffers(vk::device, &ai, &s.cmd), "allocating a command buffer");
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vk::check(vkCreateSemaphore(vk::device, &si, nullptr, &s.acquired), "creating a semaphore");
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = pool;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &g_fixed_set;
        vk::check(vkAllocateDescriptorSets(vk::device, &da, &s.set), "allocating a descriptor set");
    }
    // A window without a size yet (minimized) gets its swapchain later.
    if (!make_swapchain() && !g_sc.format) {
        if (g_sc.win_w && g_sc.win_h) return false;
        g_sc.format = VK_FORMAT_B8G8R8A8_UNORM;
        g_present_pipe = fixed_pipeline(kCopyVS, kPresentFS, g_sc.format, false, 15);
    }
    overlay::init(g_window, g_sc.format, kSlots);
    g_ui = true;
    g_thread = std::thread(thread_main);
    return true;
}

void stop() {
    if (!g_thread.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(g_mutex);
        g_quit = true;
        g_cv.notify_one();
    }
    g_thread.join();
}

// After stop(), before the window goes away.
void destroy() {
    if (!vk::device) return;
    vkDeviceWaitIdle(vk::device);
    if (g_ui) overlay::shutdown();
    g_ui = false;
    drop_swapchain_images();
    if (g_sc.sc) vkDestroySwapchainKHR(vk::device, g_sc.sc, nullptr);
    g_sc.sc = VK_NULL_HANDLE;
    if (vk::surface) SDL_Vulkan_DestroySurface(vk::instance, vk::surface, nullptr);
    vk::surface = VK_NULL_HANDLE;
}

}  // namespace output

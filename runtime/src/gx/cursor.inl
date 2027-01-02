// Menu cursor (included by render_vk.cpp, inside its anonymous namespace).
//
// The game draws its cursor into the 60 fps menu picture, a few frames after
// the input. Instead, the cursor's draw is taken out of the picture and
// repeated when the picture is put on screen, moved to where the pointer is
// at that moment. While the pointer moves, the picture is shown again with
// the new position up to the FPS cap, so the cursor follows without delay.
namespace late_cursor {

// The cursor image and its mask (content hashes).
constexpr uint64_t kColorHash = 0xf9f7d9b09a3e6d94ull, kMaskHash = 0x76b9d573db4a2143ull;
// Corner of the cursor quad relative to the pointer (picture units, 640x480).
constexpr float kOfsX = -7.95f, kOfsY = -4.95f;

struct Draw {
    bool valid = false;
    uint32_t regs[blend::kNumDrawBp + 4] = {};
    const Pipeline* pipe = nullptr;
    Unit unit[8];
    uint32_t prim = 0;
    int row = 0;
    float x = 0, y = 0;  // corner as drawn by the game
    shadergen::UniformData uni;
    std::vector<vtxload::HostVertex> verts;
};
Draw g_pending;                                 // of the picture being drawn
std::unordered_map<CopyTex*, Draw> g_of;        // of finished pictures
std::atomic<bool> g_visible{false};             // for the game thread
float g_shown_x = -1e9f, g_shown_y = -1e9f;     // pointer when last put on screen

bool pointer(float& x, float& y) {
    input::Wiimote w = input::get(0);
    input::pointer_pixels(w, x, y);
    return w.pointer_valid;
}

// Takes the cursor's draw out of the picture. Called with uniforms and textures
// set up.
bool take(const Pipeline& pipe, uint32_t prim, uint32_t count, uint32_t used) {
    if (count > 64 || count < 3 || blend::wanted() || !gx::threaded() || g_cap != CAP_OFF) return false;
    bool color = false;
    for (int m = 0; m < 8; m++)
        if ((used & (1u << m)) && (g_map_hash[m] == kColorHash || g_map_hash[m] == kMaskHash)) color = true;
    if (!color) return false;
    Draw& d = g_pending;
    d.valid = true;
    for (int i = 0; i < blend::kNumDrawBp; i++) d.regs[i] = bp(blend::kDrawBp[i]);
    for (int i = 0; i < 4; i++) d.regs[blend::kNumDrawBp + i] = xf(blend::kDrawXf[i]);
    d.pipe = &pipe;
    d.prim = prim;
    for (int m = 0; m < 8; m++) d.unit[m] = g_unit[m];
    d.uni = g_uni;
    d.verts.assign(g_verts.begin(), g_verts.end());
    d.row = std::min<int>(d.verts[0].mtx[0], 60);
    d.x = d.y = 1e9f;
    for (const auto& v : d.verts) {
        d.x = std::min(d.x, v.pos[0]);
        d.y = std::min(d.y, v.pos[1]);
    }
    static const bool dbg = getenv("SKATEIT_DEBUG_CURSOR") != nullptr;
    if (dbg) {
        float px, py, mx = -1e9f, my = -1e9f;
        pointer(px, py);
        for (const auto& v : d.verts) mx = std::max(mx, v.pos[0]), my = std::max(my, v.pos[1]);
        LOG_INFO("cursor: quad %.2f %.2f size %.2f %.2f pointer %.1f %.1f", d.x, d.y, mx - d.x, my - d.y, px, py);
    }
    return true;
}

void picture_done(CopyTex* c) {
    Draw& d = g_of[c];
    std::swap(d, g_pending);
    g_pending.valid = false;
    g_visible.store(d.valid, std::memory_order_relaxed);
}

bool on(CopyTex* c) {
    auto it = g_of.find(c);
    return it != g_of.end() && it->second.valid;
}

// The cursor is visible and has moved since it was last put on screen.
bool moved(CopyTex* c) {
    float x, y;
    return on(c) && pointer(x, y) && (std::fabs(x - g_shown_x) > 0.05f || std::fabs(y - g_shown_y) > 0.05f);
}

// Copies the picture to `out`, with the cursor in place.
void compose(CopyTex* c, CopyTex& out) {
    size_copy(out, c->pw, c->ph);
    out.w = c->w; out.h = c->h;
    end_pass();
    VkCommandBuffer cb = vk::cmd();
    copy_image(cb, c->tex->im, out.tex->im, {{0, 0}, {(uint32_t)c->pw, (uint32_t)c->ph}}, true);
    transition(cb, c->tex->im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (!on(c)) return;
    Draw& d = g_of[c];
    float x = 0, y = 0;
    bool have = pointer(x, y);

    uint32_t saved_bp[256], saved_xf[4];
    memcpy(saved_bp, gx::state.bp, sizeof(saved_bp));
    for (int i = 0; i < 4; i++) saved_xf[i] = xf(blend::kDrawXf[i]);
    for (int i = 0; i < blend::kNumDrawBp; i++) gx::state.bp[blend::kDrawBp[i]] = d.regs[i];
    for (int i = 0; i < 4; i++) gx::state.xf[blend::kDrawXf[i]] = d.regs[blend::kNumDrawBp + i];
    shadergen::UniformData u = d.uni;
    if (have) {  // move along the matrix's x and y axes
        float dx = x + kOfsX - d.x, dy = y + kOfsY - d.y;
        for (int r = 0; r < 3; r++) u.xf_mtx[d.row + r][3] += u.xf_mtx[d.row + r][0] * dx + u.xf_mtx[d.row + r][1] * dy;
        g_shown_x = x;
        g_shown_y = y;
    }
    // The same pipeline, for a picture instead of the EFB.
    PipeKey key = *d.pipe->key;
    key.target = TO_PICTURE;
    if (const Pipeline* pipe = get_pipeline(key, false, 0)) {
        size_t off = g_ustream.put(&u, sizeof(u), g_ubo_align);
        size_t at = g_vstream.put(d.verts.data(), d.verts.size() * sizeof(vtxload::HostVertex), sizeof(vtxload::HostVertex));
        begin_pass(Pass::Other, &out.tex->im, nullptr, VK_ATTACHMENT_LOAD_OP_LOAD);
        emit({pipe, off, d.unit, false, d.prim, (uint32_t)(at / sizeof(vtxload::HostVertex)), (uint32_t)d.verts.size()}, &out.tex->im);
        end_pass();
        transition(vk::cmd(), out.tex->im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    memcpy(gx::state.bp, saved_bp, sizeof(saved_bp));
    for (int i = 0; i < 4; i++) gx::state.xf[blend::kDrawXf[i]] = saved_xf[i];
}

}  // namespace late_cursor

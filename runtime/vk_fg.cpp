// Frame generation (frame_gen): AMD FSR 3's interpolation and optical flow (fsr3), and NVIDIA DLSS's own frame
// generation through the driver's NGX (dlssg, one to three generated frames, vk_dlaa.c vk_dlssg_dispatch).
//
// FSR 3 is the FidelityFX SDK 1.1.4's frame interpolation and optical flow (third_party/FidelityFX, MIT) on its Vulkan
// backend, driven directly instead of through the SDK's frame interpolation swapchain (Windows only, and it would own
// the present).
//
// Ported from Savage Wind (https://github.com/Revivedx/SavageWindRecomp @ bf6146c14c37fee8781a601e5a544b93dff6d75e,
// MIT), runtime/nvn/vulkan/framegen.cpp: the blob lookup, the backend set-up, the contexts as it makes them (what the
// SDK's ffx-api provider, ffx_provider_framegeneration.cpp, does: a shared backend context for the resources the two
// effects exchange, the optical flow context and the frame interpolation context on a second backend interface) and
// the parameters of fg_dispatch's three calls; its exec.c vk_fg_generate for the camera, the cut test and the HUD-less
// copy's encoding.
//
// Per frame, all in the replay's command buffers (vk_dlaa.c finds the places; with replay workers steps 1 and 2 go
// into the chunks that hold their places, one after the other, and step 3 follows the last chunk, so the state below
// is only ever used by one thread at a time):
// 1. vk_fg_prepare at the scene's end: the SDK dilates the scene's depth and the camera motion vectors (made there by
//    vk_dlaa.c mv_pass, at the scene's size), and reconstructs the previous frame's depth from them. With a scene
//    upscaler (FSR 3.1, FSR 4, and DLSS with frame_gen = dlssg) it runs where the upscaler does, on the upscaler's
//    depth and motion vectors, and the pictures of steps 2 and 3 are the upscaled ones.
// 2. vk_fg_hudless before the HUD's first draw: the game's float picture, drawn texel for texel into an
//    R8G8B8A8_SRGB colour attachment (hudless_draw: the colour output encodes and rounds as the game's last draw into
//    its sRGB window texture does) and copied byte for byte into an RGBA8 UNORM image, which the SDK reads. Its bytes
//    then equal the window texture's wherever the HUD is not, which is how the SDK tells the HUD apart (it compares
//    the two, exactly) and keeps it out of the interpolation. A blit encodes otherwise: on an RX 9070 (1440p field)
//    its bytes were one lower in 10 % of the channels, a quarter of the pixels, and the SDK took each such pixel for
//    HUD and mixed the game's next frame into the generated one there, a noise over the moving picture on every
//    generated frame (#1766). The draw leaves differences at the HUD alone. The blit stays the fallback when the draw
//    cannot be made.
// 3. vk_fg_generate at the end of the submission that drew the window texture: the optical flow over the HUD-less
//    picture, then the interpolation between the last frame and this one, with this frame's window texture as the
//    picture with the HUD, into an RGBA8 image holding bytes as the window texture does (sRGB transfer function).
//    DLSS does step 1 in its own way (only the scene and the camera are kept) and step 3 with NGX: one evaluation per
//    generated frame, each into its own image, with the camera matrices from the game's scene block; step 2 is shared.
// The present (vk_backend.c present_group) shows the generated pictures before the frame, through vk_fg_present_gens
// (TOTK_FG_TEST shows the first, or the picture before the HUD, in place of the frame instead, for checks only).
//
// On an HDR10 swapchain (vk_hdr.c) the present reads the game's float picture, the one the window texture is copied
// from, so that one is interpolated instead: linear Rec. 709 with the HUD's white at 1.0, which the SDK takes as scRGB
// with a luminance range that puts the display's peak at 1 (hdr_range). The HUD-less picture is then a plain copy of
// the float picture before the HUD (the same bits wherever the HUD is not), the generated frame an RGBA16F image the
// present encodes to PQ as it does the game's. vk_fg_wanted keeps frame generation off with HDR output until this path
// has been tested on an HDR display.
#include "vk_fg.h"
#include "vk_fsr3.h"
#include "vk_sssr.h"

#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <FidelityFX/host/backends/vk/ffx_vk.h>
#include <FidelityFX/host/ffx_frameinterpolation.h>
#include <FidelityFX/host/ffx_opticalflow.h>
#include <ffx_shader_blobs.h>

extern "C" {
#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "vk_dlaa.h"   // (its C functions and vk.h's must get C linkage)
}

#include "fg_hudless_spv.h"
#include "hdr_fullscreen_spv.h"

// The shaders: tools/ffx_shaders.py's blobs (wave32, 32-bit floats; frame interpolation for low-resolution motion
// vectors without jitter, both depth directions) in place of the SDK's FidelityFX_SC permutation tables
#include "ffx_shaders_vk.h"

enum { FI_PERM_DEPTH_INVERTED = 1 << 2 };  // ffx_frameinterpolation_private.h FRAMEINTERPOLATION_SHADER_PERMUTATION_*

extern "C" FfxErrorCode ffxGetPermutationBlobByIndex(FfxEffect effect, FfxPass pass, FfxBindStage, uint32_t options,
                                                     FfxShaderBlob *out) {
    if (effect == FFX_EFFECT_FRAMEINTERPOLATION && pass < FFX_FRAMEINTERPOLATION_PASS_COUNT) {
        memcpy(out, &ffx_fi_blobs[(options & FI_PERM_DEPTH_INVERTED) ? 1 : 0][pass], sizeof *out);
        return FFX_OK;
    }
    if (effect == FFX_EFFECT_OPTICALFLOW && pass < FFX_OPTICALFLOW_PASS_COUNT) {
        memcpy(out, &ffx_of_blobs[pass], sizeof *out);
        return FFX_OK;
    }
    if (effect == FFX_EFFECT_FSR3UPSCALER && vk_fsr3_blob(pass, options, out)) return FFX_OK;   // the upscaler's (vk_fsr3.cpp)
    if ((effect == FFX_EFFECT_SSSR || effect == FFX_EFFECT_DENOISER) &&
        vk_sssr_blob(effect, pass, options, out))
        return FFX_OK;
    rt_log("fg: no shader for effect %d pass %d", (int)effect, (int)pass);
    return FFX_ERROR_INVALID_ARGUMENT;
}

extern "C" FfxErrorCode ffxIsWave64(FfxEffect, uint32_t, bool &wave64) {
    wave64 = false;  // (only wave32 blobs: the backend then asks for no subgroup size)
    return FFX_OK;
}

// The backend's hook into its frame interpolation swapchain, which isn't built
FfxErrorCode ffxSetFrameGenerationConfigToSwapchainVK(FfxFrameGenerationConfig const *) { return FFX_OK; }

enum { R_OF_VECTOR, R_OF_SCD, R_DILATED_DEPTH, R_DILATED_MV = R_DILATED_DEPTH + 2, R_PREV_DEPTH = R_DILATED_MV + 2,
       R_COUNT = R_PREV_DEPTH + 2 };

// What the contexts are made for; a change makes them again, but for the scene's size, which only has to fit
// (vk_fg_prepare)
typedef struct {
    uint32_t display_w, display_h;  // the window texture's (the interpolated frame's)
    uint32_t render_w, render_h;    // the largest scene (depth and motion vectors): the output's, or a larger scene's
    VkFormat color_format;          // the window texture's bytes (its UNORM twin); HDR: the float picture's as the SDK
                                    // gets it (hdr_format)
    uint32_t inverted, infinite;
} FgConfig;

struct Img {
    VkImage img;
    VmaAllocation mem;
    VkImageView view;   // colour view for NGX (DLSS frame generation)
};

#define TSLOTS 8u           // frames of timestamps in flight: a slot is read when it comes round again
#define FG_RING 3           // picture slots: the present queue (vk_backend.c PJ_Q + the one generating)
#define CPU_RING 65536u     // frames of replay-thread times kept for the median and p99
#define LOG_EVERY 600u      // generated frames between two summary lines

static struct {
    bool live, failed;
    FgConfig cfg;
    FfxInterface shared, fi_if;
    void *scratch_shared, *scratch_fi;
    uint32_t shared_id;
    FfxOpticalflowContext of;
    FfxFrameInterpolationContext fi;
    FfxResourceInternal res[R_COUNT];
    // The backend destroys the image views of the dispatch FFX_MAX_QUEUED_FRAMES back at the end of each one without
    // knowing the GPU: the submission value of each generate's dispatches, checked as vk_fsr3.cpp wait_ring does
    uint64_t ring[FFX_MAX_QUEUED_FRAMES], ring_n, ring_waits;
    unsigned toggle;
    uint64_t frame_id, last_prep_ns, made;
    // settings read at start (vk_fg_init)
    int hdr, test, debug, times;
    uint64_t shot_at;               // TOTK_FG_SHOT: the first present shot, or (shot_w) the first after that world time
    int64_t shot_w;
    char shot_dir[260];
    bool hdr_said;                  // vk_fg_wanted's HDR line logged
    volatile int menu;              // vk_fg_menu
    // this frame
    bool prepared, hl_ok, gen_ok, chain, reset;
    bool hl_hdr;                    // the HUD-less picture is the float picture's (vk_fg_hudless)
    VkFormat pic_fmt;               // with hl_hdr: the float picture's own format
    float lum_max;                  // the scRGB range's top last passed to the SDK, nits (hdr_range)
    float near_m, far_m, fov_y, dt_ms;
    uint32_t rw, rh;                // this frame's scene size (the SDK's renderSize), at most cfg.render_w x render_h
    VkFormat win_fmt;               // the window texture's format as last seen (UNORM twin)
    int k;                          // the pair of hudless/out images this frame writes
    VkImage gen_win;                // the window texture this frame's picture was generated against (vk_fg_generate)
    VkImage show_out[3], show_hl, show_win;   // the frame just ended (vk_fg_frame), for vk_fg_present_swap / _gens
    VkFormat show_out_fmt, show_hl_fmt;
    int show_n;                     // pictures generated for the frame just ended
    // DLSS frame generation (NGX, vk_dlaa.c): the scene of this frame, its matrices and history, the generated count
    int dlssg, count, last_count;   // frame_gen = dlssg; generated frames for each drawn one (TOTK_FG_MULT - 1)
    int gen_n;                      // generated this frame
    VkFgScene sc;                   // the scene vk_fg_prepare stored
    bool have_scene;
    double vp[16], prev_vp[16];     // this and the previous frame's view-projection (OpenGL clip, row-major)
    bool vp_ok;
    float m_ctp[16], m_ptc[16], m_v2c[16], m_c2v[16];   // NGX's four matrices, D3D clip space, row-major
    // images
    uint32_t iw, ih;
    VkFormat ifmt, ofmt;            // hl's and out's formats
    bool iconv;                     // cur exists
    int nout_alloc;                 // generated-picture slots allocated per ring slot (dlssg: the multiplier in use)
    Img hl[FG_RING], out[FG_RING][3];
    Img hl_fallback;                // only when hudless_draw's pipeline cannot be made: a blit target for the HUD-less copy
    VkImageView hl_dst_view[FG_RING];   // hl[i] as hudless_draw's colour attachment (its sRGB view)
    VkFormat hl_srgb_fmt;           // that view's format: the window texture's format's sRGB twin
    Img cur;                        // HDR, a float picture the SDK cannot take as it is: its RGBA16F copy with the HUD
    // timing
    VkQueryPool qp;
    uint32_t qslot, qmask[TSLOTS];
    double gpu[4];                  // ms summed: camera motion, prepare, hudless copy, optical flow + interpolation
    double gpu_run[4];
    uint64_t timed, timed_run;
    uint64_t cpu_frame;             // ns this frame
    uint32_t *cpu_us;               // per frame with frame generation work, microseconds
    uint64_t ncpu;
    uint64_t gens, resets, skipped, gens_logged, resized;   // resized: prepares at another scene size than the last
    uint64_t drain_ns, sdk_ns, split_frames;   // since the last summary: recorder drains, the SDK's own recording
    uint64_t drain_run, sdk_run, prep_ns, prep_run;   // prep: the prepare's share of sdk
} g;

#define TRY(x) do { FfxErrorCode e_ = (x); if (e_ != FFX_OK) { rt_log("fg: %s failed: %#x", #x, (unsigned)e_); return false; } } while (0)

// The backend calls a few extension functions unchecked: the debug labels (VK_EXT_debug_utils, an instance
// extension the runtime enables only with validation) and vkGetBufferMemoryRequirements2KHR (core since 1.1 without
// the suffix)
static VKAPI_ATTR void VKAPI_CALL no_label(VkCommandBuffer, const VkDebugUtilsLabelEXT *) {}
static VKAPI_ATTR void VKAPI_CALL no_label_end(VkCommandBuffer) {}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL device_proc(VkDevice d, const char *name) {
    PFN_vkVoidFunction f = vkGetDeviceProcAddr(d, name);
    if (f) return f;
    if (!strcmp(name, "vkGetBufferMemoryRequirements2KHR")) return vkGetDeviceProcAddr(d, "vkGetBufferMemoryRequirements2");
    if (!strcmp(name, "vkCmdBeginDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)no_label;
    if (!strcmp(name, "vkCmdEndDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)no_label_end;
    return nullptr;
}

// (the backend's context in it has members the compiler aligns past malloc's 16 bytes)
static void *scratch_alloc(size_t n) {
#ifdef _WIN32
    void *p = _aligned_malloc(n, 256);
#else
    void *p = aligned_alloc(256, n);
#endif
    if (p) memset(p, 0, n);
    return p;
}

static void scratch_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static bool make_backend(VkCtx *c, FfxInterface *i, void **scratch, size_t contexts) {
    size_t n = (ffxGetScratchMemorySizeVK(c->phys, contexts) + 255) & ~(size_t)255;
    *scratch = scratch_alloc(n);
    if (!*scratch) return false;
    VkDeviceContext dc = {c->device, c->phys, device_proc};
    TRY(ffxGetInterfaceVK(i, ffxGetDeviceVK(&dc), *scratch, n, contexts));
    return true;
}

// The SDK's objects (not this file's images): the device is idle or the contexts were never used.
static void sdk_destroy(void) {
    g.ring_n = 0;   // the next contexts' backend starts with no views
    memset(g.ring, 0, sizeof g.ring);
    if (g.live) {
        for (int i = 0; i < R_COUNT; i++) g.shared.fpDestroyResource(&g.shared, g.res[i], g.shared_id);
        ffxFrameInterpolationContextDestroy(&g.fi);
        ffxOpticalflowContextDestroy(&g.of);
        g.shared.fpDestroyBackendContext(&g.shared, g.shared_id);
    }
    scratch_free(g.scratch_shared);
    scratch_free(g.scratch_fi);
    g.scratch_shared = g.scratch_fi = nullptr;
    memset(&g.of, 0, sizeof g.of);
    memset(&g.fi, 0, sizeof g.fi);
    memset(g.res, 0, sizeof g.res);
    g.live = false;
}

static void img_free(VkCtx *c, Img *m) {
    if (m->view) vkDestroyImageView(c->device, m->view, NULL);
    if (m->img) vmaDestroyImage(c->vma, m->img, m->mem);
    *m = Img{};
}

static void times_log(const char *what, const double *gpu, uint64_t timed);
static void cpu_log(const char *what, uint64_t from);

// hudless_draw's pipeline (made at the first HUD-less copy; failed: the blit does the copy)
static struct {
    bool tried, ok;
    VkFormat fmt;       // hl_dst_view's format (the attachment's; the window texture's sRGB twin)
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
} hd;

static void hudless_draw_release(VkCtx *c) {
    if (hd.pipe) vkDestroyPipeline(c->device, hd.pipe, NULL);
    if (hd.layout) vkDestroyPipelineLayout(c->device, hd.layout, NULL);
    if (hd.dsl) vkDestroyDescriptorSetLayout(c->device, hd.dsl, NULL);
    hd = {};
}

extern "C" void vk_fg_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || !c->device) return;
    if (!g.live && !g.scratch_shared && !g.hl[0].img && !g.qp) return;
    vkDeviceWaitIdle(c->device);
    vk_fg_exit_log();
    if (g.live) rt_log("fg: frame generation contexts released");
    if (g.dlssg) vk_dlssg_release();
    sdk_destroy();
    img_free(c, &g.hl_fallback), img_free(c, &g.cur);
    for (int i = 0; i < FG_RING; i++) {
        if (g.hl_dst_view[i]) vkDestroyImageView(c->device, g.hl_dst_view[i], NULL);
        img_free(c, &g.hl[i]);
        for (int j = 0; j < 3; j++) img_free(c, &g.out[i][j]);
    }
    hudless_draw_release(c);
    if (g.qp) vkDestroyQueryPool(c->device, g.qp, NULL);
    free(g.cpu_us);
    memset(&g, 0, sizeof g);
}

static bool is_float(VkFormat f) {
    return f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || f == VK_FORMAT_R16G16B16A16_SFLOAT;
}

static bool create(VkCtx *c, const FgConfig *cf) {
    g.cfg = *cf;
    if (!make_backend(c, &g.shared, &g.scratch_shared, 1) || !make_backend(c, &g.fi_if, &g.scratch_fi, 2)) return false;
    TRY(g.shared.fpCreateBackendContext(&g.shared, FFX_EFFECT_SHAREDAPIBACKEND, nullptr, &g.shared_id));
    FfxOpticalflowContextDescription od = {};
    od.backendInterface = g.fi_if;
    od.resolution = {cf->display_w, cf->display_h};
    TRY(ffxOpticalflowContextCreate(&g.of, &od));
    FfxFrameInterpolationContextDescription fd = {};
    fd.backendInterface = g.fi_if;
    fd.flags = (cf->inverted ? FFX_FRAMEINTERPOLATION_ENABLE_DEPTH_INVERTED : 0) |
               (cf->infinite ? FFX_FRAMEINTERPOLATION_ENABLE_DEPTH_INFINITE : 0);
    fd.maxRenderSize = {cf->render_w, cf->render_h};
    fd.displaySize = {cf->display_w, cf->display_h};
    fd.backBufferFormat = ffxGetSurfaceFormatVK(cf->color_format);
    // the HUD-less copy's: the SDK copies that picture into an image of this format, so it is the same one
    fd.previousInterpolationSourceFormat = ffxGetSurfaceFormatVK(is_float(cf->color_format) ? cf->color_format
                                                                 : VK_FORMAT_R8G8B8A8_UNORM);
    TRY(ffxFrameInterpolationContextCreate(&g.fi, &fd));
    FfxOpticalflowSharedResourceDescriptions ord = {};
    TRY(ffxOpticalflowGetSharedResourceDescriptions(&g.of, &ord));
    TRY(g.shared.fpCreateResource(&g.shared, &ord.opticalFlowVector, g.shared_id, &g.res[R_OF_VECTOR]));
    TRY(g.shared.fpCreateResource(&g.shared, &ord.opticalFlowSCD, g.shared_id, &g.res[R_OF_SCD]));
    FfxFrameInterpolationSharedResourceDescriptions frd = {};
    TRY(ffxFrameInterpolationGetSharedResourceDescriptions(&g.fi, &frd));
    for (int i = 0; i < 2; i++) {
        TRY(g.shared.fpCreateResource(&g.shared, &frd.dilatedDepth, g.shared_id, &g.res[R_DILATED_DEPTH + i]));
        TRY(g.shared.fpCreateResource(&g.shared, &frd.dilatedMotionVectors, g.shared_id, &g.res[R_DILATED_MV + i]));
        TRY(g.shared.fpCreateResource(&g.shared, &frd.reconstructedPrevNearestDepth, g.shared_id, &g.res[R_PREV_DEPTH + i]));
    }
    g.live = true;
    return true;
}

static int knob_int(const char *key) {
    const char *v = cfg_get(key);
    return v && *v ? atoi(v) : 0;
}

extern "C" VkFgEngine vk_fg_engine(void) {
    static volatile int e = VK_FG_OFF;
    static volatile unsigned seen;   // the cfg_version read, + 1 (0: never)
    unsigned v = cfg_version();
    if (__atomic_load_n(&seen, __ATOMIC_ACQUIRE) != v + 1) {
        const char *s = cfg_value("TOTK_FRAME_GEN");
        int n = !strcmp(s, "fsr3") ? VK_FG_FSR3 : !strcmp(s, "dlssg") ? VK_FG_DLSSG : VK_FG_OFF;
        static char said[16];
        if (strncmp(said, s, sizeof said - 1)) {
            snprintf(said, sizeof said, "%s", s);
            if (n == VK_FG_OFF && strcmp(s, "off")) rt_log("fg: frame_gen = %s is not off, fsr3 or dlssg: off", s);
            else if (seen) rt_log("fg: frame_gen = %s", s);
        }
        e = n;
        __atomic_store_n(&seen, v + 1, __ATOMIC_RELEASE);
    }
    return (VkFgEngine)e;
}

// The settings and the contexts, once: at start with frame_gen naming a generator, else at the first frame after the
// menu turns one on (vk_fg_wanted). DLSS frame generation is brought up by vk_dlss_start with NGX before the first
// frame: only the sizes and the count are set here, and it needs a restart to be picked.
static bool started;
static void start(void) {
    started = true;
    VkCtx *c = vk_ctx();
    if (!c) return;
    g.hdr = vk_hdr_wanted();
    g.test = knob_int("TOTK_FG_TEST");
    g.debug = knob_int("TOTK_FG_DEBUG");
    g.times = !cfg_get("TOTK_FG_TIMES") || knob_int("TOTK_FG_TIMES");
    const char *sh = cfg_get("TOTK_FG_SHOT");
    if (sh && (sh[0] == 'w' || sh[0] == 'W')) g.shot_w = (int64_t)(atof(sh + 1) * 1e6);
    else g.shot_at = (uint64_t)knob_int("TOTK_FG_SHOT");
    const char *d = cfg_get("TOTK_FG_SHOT_DIR");
    snprintf(g.shot_dir, sizeof g.shot_dir, "%s", d && *d ? d : ".");
    g.cpu_us = (uint32_t *)calloc(CPU_RING, sizeof *g.cpu_us);
    if (g.times) {
        VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP,
                                    TSLOTS * FG_T_N, 0};
        if (vkCreateQueryPool(c->device, &qi, NULL, &g.qp) != VK_SUCCESS) g.qp = VK_NULL_HANDLE;
    }
    if (vk_fg_engine() == VK_FG_DLSSG) {
        g.dlssg = 1, g.win_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        if (!vk_dlssg_available()) {
            rt_log("fg: DLSS frame generation is not available on this system (NGX without nvngx_dlssg.dll, or a GPU "
                   "or driver that does not offer it: see the dlssg lines): frame generation off");
            g.failed = true;
            return;
        }
        int maxm = vk_dlssg_max_mult(), n = knob_int("TOTK_FG_MULT");
        if (n < 1) n = 1;
        if (n > maxm - 1) n = maxm - 1;
        g.count = g.last_count = n;
        g.live = true;
        rt_log("fg: NVIDIA DLSS frame generation, %d frame%s generated for each drawn one (%dx; up to %dx on this GPU)%s%s",
               n, n == 1 ? "" : "s", n + 1, maxm, g.test == 1 ? "; TOTK_FG_TEST=1: the generated frame is shown in "
               "place of the game's" : g.test == 2 ? "; TOTK_FG_TEST=2: the picture before the HUD is shown in place "
               "of the game's" : "", g.debug ? "; TOTK_FG_DEBUG: the feature's debug view" : "");
        return;
    }
    // The first contexts at the output size from the settings; vk_fg_prepare makes them again for the real scene
    uint32_t w = 1920, h = 1080;
    sscanf(cfg_value("TOTK_OUTPUT_RES"), "%ux%u", &w, &h);
    if (w < 64 || h < 64 || w > 16384 || h > 16384) w = 1920, h = 1080;
    FgConfig cf = {w, h, w, h, VK_FORMAT_R8G8B8A8_UNORM, 0, 0};
    if (!create(c, &cf)) {
        rt_log("fg: frame interpolation unavailable (the contexts could not be made)");
        g.live = false;  // (a half-made set is not destroyed through its context functions: only its memory is freed)
        sdk_destroy();
        g.failed = true;
        return;
    }
    g.win_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    rt_log("fg: FSR 3 frame interpolation contexts created at %ux%u (FidelityFX SDK 1.1.4)%s%s", w, h,
           g.test == 1 ? "; TOTK_FG_TEST=1: the generated frame is shown in place of the game's"
           : g.test == 2 ? "; TOTK_FG_TEST=2: the picture before the HUD is shown in place of the game's" : "",
           g.debug ? "; TOTK_FG_DEBUG: the SDK's debug view" : "");
}

extern "C" void vk_fg_init(void) {
    // DLSS frame generation waits for the first frame: boot brings NGX up after the device exists (vk_dlss_start),
    // so dlssg availability is not known yet here.
    if (vk_fg_engine() == VK_FG_FSR3) start();
}

extern "C" int vk_fg_active(void) { return g.live && vk_fg_engine() != VK_FG_OFF; }

extern "C" void vk_fg_menu(int open) { __atomic_store_n(&g.menu, open, __ATOMIC_RELAXED); }

extern "C" int vk_fg_wanted(void) {
    VkFgEngine e = vk_fg_engine();
    if (e == VK_FG_OFF) return 0;
    if (!started) start();   // turned on in the menu: the contexts now; the first prepare makes them for the scene
    if (!g.live || g.failed) return 0;
    if (e == VK_FG_DLSSG && !g.dlssg) {   // NGX was not brought up for it (picked live, not at start)
        static int said;
        if (!said) said = 1, rt_log("fg: frame_gen = dlssg applies after a restart (NGX is not up): frame generation off");
        return 0;
    }
    // sync_ahead only moves the game's frame wait; the replay and the presents keep their order, and the replay's
    // next submission waits until the present thread submitted the blit (vk_backend.c submit_sync, vk_present_drain),
    // so out[] and hl[] alternate safely with it on.
    // HDR output (hdr = 1, read at start) keeps it off for now: the float-picture path below (vk_fg_hudless's hdr,
    // hdr_range, vk_dlaa.c vk_dlaa_sub_end) awaits a test on an HDR display.
    if (g.hdr) {
        if (!g.hdr_said) g.hdr_said = true, rt_log("fg: frame generation off while HDR output (hdr = 1)");
        return 0;
    }
    return !__atomic_load_n(&g.menu, __ATOMIC_RELAXED);
}

// ---------------------------------------------------------------- the camera
static struct {
    bool have, logged;
    float pos[3], fwd[3];
    int inverted, infinite;
} cam;

extern "C" int vk_fg_camera(const float *r, int minus_w, const float dr[2], VkFgScene *s) {
    memcpy(s->rows, r, sizeof s->rows);   // DLSS frame generation's matrices (rows 3-6 view-projection, 7-10 projection)
    s->minus_w = minus_w, s->dr[0] = dr[0], s->dr[1] = dr[1];
    // rows 0-2: the view, 3x4 by rows (right, up, back; the translation in .w); rows 7-10: the projection
    const float *v0 = r, *v1 = r + 4, *v2 = r + 8, *py = r + 8 * 4, *pz = r + 9 * 4, *pw = r + 10 * 4;
    for (int k = 0; k < 3; k++) {
        s->right[k] = v0[k], s->up[k] = v1[k], s->fwd[k] = -v2[k];
        s->pos[k] = -(v0[k] * v0[3] + v1[k] * v1[3] + v2[k] * v2[3]);
    }
    s->fov_y = 2.0f * atanf(1.0f / (py[1] > 1e-3f ? py[1] : 1.0f));
    // A point on the view axis at distance t: its clip z and w, the depth before the viewport's range (d01) and the
    // device depth the depth image holds
    auto d01 = [&](double t) {
        double zc = -pz[2] * t + pz[3], wc = -pw[2] * t + pw[3];
        double z = wc != 0 ? zc / wc : 0;
        return minus_w ? z * 0.5 + 0.5 : z;
    };
    auto dev = [&](double t) { return dr[0] + (dr[1] - dr[0]) * d01(t); };
    int inv01 = d01(1.0) > d01(100.0);
    s->inverted = dev(1.0) > dev(100.0);
    // the planes: where d01 reaches its near and far ends, in clip z: t = (tz * pw.w - pz.w) / (tz * pw.z - pz.z)
    auto plane = [&](double end) {
        double tz = minus_w ? end * 2 - 1 : end, den = tz * pw[2] - pz[2];
        return fabs(den) > 1e-12 ? (tz * pw[3] - pz[3]) / den : -1.0;
    };
    double tn = plane(inv01 ? 1.0 : 0.0), tf = plane(inv01 ? 0.0 : 1.0);
    s->infinite = !(tf > 0 && tf < 1e7);
    s->near_m = tn > 0 ? (float)tn : 0.1f;
    s->far_m = s->infinite ? 1e7f : (float)tf;
    if (!cam.logged || s->inverted != cam.inverted || s->infinite != cam.infinite) {
        cam.logged = true, cam.inverted = s->inverted, cam.infinite = s->infinite;
        rt_log("fg: camera from the scene block: near %.4g m, far %s%.6g m, vertical field of view %.1f degrees; depth %s "
               "(NVN depth mode %s, viewport depth range %g..%g; device depth at 1 m %.6f, 100 m %.6f, 10 km %.6f); "
               "projection z row %g %g %g %g, w row %g %g %g %g; view axes |right| %.3f |up| %.3f |back| %.3f; camera "
               "at %.1f %.1f %.1f", s->near_m, s->infinite ? "infinite, " : "", tf, s->fov_y * 57.29578f,
               s->inverted ? "inverted (1 near)" : "standard (0 near)", minus_w ? "-w..w" : "0..w", dr[0], dr[1],
               dev(1.0), dev(100.0), dev(10000.0), pz[0], pz[1], pz[2], pz[3], pw[0], pw[1], pw[2], pw[3],
               sqrtf(v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]), sqrtf(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]),
               sqrtf(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]), s->pos[0], s->pos[1], s->pos[2]);
        if (!minus_w || fabsf(dr[0]) > 1e-6f || fabsf(dr[1] - 1.0f) > 1e-6f)
            rt_log("fg: the camera motion pass (shaders/dlaa_mv.comp) takes depth as z_ndc * 0.5 + 0.5 over 0..1: this "
                   "depth mode or range does not fit it, its vectors are off for anything the camera moves past");
    }
    // a cut: no history (a jump of over 10 m, or the view turned over ~35 degrees in a frame)
    float dp = 0, dot = 0;
    for (int k = 0; k < 3; k++)
        dp += (s->pos[k] - cam.pos[k]) * (s->pos[k] - cam.pos[k]), dot += s->fwd[k] * cam.fwd[k];
    int cut = !cam.have || dp > 100.0f || dot < 0.82f;
    cam.have = true;
    memcpy(cam.pos, s->pos, sizeof cam.pos), memcpy(cam.fwd, s->fwd, sizeof cam.fwd);
    return cut;
}

// ---------------------------------------------------------------- timing
static void times_log(const char *what, const double *gpu, uint64_t timed) {
    double n = timed ? (double)timed : 1.0;
    rt_log("fg times %s: gpu camera motion %.3f ms, prepare %.3f ms, HUD-less copy %.3f ms, optical flow + "
           "interpolation %.3f ms (%llu frames timed)", what, gpu[0] / n, gpu[1] / n, gpu[2] / n, gpu[3] / n,
           (unsigned long long)timed);
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

static void cpu_log(const char *what, uint64_t from) {
    uint64_t n = g.ncpu - from;
    if (!n || !g.cpu_us) return;
    if (n > CPU_RING) n = CPU_RING, from = g.ncpu - n;
    uint32_t *v = (uint32_t *)malloc(n * sizeof *v);
    if (!v) return;
    for (uint64_t i = 0; i < n; i++) v[i] = g.cpu_us[(from + i) % CPU_RING];
    qsort(v, n, sizeof *v, cmp_u32);
    rt_log("fg cpu %s: replay-thread recording %.3f ms median, %.3f ms p99, %.3f ms max a frame (%llu frames)", what,
           v[n / 2] / 1e3, v[n * 99 / 100] / 1e3, v[n - 1] / 1e3, (unsigned long long)n);
    free(v);
}

extern "C" void vk_fg_mark(VkCommandBuffer cb, int which) {
    if (!g.qp) return;
    if (which == FG_T_MV0) {   // the frame's slot: its last frame's results are read, then it is reset
        g.qslot = (g.qslot + 1) % TSLOTS;
        if (g.qmask[g.qslot] == (1u << FG_T_N) - 1) {
            uint64_t q[FG_T_N];
            if (vkGetQueryPoolResults(vk_ctx()->device, g.qp, g.qslot * FG_T_N, FG_T_N, sizeof q, q, sizeof q[0],
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                double ms = vk_ctx()->props.limits.timestampPeriod / 1e6;
                double d[4] = {(double)(q[FG_T_MV1] - q[FG_T_MV0]) * ms, (double)(q[FG_T_PREP1] - q[FG_T_PREP0]) * ms,
                               (double)(q[FG_T_HL1] - q[FG_T_HL0]) * ms, (double)(q[FG_T_FI1] - q[FG_T_FI0]) * ms};
                for (int i = 0; i < 4; i++) g.gpu[i] += d[i], g.gpu_run[i] += d[i];
                g.timed++, g.timed_run++;
            }
        }
        g.qmask[g.qslot] = 0;
        vkCmdResetQueryPool(cb, g.qp, g.qslot * FG_T_N, FG_T_N);
    }
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g.qp, g.qslot * FG_T_N + (uint32_t)which);
    g.qmask[g.qslot] |= 1u << which;
}

extern "C" void vk_fg_cpu(uint64_t ns) { g.cpu_frame += ns; }

// ---------------------------------------------------------------- images
static void full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, di.memoryBarrierCount = 1, di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
}

static bool img_make(VkCtx *c, VkCommandBuffer cb, Img *m, uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags u,
                     VkImageCreateFlags fl) {
    VkImageCreateInfo ii = {};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, ii.flags = fl, ii.imageType = VK_IMAGE_TYPE_2D, ii.format = f;
    ii.extent = {w, h, 1}, ii.mipLevels = 1, ii.arrayLayers = 1, ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL, ii.usage = u, ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(c->vma, &ii, &ai, &m->img, &m->mem, NULL) != VK_SUCCESS) return m->img = VK_NULL_HANDLE, false;
    VkImageMemoryBarrier2 b = {};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = m->img, b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di = {};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, di.imageMemoryBarrierCount = 1, di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
    return true;
}

// A colour view of m's image, level 0 layer 0 (NGX's resources take one).
static bool img_make_view(VkCtx *c, Img *m, VkFormat f) {
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = m->img, vi.viewType = VK_IMAGE_VIEW_TYPE_2D, vi.format = f;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vkCreateImageView(c->device, &vi, NULL, &m->view) == VK_SUCCESS;
}

// The HUD-less copies and the generated frames at w x h, two of each (the present of the frame before may still read
// the other pair). Another size or format: the old ones go once every present and submission before is done.
// hl_fmt RGBA8 UNORM: the window texture's bytes. The HUD-less draw renders into an sRGB view of hl[i] itself (the
// image is made with VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT), so its colour output sRGB-encodes into the bytes NGX reads
// and no separate sRGB image and full-frame copy are needed. A float hl_fmt (HDR): the float picture's values, the
// generated frame in RGBA16F (the SDK keeps a weight in the output's alpha between its passes, so a format without
// alpha will not do), and with conv the image for the float picture's RGBA16F copy.
static bool images_for(VkCommandBuffer cb, uint32_t w, uint32_t h, VkFormat hl_fmt, bool conv) {
    int need = g.dlssg ? (g.count > 0 ? g.count : 1) : 1;
    if (g.hl[0].img && g.iw == w && g.ih == h && g.ifmt == hl_fmt && g.iconv == conv && g.nout_alloc >= need)
        return true;
    VkCtx *c = vk_ctx();
    if (g.hl[0].img) {
        vk_present_drain();
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        for (int i = 0; i < 3; i++) g.show_out[i] = VK_NULL_HANDLE;
        g.show_hl = VK_NULL_HANDLE, g.show_n = 0;
    }
    img_free(c, &g.hl_fallback), img_free(c, &g.cur);
    for (int i = 0; i < FG_RING; i++) {
        if (g.hl_dst_view[i]) vkDestroyImageView(c->device, g.hl_dst_view[i], NULL), g.hl_dst_view[i] = VK_NULL_HANDLE;
        img_free(c, &g.hl[i]);
        for (int j = 0; j < 3; j++) img_free(c, &g.out[i][j]);
    }
    const VkImageUsageFlags t = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bool hdr = is_float(hl_fmt);
    // NGX's generated pictures take the window texture's bytes: its UNORM format (RGBA8 for FSR 3, which writes an
    // RGBA8 image itself). The HUD-less draw's sRGB view encodes into the same bytes the window texture has wherever
    // the HUD is not; without a view the blit into hl_fallback and the copy cover it.
    VkFormat out_fmt = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : g.dlssg ? hl_fmt : VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat srgb_fmt = hl_fmt == VK_FORMAT_B8G8R8A8_UNORM ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_R8G8B8A8_SRGB;
    int nout = need;
    bool ok = true;
    if (!hdr) g.hl_srgb_fmt = srgb_fmt;
    if (ok && conv) ok = img_make(c, cb, &g.cur, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, t | VK_IMAGE_USAGE_SAMPLED_BIT, 0);
    VkImageUsageFlags hu = t | VK_IMAGE_USAGE_SAMPLED_BIT | (hdr ? 0 : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    for (int i = 0; i < FG_RING && ok; i++) {
        ok = img_make(c, cb, &g.hl[i], w, h, hl_fmt, hu, hdr ? 0 : VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
             img_make_view(c, &g.hl[i], hl_fmt);
        if (ok && !hdr) {
            VkImageViewCreateInfo vi = {};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, vi.image = g.hl[i].img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D, vi.format = srgb_fmt;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(c->device, &vi, NULL, &g.hl_dst_view[i]) != VK_SUCCESS) g.hl_dst_view[i] = VK_NULL_HANDLE;
        }
    }
    VkImageUsageFlags u = t | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    for (int i = 0; i < FG_RING && ok; i++)
        for (int j = 0; j < nout && ok; j++) {
            ok = img_make(c, cb, &g.out[i][j], w, h, out_fmt, u, 0) && img_make_view(c, &g.out[i][j], out_fmt);
        }
    if (!ok) {
        rt_log("fg: no memory for the %ux%u pictures: frame generation off for this run", w, h);
        g.failed = true;
        return false;
    }
    g.iw = w, g.ih = h, g.ifmt = hl_fmt, g.ofmt = out_fmt, g.iconv = conv;
    g.nout_alloc = nout;
    return true;
}

// The format the SDK gets a float picture in: its own when the device can make the SDK's copy of it (a storage image,
// which Vulkan does not require of B10G11R11), else RGBA16F, which holds every value of the smaller float formats.
static VkFormat hdr_format(VkFormat pic) {
    static VkFormat asked, answer;
    if (pic == asked) return answer;
    asked = pic, answer = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkImageFormatProperties ip;
    if (is_float(pic) &&
        vkGetPhysicalDeviceImageFormatProperties(vk_ctx()->phys, pic, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0,
                                                 &ip) == VK_SUCCESS)
        answer = pic;
    else
        rt_log("fg: HDR: the device makes no storage image of the float picture's format %d: it is interpolated as "
               "RGBA16F copies", (int)pic);
    return answer;
}

// The scRGB luminance range for the float picture, in nits where scRGB's 1.0 is 80: the SDK takes
// (value - min / 80) / ((max - min) / 80) as linear light, and its optical flow stores L* of that times 255 in a byte,
// so the brightest value has to come out at 1 or below. shaders/hdr_tonemap.frag rolls off at peak / ui times the HUD's
// white per Rec. 2020 channel; its gamma correction per Rec. 709 channel and the game's passes after it are not held
// to that, hence the headroom.
#define HDR_HEADROOM 1.25f
static float hdr_range(void) {
    float s[4];
    vk_hdr_support(s);
    return 80.0f * s[0] * s[1] * HDR_HEADROOM;
}

static FfxResource res(VkImage img, VkFormat f, uint32_t w, uint32_t h, bool write, const wchar_t *name) {
    VkImageCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = f;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | (write ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
    // (every image of the runtime is in GENERAL: the backend takes both states as GENERAL and leaves them so)
    return ffxGetResourceVK((void *)img, ffxGetImageResourceDescriptionVK(img, ci, write ? FFX_RESOURCE_USAGE_UAV
                            : FFX_RESOURCE_USAGE_READ_ONLY), name, write ? FFX_RESOURCE_STATE_UNORDERED_ACCESS
                            : FFX_RESOURCE_STATE_GENERIC_READ);
}

static FfxResource shared(int i) { return g.shared.fpGetResource(&g.shared, g.res[i]); }

static VkFormat unorm_of(VkFormat f) {  // (the bytes as written: an sRGB image is interpolated as stored)
    return f == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM : f == VK_FORMAT_B8G8R8A8_SRGB ? VK_FORMAT_B8G8R8A8_UNORM : f;
}

// ---------------------------------------------------------------- the frame
// 4x4 helpers for DLSS frame generation's matrices: row-major, column vectors (the game's uniform block convention).
static void m4_mul(const double *a, const double *b, double *o) {
    double t[16];
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            double v = 0;
            for (int k = 0; k < 4; k++) v += a[r * 4 + k] * b[k * 4 + c];
            t[r * 4 + c] = v;
        }
    memcpy(o, t, sizeof t);
}

static bool m4_inv(const double *m, double *o) {
    double a[4][8];
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 8; c++) a[r][c] = c < 4 ? m[r * 4 + c] : (double)(c - 4 == r);
    for (int c = 0; c < 4; c++) {
        int p = c;
        for (int r = c + 1; r < 4; r++)
            if (fabs(a[r][c]) > fabs(a[p][c])) p = r;
        if (fabs(a[p][c]) < 1e-12) return false;
        for (int k = 0; k < 8; k++) {
            double t = a[c][k];
            a[c][k] = a[p][k], a[p][k] = t;
        }
        double d = a[c][c];
        for (int k = 0; k < 8; k++) a[c][k] /= d;
        for (int r = 0; r < 4; r++) {
            if (r == c) continue;
            double t = a[r][c];
            for (int k = 0; k < 8; k++) a[r][k] -= t * a[c][k];
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) o[r * 4 + c] = a[r][c + 4];
    return true;
}

// The matrix taking the game's OpenGL clip space to the device depth the depth image holds: z 0..1 with the usual
// viewport range. NGX takes D3D's clip space, so its matrices carry this too.
static void depth_matrix(const VkFgScene *s, double *sm, double *si) {
    // z_ndc to the image: (z * 0.5 + 0.5) over the viewport range with the -w..w depth mode, z itself without it
    double z0 = s->minus_w ? 0.5 : 1.0, b0 = s->minus_w ? 0.5 : 0.0;
    double dz = (s->dr[1] - s->dr[0]) * z0, bz = s->dr[0] + (s->dr[1] - s->dr[0]) * b0;
    if (dz == 0) dz = 0.5, bz = 0.5;
    static const double id[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    memcpy(sm, id, sizeof id);
    sm[10] = dz, sm[11] = bz;
    memcpy(si, id, sizeof id);
    si[10] = 1.0 / dz, si[11] = -bz / dz;
}

// The scene's matrices for NGX (D3D clip space), from the camera block's rows 3-6 (view-projection) and 7-10
// (projection), row-major, column vectors. Called once per frame, with s->reset set on a cut or a new history: the
// previous frame's view-projection is then this one's.
static bool dlssg_matrices(const VkFgScene *s, bool reset) {
    const float *r = s->rows;
    double vp[16], proj[16], S[16], Si[16], vpi[16], pi[16], pvpi[16], t[16], u[16];
    for (int i = 0; i < 16; i++) vp[i] = r[12 + i], proj[i] = r[28 + i];
    // The block's matrices carry this frame's jitter (x_clip += sx w, y_clip += sy w; window y grows down); NGX takes
    // them without it and the jitter separately. The depth image keeps it, as DLSS's does. Where the jitter is the
    // viewport's instead (vk_dlaa_viewport), the matrices do not have it.
    if (s->jit_in_cam && s->w && s->h) {
        double sx = 2.0 * (double)s->jx / (double)s->w, sy = -2.0 * (double)s->jy / (double)s->h;
        for (int c = 0; c < 4; c++) {
            vp[c] -= sx * vp[12 + c], vp[4 + c] -= sy * vp[12 + c];
            proj[c] -= sx * proj[12 + c], proj[4 + c] -= sy * proj[12 + c];
        }
    }
    depth_matrix(s, S, Si);
    bool ok = m4_inv(vp, vpi) && m4_inv(proj, pi);
    if (!g.vp_ok || reset) memcpy(g.prev_vp, vp, sizeof vp);
    ok = ok && m4_inv(g.prev_vp, pvpi);
    if (!ok) {   // degenerate: no camera motion this frame (NGX's reset makes it start over)
        memcpy(g.m_ctp, S, sizeof g.m_ctp);
        memcpy(g.m_v2c, proj, sizeof g.m_v2c);
        for (int i = 0; i < 16; i++) g.m_ptc[i] = g.m_c2v[i] = i % 5 == 0 ? 1.0f : 0.0f;
        g.vp_ok = true;
        return false;
    }
    m4_mul(vpi, g.prev_vp, t), m4_mul(S, t, u), m4_mul(u, Si, t);       // clipToPrevClip
    for (int i = 0; i < 16; i++) g.m_ctp[i] = (float)t[i];
    m4_mul(pvpi, vp, t), m4_mul(S, t, u), m4_mul(u, Si, t);             // prevClipToClip
    for (int i = 0; i < 16; i++) g.m_ptc[i] = (float)t[i];
    m4_mul(S, proj, t);                                                // cameraViewToClip
    for (int i = 0; i < 16; i++) g.m_v2c[i] = (float)t[i];
    m4_mul(pi, Si, t);                                                 // clipToCameraView
    for (int i = 0; i < 16; i++) g.m_c2v[i] = (float)t[i];
    memcpy(g.prev_vp, vp, sizeof vp);
    g.vp_ok = true;
    return true;
}

extern "C" int vk_fg_prepare(VkCommandBuffer cb, const VkFgScene *s) {
    g.prepared = false;
    if (g.dlssg) {   // NGX reads the inputs at the end of the frame (vk_fg_generate): only the camera is taken here
        if (g.failed || !g.live) return 0;
        int n = knob_int("TOTK_FG_MULT"), maxm = vk_dlssg_max_mult();   // live: the menu changes it
        if (n < 1) n = 1;
        if (n > maxm - 1) n = maxm - 1;
        g.count = n;
        if (g.hl[0].img && g.iw && g.count > g.nout_alloc) g.iw = 0;   // the HUD-less copy makes the ring for the new count
        g.rw = s->w, g.rh = s->h;
        g.sc = *s, g.have_scene = true;
        // (a scene size change is not a reset: the feature runs with dynamic resolution and takes each frame's
        // extents; only a cut, a broken chain or another count start over)
        g.reset = s->reset || !g.chain || g.count != g.last_count;
        g.last_count = g.count;
        g.reset |= !dlssg_matrices(s, g.reset);
        g.prepared = true;
        return 1;
    }
    if (g.failed || !g.scratch_shared) return 0;
    // The game's dynamic resolution moves the scene between sizes (1600x896, 1432x808 and 1280x720 under a 1920x1080
    // output, seen within seconds in the town) and each remake waits for the device to idle (89 ms measured). The
    // contexts are made for a largest scene, the output's size (or a larger scene's, once one comes), and each frame
    // passes its own size as the SDK's renderSize: the SDK sizes its own images by maxRenderSize, dispatches over
    // renderSize and divides the motion vector scale by it, as its dynamic resolution path intends.
    FgConfig want = {s->ow, s->oh, s->w > s->ow ? s->w : s->ow, s->h > s->oh ? s->h : s->oh, g.win_fmt,
                     (uint32_t)s->inverted, (uint32_t)s->infinite};
    if (g.live) {   // a scene the contexts hold keeps them; a larger one makes them for the largest of both
        if (g.cfg.render_w > want.render_w) want.render_w = g.cfg.render_w;
        if (g.cfg.render_h > want.render_h) want.render_h = g.cfg.render_h;
    }
    if (!g.live || memcmp(&g.cfg, &want, sizeof want)) {
        // what the old contexts recorded is queued or submitted: every submission done before they go
        VkCtx *c = vk_ctx();
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        sdk_destroy();
        if (!create(c, &want)) {
            rt_log("fg: the contexts could not be made again: frame generation off for this run");
            sdk_destroy();
            g.failed = true;
            return 0;
        }
        g.chain = false;
        rt_log("fg: contexts %llu made for a %ux%u output from scenes up to %ux%u, %s depth%s, window texture format %d",
               (unsigned long long)++g.made, want.display_w, want.display_h, want.render_w, want.render_h,
               want.inverted ? "inverted" : "standard", want.infinite ? " without a far plane" : "", (int)want.color_format);
    }
    uint64_t now = kern_now_ns();
    double dt = g.last_prep_ns ? (double)(now - g.last_prep_ns) / 1e6 : 0.0;
    g.last_prep_ns = now;
    g.dt_ms = dt > 0.0 && dt < 100.0 ? (float)dt : 16.67f;
    g.near_m = s->near_m, g.far_m = s->far_m, g.fov_y = s->fov_y;
    // a frame at another scene size than the last: last frame's dilated depth and vectors are of the other size, and
    // the interpolation starts over from this one
    bool resized = s->w != g.rw || s->h != g.rh;
    g.rw = s->w, g.rh = s->h;
    g.toggle ^= 1;
    FfxFrameInterpolationPrepareDescription pd = {};
    pd.commandList = ffxGetCommandListVK(cb);
    pd.renderSize = {s->w, s->h};
    // the vectors are last frame's window position minus this frame's in scene pixels, y down: the SDK's convention
    // at a scale of one (its constant divides by the render size)
    pd.motionVectorScale = {1.0f, 1.0f};
    pd.jitterOffset = {s->jx, s->jy};
    pd.frameTimeDelta = g.dt_ms;
    pd.cameraNear = s->near_m;
    pd.cameraFar = s->far_m;
    pd.viewSpaceToMetersFactor = 1;  // (TotK's units are metres)
    pd.cameraFovAngleVertical = s->fov_y;
    pd.depth = res(s->depth, VK_FORMAT_D32_SFLOAT, s->w, s->h, false, L"FG_Depth");
    pd.motionVectors = res(s->mv, VK_FORMAT_R16G16_SFLOAT, s->w, s->h, false, L"FG_MotionVectors");
    pd.frameID = ++g.frame_id;
    pd.dilatedDepth = shared(R_DILATED_DEPTH + g.toggle);
    pd.dilatedMotionVectors = shared(R_DILATED_MV + g.toggle);
    pd.reconstructedPrevDepth = shared(R_PREV_DEPTH + g.toggle);
    memcpy(pd.cameraPosition, s->pos, sizeof pd.cameraPosition);
    memcpy(pd.cameraUp, s->up, sizeof pd.cameraUp);
    memcpy(pd.cameraRight, s->right, sizeof pd.cameraRight);
    memcpy(pd.cameraForward, s->fwd, sizeof pd.cameraForward);
    vk_fg_mark(cb, FG_T_PREP0);
    uint64_t t0 = kern_now_ns();
    rec_drain();   // the SDK records into cb itself: the recorder must have made every call queued before
    uint64_t t1 = kern_now_ns();
    FfxErrorCode e = ffxFrameInterpolationPrepare(&g.fi, &pd);
    uint64_t t2 = kern_now_ns();
    g.drain_ns += t1 - t0, g.sdk_ns += t2 - t1, g.prep_ns += t2 - t1;
    vk_fg_mark(cb, FG_T_PREP1);
    if (e != FFX_OK) {
        rt_log("fg: the SDK's prepare failed (%#x): frame generation off for this run", (unsigned)e);
        g.failed = true;
        return 0;
    }
    g.reset = s->reset || !g.chain || resized;
    g.resized += resized && g.chain;
    g.prepared = true;
    return 1;
}

static void blit_whole(VkCommandBuffer cb, VkImage src, uint32_t level, uint32_t layer, VkImage dst, uint32_t w, uint32_t h) {
    VkImageBlit b = {};
    b.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
    b.srcOffsets[1] = {(int32_t)w, (int32_t)h, 1};
    b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_NEAREST);
    full_barrier(cb);
}

static void copy_whole(VkCommandBuffer cb, VkImage src, uint32_t level, uint32_t layer, VkImage dst, uint32_t w, uint32_t h) {
    VkImageCopy cp = {};
    cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
    cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.extent = {w, h, 1};
    vkCmdCopyImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    full_barrier(cb);
}

static bool hudless_pipeline(VkCtx *c, VkFormat fmt) {
    if (hd.tried) {
        if (!hd.ok || hd.fmt == fmt) return hd.ok;
        hudless_draw_release(c);   // another attachment format: made again for it
    }
    hd.tried = true;
    hd.fmt = fmt;
    hd.push = vk_pipeline_push_fn();
    VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dci = {};
    dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, dci.bindingCount = 1, dci.pBindings = &b;
    VkPipelineLayoutCreateInfo lci = {};
    lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, lci.setLayoutCount = 1, lci.pSetLayouts = &hd.dsl;
    VkShaderModuleCreateInfo vmi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof hdr_fullscreen_spv,
                                    hdr_fullscreen_spv};
    VkShaderModuleCreateInfo fmi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof fg_hudless_spv,
                                    fg_hudless_spv};
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    bool ok = hd.push && vkCreateDescriptorSetLayout(c->device, &dci, NULL, &hd.dsl) == VK_SUCCESS &&
              vkCreatePipelineLayout(c->device, &lci, NULL, &hd.layout) == VK_SUCCESS &&
              vkCreateShaderModule(c->device, &vmi, NULL, &vs) == VK_SUCCESS &&
              vkCreateShaderModule(c->device, &fmi, NULL, &fs) == VK_SUCCESS;
    if (ok) {
        VkPipelineShaderStageCreateInfo st[2] = {};
        st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT, st[0].module = vs, st[0].pName = "main";
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT, st[1].module = fs, st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi = {};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia = {};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp = {};   // (counts come with the dynamic state)
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        VkPipelineRasterizationStateCreateInfo rs = {};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL, rs.cullMode = VK_CULL_MODE_NONE, rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms = {};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState ba = {};
        ba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cbs = {};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, cbs.attachmentCount = 1;
        cbs.pAttachments = &ba;
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
        VkPipelineDynamicStateCreateInfo ds = {};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, ds.dynamicStateCount = 2, ds.pDynamicStates = dyn;
        VkFormat f = fmt;
        VkPipelineRenderingCreateInfo ri = {};
        ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &f;
        VkGraphicsPipelineCreateInfo gi = {};
        gi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, gi.pNext = &ri, gi.stageCount = 2, gi.pStages = st;
        gi.pVertexInputState = &vi, gi.pInputAssemblyState = &ia, gi.pViewportState = &vp, gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms, gi.pColorBlendState = &cbs, gi.pDynamicState = &ds, gi.layout = hd.layout;
        ok = vkCreateGraphicsPipelines(c->device, VK_NULL_HANDLE, 1, &gi, NULL, &hd.pipe) == VK_SUCCESS;
    }
    if (vs) vkDestroyShaderModule(c->device, vs, NULL);
    if (fs) vkDestroyShaderModule(c->device, fs, NULL);
    if (!ok) {
        rt_log("fg: the HUD-less copy's draw could not be made: a blit copies the picture before the HUD, and the SDK "
               "may take pixels where its encode differs from the game's for HUD");
        hudless_draw_release(c);
        hd.tried = true;
        return false;
    }
    return hd.ok = true;
}

// The picture before the HUD into dst (the sRGB view of hl[k]) by a draw: the colour output's sRGB encode is the one
// the game's last draw into the window texture goes through (see step 2 at the top). A view of the picture per frame,
// destroyed once the GPU is past this submission (its image may go between frames).
static bool hudless_draw(VkCommandBuffer cb, VkImage src, VkFormat fmt, uint32_t level, uint32_t layer, uint32_t w,
                         uint32_t h, VkImageView dst) {
    VkCtx *c = vk_ctx();
    if (!dst || !hudless_pipeline(c, g.hl_srgb_fmt)) return false;
    VkImageViewCreateInfo vi = {};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, vi.image = src, vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt, vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, layer, 1};
    VkImageView sv = VK_NULL_HANDLE;
    if (vkCreateImageView(c->device, &vi, NULL, &sv) != VK_SUCCESS) return false;
    VkRenderingAttachmentInfo ca = {};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, ca.imageView = dst;
    ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL, ca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri = {};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, ri.renderArea = {{0, 0}, {w, h}}, ri.layerCount = 1;
    ri.colorAttachmentCount = 1, ri.pColorAttachments = &ca;
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, hd.pipe);
    VkViewport v = {0, 0, (float)w, (float)h, 0, 1};
    VkRect2D sc = {{0, 0}, {w, h}};
    vkCmdSetViewportWithCount(cb, 1, &v);
    vkCmdSetScissorWithCount(cb, 1, &sc);
    VkDescriptorImageInfo ii = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr = {};
    wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr.dstBinding = 0, wr.descriptorCount = 1;
    wr.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, wr.pImageInfo = &ii;
    rec_push(hd.push, cb, VK_PIPELINE_BIND_POINT_GRAPHICS, hd.layout, 0, 1, &wr);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    full_barrier(cb);
    vk_defer_view(sv);
    return true;
}

extern "C" int vk_fg_hudless(VkCommandBuffer cb, VkImage src, VkFormat fmt, uint32_t level, uint32_t layer, uint32_t w,
                             uint32_t h, int hdr) {
    if (!g.prepared || g.failed) return 0;
    VkFormat hf = hdr ? hdr_format(fmt) : g.dlssg ? unorm_of(g.win_fmt) : VK_FORMAT_R8G8B8A8_UNORM;
    if (!images_for(cb, w, h, hf, hdr && hf != fmt)) return 0;
    vk_fg_mark(cb, FG_T_HL0);
    if (!hdr) {
        if (!hudless_draw(cb, src, fmt, level, layer, w, h, g.hl_dst_view[g.k])) {
            VkCtx *c = vk_ctx();
            if (!g.hl_fallback.img) {
                const VkImageUsageFlags t = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                if (!img_make(c, cb, &g.hl_fallback, w, h, g.hl_srgb_fmt, t, 0)) return 0;
            }
            blit_whole(cb, src, level, layer, g.hl_fallback.img, w, h);
            copy_whole(cb, g.hl_fallback.img, 0, 0, g.hl[g.k].img, w, h);
        }
    } else if (hf == fmt) {
        copy_whole(cb, src, level, layer, g.hl[g.k].img, w, h);
    } else {
        blit_whole(cb, src, level, layer, g.hl[g.k].img, w, h);
    }
    vk_fg_mark(cb, FG_T_HL1);
    g.hl_ok = true, g.hl_hdr = hdr != 0, g.pic_fmt = fmt;
    return 1;
}

// ---- shots (TOTK_FG_SHOT=<frame>): the window texture, the generated and the HUD-less picture of three frames from
// there, as PNGs in TOTK_FG_SHOT_DIR (fg_<frame>_real.png, _gen.png, _hudless.png). HDR: the float pictures, clipped
// at the HUD's white and sRGB-encoded; the log line of each names its largest channel value before the clip.
struct Shot {
    VkBuffer buf;
    VmaAllocation mem;
    void *map;
    uint32_t w, h;
    int bgra;
    VkFormat fmt;
    char path[300];
};

// An unsigned float of 5 exponent bits and mbits of mantissa: the fields of B10G11R11, and a half float without its sign
static float ufloat(uint32_t v, int mbits) {
    uint32_t e = v >> mbits, m = v & ((1u << mbits) - 1);
    if (e == 31) return m ? NAN : INFINITY;
    return e ? ldexpf((float)(m | 1u << mbits), (int)e - 15 - mbits) : ldexpf((float)m, -14 - mbits);
}

// The float picture in s->map to sRGB bytes in its place (4 bytes a pixel, the source's are 4 or 8)
static void shot_float(Shot *s) {
    uint8_t *p = (uint8_t *)s->map;
    float top = 0;
    size_t bad = 0, over = 0, n = (size_t)s->w * s->h;
    for (size_t i = 0; i < n; i++) {
        float c[3];
        if (s->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            uint32_t v;
            memcpy(&v, p + 4 * i, 4);
            c[0] = ufloat(v & 0x7ff, 6), c[1] = ufloat(v >> 11 & 0x7ff, 6), c[2] = ufloat(v >> 22, 5);
        } else {
            uint16_t v[3];
            memcpy(v, p + 8 * i, 6);
            for (int k = 0; k < 3; k++) c[k] = v[k] & 0x8000 ? -ufloat(v[k] & 0x7fff, 10) : ufloat(v[k], 10);
        }
        bool hi = false;
        for (int k = 0; k < 3; k++) {
            if (!isfinite(c[k])) bad++, c[k] = 0;
            if (c[k] > top) top = c[k];
            hi |= c[k] > 1.0f;
            float l = fminf(fmaxf(c[k], 0.0f), 1.0f);
            p[4 * i + k] = (uint8_t)((l <= 0.0031308f ? 12.92f * l : 1.055f * powf(l, 1.0f / 2.4f) - 0.055f) * 255.0f + 0.5f);
        }
        over += hi;
    }
    rt_log("fg: shot %s: format %d, largest channel value %.4f (1 = the HUD's white), %zu of %zu pixels above 1, %zu "
           "channel values not finite", s->path, (int)s->fmt, top, over, n, bad);
}

static void shot_write(void *arg) {
    Shot *s = (Shot *)arg;
    VkCtx *c = vk_ctx();
    vmaInvalidateAllocation(c->vma, s->mem, 0, VK_WHOLE_SIZE);
    uint8_t *p = (uint8_t *)s->map;
    if (is_float(s->fmt)) shot_float(s);
    if (s->bgra)
        for (size_t i = 0; i < (size_t)s->w * s->h; i++) {
            uint8_t t = p[4 * i];
            p[4 * i] = p[4 * i + 2], p[4 * i + 2] = t;
        }
    for (size_t i = 0; i < (size_t)s->w * s->h; i++) p[4 * i + 3] = 255;
    rt_write_png(s->path, p, s->w, s->h);
    if (!is_float(s->fmt)) rt_log("fg: shot %s", s->path);
    vmaDestroyBuffer(c->vma, s->buf, s->mem);
    free(s);
}

static void shot(VkCommandBuffer cb, uint64_t fence, VkImage img, VkFormat f, uint32_t w, uint32_t h, uint64_t frame,
                 const char *kind) {
    if (is_float(f) && f != VK_FORMAT_R16G16B16A16_SFLOAT && f != VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        static int said;
        if (!said) said = 1, rt_log("fg: no shot of format %d (shot_float reads RGBA16F and B10G11R11 only)", (int)f);
        return;
    }
    VkCtx *c = vk_ctx();
    Shot *s = (Shot *)calloc(1, sizeof *s);
    if (!s) return;
    VkBufferCreateInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = (VkDeviceSize)w * h * (f == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4);
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &s->buf, &s->mem, &info) != VK_SUCCESS) return free(s);
    s->map = info.pMappedData, s->w = w, s->h = h, s->fmt = f;
    s->bgra = f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB;
    snprintf(s->path, sizeof s->path, "%s/fg_%llu_%s.png", g.shot_dir, (unsigned long long)frame, kind);
    VkBufferImageCopy r = {};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, s->buf, 1, &r);
    vk_completion_add(fence, shot_write, s);
}

// TOTK_FG_MVSHOT=1 (test): the frame's motion image as a PNG next to the other shots, R = x and G = y in render
// pixels around 128 (four pixels a level, clipped at +-31), so a character's own motion can be read at a glance.
struct MvShot {
    VkBuffer buf;
    VmaAllocation mem;
    void *map;
    uint32_t w, h;
    char path[300];
};

static float half_to_float(uint16_t v) {
    _Float16 f;
    memcpy(&f, &v, sizeof f);
    return (float)f;
}

static void mv_shot_write(void *arg) {
    MvShot *s = (MvShot *)arg;
    VkCtx *c = vk_ctx();
    vmaInvalidateAllocation(c->vma, s->mem, 0, VK_WHOLE_SIZE);
    uint8_t *px = (uint8_t *)malloc((size_t)s->w * s->h * 4), *p = (uint8_t *)s->map;
    if (px) {
        for (size_t i = 0; i < (size_t)s->w * s->h; i++) {
            uint16_t hx, hy;
            memcpy(&hx, p + 4 * i, 2), memcpy(&hy, p + 4 * i + 2, 2);
            float x = half_to_float(hx), y = half_to_float(hy);
            int ix = 128 + (int)(x * 0.5f), iy = 128 + (int)(y * 0.5f);
            px[4 * i] = (uint8_t)(ix < 0 ? 0 : ix > 255 ? 255 : ix);
            px[4 * i + 1] = (uint8_t)(iy < 0 ? 0 : iy > 255 ? 255 : iy);
            px[4 * i + 2] = 0, px[4 * i + 3] = 255;
        }
        rt_write_png(s->path, px, s->w, s->h);
        free(px);
        rt_log("fg: mv shot %s", s->path);
    }
    vmaDestroyBuffer(c->vma, s->buf, s->mem);
    free(s);
}

static void mv_shot(VkCommandBuffer cb, uint64_t fence, VkImage img, uint32_t w, uint32_t h, uint64_t frame) {
    VkCtx *c = vk_ctx();
    MvShot *s = (MvShot *)calloc(1, sizeof *s);
    if (!s) return;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = (VkDeviceSize)w * h * 4, bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &s->buf, &s->mem, &info) != VK_SUCCESS) return free(s);
    s->map = info.pMappedData, s->w = w, s->h = h;
    snprintf(s->path, sizeof s->path, "%s/fg_%llu_mv.png", g.shot_dir, (unsigned long long)frame);
    VkBufferImageCopy r = {};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, r.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, s->buf, 1, &r);
    vk_completion_add(fence, mv_shot_write, s);
}

// TOTK_FG_DSHOT=1 (test): the frame's depth image as raw D32F next to the other shots.
struct DShot { VkBuffer buf; VmaAllocation mem; void *map; uint32_t w, h; char path[300]; };
static void dshot_write(void *arg) {
    DShot *s = (DShot *)arg;
    VkCtx *c = vk_ctx();
    vmaInvalidateAllocation(c->vma, s->mem, 0, VK_WHOLE_SIZE);
    FILE *f = fopen(s->path, "wb");
    if (f) { fwrite(s->map, 4, (size_t)s->w * s->h, f); fclose(f); rt_log("fg: depth shot %s", s->path); }
    vmaDestroyBuffer(c->vma, s->buf, s->mem);
    free(s);
}
static void dshot(VkCommandBuffer cb, uint64_t fence, VkImage img, uint32_t w, uint32_t h, uint64_t frame) {
    VkCtx *c = vk_ctx();
    DShot *s = (DShot *)calloc(1, sizeof *s);
    if (!s) return;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = (VkDeviceSize)w * h * 4, bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &s->buf, &s->mem, &info) != VK_SUCCESS) return free(s);
    s->map = info.pMappedData, s->w = w, s->h = h;
    snprintf(s->path, sizeof s->path, "%s/fg_%llu_depth.raw", g.shot_dir, (unsigned long long)frame);
    VkBufferImageCopy r = {};
    r.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, r.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, s->buf, 1, &r);
    vk_completion_add(fence, dshot_write, s);
}

// Before a generate's dispatches: the submission of the generate FFX_MAX_QUEUED_FRAMES - 1 back must be done, since
// the backend destroys that one's views now. Long done with two or three frames in flight; else waited for (counted).
// False after a 2 s wait: the GPU is stuck or lost, and the dispatch must not run.
static bool fg_wait_ring(uint64_t fence) {
    if (g.ring_n >= FFX_MAX_QUEUED_FRAMES - 1) {
        uint64_t back = g.ring[(g.ring_n + 1) % FFX_MAX_QUEUED_FRAMES];
        if (back && vk_sync_fence_done() < back) {
            if (!g.ring_waits++) rt_log("fg: waiting for the submission of a generated frame %d back (more frames in "
                                        "flight than the SDK's rings hold)", FFX_MAX_QUEUED_FRAMES - 1);
            if (!vk_sync_fence_wait(back, 2000000000ull)) {
                rt_log("fg: the submission %llu of a generated frame %d back is not done after 2 s: frame generation off "
                       "for this run", (unsigned long long)back, FFX_MAX_QUEUED_FRAMES - 1);
                return false;
            }
        }
    }
    g.ring[g.ring_n++ % FFX_MAX_QUEUED_FRAMES] = fence;
    return true;
}

// The window texture's colour view for NGX, kept for the texture and format (the game presents from a small set of
// textures). It is never destroyed before the device: releasing it at the frame's fence was a use-after-free with a
// chunked or asynchronous replay, where the command that reads it can be submitted after that fence (the driver then
// accessed a freed object: nvoglv64 access violation in the recorder thread).
static VkImageView dlssg_color_view(VkImage img, VkFormat f) {
    // Grows with the window textures seen: a fixed 8 entries made every frame of a ninth texture create (and leak) a
    // view. Views still live until the device goes, as above.
    static struct { VkImage img; VkFormat fmt; VkImageView view; } *tab;
    static int n, cap;
    for (int i = 0; i < n; i++)
        if (tab[i].img == img && tab[i].fmt == f) return tab[i].view;
    VkCtx *c = vk_ctx();
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img, vi.viewType = VK_IMAGE_VIEW_TYPE_2D, vi.format = f;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    if (vkCreateImageView(c->device, &vi, NULL, &v) != VK_SUCCESS) return VK_NULL_HANDLE;
    if (n == cap) {
        int nc = cap ? cap * 2 : 16;
        void *nt = realloc(tab, sizeof *tab * (size_t)nc);
        if (!nt) return v;   // (out of memory: the view still serves this frame)
        tab = static_cast<decltype(tab)>(nt), cap = nc;
    }
    tab[n++] = {img, f, v};
    return v;
}

// DLSS frame generation's end of frame: NGX makes f->count pictures from this frame's depth, motion vectors, HUD-less
// picture and window texture, and vk_backend.c presents them between the last frame and this one.
static int generate_dlssg(VkCommandBuffer cb, uint64_t fence, uint64_t frame, VkImage win, VkFormat fmt, uint32_t w,
                          uint32_t h) {
    VkFormat wf = unorm_of(fmt);
    g.win_fmt = wf;
    if (!g.have_scene) return 0;
    int n = g.count;
    if (n < 1) n = 1;
    if (n > vk_dlssg_max_mult() - 1) n = vk_dlssg_max_mult() - 1;
    if (n > g.nout_alloc) {
        if (g.nout_alloc < 1) return 0;
        n = g.nout_alloc;   // (the ring did not grow yet; the next frame has it)
    }
    if (g.ifmt != wf || g.iw != w || g.ih != h || g.ofmt != wf) {
        static int said;
        if (said++ < 4)
            rt_log("fg: DLSS: the window texture is %ux%u format %d, the HUD-less picture %ux%u format %d: no frame "
                   "generated this time (the next prepare makes the pictures for the window texture)", w, h, (int)fmt,
                   g.iw, g.ih, (int)g.ifmt);
        return 0;
    }
    VkDlssgFrame f = {};
    f.cb = cb;
    f.color = win, f.color_fmt = wf, f.color_view = dlssg_color_view(win, wf);
    f.hudless = g.hl[g.k].img, f.hudless_fmt = g.ifmt, f.hudless_view = g.hl[g.k].view;
    static int hleq = -1;   // TOTK_DLSSG_HLEQ=1 (test): the backbuffer itself as the HUD-less picture
    if (hleq < 0) hleq = knob_int("TOTK_DLSSG_HLEQ") != 0;
    if (hleq) f.hudless = win, f.hudless_fmt = wf, f.hudless_view = f.color_view;
    f.depth = g.sc.depth, f.depth_fmt = VK_FORMAT_D32_SFLOAT, f.depth_view = g.sc.depth_view;
    f.mv = g.sc.mv, f.mv_fmt = VK_FORMAT_R16G16_SFLOAT, f.mv_view = g.sc.mv_view;
    static int mvhl = -1;   // TOTK_DLSSG_MVHL=1 (test): the HUD-less colour image as the motion vectors
    if (mvhl < 0) mvhl = knob_int("TOTK_DLSSG_MVHL") != 0;
    if (mvhl) f.mv = g.hl[g.k].img, f.mv_fmt = g.ifmt, f.mv_view = g.hl[g.k].view;
    for (int i = 0; i < n; i++)
        f.out[i] = g.out[g.k][i].img, f.out_view[i] = g.out[g.k][i].view;
    f.out_fmt = g.ofmt;
    f.w = w, f.h = h, f.rw = g.sc.w, f.rh = g.sc.h;
    f.count = n, f.reset = g.reset, f.inverted = g.sc.inverted;
    f.jitter_x = g.sc.jx, f.jitter_y = g.sc.jy;
    f.aspect = f.rh ? (float)f.rw / (float)f.rh : 1.7778f;
    f.near_m = g.sc.near_m, f.far_m = g.sc.far_m, f.fov_y = g.sc.fov_y;
    memcpy(f.cam_pos, g.sc.pos, sizeof f.cam_pos), memcpy(f.cam_up, g.sc.up, sizeof f.cam_up);
    memcpy(f.cam_right, g.sc.right, sizeof f.cam_right), memcpy(f.cam_fwd, g.sc.fwd, sizeof f.cam_fwd);
    memcpy(f.clip_to_prev, g.m_ctp, sizeof f.clip_to_prev), memcpy(f.prev_to_clip, g.m_ptc, sizeof f.prev_to_clip);
    memcpy(f.view_to_clip, g.m_v2c, sizeof f.view_to_clip), memcpy(f.clip_to_view, g.m_c2v, sizeof f.clip_to_view);
    if (!f.color_view || !f.hudless_view || !f.depth_view || !f.mv_view) {
        rt_log("fg: DLSS: no image views for the frame generation inputs: no frame generated");
        return 0;
    }
    vk_fg_mark(cb, FG_T_FI0);
    uint64_t t0 = kern_now_ns();
    int ok = vk_dlssg_dispatch(&f);
    g.sdk_ns += kern_now_ns() - t0;
    vk_fg_mark(cb, FG_T_FI1);
    if (!ok) {
        g.failed = true;
        return 0;
    }
    g.gen_ok = true, g.gen_n = n, g.gen_win = win;
    g.gens += (uint64_t)n, g.resets += g.reset;
    if (g.gens == (uint64_t)n)
        rt_log("fg: first DLSS frames generated: %d of %ux%u from a %ux%u scene (near %g m, far %g m, vertical field of "
               "view %.1f degrees), window texture format %d", n, w, h, f.rw, f.rh, f.near_m, f.far_m,
               f.fov_y * 57.29578f, (int)fmt);
    if (g.shot_w > 0 && !g.shot_at && frame_step_world_us() >= g.shot_w) g.shot_at = frame;
    if (g.shot_at && frame >= g.shot_at && frame < g.shot_at + 3) {
        shot(cb, fence, win, fmt, w, h, frame, "real");
        shot(cb, fence, g.out[g.k][0].img, g.ofmt, w, h, frame, g.reset ? "gen-reset" : "gen");
        shot(cb, fence, g.hl[g.k].img, g.ifmt, w, h, frame, "hudless");
        static int mvshot = -1;
        if (mvshot < 0) mvshot = knob_int("TOTK_FG_MVSHOT") != 0;
        if (mvshot) mv_shot(cb, fence, g.sc.mv, f.rw, f.rh, frame);
        static int dshot_on = -1;
        if (dshot_on < 0) dshot_on = knob_int("TOTK_FG_DSHOT") != 0;
        if (dshot_on) dshot(cb, fence, g.sc.depth, f.rw, f.rh, frame);
        full_barrier(cb);
    }
    return 1;
}

extern "C" int vk_fg_generate(VkCommandBuffer cb, uint64_t fence, uint64_t frame, VkImage win, VkFormat fmt, uint32_t w,
                              uint32_t h) {
    if (!g.prepared || !g.hl_ok || g.failed) return 0;
    if (g.dlssg) return generate_dlssg(cb, fence, frame, win, fmt, w, h);
    VkFormat wf = unorm_of(fmt);
    if (g.hl_hdr) {
        if (fmt != g.pic_fmt) return 0;
        wf = g.ifmt;
    } else if (wf != VK_FORMAT_R8G8B8A8_UNORM && wf != VK_FORMAT_B8G8R8A8_UNORM) {
        static int said;
        if (!said) said = 1, rt_log("fg: the window texture's format %d is not 8-bit RGBA: no frame generated", (int)fmt);
        return 0;
    }
    if (wf != g.cfg.color_format || w != g.cfg.display_w || h != g.cfg.display_h || w != g.iw || h != g.ih) {
        g.win_fmt = wf;   // the next prepare makes the contexts for it
        static int said;
        if (said++ < 4)
            rt_log("fg: window texture %ux%u format %d against contexts for %ux%u format %d, HUD-less picture %ux%u: "
                   "no frame generated this time", w, h, (int)fmt, g.cfg.display_w, g.cfg.display_h,
                   (int)g.cfg.color_format, g.iw, g.ih);
        return 0;
    }
    if (!fg_wait_ring(fence)) {
        g.failed = true;
        return 0;
    }
    VkImage cur = win;
    float lum_max = 1;
    if (g.hl_hdr) {
        lum_max = hdr_range();
        if (lum_max != g.lum_max) {   // the same values now mean another light: nothing of the last frame's compares
            static int said;
            if (said++ < 8)
                rt_log("fg: HDR: the float picture (format %d) is interpolated%s, the generated frame is format %d; scRGB "
                       "with a luminance range of 0 to %.1f nits (the HUD's white, 1.0, at 80)", (int)fmt,
                       g.iconv ? " as RGBA16F copies" : "", (int)g.ofmt, lum_max);
            g.lum_max = lum_max, g.reset = true;
        }
        if (g.iconv) blit_whole(cb, win, 0, 0, cur = g.cur.img, w, h);
    }
    VkImage hl = g.hl[g.k].img, out = g.out[g.k][0].img;
    vk_fg_mark(cb, FG_T_FI0);
    uint64_t t0 = kern_now_ns();
    rec_drain();   // the SDK records into cb itself
    uint64_t t1 = kern_now_ns();
    FfxCommandList cl = ffxGetCommandListVK(cb);
    FfxBackbufferTransferFunction tf = g.hl_hdr ? FFX_BACKBUFFER_TRANSFER_FUNCTION_SCRGB
                                                : FFX_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
    FfxResource hud_less = res(hl, g.ifmt, w, h, false, L"FG_HudlessColor");
    FfxOpticalflowDispatchDescription od = {};
    od.commandList = cl;
    od.color = hud_less;
    od.reset = g.reset;
    od.backbufferTransferFunction = tf;
    if (g.hl_hdr) od.minMaxLuminance = {0, lum_max};
    od.opticalFlowVector = shared(R_OF_VECTOR);
    od.opticalFlowSCD = shared(R_OF_SCD);
    FfxErrorCode e = ffxOpticalflowContextDispatch(&g.of, &od);
    if (e == FFX_OK) {
        FfxFrameInterpolationDispatchDescription dd = {};
        dd.flags = g.debug ? FFX_FRAMEINTERPOLATION_DISPATCH_DRAW_DEBUG_VIEW : 0;
        dd.commandList = cl;
        dd.displaySize = {w, h};
        dd.renderSize = {g.rw, g.rh};
        dd.currentBackBuffer = res(cur, wf, w, h, false, L"FG_Color");
        dd.currentBackBuffer_HUDLess = hud_less;
        dd.output = res(out, g.ofmt, w, h, true, L"FG_Output");
        dd.interpolationRect = {0, 0, (int)w, (int)h};
        dd.opticalFlowVector = shared(R_OF_VECTOR);
        dd.opticalFlowSceneChangeDetection = shared(R_OF_SCD);
        dd.opticalFlowBufferSize = {w / 8, h / 8};  // (unused by the shaders: the SDK's provider leaves it too)
        dd.opticalFlowScale = {1.0f / w, 1.0f / h};
        dd.opticalFlowBlockSize = 8;
        dd.cameraNear = g.near_m;
        dd.cameraFar = g.far_m;
        dd.cameraFovAngleVertical = g.fov_y;
        dd.viewSpaceToMetersFactor = 1;
        dd.frameTimeDelta = g.dt_ms;
        dd.reset = g.reset;
        dd.backBufferTransferFunction = tf;
        dd.minMaxLuminance[0] = 0;
        dd.minMaxLuminance[1] = lum_max;
        dd.frameID = g.frame_id;
        dd.dilatedDepth = shared(R_DILATED_DEPTH + g.toggle);
        dd.dilatedMotionVectors = shared(R_DILATED_MV + g.toggle);
        dd.reconstructedPrevDepth = shared(R_PREV_DEPTH + g.toggle);
        e = ffxFrameInterpolationDispatch(&g.fi, &dd);
    }
    g.drain_ns += t1 - t0, g.sdk_ns += kern_now_ns() - t1;
    full_barrier(cb);
    vk_fg_mark(cb, FG_T_FI1);
    if (e != FFX_OK) {
        rt_log("fg: the SDK's optical flow or interpolation failed (%#x): frame generation off for this run", (unsigned)e);
        g.failed = true;
        return 0;
    }
    g.gen_ok = true, g.gen_n = 1;
    g.gen_win = win;
    g.gens++, g.resets += g.reset;
    if (g.gens == 1)
        rt_log("fg: first frame generated: %ux%u from a %ux%u scene (near %g m, far %g m, vertical field of view %.1f "
               "degrees), window texture format %d", w, h, g.rw, g.rh, g.near_m, g.far_m,
               g.fov_y * 57.29578f, (int)fmt);
    if (g.shot_w > 0 && !g.shot_at && frame_step_world_us() >= g.shot_w) g.shot_at = frame;
    if (g.shot_at && frame >= g.shot_at && frame < g.shot_at + 3) {
        shot(cb, fence, win, fmt, w, h, frame, "real");
        shot(cb, fence, out, g.ofmt, w, h, frame, g.reset ? "gen-reset" : "gen");
        shot(cb, fence, hl, g.ifmt, w, h, frame, "hudless");
        full_barrier(cb);
    }
    return 1;
}

extern "C" void vk_fg_frame(void) {
    if (g.prepared || g.cpu_frame) {
        if (g.cpu_us) g.cpu_us[g.ncpu % CPU_RING] = (uint32_t)(g.cpu_frame / 1000);
        g.ncpu++;
        if (!g.gen_ok) g.skipped++;
    }
    g.show_out_fmt = g.ofmt, g.show_hl_fmt = g.ifmt;
    g.show_n = g.gen_ok ? g.gen_n : 0;
    for (int i = 0; i < 3; i++) g.show_out[i] = i < g.show_n ? g.out[g.k][i].img : VK_NULL_HANDLE;
    g.show_win = g.gen_ok ? g.gen_win : VK_NULL_HANDLE;
    g.show_hl = g.hl_ok ? g.hl[g.k].img : VK_NULL_HANDLE;
    if (g.hl_ok) g.k = (g.k + 1) % FG_RING;
    g.chain = g.gen_ok;   // a frame without a generated picture breaks the chain: the next one starts over
    g.prepared = g.hl_ok = g.gen_ok = g.hl_hdr = false;
    g.gen_n = 0;
    g.cpu_frame = 0;
    if (g.gens >= g.gens_logged + LOG_EVERY) {
        static uint64_t from;
        rt_log("fg: %llu frames generated (%llu without history, %llu of them at a new scene size), %llu frames prepared "
               "without one", (unsigned long long)g.gens, (unsigned long long)g.resets, (unsigned long long)g.resized,
               (unsigned long long)g.skipped);
        if (g.timed) times_log("last frames", g.gpu, g.timed);
        cpu_log("last frames", from);
        uint64_t n = g.ncpu - from ? g.ncpu - from : 1;
        rt_log("fg cpu last frames: of it recorder drains %.3f ms, the SDK's recording %.3f ms (prepare %.3f ms) a frame "
               "(means)", g.drain_ns / 1e6 / n, g.sdk_ns / 1e6 / n, g.prep_ns / 1e6 / n);
        g.drain_run += g.drain_ns, g.sdk_run += g.sdk_ns, g.prep_run += g.prep_ns, g.drain_ns = g.sdk_ns = g.prep_ns = 0;
        from = g.ncpu;
        memset(g.gpu, 0, sizeof g.gpu), g.timed = 0;
        g.gens_logged = g.gens;
    }
}

extern "C" void vk_fg_exit_log(void) {
    static int done;
    if (done || !g.ncpu) return;
    done = 1;
    rt_log("fg: over the run %llu frames generated (%llu without history, %llu of them at a new scene size), %llu "
           "frames prepared without one", (unsigned long long)g.gens, (unsigned long long)g.resets,
           (unsigned long long)g.resized, (unsigned long long)g.skipped);
    if (g.timed_run) times_log("over the run", g.gpu_run, g.timed_run);
    cpu_log("over the run", 0);
    rt_log("fg cpu over the run: of it recorder drains %.3f ms, the SDK's recording %.3f ms (prepare %.3f ms) a frame "
           "(means)", (g.drain_run + g.drain_ns) / 1e6 / g.ncpu, (g.sdk_run + g.sdk_ns) / 1e6 / g.ncpu,
           (g.prep_run + g.prep_ns) / 1e6 / g.ncpu);
}

extern "C" void vk_fg_present_gens(VkImage presented, VkImage out[3], VkFormat *fmt, int *n) {
    *n = 0;
    if (g.test || !g.show_n || presented != g.show_win) return;
    for (int i = 0; i < g.show_n; i++) out[i] = g.show_out[i];
    *fmt = g.show_out_fmt;
    *n = g.show_n;
}

extern "C" int vk_fg_output_factor(void) {
    if (!g.live || !g.dlssg || vk_fg_engine() != VK_FG_DLSSG) return vk_fg_active() ? 2 : 1;
    return g.count + 1;
}

extern "C" int vk_fg_present_swap(VkImage *img, VkFormat *fmt) {
    VkImage s = g.test == 1 ? g.show_out[0] : g.test == 2 ? g.show_hl : VK_NULL_HANDLE;
    if (!s) return 0;
    *img = s, *fmt = g.test == 1 ? g.show_out_fmt : g.show_hl_fmt;
    return 1;
}

// DLAA (vk_dlaa.c): the scene upscaler, NVIDIA DLSS, AMD FSR 3.1 (vk_fsr3.cpp) or AMD FSR 4 (vk_ffx.c, Windows), behind
// scene_upscaler (dlaa = 1 without it: DLSS).
#pragma once
#include "vk.h"

// The narrowest scene the DLSS pass and the motion passes recognise by its D32F depth: Ultra Performance at a 1080p
// output renders 640 wide, smaller windows less.
#define DLAA_SCENE_MIN_W 320u

int vk_dlaa_wanted(void);   // DLSS is the scene upscaler picked at start (the device may still lack it)
int vk_ngx_wanted(void);    // DLSS or DLSS frame generation picked at start needs NGX and its device extensions
// vk_device.c: NGX's instance and device extensions join the lists (room for max names); vk_dlaa_init after the
// device exists sets up FSR. The game renderer starts NGX separately before the first frame.
void vk_dlaa_instance_exts(const char **ext, uint32_t *n, uint32_t max);
void vk_dlaa_device_exts(VkInstance inst, VkPhysicalDevice phys, const VkExtensionProperties *have, uint32_t nhave,
                         const char **ext, uint32_t *n, uint32_t max);
void vk_dlaa_init(void);
void vk_dlss_start(void);
// 1 when dlaa is on and NGX came up with DLSS (after vk_dlaa_init): a DLSS mode's smaller scene is scaled up by DLSS.
int vk_dlaa_available(void);
// 1 when the per-object motion runs (the upscaler's half after vk_dlaa_init, frame generation's live): DLSS with NGX
// up (vk_dlaa_available), FSR 3.1 picked as the scene upscaler, FSR 4 picked and offered for the device
// (vk_ffx_available), or frame generation following the scene with its objects (vk_fg_objects_on: TOTK_FG_OBJECTS,
// default 1).
int vk_objmv_wanted(void);
int vk_fg_objects_on(void);
// vk_exec.c vk_exec_pass_begin, once the pass's targets are resolved and before its barrier: arms the frame on the
// scene's light target or, at the first quarter-width pass after it, runs DLAA on that target. Each present ends the
// frame (vk_dlaa_frame).
typedef struct VkExec VkExec;
typedef struct VkExecJob VkExecJob;
void vk_dlaa_pass(VkExec *ex);
// The same decision for a chunked replay's scan, in replay order: 1 with the record due before this pass (j), which
// vk_dlaa_exec makes on the chunk that holds the op (vk_exec.c run_job).
int vk_dlaa_plan(const VkExec *ex, VkExecJob *j);
void vk_dlaa_exec(VkExec *ex, const VkExecJob *j);
void vk_dlaa_frame(void);
// Frame generation (vk_dlaa.c, "frame generation"): vk_dlaa_hud before each draw once its pass has begun
// (vk_exec_draw.c prepare_draw, while vk_dlaa_fg_on; it leaves a chunk's draws alone), vk_dlaa_sub_end at the end of
// each submission's replay with no pass open (vk_exec.c vk_exec_record). A chunked replay's scan asks vk_dlaa_hud_plan
// at each draw instead, after vk_dlaa_plan: 1 with the copy due before that draw (j), which vk_dlaa_exec records.
extern int vk_dlaa_fg_on;
void vk_dlaa_hud(VkExec *ex);
int vk_dlaa_hud_plan(const VkExec *ex, VkExecJob *j);
void vk_dlaa_sub_end(VkExec *ex);
// vk_exec_draw.c, each draw before its fixed state is recorded: notes the scene camera block (vk_dlaa_draw), and moves
// the viewport of the scene's draws by the frame's jitter (vk_dlaa_viewport, when the viewport is recorded).
void vk_dlaa_draw(VkExec *ex);
void vk_dlaa_scan_draw(const VkExec *ex);   // a chunked replay's scan, at each draw: the camera note of vk_dlaa_draw
void vk_dlaa_viewport(VkExec *ex, VkViewport *v);
// vk_mvsurvey.c (TOTK_MV_SURVEY): notes the uniform blocks of each scene draw, beside vk_dlaa_draw; each present
// compares them with the previous frames' and logs a summary now and then.
void vk_mvsurvey_draw(VkExec *ex);
void vk_mvsurvey_frame(void);
void vk_mvprev_draw(VkExec *ex);   // vk_mvprev.c: notes the scene draw's object and bone blocks
// Per-object motion (vk_exec_draw.c): the moving scene draws are listed again during the replay with
// their vertex shader's last-frame variant; vk_dlaa.c mv_pass records them over the camera motion into ex->cb (and
// leaves every binding of the replay to be set again; draws whose camera block is not cam are left out).
// vk_dlaa_prev_camera: last frame's camera block and this frame's jitter, 0 when there is no history.
int vk_mvobj_execute(VkExec *ex, uint64_t cam, VkImageView mv, VkImageView depth, VkFormat depth_fmt, uint32_t w,
                     uint32_t h);
int vk_dlaa_prev_camera(VkDescriptorBufferInfo *out, float jitter[2]);
// nvn_api_core.c ov_memcpy, after a 64-byte copy on the game's thread: the camera jitter of 1.4.3 (vk_dlaa.c).
void vk_dlaa_camera_copied(uint64_t lr, uint64_t dst, uint64_t off);
void vk_dlaa_game_present(void);   // vk_backend.c, each of the game's presents, on its thread
// vk_mvcheck.c (TOTK_MV_CHECK, test): mv_pass hands it the motion image after the camera pass and, after the object
// pass, the motion image again and the scene light target it ran on; it measures how well the vectors fit the picture.
void vk_mvcheck_camera(VkCommandBuffer cb, VkImage mv, uint32_t w, uint32_t h, float jx, float jy);
void vk_mvcheck_final(VkCommandBuffer cb, uint64_t fence, VkImage mv, VkImage cimg, VkFormat cfmt, uint32_t level,
                      uint32_t layer, uint32_t w, uint32_t h, float jx, float jy);
const char *vk_mvobj_frame_masks(void);   // vk_exec_draw.c: the last motion list, per position and changed banks
void vk_mvcheck_output(VkCommandBuffer cb, VkImage out, uint32_t ow, uint32_t oh);   // after DLSS on a check frame
// vk_exec_draw.c, once a draw's fragment shader is known: 1 skips the draw (the game's FXAA while TOTK_FXAA is 0, its
// scaling draw when DLSS wrote the scaled picture).
int vk_dlaa_skip_draw(VkExec *ex, const GfxShader *fs);

// ---------------------------------------------------------------- NVIDIA DLSS frame generation (vk_dlaa.c)
// NGX's own frame generation (NVSDK_NGX_Feature_FrameGeneration), called directly instead of through Streamline: the
// frames between the previous evaluation's and this one's (1 to 3 of them, NGX's multi frame generation), recorded into
// the frame's command buffer as FSR 3's interpolation is (vk_fg.cpp, vk_fg_generate). The driver's NGX core loads
// nvngx_dlssg.dll from the executable's folder; the setup downloads it beside nvngx_dlss.dll.
//
// Inputs and camera conventions: all the runtime's images are in VK_IMAGE_LAYOUT_GENERAL. The depth image is the scene's
// D32F depth (0 near unless inverted), the motion vectors the scene's RG16F camera motion at the scene's size (last
// frame's window position minus this frame's, render pixels, without the jitter, as DLSS Super Resolution takes them)
// and the picture before the HUD the window texture's bytes without the UI. The four 4x4 matrices are row-major,
// column-vector matrices of the OpenGL clip space the game's uniform block holds (z -w..w); the dispatch scales z into
// the 0..1 device depth the image holds before handing them to NGX, which takes D3D's space.
typedef struct {
    VkCommandBuffer cb;
    VkImage color, hudless, depth, mv, out[3];
    VkImageView color_view, hudless_view, depth_view, mv_view, out_view[3];
    VkFormat color_fmt, hudless_fmt, depth_fmt, mv_fmt, out_fmt;
    uint32_t w, h;      // the final picture (the window texture), and the pictures generated into out[]
    uint32_t rw, rh;    // the depth and motion vectors' size (the scene)
    int count;          // generated frames this call: 1 to vk_dlssg_max_mult() - 1
    int reset;          // no history (a cut, a new size, the first frame, a new count)
    int inverted;       // device depth 1 is the near plane
    float jitter_x, jitter_y;      // the scene's jitter, render pixels
    float aspect, near_m, far_m, fov_y;
    float cam_pos[3], cam_up[3], cam_right[3], cam_fwd[3];
    float clip_to_prev[16], prev_to_clip[16], view_to_clip[16], clip_to_view[16];  // OpenGL clip, row-major
} VkDlssgFrame;

// 1 when the frame generation feature came up (NGX initialized, nvngx_dlssg.dll found, the GPU/driver offers it).
int vk_dlssg_available(void);
// Frames shown for each one drawn: 2 (one generated), up to 4 (three). 2 when unavailable.
int vk_dlssg_max_mult(void);
// Records f->count evaluations into f->cb, one per generated frame (NGX's multi frame index 1 .. count, the first
// writes out[0]). The recorder is drained here; a failure turns the feature off for the run and returns 0 (the caller
// presents the frame alone). 1: recorded.
int vk_dlssg_dispatch(const VkDlssgFrame *f);
// vk_fg_release, before the device goes away (the GPU idle first).
void vk_dlssg_release(void);

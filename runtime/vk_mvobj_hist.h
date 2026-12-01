// Per-draw history for per-object motion vectors (vk_exec_draw.c mvobj_draw_): which block addresses a scene
// draw's vertex shader read last frame, found by the draw's identity rather than by an address rule.
//
// The address rule in vk_mvprev.c finds last frame's block from this frame's address (the game's two copies take
// turns: addr +- step). That fails for a block the game writes at a new address every frame, the c8 view of an
// object drawn with its own camera (the draw is then left out of the motion pass, "another camera" in the summary).
// The previous frame's bytes are already kept by vk_usnap_prev; what is missing is the address they were at last
// frame. This module keeps, per frame, a table identity -> the addresses each bank was bound at, and hands the
// previous frame's addresses back for the same identity.
//
// Identity: the vertex and fragment shader pointers, the index buffer and range, the base vertex and the instance
// count, and an ordinal among the frame's draws with the same value (the same mesh drawn for several objects). A
// draw that is culled or added between frames shifts the ordinals after it; the caller still checks the block it
// gets (mo_similar), so a wrong previous block is refused rather than turned into motion.
#pragma once
#include <stdint.h>

struct GfxShader;

// Starts a frame: the previous frame's table becomes "previous", this frame's starts empty.
void vk_mvobj_hist_begin(uint64_t frame);

// The identity of a draw (see above). Fast: a few xors and a multiply.
uint64_t vk_mvobj_hist_key(const struct GfxShader *vs, const struct GfxShader *fs, uint64_t ib, uint64_t ib_off,
                           uint32_t count, int32_t base_vertex, uint32_t instances);

// The next ordinal for this identity in this frame.
uint32_t vk_mvobj_hist_ord(uint64_t key);

// Records this frame's addresses (index 0 = c3, index n = c(n+3)); 0 for a bank not bound.
void vk_mvobj_hist_note(uint64_t key, uint32_t ord, const uint64_t *addr, int n);

// The previous frame's addresses for the same identity; 1 and out filled: found.
int vk_mvobj_hist_prev(uint64_t key, uint32_t ord, uint64_t *addr, int n);

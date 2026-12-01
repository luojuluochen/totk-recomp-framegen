#include <stdint.h>
#include <string.h>

#include "vk_mvobj_hist.h"

#define HASH (1u << 14)     // identity -> addresses, per frame
#define ORDS (1u << 10)     // identity -> draws so far, per frame
#define NB 17               // c3..c16 (index 0 = c3)

typedef struct { uint64_t key; uint32_t ord; uint64_t addr[NB]; uint8_t used; } Entry;
typedef struct { uint64_t key; uint32_t n; uint8_t used; } Ord;

static Entry tab[2][HASH];
static Ord ords[ORDS];
static int cur;            // the frame being recorded

static uint32_t slot(uint64_t key, uint32_t ord) {
    return (uint32_t)((key * 0x9E3779B97F4A7C15ull ^ (uint64_t)ord * 0xD6E8FEB86659FD93ull) >> 50);
}

void vk_mvobj_hist_begin(uint64_t frame) {
    (void)frame;
    cur ^= 1;
    memset(tab[cur], 0, sizeof tab[cur]);
    memset(ords, 0, sizeof ords);
}

uint64_t vk_mvobj_hist_key(const struct GfxShader *vs, const struct GfxShader *fs, uint64_t ib, uint64_t ib_off,
                           uint32_t count, int32_t base_vertex, uint32_t instances) {
    uint64_t h = 0xcbf29ce484222325ull;
    uint64_t w[7] = {(uint64_t)(uintptr_t)vs, (uint64_t)(uintptr_t)fs, ib, ib_off,
                     (uint64_t)count | (uint64_t)(uint32_t)base_vertex << 32, (uint64_t)instances, 0x9e3779b97f4a7c15ull};
    for (int i = 0; i < 7; i++) h = (h ^ w[i]) * 0x100000001b3ull;
    return h;
}

uint32_t vk_mvobj_hist_ord(uint64_t key) {
    uint32_t i = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 54);
    for (uint32_t n = 0; n < ORDS; n++) {
        uint32_t j = (i + n) & (ORDS - 1);
        if (!ords[j].used) {
            ords[j].used = 1, ords[j].key = key, ords[j].n = 0;
            return 0;
        }
        if (ords[j].key == key) return ords[j].n++;
    }
    return 0;
}

void vk_mvobj_hist_note(uint64_t key, uint32_t ord, const uint64_t *addr, int n) {
    if (n > NB) n = NB;
    Entry *t = tab[cur];
    for (uint32_t k = 0; k < HASH; k++) {
        uint32_t j = (slot(key, ord) + k) & (HASH - 1);
        if (!t[j].used) {
            t[j].used = 1, t[j].key = key, t[j].ord = ord;
            memcpy(t[j].addr, addr, (size_t)n * sizeof *addr);
            for (int i = n; i < NB; i++) t[j].addr[i] = 0;
            return;
        }
        if (t[j].key == key && t[j].ord == ord) {
            memcpy(t[j].addr, addr, (size_t)n * sizeof *addr);
            return;
        }
    }
}

int vk_mvobj_hist_prev(uint64_t key, uint32_t ord, uint64_t *addr, int n) {
    if (n > NB) n = NB;
    Entry *t = tab[cur ^ 1];
    for (uint32_t k = 0; k < HASH; k++) {
        uint32_t j = (slot(key, ord) + k) & (HASH - 1);
        if (!t[j].used) return 0;
        if (t[j].key == key && t[j].ord == ord) {
            memcpy(addr, t[j].addr, (size_t)n * sizeof *addr);
            return 1;
        }
    }
    return 0;
}

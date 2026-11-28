// DLSS 5 Neural Rendering groundwork (TOTK_DLSS_NR): what the community runtime needs and what this port can
// already see of it. Nothing renders here yet - the runtime is a modified, unsigned nvngx_dlssnr.dll that NVIDIA
// has not shipped in a public SDK, so this only reports whether NGX knows the feature and whether the file is
// beside the executable. See docs/dlss5-nr.md for the findings and the remaining steps.
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#include "cfg.h"
#include "host.h"

// Set by vk_dlaa.c once its NGX parameters exist; see NGX probes below.
int (*dlss_nr_probe_caps)(const char *name, int *value);   // NULL until NGX is up

void dlss_nr_report(const wchar_t *exe_dir) {
    const char *v = cfg_get("TOTK_DLSS_NR");
    if (!v || !*v || !strcmp(v, "0")) return;   // opt-in only: the report is for people trying the runtime
    wchar_t path[1024];
    swprintf(path, 1024, L"%ls\\nvngx_dlssnr.dll", exe_dir);
    FILE *f = _wfopen(path, L"rb");
    long bytes = 0;
    if (f) {
        fseek(f, 0, SEEK_END);
        bytes = ftell(f);
        fclose(f);
    }
    rt_log("dlss_nr: %s beside the executable (%ld bytes)", f ? "nvngx_dlssnr.dll present" : "no nvngx_dlssnr.dll",
           bytes);
    if (!dlss_nr_probe_caps) {
        rt_log("dlss_nr: NGX is not up, nothing to ask it");
        return;
    }
    static const char *const names[] = {"DLSSNR.Available", "DLSSNR.NeedsUpdatedDriver", "DLSSNR.FeatureInitResult",
                                        "DLSSNR.MinDriverVersionMajor", "DLSSNR.MinDriverVersionMinor"};
    char line[256];
    int o = 0;
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        int val = -1;
        int ok = dlss_nr_probe_caps(names[i], &val);
        o += snprintf(line + o, sizeof line - o, "%s%s%s=%d", i ? ", " : "", names[i],
                      ok ? "" : " (unreadable)", ok ? val : 0);
        if (o >= (int)sizeof line - 1) break;
    }
    rt_log("dlss_nr: NGX capability parameters: %s", line);
}

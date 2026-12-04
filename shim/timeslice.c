// Berth's short time slice for the DRAFTER process (arXiv 2611.25091, section 3.5).
//
//   LD_PRELOAD=shim/libtimeslice.so KIT_TIMESLICE_US=500 <drafter command>      (drafter NOT an MPS client)
//
// The CUDA driver library sets the time slice of each context's channel group to 2048 us with the RM control
// NVA06C_CTRL_CMD_SET_TIMESLICE, issued from the process itself. This library defines ioctl(), recognises exactly that
// control and overwrites the value; everything else passes through untouched. Nothing else of CUDA is intercepted.
// Constants from NVIDIA's open-gpu-kernel-modules (ctrla06c.h, nv_escape.h, nvos.h), checked 2026-11-24.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>

#define NV_IOCTL_MAGIC 'F'
#define NV_ESC_RM_CONTROL 0x2A
#define NVA06C_CTRL_CMD_SET_TIMESLICE 0xa06c0103u

typedef struct {
    uint32_t hClient, hObject, cmd, flags;
    uint64_t params;              // NvP64
    uint32_t paramsSize, status;
} nvos54_t;

static int (*real_ioctl)(int, unsigned long, void *) = NULL;
static long want = -1;
static int n_set = 0;

int ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (!real_ioctl) {
        real_ioctl = dlsym(RTLD_NEXT, "ioctl");
        const char *e = getenv("KIT_TIMESLICE_US");
        want = e && *e ? atol(e) : 0;
    }
    if (want > 0 && arg && _IOC_TYPE(req) == NV_IOCTL_MAGIC && _IOC_NR(req) == NV_ESC_RM_CONTROL && _IOC_SIZE(req) >= sizeof(nvos54_t)) {
        nvos54_t *p = arg;
        if (p->cmd == NVA06C_CTRL_CMD_SET_TIMESLICE && p->paramsSize >= 8 && p->params) {
            uint64_t *us = (uint64_t *)(uintptr_t)p->params;
            if (n_set++ < 8) fprintf(stderr, "kit-timeslice: SET_TIMESLICE %llu us -> %ld us\n", (unsigned long long)*us, want);
            *us = (uint64_t)want;
        }
    }
    return real_ioctl(fd, req, arg);
}

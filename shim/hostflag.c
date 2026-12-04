// Host-side preload shim: a "the GPU really has host work" flag derived from the host
// process's own CUDA calls, with no change to the host's code.
//
//   LD_PRELOAD=shim/libhostflag.so KIT_SHIM_KEY=<gate key> [KIT_SHIM_MODE=observe|drive] <host command>
//
// Rule (the "arrival deadline" reference of Berth, arXiv 2611.25091, and the API-pattern markers of Hummingbird, arXiv
// 2601.04071): the flag goes up at the first kernel / graph launch after a synchronising call and comes down when
// the next synchronising call (stream / device / event synchronize, blocking copy) returns.
//   observe (default): only records, in the extension area of the gate file /dev/shm/kit-gate-<key> (bytes 104..):
//       104 u8  gpu_busy          112 f64 t_up (CLOCK_MONOTONIC s)   120 f64 t_down
//       128 u64 launches          136 u64 up edges                   144 f64 seconds the flag was up
//       152 u64 calls seen per hook class: 152 runtime launches, 160 driver launches, 168 graph launches, 176 syncs
//   drive: additionally writes the gate's own busy byte + timestamp (offset 0, "<Bd"), so that a gated drafter obeys
//       this flag instead of the Python hook's (start the host WITHOUT KIT_GATE_KEY then). Since 2026-11-25 it also
//       publishes the time of each lowering (192 f64 t_drop, written before the byte goes down; the drafter's
//       KIT_GATE_GRACE_US counts from it) and sets 233 u8 caps bit 1.
//   hybrid (2026-11-25; gate option shim=hybrid): drive + the host FRONT END's pre-raise (gate.py PreRaise: 200 f64
//       t_pre, 208 u64 pre_seq). At every up edge the shim copies pre_seq to 216 u64 pre_ack (after raising the byte),
//       which ends that pre-raise: from then on the GPU flag covers the batch and comes down when the work is done.
//       caps bit 2. The reader (KIT_GATE_PRE=1) ORs the unacknowledged pre-raise with the byte; rules in gate.py.
// All of the 2026-11-25 additions (t_drop, caps, pre-raise acks, the 256-byte mapping) need KIT_GATE_EXT=1 (mech/gate/
// mode.sh sets it with grace= / shim=hybrid). Without it the shim maps the old 192 bytes and makes exactly the old stores
// in observe / drive mode; KIT_SHIM_MODE=hybrid without it stops the process at load time (exit status 2).
// Only 104..191 is cleared at start, as before.
// Cost per launch: one load and (on an edge) a few stores. Nothing is delayed, nothing is intercepted in the drafter.
// Known limit: dlsym is interposed; a dlsym(RTLD_NEXT, ...) made by OTHER code in the host process is passed through
// unchanged in arguments but is then resolved relative to this library.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static unsigned char *g = NULL;      // mapped gate file (192 bytes, 256 with KIT_GATE_EXT) or NULL
static int drive = 0, hybrid = 0, ext = 0, inited = 0;
#define MAPSZ_OLD 192
#define MAPSZ 256
#define BARRIER() __asm__ __volatile__("" ::: "memory")   // keep the order of our stores (x86 keeps it across CPUs)
static __thread int depth = 0;       // nested hooks (runtime API calling the driver API): count the outermost only

#ifdef KIT_SHIM_TEST                 // unit tests (tests/test_gate_grace.py): fake clock, no interposition
static double fake_now = -1;
void kit_test_clock(double t) { fake_now = t; }
static double now(void) {
    if (fake_now >= 0) return fake_now;
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec;
}
#else
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#endif

static int ext_env(void) { const char *e = getenv("KIT_GATE_EXT"); return e && *e && strcmp(e, "0"); }

// refuse a half-configured run before the host does anything: shim=hybrid needs the extension (gate.py does the same)
__attribute__((constructor)) static void check_cfg(void) {
    const char *mode = getenv("KIT_SHIM_MODE");
    if (mode && !strcmp(mode, "hybrid") && !ext_env()) {
        fprintf(stderr, "kit-shim: KIT_SHIM_MODE=hybrid needs KIT_GATE_EXT=1 (use mech/gate/mode.sh shim=hybrid): refusing to start\n");
        _exit(2);
    }
}

static double t_init = 0;
static inline double get_d(int off);
static void init(void) {
    inited = 1;
    const char *key = getenv("KIT_SHIM_KEY");
    if (!key || !*key) return;
    const char *mode = getenv("KIT_SHIM_MODE");
    ext = ext_env();
    hybrid = ext && mode && !strcmp(mode, "hybrid");
    drive = mode && (!strcmp(mode, "drive") || hybrid);
    int mapsz = ext ? MAPSZ : MAPSZ_OLD;
    char path[256];
#ifdef KIT_SHIM_TEST
    snprintf(path, sizeof path, "%s/kit-gate-%s", getenv("KIT_SHM_DIR") ? getenv("KIT_SHM_DIR") : "/dev/shm", key);
#else
    snprintf(path, sizeof path, "/dev/shm/kit-gate-%s", key);
#endif
    int fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd < 0) return;
    if (lseek(fd, 0, SEEK_END) < mapsz && ftruncate(fd, mapsz) != 0) { close(fd); return; }
    void *m = mmap(NULL, mapsz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return;
    memset((unsigned char *)m + 104, 0, 88);
    if (ext && drive) ((unsigned char *)m)[233] = hybrid ? 3 : 1;
    g = m;
    t_init = now();
    if (ext) fprintf(stderr, "kit-shim: %s, mode %s, extension on (%d bytes)\n", path, hybrid ? "hybrid" : drive ? "drive" : "observe", mapsz);
    else fprintf(stderr, "kit-shim: %s, mode %s\n", path, drive ? "drive" : "observe");
}

__attribute__((destructor)) static void fini(void) {
    if (!g) return;
    uint64_t v[4], l, e;
    memcpy(v, g + 152, 32); memcpy(&l, g + 128, 8); memcpy(&e, g + 136, 8);
    fprintf(stderr, "kit-shim: exit after %.1f s: %llu launches (runtime API %llu, driver API %llu, graph %llu), %llu sync returns, "
            "%llu up edges, flag up %.3f s\n", now() - t_init, (unsigned long long)l, (unsigned long long)v[0],
            (unsigned long long)v[1], (unsigned long long)v[2], (unsigned long long)v[3], (unsigned long long)e, get_d(144));
    if (drive) g[0] = 0;
}

static inline void put_d(int off, double v) { memcpy(g + off, &v, 8); }
static inline double get_d(int off) { double v; memcpy(&v, g + off, 8); return v; }
static inline void inc(int off) { uint64_t v; memcpy(&v, g + off, 8); v++; memcpy(g + off, &v, 8); }

static inline void on_launch(int cls) {
    if (!inited) init();
    if (!g) return;
    inc(cls);
    if (depth > 1) return;
    inc(128);
    if (!g[104]) {
        double t = now();
        put_d(112, t);
        g[104] = 1;
        inc(136);
        if (drive) { memcpy(g + 1, &t, 8); g[0] = 1; }
        if (hybrid) {                         // the pending pre-raise (if any) is now covered by the GPU flag: ack it
            BARRIER();                        // (after the byte is up: a reader never sees it acked with the byte low)
            uint64_t s; memcpy(&s, g + 208, 8); memcpy(g + 216, &s, 8);
        }
    } else if (drive) {                       // keep the gate's timestamp fresh (the reader ignores a stale flag)
        double t = now();
        if (t - get_d(1) > 0.05) memcpy(g + 1, &t, 8);
    }
}

static inline void on_sync_return(void) {
    if (!inited) init();
    if (!g) return;
    inc(176);
    if (depth > 1) return;
    if (g[104]) {
        double t = now();
        put_d(144, get_d(144) + (t - get_d(112)));
        put_d(120, t);
        g[104] = 0;
        if (drive) {
            if (ext) { put_d(192, t); BARRIER(); }          // KIT_GATE_EXT: t_drop first, then the byte
            memcpy(g + 1, &t, 8); g[0] = 0;
        }
    }
}


#ifdef KIT_SHIM_TEST
void kit_test_launch(void) { depth++; on_launch(160); depth--; }
void kit_test_sync(void) { depth++; on_sync_return(); depth--; }
#else
// ---- driver entry points that are NOT reached through the dynamic linker ------------------------------------------------
// TensorRT's libnvinfer links the CUDA runtime statically and reaches the driver with dlopen("libcuda.so.1") +
// dlsym(handle, "cuGetProcAddress[_v2]") (checked: `ldd libnvinfer.so.11` shows no CUDA library, `strings` shows both
// names). A preloaded cuLaunchKernel is never called on that path. So dlsym is interposed for exactly these lookups: the
// cuGetProcAddress it returns is wrapped, and the launch / synchronise entry points that one hands out are replaced by
// counting trampolines. All of them take at most 11 integer-class arguments, so one generic trampoline shape serves.
typedef long (*fn11)(long, long, long, long, long, long, long, long, long, long, long);
#define NSLOT 12
static fn11 real_l[NSLOT], real_s[NSLOT];
#define TRAMP(i) \
    static long hook_l##i(long a, long b, long c, long d, long e, long f, long g_, long h, long i_, long j, long k) { \
        depth++; on_launch(160); long r = real_l[i](a, b, c, d, e, f, g_, h, i_, j, k); depth--; return (int)r; } \
    static long hook_s##i(long a, long b, long c, long d, long e, long f, long g_, long h, long i_, long j, long k) { \
        depth++; long r = real_s[i](a, b, c, d, e, f, g_, h, i_, j, k); on_sync_return(); depth--; return (int)r; }
TRAMP(0) TRAMP(1) TRAMP(2) TRAMP(3) TRAMP(4) TRAMP(5) TRAMP(6) TRAMP(7) TRAMP(8) TRAMP(9) TRAMP(10) TRAMP(11)
static fn11 hooks_l[NSLOT] = {hook_l0, hook_l1, hook_l2, hook_l3, hook_l4, hook_l5, hook_l6, hook_l7, hook_l8, hook_l9, hook_l10, hook_l11};
static fn11 hooks_s[NSLOT] = {hook_s0, hook_s1, hook_s2, hook_s3, hook_s4, hook_s5, hook_s6, hook_s7, hook_s8, hook_s9, hook_s10, hook_s11};

static int kind_of(const char *n) {            // 1 = launch, 2 = synchronising call, 0 = not ours
    static const char *L[] = {"cuLaunchKernel", "cuLaunchKernel_ptsz", "cuLaunchKernelEx", "cuLaunchKernelEx_ptsz",
                              "cuGraphLaunch", "cuGraphLaunch_ptsz", NULL};
    static const char *S[] = {"cuStreamSynchronize", "cuStreamSynchronize_ptsz", "cuCtxSynchronize", "cuCtxSynchronize_v2",
                              "cuEventSynchronize", "cuMemcpyDtoH_v2", "cuMemcpyDtoH_v2_ptds", NULL};
    for (int i = 0; L[i]; i++) if (!strcmp(n, L[i])) return 1;
    for (int i = 0; S[i]; i++) if (!strcmp(n, S[i])) return 2;
    return 0;
}

static void *swap(void *p, int kind) {         // the trampoline for this real entry point (one per distinct pointer)
    fn11 *real = kind == 1 ? real_l : real_s, *hooks = kind == 1 ? hooks_l : hooks_s;
    for (int i = 0; i < NSLOT; i++) {
        if (real[i] == (fn11)p) return (void *)hooks[i];
        if (!real[i]) { real[i] = (fn11)p; return (void *)hooks[i]; }
    }
    return p;                                  // out of slots: leave it alone
}

static int (*real_gpa)(const char *, void **, int, unsigned long long) = NULL;
static int (*real_gpa2)(const char *, void **, int, unsigned long long, void *) = NULL;
static int my_gpa(const char *name, void **ptr, int ver, unsigned long long flags) {
    int r = real_gpa(name, ptr, ver, flags);
    int k = name ? kind_of(name) : 0;
    if (getenv("KIT_SHIM_DEBUG") && k) fprintf(stderr, "kit-shim: cuGetProcAddress(%s, ver %d) -> %d %p\n", name, ver, r, ptr ? *ptr : NULL);
    if (r == 0 && k && ptr && *ptr && getenv("KIT_SHIM_KEY")) *ptr = swap(*ptr, k);
    return r;
}
static int my_gpa2(const char *name, void **ptr, int ver, unsigned long long flags, void *status) {
    int r = real_gpa2(name, ptr, ver, flags, status);
    int k = name ? kind_of(name) : 0;
    if (getenv("KIT_SHIM_DEBUG") && k) fprintf(stderr, "kit-shim: cuGetProcAddress_v2(%s, ver %d) -> %d %p\n", name, ver, r, ptr ? *ptr : NULL);
    if (r == 0 && k && ptr && *ptr && getenv("KIT_SHIM_KEY")) *ptr = swap(*ptr, k);
    return r;
}

static void *(*real_dlsym)(void *, const char *) = NULL;
void *dlsym(void *handle, const char *name) {
    if (!real_dlsym) {
        real_dlsym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
        if (!real_dlsym) real_dlsym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
        if (!real_dlsym) abort();
    }
    void *p = real_dlsym(handle, name);
    static int dbg = -1, nlog = 0;
    if (dbg < 0) dbg = getenv("KIT_SHIM_DEBUG") != NULL;
    if (dbg && name && name[0] == 'c' && name[1] == 'u' && nlog++ < 400)
        fprintf(stderr, "kit-shim: dlsym(%s, %s) -> %p\n", handle == RTLD_NEXT ? "NEXT" : handle == RTLD_DEFAULT ? "DEFAULT" : "handle", name, p);
    if (!p || !name || handle == RTLD_NEXT || handle == RTLD_DEFAULT) return p;
    if (!strcmp(name, "cuGetProcAddress")) { real_gpa = p; return (void *)my_gpa; }
    if (!strcmp(name, "cuGetProcAddress_v2")) { real_gpa2 = p; return (void *)my_gpa2; }
    int k = kind_of(name);                     // a driver entry point looked up directly in the dlopen'ed libcuda
    if (k && getenv("KIT_SHIM_KEY")) return swap(p, k);
    return p;
}

#define REAL(name) static typeof(name) *real = NULL; if (!real) real = dlsym(RTLD_NEXT, #name);

typedef struct { unsigned x, y, z; } dim3_t;

int cudaLaunchKernel(const void *f, dim3_t grid, dim3_t block, void **args, size_t shm, void *stream) {
    REAL(cudaLaunchKernel)
    depth++; on_launch(152); int r = real(f, grid, block, args, shm, stream); depth--; return r;
}
int cudaLaunchKernelExC(const void *cfg, const void *f, void **args) {
    REAL(cudaLaunchKernelExC)
    depth++; on_launch(152); int r = real(cfg, f, args); depth--; return r;
}
int cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shm,
                   void *stream, void **params, void **extra) {
    REAL(cuLaunchKernel)
    depth++; on_launch(160); int r = real(f, gx, gy, gz, bx, by, bz, shm, stream, params, extra); depth--; return r;
}
int cuLaunchKernelEx(const void *cfg, void *f, void **params, void **extra) {
    REAL(cuLaunchKernelEx)
    depth++; on_launch(160); int r = real(cfg, f, params, extra); depth--; return r;
}
int cudaGraphLaunch(void *graph, void *stream) {
    REAL(cudaGraphLaunch)
    depth++; on_launch(168); int r = real(graph, stream); depth--; return r;
}
int cuGraphLaunch(void *graph, void *stream) {
    REAL(cuGraphLaunch)
    depth++; on_launch(168); int r = real(graph, stream); depth--; return r;
}

#define SYNC1(name, T) int name(T a) { REAL(name) depth++; int r = real(a); on_sync_return(); depth--; return r; }
SYNC1(cudaStreamSynchronize, void *)
SYNC1(cuStreamSynchronize, void *)
SYNC1(cudaEventSynchronize, void *)
SYNC1(cuEventSynchronize, void *)
int cudaDeviceSynchronize(void) { REAL(cudaDeviceSynchronize) depth++; int r = real(); on_sync_return(); depth--; return r; }
int cuCtxSynchronize(void) { REAL(cuCtxSynchronize) depth++; int r = real(); on_sync_return(); depth--; return r; }
int cudaMemcpy(void *dst, const void *src, size_t n, int kind) {
    REAL(cudaMemcpy)
    depth++; int r = real(dst, src, n, kind); on_sync_return(); depth--; return r;
}
int cuMemcpyDtoH_v2(void *dst, unsigned long long src, size_t n) {
    REAL(cuMemcpyDtoH_v2)
    depth++; int r = real(dst, src, n); on_sync_return(); depth--; return r;
}
#endif  // KIT_SHIM_TEST

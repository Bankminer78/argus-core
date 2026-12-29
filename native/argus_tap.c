// argus_tap.c -- Minimal LD_PRELOAD tap on the NVIDIA RM ioctl/mmap boundary.
// Captures untouched 32-byte raw PMA hardware packets (pma.bin) before CUPTI frees them,
// logs 0xB0CC profiler controls, and optionally overrides/appends EXEC_REG_OPS in flight.
//
// Env:
//   ARGUS_OUT      output directory (default: /tmp/argus_out)
//   ARGUS_TAG      file prefix (default: cap)
//   ARGUS_QUIET    1 = skip per-regop verbose lines (default: 1)
//   ARGUS_REGOVR   "0xOFF=0xVAL,..." rewrite matching 32-bit writes in EXEC_REG_OPS
//   ARGUS_REGADD   "0xOFF=0xVAL,..." append 32-bit writes when trigger offset is written
//   ARGUS_REGADD_AT trigger offset (default: 0x4243dc)
//
// Struct layouts from public open-gpu-kernel-modules headers (nvos.h, ctrlb0ccprofiler.h).
#define _GNU_SOURCE
#undef _FORTIFY_SOURCE
#define _FORTIFY_SOURCE 0
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef struct { uint32_t hClient, hObject, cmd, flags; uint64_t params; uint32_t size, status; } os54_t;
typedef struct { uint32_t hClient, hDevice, hMemory, pad; uint64_t offset, length, pLinear; uint32_t status, flags; int fd, pad2; } os33fd_t;
typedef struct { uint8_t op, type, status, quad; uint32_t grp, sub, off, hi, lo, andhi, andlo; } regop_t;
typedef struct { uint32_t count, mode; uint8_t passed, direct, pad[2]; regop_t ops[124]; } regops_t;
typedef struct { uint32_t hMem, pad0; uint64_t off, size; uint32_t hBytes, pad1; uint64_t bytesOff; uint8_t ctxsw, pad2[3]; uint32_t chan; uint64_t va; } pma_alloc_t;
typedef struct { uint64_t consumed; uint8_t upd, wait, pad0[6]; uint64_t avail; uint8_t retput, pad1[7]; uint64_t put; uint32_t chan; uint8_t ovf, pad2[3]; } pma_gp_t;
typedef struct { uint32_t cmd, size; void* ptr; } nv_xfer_t;

#define C_ALLOC_PMA 0xb0cc0105u
#define C_GETPUT    0xb0cc0109u
#define C_REGOPS    0xb0cc010au

static int (*real_ioctl)(int, unsigned long, ...);
static void* (*real_mmap)(void*, size_t, int, int, int, off_t);
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static __thread int in_hook = 0;
static FILE* logf_ = NULL;
static int dumpfd = -1;
static int quiet = 1;
static int tap_gated = 0, tap_on = 1;
static uint64_t dumped = 0;

#define NM 4096
static struct { uint32_t h; int fd; uint8_t* cpu; uint64_t len; } mem[NM];
static int nmem = 0;
static uint32_t pma_h = 0;
static uint8_t* pma_cpu = NULL;
static uint64_t pma_size = 0, pma_cons = 0, pma_copied = 0;
static uint32_t saved_count = 0;

static void init_once(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    real_ioctl = dlsym(RTLD_NEXT, "ioctl");
    real_mmap = dlsym(RTLD_NEXT, "mmap");
    const char* dir = getenv("ARGUS_OUT") ? getenv("ARGUS_OUT") : "/tmp/argus_out";
    const char* tag = getenv("ARGUS_TAG") ? getenv("ARGUS_TAG") : "cap";
    const char* q = getenv("ARGUS_QUIET");
    quiet = q ? (atoi(q) != 0) : 1;
    mkdir(dir, 0755);
    char p[512];
    snprintf(p, sizeof p, "%s/%s_ioctl.log", dir, tag);
    logf_ = fopen(p, "a");
    snprintf(p, sizeof p, "%s/%s_pma.bin", dir, tag);
    dumpfd = open(p, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (logf_) { fprintf(logf_, "TAP start pid=%d\n", getpid()); fflush(logf_); }
}

void argus_tap_mark(const char* text) {
    pthread_mutex_lock(&mu);
    init_once();
    if (text) {
        if (strncmp(text, "gate=1", 6) == 0) { tap_gated = 1; tap_on = 0; }
        else if (strncmp(text, "start ", 6) == 0) { tap_on = 1; }
        else if (strncmp(text, "stop ", 5) == 0) { tap_on = 0; }
    }
    if (logf_) {
        fprintf(logf_, "MARK %s dumped=%llu\n", text ? text : "", (unsigned long long)dumped);
        fflush(logf_);
    }
    pthread_mutex_unlock(&mu);
}

static void copy_upto(uint64_t end) {
    if (end <= pma_copied) return;
    if (tap_gated && !tap_on) { pma_copied = end; return; }
    uint64_t n = end - pma_copied;
    if (!pma_cpu || !pma_size || dumpfd < 0) { pma_copied = end; return; }
    while (n) {
        uint64_t r = pma_copied % pma_size;
        uint64_t k = pma_size - r;
        if (k > n) k = n;
        ssize_t w = write(dumpfd, pma_cpu + r, k);
        if (w <= 0) break;
        dumped += (uint64_t)w;
        n -= (uint64_t)w;
        pma_copied += (uint64_t)w;
    }
}

int ioctl(int fd, unsigned long req, ...) {
    va_list ap; va_start(ap, req); void* arg = va_arg(ap, void*); va_end(ap);
    pthread_mutex_lock(&mu); init_once(); pthread_mutex_unlock(&mu);
    unsigned type = (req >> 8) & 0xff, nr = req & 0xff;
    if (in_hook || type != 'F' || !arg) return real_ioctl(fd, req, arg);
    in_hook = 1;

    unsigned inr = nr;
    void* iarg = arg;
    if (nr == 211) {
        nv_xfer_t* x = (nv_xfer_t*)arg;
        inr = x->cmd & 0xff;
        iarg = x->ptr;
    }

    os54_t* c = (os54_t*)iarg;
    uint32_t cmd = 0;
    if (inr == 0x2a && iarg) {
        cmd = c->cmd;
        pthread_mutex_lock(&mu);
        if (cmd == C_REGOPS && c->params) {
            regops_t* r = (regops_t*)(uintptr_t)c->params;
            struct { uint32_t off, val; } ovr[64]; int novr = 0;
            const char* o = getenv("ARGUS_REGOVR");
            while (o && *o && novr < 64) {
                char* e; ovr[novr].off = (uint32_t)strtoul(o, &e, 0);
                if (*e != '=') break;
                ovr[novr].val = (uint32_t)strtoul(e + 1, &e, 0);
                novr++; o = (*e == ',') ? e + 1 : e;
            }
            uint32_t at = getenv("ARGUS_REGADD_AT") ? (uint32_t)strtoul(getenv("ARGUS_REGADD_AT"), NULL, 0) : 0x4243dcu;
            int hit = 0;
            for (uint32_t i = 0; i < r->count && i < 124; ++i) {
                if (r->ops[i].off == at && (r->ops[i].op & 1) && r->ops[i].lo) hit = 1;
                for (int j = 0; j < novr; ++j)
                    if (r->ops[i].off == ovr[j].off && (r->ops[i].op & 1)) {
                        if (logf_) fprintf(logf_, "OVR off=0x%06x 0x%08x->0x%08x\n", r->ops[i].off, r->ops[i].lo, ovr[j].val);
                        r->ops[i].lo = ovr[j].val;
                    }
            }
            const char* a = getenv("ARGUS_REGADD");
            if (hit && a && *a) {
                saved_count = r->count + 1;
                while (*a && r->count < 124) {
                    char* e; uint32_t off = (uint32_t)strtoul(a, &e, 0);
                    if (*e != '=') break;
                    uint32_t v = (uint32_t)strtoul(e + 1, &e, 0);
                    regop_t* q = &r->ops[r->count++];
                    memset(q, 0, sizeof *q);
                    q->op = 1; q->type = 1; q->off = off; q->lo = v; q->andlo = 0xffffffffu;
                    if (logf_) fprintf(logf_, "ADD off=0x%06x val=0x%08x\n", off, v);
                    a = (*e == ',') ? e + 1 : e;
                }
            }
        }
        if (cmd == C_GETPUT && c->params) {
            pma_gp_t* g = (pma_gp_t*)(uintptr_t)c->params;
            if (g->consumed) { pma_cons += g->consumed; copy_upto(pma_cons); }
        }
        pthread_mutex_unlock(&mu);
    }

    int ret = real_ioctl(fd, req, arg);

    pthread_mutex_lock(&mu);
    if (logf_ && iarg) {
        if (inr == 0x2a && (cmd >> 16) == 0xb0cc) {
            if (!quiet || cmd != C_REGOPS)
                fprintf(logf_, "CTRL cmd=0x%08x st=0x%x\n", cmd, c->status);
            if (cmd == C_REGOPS && c->params) {
                regops_t* r = (regops_t*)(uintptr_t)c->params;
                if (!quiet) {
                    for (uint32_t i = 0; i < r->count && i < 124; ++i)
                        fprintf(logf_, "RO op=%u type=%u st=%u off=0x%06x lo=0x%08x mask=0x%08x\n",
                                r->ops[i].op, r->ops[i].type, r->ops[i].status, r->ops[i].off, r->ops[i].lo, r->ops[i].andlo);
                }
                if (saved_count) { r->count = saved_count - 1; saved_count = 0; }
            }
            if (cmd == C_ALLOC_PMA && c->params) {
                pma_alloc_t* a = (pma_alloc_t*)(uintptr_t)c->params;
                pma_h = a->hMem; pma_size = a->size; pma_cons = pma_copied = 0; pma_cpu = NULL;
                for (int i = nmem - 1; i >= 0; --i)
                    if (mem[i].h == pma_h && mem[i].cpu) { pma_cpu = mem[i].cpu + a->off; break; }
                fprintf(logf_, "PMA hMem=0x%x size=%llu chan=%u cpu=%p\n", a->hMem, (unsigned long long)a->size, a->chan, (void*)pma_cpu);
            }
            if (cmd == C_GETPUT && c->params) {
                pma_gp_t* g = (pma_gp_t*)(uintptr_t)c->params;
                if (g->avail) copy_upto(pma_cons + g->avail);
                fprintf(logf_, "GETPUT avail=%llu ovf=%u dumped=%llu\n", (unsigned long long)g->avail, g->ovf, (unsigned long long)dumped);
            }
        } else if (inr == 0x4e) {
            os33fd_t* m = (os33fd_t*)iarg;
            if (nmem < NM) {
                mem[nmem].h = m->hMemory;
                mem[nmem].fd = m->fd > 0 ? m->fd : fd;
                mem[nmem].cpu = NULL;
                mem[nmem].len = m->length;
                nmem++;
            }
        }
        fflush(logf_);
    }
    pthread_mutex_unlock(&mu);
    in_hook = 0;
    return ret;
}

void* mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
    if (!real_mmap) return (void*)syscall(SYS_mmap, addr, len, prot, flags, fd, off);
    void* r = real_mmap(addr, len, prot, flags, fd, off);
    if (fd >= 0) {
        pthread_mutex_lock(&mu);
        for (int i = nmem - 1; i >= 0; --i)
            if (mem[i].fd == fd && !mem[i].cpu) {
                mem[i].cpu = (uint8_t*)r;
                if (mem[i].h == pma_h && pma_h && len >= pma_size) pma_cpu = (uint8_t*)r;
                break;
            }
        pthread_mutex_unlock(&mu);
    }
    return r;
}
void* mmap64(void* addr, size_t len, int prot, int flags, int fd, off_t off) { return mmap(addr, len, prot, flags, fd, off); }

__attribute__((destructor)) static void fini(void) {
    pthread_mutex_lock(&mu);
    if (logf_) { fprintf(logf_, "END dumped=%llu\n", (unsigned long long)dumped); fclose(logf_); logf_ = NULL; }
    if (dumpfd >= 0) { close(dumpfd); dumpfd = -1; }
    pthread_mutex_unlock(&mu);
}

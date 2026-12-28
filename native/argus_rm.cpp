// argus_rm.cpp -- Minimal zero-CUPTI programmable RM 0xB2CC register engine (Hopper + Blackwell).
// Lets any agent program %pm0..%pm7 (SM-PM 0x424800) OR run arbitrary RM EXEC_REG_OPS scripts
// on any CUDA process, including multi-GPU (CUDA_VISIBLE_DEVICES=7) and SIMULTANEOUSLY with
// CUPTI PC Sampling (ARGUS_SMPC_ONLY=1 reserves PM_AREA_SMPC without colliding on HWPM_LEGACY!).
//
// Env:
//   ARGUS_RM_CFG       path to regop program file (ctrl/regops/op/end)
//   ARGUS_RM_REGOPS    inline "0xOFF=0xVAL,0xOFF=0xVAL/0xMASK,..." written via GR_CTX W32
//   ARGUS_RM_PM        preset: "default" (Bank A: tensor,FFMA,issue,cycles; Bank B: MMA256,MUFU,LDS,MMA256)
//   ARGUS_SMPC_ONLY    1 = reserve only PM_AREA_SMPC (allows simultaneous CUPTI PC Sampling!)
//   ARGUS_RM_SKIP      number of launches to skip before arming (default: 0)
#include <dlfcn.h>
#include <linux/ioctl.h>
#include <stdarg.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {
struct Obj { uint32_t client, parent, handle, cls; int fd; };
struct NVOS21 { uint32_t hRoot, hParent, hNew, hClass; void* p; uint32_t psz, status; };
struct NVOS54 { uint32_t hClient, hObject, cmd, flags; void* p; uint32_t psz, status; };
struct NVOS00 { uint32_t hRoot, hParent, hOld, status; };
struct RegOp { uint8_t op, type, status, quad; uint32_t grp, sub, off, hi, lo, andn_hi, andn_lo; };
struct ExecRegOps { uint32_t count, mode; uint8_t passed, direct, pad[2]; RegOp ops[124]; };

typedef int (*ioctl_t)(int, unsigned long, ...);
static ioctl_t real_ioctl() { static ioctl_t f = (ioctl_t)dlsym(RTLD_NEXT, "ioctl"); return f; }

static std::mutex g_mu;
static std::vector<Obj> g_objs;
static std::atomic<bool> g_armed{false};
static std::atomic<int> g_seen{0};
static thread_local bool g_in = false;
static int g_fd = -1;
static uint32_t g_client = 0, g_parent = 0, g_prof = 0;

static uint32_t rm_ctl(uint32_t cmd, void* p, uint32_t sz) {
    NVOS54 a = {g_client, g_prof, cmd, 0, sz ? p : nullptr, sz, 0};
    int r = real_ioctl()(g_fd, _IOWR('F', 0x2A, NVOS54), &a);
    return r ? (0xEEEE0000u | (uint32_t)r) : a.status;
}

static RegOp mk_w32(uint32_t off, uint32_t val, uint32_t mask = 0xffffffffu, uint8_t typ = 1) {
    RegOp r{}; r.op = 1; r.type = typ; r.off = off; r.lo = val; r.andn_lo = mask; return r;
}

static int run_ops(const std::vector<RegOp>& v, uint32_t mode = 1) {
    int bad = 0;
    for (size_t b = 0; b < v.size(); b += 124) {
        ExecRegOps e{};
        size_t n = std::min<size_t>(124, v.size() - b);
        e.count = (uint32_t)n; e.mode = mode;
        memcpy(e.ops, &v[b], n * sizeof(RegOp));
        uint32_t st = rm_ctl(0xB0CC010A, &e, sizeof(e));
        for (size_t i = 0; i < n; ++i) if (e.ops[i].status) ++bad;
        if (st && bad == 0) bad += (int)n;
    }
    return bad;
}

static std::vector<uint8_t> unhex(const std::string& h) {
    std::vector<uint8_t> b;
    for (size_t i = 0; i + 1 < h.size(); i += 2) b.push_back((uint8_t)strtol(h.substr(i, 2).c_str(), nullptr, 16));
    return b;
}

static void apply_inline_regops(const char* spec) {
    std::vector<RegOp> ops;
    const char* p = spec;
    while (p && *p) {
        char* e;
        uint32_t off = (uint32_t)strtoul(p, &e, 0);
        if (*e != '=') break;
        uint32_t val = (uint32_t)strtoul(e + 1, &e, 0);
        uint32_t mask = 0xffffffffu;
        if (*e == '/') mask = (uint32_t)strtoul(e + 1, &e, 0);
        ops.push_back(mk_w32(off, val, mask));
        p = (*e == ',') ? e + 1 : e;
    }
    int bad = run_ops(ops, 1);
    fprintf(stderr, "[argus-rm] inline regops=%zu bad=%d\n", ops.size(), bad);
}

static void apply_cfg_file(const char* path) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "[argus-rm] cannot open %s\n", path); return; }
    static const std::map<std::string, int> opm = {{"R32",0},{"W32",1},{"R64",2},{"W64",3},{"R08",4},{"W08",5}};
    static const std::map<std::string, int> tym = {{"GLOBAL",0},{"GR_CTX",1},{"GR_CTX_TPC",2},{"GR_CTX_SM",4},{"CROP",8},{"ZROP",16},{"FB",32},{"QUAD",64},{"DEVICE",128}};
    std::string line; std::vector<RegOp> batch; uint32_t mode = 1; bool inb = false; int nbad = 0;
    while (std::getline(in, line)) {
        auto h = line.find('#'); if (h != std::string::npos) line = line.substr(0, h);
        std::istringstream ss(line); std::string k; if (!(ss >> k)) continue;
        if (k == "ctrl") {
            std::string c, hx; ss >> c >> hx; auto b = unhex(hx);
            rm_ctl((uint32_t)strtoul(c.c_str(), nullptr, 0), b.data(), (uint32_t)b.size());
        } else if (k == "regops") { inb = true; batch.clear(); mode = 1; ss >> mode; }
        else if (k == "op" && inb) {
            std::string o, t, g, s, off, hi, lo, ah = "0", al = "0";
            ss >> o >> t >> g >> s >> off >> hi >> lo >> ah >> al;
            RegOp r{};
            r.op = (uint8_t)(opm.count(o) ? opm.at(o) : (int)strtol(o.c_str(), nullptr, 0));
            r.type = (uint8_t)(tym.count(t) ? tym.at(t) : (int)strtol(t.c_str(), nullptr, 0));
            r.grp = (uint32_t)strtoul(g.c_str(), nullptr, 0); r.sub = (uint32_t)strtoul(s.c_str(), nullptr, 0);
            r.off = (uint32_t)strtoul(off.c_str(), nullptr, 0);
            r.hi  = (uint32_t)strtoul(hi.c_str(), nullptr, 0);  r.lo  = (uint32_t)strtoul(lo.c_str(), nullptr, 0);
            r.andn_hi = (uint32_t)strtoul(ah.c_str(), nullptr, 0); r.andn_lo = (uint32_t)strtoul(al.c_str(), nullptr, 0);
            batch.push_back(r);
        } else if (k == "end" && inb) { nbad += run_ops(batch, mode); inb = false; }
    }
    fprintf(stderr, "[argus-rm] cfg=%s bad=%d\n", path, nbad);
}

static void apply_default_smp(bool smpc_only) {
    uint8_t one = 1;
    if (!smpc_only) {
        uint8_t pwr[12] = {0,0,0,0, 0x45,0x05,0,0, 0,0,0,0};
        rm_ctl(0xB0CC0301, pwr, sizeof(pwr));
        rm_ctl(0xB0CC0101, &one, 1); // RESERVE_HWPM_LEGACY
    }
    uint32_t s_smpc = rm_ctl(0xB0CC0103, &one, 1); // RESERVE_PM_AREA_SMPC
    uint32_t s_bind = rm_ctl(0xB0CC0107, nullptr, 0); // BIND_PM_RESOURCES
    if (!smpc_only)
        run_ops({mk_w32(0x424180, 0x001ea201), mk_w32(0x4241c0, 0x001ea201), mk_w32(0x424304, 0x80808080, 0x80808080)}, 1);

    const uint32_t B = 0x424800u; // Hopper sm_90 + Blackwell sm_100/sm_120 broadcast SM-PM
    const uint32_t sels[8] = {4u, 22u, 7u, 3u, 0u, 9u, 18u, 0u}; // tensor, FFMA, issue, cycles | MMA256, MUFU, LDS, MMA256
    std::vector<RegOp> ops = {
        mk_w32(B + 0x08, 0, 0xf0000000u), mk_w32(B + 0x0c, 0, 0xf0000000u),
        mk_w32(B + 0x00, 0x1d0f1b0fu),    mk_w32(B + 0x04, 0x000b150eu),
        mk_w32(B + 0x08, 0x2222),         mk_w32(B + 0x0c, 0x2222),
        mk_w32(B + 0x10, 0x01010101),     mk_w32(B + 0x14, 0x01010101),
        mk_w32(B + 0x18, 0x01010101),     mk_w32(B + 0x1c, 0x01010101),
        mk_w32(B + 0x40, 0xf000001f),     mk_w32(B + 0x48, 0x1fffffff),
    };
    for (uint32_t i = 0; i < 8; ++i) ops.push_back(mk_w32(B + 0x20 + 4 * i, sels[i]));
    ops.push_back(mk_w32(B + 0x08, 0xf0000000u, 0xf0000000u));
    ops.push_back(mk_w32(B + 0x0c, 0xf0000000u, 0xf0000000u));
    int bad = run_ops(ops, 1);
    fprintf(stderr, "[argus-rm] armed sm-pm smpc_only=%d smpc=0x%x bind=0x%x bad=%d\n", (int)smpc_only, s_smpc, s_bind, bad);
}

static bool is_compute_cls(uint32_t cls) {
    return cls == 0xCDC0 || cls == 0xCEC0 || cls == 0xCBC0; // Blackwell sm_100/sm_120 + Hopper sm_90
}

static void arm_if_ready() {
    int skip = getenv("ARGUS_RM_SKIP") ? atoi(getenv("ARGUS_RM_SKIP")) : 0;
    if (g_seen.fetch_add(1) < skip) return;
    if (g_armed.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_armed.load(std::memory_order_relaxed)) return;

    const Obj *tsg = nullptr, *sub = nullptr;
    bool has_comp = false;
    for (const auto& o : g_objs) {
        if (!tsg && o.cls == 0xa06c) tsg = &o;
        if (is_compute_cls(o.cls)) has_comp = true;
    }
    if (!tsg || !has_comp) return;
    for (const auto& o : g_objs)
        if (o.cls == 0x2080 && o.client == tsg->client && o.parent == tsg->parent) { sub = &o; break; }
    if (!sub) return;

    g_in = true;
    g_fd = sub->fd; g_client = sub->client; g_parent = sub->handle;
    uint32_t ap[2] = {tsg->client, tsg->handle};
    NVOS21 a = {g_client, g_parent, 0xBEEF0007u, 0xB2CC, ap, 8, 0};
    int r = real_ioctl()(g_fd, _IOWR('F', 0x2B, NVOS21), &a);
    g_armed.store(true);
    if (r || a.status) {
        fprintf(stderr, "[argus-rm] FAIL alloc 0xB2CC ret=%d st=0x%x\n", r, a.status);
        g_in = false; return;
    }
    g_prof = a.hNew;
    bool smpc_only = getenv("ARGUS_SMPC_ONLY") && atoi(getenv("ARGUS_SMPC_ONLY")) != 0;
    if (const char* cfg = getenv("ARGUS_RM_CFG"); cfg && *cfg) apply_cfg_file(cfg);
    else {
        apply_default_smp(smpc_only);
        if (const char* ro = getenv("ARGUS_RM_REGOPS"); ro && *ro) apply_inline_regops(ro);
    }
    g_in = false;
}

__attribute__((destructor)) static void rm_fini() {
    if (!g_prof || g_fd < 0) return;
    g_in = true;
    NVOS00 f = {g_client, g_parent, g_prof, 0};
    real_ioctl()(g_fd, _IOWR('F', 0x29, NVOS00), &f);
    g_prof = 0; g_in = false;
}
} // namespace

struct ArgusDim3 { unsigned x, y, z; };
extern "C" int cuLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                              unsigned smem, void* s, void** p, void** e) {
    using fn_t = int(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
    static fn_t rf = (fn_t)dlsym(RTLD_NEXT, "cuLaunchKernel");
    arm_if_ready(); return rf(f, gx, gy, gz, bx, by, bz, smem, s, p, e);
}
extern "C" int cuLaunchKernelEx(const void* c, void* f, void** p, void** e) {
    using fn_t = int(*)(const void*, void*, void**, void**);
    static fn_t rf = (fn_t)dlsym(RTLD_NEXT, "cuLaunchKernelEx");
    arm_if_ready(); return rf(c, f, p, e);
}
extern "C" int cudaLaunchKernel(const void* f, ArgusDim3 g, ArgusDim3 b, void** a, size_t s, void* st) {
    using fn_t = int(*)(const void*, ArgusDim3, ArgusDim3, void**, size_t, void*);
    static fn_t rf = (fn_t)dlsym(RTLD_NEXT, "cudaLaunchKernel");
    arm_if_ready(); return rf(f, g, b, a, s, st);
}
extern "C" int ioctl(int fd, unsigned long req, ...) {
    va_list ap; va_start(ap, req); void* arg = va_arg(ap, void*); va_end(ap);
    int r = real_ioctl()(fd, req, arg);
    if (!g_in && r == 0 && arg && ((req >> 8) & 0xff) == 'F') {
        g_in = true;
        uint32_t nr = req & 0xff, sz = (req >> 16) & 0x3fff;
        void* p = arg;
        if (nr == 211) { nr = *(uint32_t*)arg & 0xff; sz = ((uint32_t*)arg)[1]; p = *(void**)((char*)arg + 8); }
        if (nr == 0x2B && (sz == 32 || sz == 48)) {
            uint32_t* u = (uint32_t*)p;
            if (u[sz == 32 ? 7 : 11] == 0) {
                std::lock_guard<std::mutex> lk(g_mu);
                g_objs.push_back({u[0], u[1], u[2], u[3], fd});
            }
        }
        g_in = false;
    }
    return r;
}

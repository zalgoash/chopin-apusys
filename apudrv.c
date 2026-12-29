#include <stdint.h>
#include <stddef.h>

extern void __libc_init(void *raw, void (*onexit)(void),
                        int (*slingshot)(int, char **, char **), void *structors);
extern void *dlopen(const char *path, int flag);
extern void *dlsym(void *handle, const char *sym);
extern int printf(const char *fmt, ...);
extern int fflush(void *f);
extern int strcmp(const char *a, const char *b);
extern void *memset(void *s, int c, size_t n);
extern void *memcpy(void *d, const void *s, size_t n);
extern int memcmp(const void *a, const void *b, size_t n);
extern void *memmove(void *d, const void *s, size_t n);
extern void *malloc(size_t n);
extern void *calloc(size_t nmemb, size_t size);
extern void free(void *p);
extern int open(const char *path, int flags, ...);
extern int close(int fd);
extern int64_t lseek(int fd, int64_t offset, int whence);
extern void *mmap(void *addr, size_t len, int prot, int flags, int fd, int64_t offset);
extern int munmap(void *addr, size_t len);
extern int64_t read(int fd, void *buf, size_t count);
extern int64_t write(int fd, const void *buf, size_t count);
typedef struct { int64_t tvSec; int64_t tvNsec; } TimeSpec;
extern int clock_gettime(int clkId, TimeSpec *tp);
extern int sched_setaffinity(int pid, size_t cpuSetSize, const void *mask);
extern void exit(int status);

void *const _structors[3] __attribute__((used)) = {0, 0, 0};
void __attribute__((naked)) _start(void) {
    __asm__ volatile(
        "mov x0, sp\n mov x1, xzr\n"
        "adrp x2, main\n add x2, x2, :lo12:main\n"
        "adrp x3, _structors\n add x3, x3, :lo12:_structors\n"
        "b __libc_init\n"
    );
}

#define P(...) do { printf(__VA_ARGS__); fflush(0); } while (0)
#define align64(x) (((size_t)(x) + 63u) & ~63u)

enum {
    flagRdOnly = 0,
    flagWrCreateTrunc = 0x241,
    seekSet = 0,
    seekEnd = 2,
    protRead = 1,
    mapShared = 1,
    clkMono = 1,
    rtldNow = 2,
    opInt32 = 1,
    opFloat32 = 0,
    opTensorF32 = 3,
    opTensorI32 = 4,
    opTensorU8 = 5,
    opTensorF16 = 8,
    opTensorPerCh = 11,
    opTensorS8 = 14,
    actAdd = 0,
    actAvgPool2d = 1,
    actConcat = 2,
    actConv2d = 3,
    actDwConv2d = 4,
    actFc = 9,
    actLogistic = 14,
    actMaxPool2d = 17,
    actMul = 18,
    actRelu = 19,
    actReshape = 22,
    actSoftmax = 25,
    actTranspose = 37,
    prefSustained = 2,
};

static struct { double qkv, o, ffn, lm, tot; uint32_t n; } gProf;
static uint32_t gOffload = 15;
static int gBoost = 0;
static uint64_t gRng = 0x9e3779b97f4a7c15ULL;

static void *xcalloc(size_t n, size_t sz, const char *tag) {
    void *p = calloc(n, sz);
    if (!p && n > 0 && sz > 0) {
        P("oom %s %.1fMiB\n", tag, (double)n * (double)sz / 1048576.0);
        exit(1);
    }
    return p;
}

static void *xmalloc(size_t sz, const char *tag) {
    void *p = malloc(sz);
    if (!p && sz > 0) {
        P("oom %s %.1fMiB\n", tag, (double)sz / 1048576.0);
        exit(1);
    }
    return p;
}

static inline float mSqrtf(float x) { return __builtin_sqrtf(x); }
static inline float mFabsf(float x) { return __builtin_fabsf(x); }
static inline float mFloorf(float x) { return __builtin_floorf(x); }
static inline int32_t mRoundi(float x) { return (int32_t)__builtin_rintf(x); }

static float mExpf(float x) {
    if (x > 88.0f) return 3.4e38f;
    if (x < -88.0f) return 0.0f;
    float kf = mFloorf(x * 1.44269504089f + 0.5f);
    int32_t k = (int32_t)kf;
    float r = x - kf * 0.69314718056f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * (0.0083333338f + r * 0.0013888889f)))));
    union { uint32_t u; float f; } u;
    u.u = (uint32_t)(k + 127) << 23;
    return p * u.f;
}

static float mLogf(float x) {
    if (x <= 0.0f) return -1e30f;
    union { float f; uint32_t u; } u = { x };
    int32_t e = (int32_t)((u.u >> 23) & 0xFF) - 127;
    u.u = (u.u & 0x007FFFFFu) | (127u << 23);
    float m = u.f;
    if (m > 1.41421356f) { m *= 0.5f; e++; }
    float t = (m - 1.0f) / (m + 1.0f), t2 = t * t;
    float s = t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * (0.14285714f + t2 * 0.11111111f))));
    return 2.0f * s + (float)e * 0.69314718056f;
}

static float mPowf(float b, float e) { return mExpf(e * mLogf(b)); }
static float mTanhf(float x) { if (x > 10.0f) return 1.0f; if (x < -10.0f) return -1.0f; float e2 = mExpf(2.0f * x); return (e2 - 1.0f) / (e2 + 1.0f); }

static void mSincosf(double angle, float *sOut, float *cOut) {
    const double twoPi = 6.2831853071795864769, pi = 3.1415926535897932385, halfPi = 1.5707963267948966192;
    double n = __builtin_floor(angle / twoPi + 0.5);
    double x = angle - n * twoPi, signC = 1.0;
    if (x > halfPi) { x = pi - x; signC = -1.0; }
    else if (x < -halfPi) { x = -pi - x; signC = -1.0; }
    double x2 = x * x;
    *sOut = (float)(x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 - x2 / 362880.0)))));
    *cOut = (float)((1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 / 40320.0)))) * signC);
}

static float randF32(void) {
    uint64_t x = gRng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    gRng = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

static uint64_t fnv1a64(const void *data, size_t len, uint64_t h) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}

static int hasSubstr(const char *s, const char *sub) {
    if (!s || !sub) return 0;
    for (; *s; s++) {
        const char *a = s, *b = sub;
        while (*a && *b && *a == *b) { a++; b++; }
        if (!*b) return 1;
    }
    return 0;
}

static int parseInt(const char *s) {
    int neg = 0, v = 0;
    if (*s == '-') { neg = 1; s++; }
    while (*s >= '0' && *s <= '9') { v = v * 10 + (*s - '0'); s++; }
    return neg ? -v : v;
}

static float parseFloat(const char *s) {
    float neg = 1.0f, v = 0.0f, frac = 0.1f;
    if (*s == '-') { neg = -1.0f; s++; }
    while (*s >= '0' && *s <= '9') { v = v * 10.0f + (float)(*s - '0'); s++; }
    if (*s == '.') {
        s++;
        while (*s >= '0' && *s <= '9') { v += (float)(*s - '0') * frac; frac *= 0.1f; s++; }
    }
    return neg * v;
}

static double nowMs(void) {
    TimeSpec ts;
    clock_gettime(clkMono, &ts);
    return (double)ts.tvSec * 1000.0 + (double)ts.tvNsec * 1e-6;
}

static void makeTag(char *out, const char *a, uint32_t num, const char *b) {
    int i = 0; while (a && *a) out[i++] = *a++;
    char tmp[12]; int j = 0;
    if (num == 0) tmp[j++] = '0';
    else while (num) { tmp[j++] = (char)('0' + (num % 10)); num /= 10; }
    while (j > 0) out[i++] = tmp[--j];
    while (b && *b) out[i++] = *b++;
    out[i] = 0;
}

static int writeAll(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        int64_t n = write(fd, p + done, len - done);
        if (n <= 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static uint8_t *readFile(const char *path, size_t *outLen) {
    int fd = open(path, flagRdOnly);
    if (fd < 0) return 0;
    int64_t sz = lseek(fd, 0, seekEnd);
    if (sz < 0) { close(fd); return 0; }
    lseek(fd, 0, seekSet);
    uint8_t *buf = (uint8_t *)xmalloc((size_t)sz + 1, "readFile");
    size_t done = 0;
    while (done < (size_t)sz) {
        int64_t n = read(fd, buf + done, (size_t)sz - done);
        if (n <= 0) { free(buf); close(fd); return 0; }
        done += (size_t)n;
    }
    close(fd);
    *outLen = (size_t)sz;
    return buf;
}

static inline int32_t dotI8Sdot(const int8_t *a, const int8_t *b, uint32_t n) {
    int32_t out = 0;
    uint32_t ch32 = n >> 5, rem = n & 31u;
    if (ch32) {
        __asm__ volatile(
            "movi v0.4s, #0\n"
            "movi v1.4s, #0\n"
            "1:\n"
            "ldp  q2, q3, [%[a]], #32\n"
            "ldp  q4, q5, [%[b]], #32\n"
            "sdot v0.4s, v2.16b, v4.16b\n"
            "sdot v1.4s, v3.16b, v5.16b\n"
            "subs %w[ch], %w[ch], #1\n"
            "b.ne 1b\n"
            "add  v0.4s, v0.4s, v1.4s\n"
            "addv s0, v0.4s\n"
            "fmov %w[out], s0\n"
            : [a] "+r" (a), [b] "+r" (b), [ch] "+r" (ch32), [out] "=r" (out)
            : : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
        );
    }
    for (uint32_t i = 0; i < rem; i++) out += (int32_t)a[i] * (int32_t)b[i];
    return out;
}

static inline float dotF32F16Neon(const float *q, const __fp16 *k, uint32_t n) {
    uint32_t bits = 0, ch8 = n >> 3, rem = n & 7u;
    if (ch8) {
        __asm__ volatile(
            "movi v0.4s, #0\n"
            "1:\n"
            "ldr    q1, [%[k]], #16\n"
            "fcvtl  v2.4s, v1.4h\n"
            "fcvtl2 v3.4s, v1.8h\n"
            "ldp    q4, q5, [%[q]], #32\n"
            "fmla   v0.4s, v4.4s, v2.4s\n"
            "fmla   v0.4s, v5.4s, v3.4s\n"
            "subs   %w[ch], %w[ch], #1\n"
            "b.ne   1b\n"
            "faddp  v0.4s, v0.4s, v0.4s\n"
            "faddp  s0, v0.2s\n"
            "fmov   %w[bits], s0\n"
            : [q] "+r" (q), [k] "+r" (k), [ch] "+r" (ch8), [bits] "=r" (bits)
            : : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
        );
    }
    float acc; memcpy(&acc, &bits, 4);
    for (uint32_t i = 0; i < rem; i++) acc += q[i] * (float)k[i];
    return acc;
}

static inline void axpyF32F16Neon(float *o, const __fp16 *v, float w, uint32_t n) {
    uint32_t ch8 = n >> 3, rem = n & 7u, wb;
    memcpy(&wb, &w, 4);
    if (ch8) {
        __asm__ volatile(
            "dup    v6.4s, %w[wb]\n"
            "1:\n"
            "ldr    q1, [%[v]], #16\n"
            "fcvtl  v2.4s, v1.4h\n"
            "fcvtl2 v3.4s, v1.8h\n"
            "ldp    q4, q5, [%[o]]\n"
            "fmla   v4.4s, v2.4s, v6.4s\n"
            "fmla   v5.4s, v3.4s, v6.4s\n"
            "stp    q4, q5, [%[o]], #32\n"
            "subs   %w[ch], %w[ch], #1\n"
            "b.ne   1b\n"
            : [o] "+r" (o), [v] "+r" (v), [ch] "+r" (ch8)
            : [wb] "r" (wb)
            : "v1", "v2", "v3", "v4", "v5", "v6", "cc", "memory"
        );
    }
    for (uint32_t i = 0; i < rem; i++) o[i] += w * (float)v[i];
}

typedef struct {
    int32_t type;
    uint32_t dimCount;
    const uint32_t *dims;
    float scale;
    int32_t zeroPoint;
} NOperandType;

typedef struct {
    uint32_t channelDim;
    uint32_t scaleCount;
    const float *scales;
} NPerChParams;

typedef struct {
    void *lib;
    void *mdlaDev;
    void *dspDev;
    void *gpuDev;
    int  (*getCnt)(uint32_t *);
    int  (*getDev)(uint32_t, void **);
    int  (*getName)(const void *, const char **);
    int  (*mCreate)(void **);
    void (*mFree)(void *);
    int  (*mFinish)(void *);
    int  (*mAddOpnd)(void *, const NOperandType *);
    int  (*mSetVal)(void *, int32_t, const void *, size_t);
    int  (*mPerCh)(void *, int32_t, const NPerChParams *);
    int  (*mAddOp)(void *, int32_t, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
    int  (*mIdIO)(void *, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
    int  (*mGetSup)(const void *, const void * const *, uint32_t, uint8_t *);
    int  (*mRestore)(void **, void **, const void *, size_t);
    int  (*cCreate)(void *, const void * const *, uint32_t, void **);
    void (*cFree)(void *);
    int  (*cPref)(void *, int32_t);
    int  (*cPrio)(void *, int32_t);
    int  (*cL1)(void *, uint32_t);
    int  (*cCache)(void *, const char *, const uint8_t *);
    int  (*cFinish)(void *);
    int  (*cGetDlaSz)(void *, size_t *);
    int  (*cStoreDla)(void *, void *, size_t);
    int  (*eCreate)(void *, void **);
    void (*eFree)(void *);
    int  (*eBoost)(void *, uint8_t);
    int  (*eSetIn)(void *, int32_t, const void *, const void *, size_t);
    int  (*eSetOut)(void *, int32_t, const void *, void *, size_t);
    int  (*eComp)(void *);
} NeuronApi;

typedef struct { int32_t ionFd; } RtBufAttr;

typedef struct {
    void *lib;
    int  (*create)(const void *, void **);
    int  (*loadFile)(void *, const char *);
    int  (*loadBuf)(void *, const void *, size_t);
    int  (*getSingleInSz)(void *, size_t *);
    int  (*getSingleOutSz)(void *, size_t *);
    int  (*getInSz)(void *, uint64_t, size_t *);
    int  (*getOutSz)(void *, uint64_t, size_t *);
    int  (*setSingleIn)(void *, const void *, size_t, RtBufAttr);
    int  (*setSingleOut)(void *, void *, size_t, RtBufAttr);
    int  (*setIn)(void *, uint64_t, const void *, size_t, RtBufAttr);
    int  (*setOut)(void *, uint64_t, void *, size_t, RtBufAttr);
    int  (*infer)(void *);
    void (*release)(void *);
    int  (*getVer)(void *);
} RuntimeApi;

static int neuronLoad(NeuronApi *n) {
    memset(n, 0, sizeof(*n));
    n->lib = dlopen("/vendor/lib64/libneuron_adapter.so", rtldNow);
    if (!n->lib) { P("dlopen adapter fail\n"); return -1; }
    #define LD(f, s) do { *(void **)(&n->f) = dlsym(n->lib, s); if (!n->f) { P("missing %s\n", s); return -1; } } while (0)
    LD(getCnt, "Neuron_getDeviceCount"); LD(getDev, "Neuron_getDevice"); LD(getName, "NeuronDevice_getName");
    LD(mCreate, "NeuronModel_create"); LD(mFree, "NeuronModel_free"); LD(mFinish, "NeuronModel_finish");
    LD(mAddOpnd, "NeuronModel_addOperand"); LD(mSetVal, "NeuronModel_setOperandValue");
    LD(mPerCh, "NeuronModel_setOperandSymmPerChannelQuantParams");
    LD(mAddOp, "NeuronModel_addOperation"); LD(mIdIO, "NeuronModel_identifyInputsAndOutputs");
    LD(cCreate, "NeuronCompilation_createForDevices"); LD(cFree, "NeuronCompilation_free");
    LD(cPref, "NeuronCompilation_setPreference"); LD(cFinish, "NeuronCompilation_finish");
    LD(eCreate, "NeuronExecution_create"); LD(eFree, "NeuronExecution_free");
    LD(eSetIn, "NeuronExecution_setInput"); LD(eSetOut, "NeuronExecution_setOutput"); LD(eComp, "NeuronExecution_compute");
    #undef LD
    *(void **)(&n->mGetSup)   = dlsym(n->lib, "NeuronModel_getSupportedOperationsForDevices");
    *(void **)(&n->cL1)       = dlsym(n->lib, "NeuronCompilation_setL1MemorySizeKb");
    *(void **)(&n->cCache)    = dlsym(n->lib, "NeuronCompilation_setCaching");
    *(void **)(&n->cPrio)     = dlsym(n->lib, "NeuronCompilation_setPriority");
    *(void **)(&n->cGetDlaSz) = dlsym(n->lib, "NeuronCompilation_getCompiledNetworkSize");
    *(void **)(&n->cStoreDla) = dlsym(n->lib, "NeuronCompilation_storeCompiledNetwork");
    *(void **)(&n->mRestore)  = dlsym(n->lib, "NeuronModel_restoreFromCompiledNetwork");
    *(void **)(&n->eBoost)    = dlsym(n->lib, "NeuronExecution_setBoostHint");

    uint32_t nd = 0; n->getCnt(&nd);
    for (uint32_t i = 0; i < nd; i++) {
        void *dev = 0; const char *name = 0;
        n->getDev(i, &dev); n->getName(dev, &name);
        if (hasSubstr(name, "mdla")) n->mdlaDev = dev;
        else if (hasSubstr(name, "dsp")) n->dspDev = dev;
        else if (hasSubstr(name, "gpu")) n->gpuDev = dev;
    }
    return 0;
}

static int runtimeLoad(RuntimeApi *r) {
    memset(r, 0, sizeof(*r));
    r->lib = dlopen("/vendor/lib64/mt6893/libneuron_runtime.5.so", rtldNow);
    if (!r->lib) r->lib = dlopen("/vendor/lib64/libneuron_runtime.5.so", rtldNow);
    if (!r->lib) { P("dlopen runtime fail\n"); return -1; }
    #define LD(f, s) do { *(void **)(&r->f) = dlsym(r->lib, s); if (!r->f) { P("missing %s\n", s); return -1; } } while (0)
    LD(create, "NeuronRuntime_create");
    LD(loadFile, "NeuronRuntime_loadNetworkFromFile");
    LD(loadBuf, "NeuronRuntime_loadNetworkFromBuffer");
    LD(getSingleInSz, "NeuronRuntime_getSingleInputSize");
    LD(getSingleOutSz, "NeuronRuntime_getSingleOutputSize");
    LD(getInSz, "NeuronRuntime_getInputSize");
    LD(getOutSz, "NeuronRuntime_getOutputSize");
    LD(setSingleIn, "NeuronRuntime_setSingleInput");
    LD(setSingleOut, "NeuronRuntime_setSingleOutput");
    LD(setIn, "NeuronRuntime_setInput");
    LD(setOut, "NeuronRuntime_setOutput");
    LD(infer, "NeuronRuntime_inference");
    LD(release, "NeuronRuntime_release");
    #undef LD
    *(void **)(&r->getVer) = dlsym(r->lib, "NeuronRuntime_getVersion");
    return 0;
}

static uint32_t addI32(NeuronApi *n, void *m, uint32_t *idx, int32_t val) {
    NOperandType t = { opInt32, 0, 0, 0.0f, 0 }; uint32_t id = (*idx)++;
    n->mAddOpnd(m, &t); n->mSetVal(m, (int32_t)id, &val, sizeof(val)); return id;
}

static uint32_t addTen(NeuronApi *n, void *m, uint32_t *idx, int32_t type,
                       uint32_t ndim, const uint32_t *dims, float sc, int32_t zp) {
    NOperandType t = { type, ndim, dims, sc, zp }; uint32_t id = (*idx)++;
    n->mAddOpnd(m, &t); return id;
}

static int probeOpPair(NeuronApi *n, void *dev, const char *label, int32_t op, int32_t t, int perCh) {
    if (!dev || !n->mGetSup) return -1;
    void *m = 0; n->mCreate(&m);
    uint32_t idx = 0;
    float sc = (t == opTensorU8) ? 0.01f : 0.0f;
    int32_t zp = (t == opTensorU8) ? 128 : 0;
    uint32_t ins[11], nIn = 0, outId = 0, inId = 0;
    uint32_t d4[4] = {1, 4, 4, 4}, d2[2] = {1, 8}, dw4[4] = {4, 1, 1, 4}, dw2[2] = {8, 8}, db[1] = {4}, db2[1] = {8};
    uint8_t zeroBuf[256]; memset(zeroBuf, 0, sizeof(zeroBuf));
    float scales[8]; for (int i = 0; i < 8; i++) scales[i] = 0.01f;

    if (op == actConv2d) {
        inId = addTen(n, m, &idx, t, 4, d4, sc, zp);
        uint32_t fid = addTen(n, m, &idx, perCh ? opTensorPerCh : t, 4, dw4, perCh ? 0.0f : sc, perCh ? 0 : zp);
        if (perCh) { NPerChParams pq = {0, 4, scales}; n->mPerCh(m, (int32_t)fid, &pq); }
        n->mSetVal(m, (int32_t)fid, zeroBuf, (t == opTensorF16) ? 32 : 16);
        uint32_t bid = addTen(n, m, &idx, (t == opTensorF16) ? opTensorF16 : opTensorI32, 1, db, (t == opTensorU8 && !perCh) ? 0.0001f : 0.0f, 0);
        n->mSetVal(m, (int32_t)bid, zeroBuf, (t == opTensorF16) ? 8 : 16);
        outId = addTen(n, m, &idx, t, 4, d4, sc, zp);
        uint32_t p0 = addI32(n, m, &idx, 0), s1 = addI32(n, m, &idx, 1);
        ins[0]=inId; ins[1]=fid; ins[2]=bid; ins[3]=p0; ins[4]=p0; ins[5]=p0; ins[6]=p0; ins[7]=s1; ins[8]=s1; ins[9]=p0; nIn = 10;
    } else if (op == actDwConv2d) {
        uint32_t dw[4] = {1, 3, 3, 4}, do4[4] = {1, 2, 2, 4};
        inId = addTen(n, m, &idx, t, 4, d4, sc, zp);
        uint32_t fid = addTen(n, m, &idx, t, 4, dw, sc, zp);
        n->mSetVal(m, (int32_t)fid, zeroBuf, (t == opTensorF16) ? 72 : 36);
        uint32_t bid = addTen(n, m, &idx, (t == opTensorF16) ? opTensorF16 : opTensorI32, 1, db, (t == opTensorU8) ? 0.0001f : 0.0f, 0);
        n->mSetVal(m, (int32_t)bid, zeroBuf, (t == opTensorF16) ? 8 : 16);
        outId = addTen(n, m, &idx, t, 4, do4, sc, zp);
        uint32_t p0 = addI32(n, m, &idx, 0), s1 = addI32(n, m, &idx, 1);
        ins[0]=inId; ins[1]=fid; ins[2]=bid; ins[3]=p0; ins[4]=p0; ins[5]=p0; ins[6]=p0; ins[7]=s1; ins[8]=s1; ins[9]=s1; ins[10]=p0; nIn = 11;
    } else if (op == actFc) {
        inId = addTen(n, m, &idx, t, 2, d2, sc, zp);
        uint32_t fid = addTen(n, m, &idx, t, 2, dw2, sc, zp);
        n->mSetVal(m, (int32_t)fid, zeroBuf, (t == opTensorF16) ? 128 : 64);
        uint32_t bid = addTen(n, m, &idx, (t == opTensorF16) ? opTensorF16 : opTensorI32, 1, db2, (t == opTensorU8) ? 0.0001f : 0.0f, 0);
        n->mSetVal(m, (int32_t)bid, zeroBuf, (t == opTensorF16) ? 16 : 32);
        outId = addTen(n, m, &idx, t, 2, d2, sc, zp);
        uint32_t a0 = addI32(n, m, &idx, 0);
        ins[0]=inId; ins[1]=fid; ins[2]=bid; ins[3]=a0; nIn = 4;
    } else if (op == actAdd || op == actMul) {
        inId = addTen(n, m, &idx, t, 2, d2, sc, zp);
        uint32_t in2 = addTen(n, m, &idx, t, 2, d2, sc, zp);
        n->mSetVal(m, (int32_t)in2, zeroBuf, 16);
        outId = addTen(n, m, &idx, t, 2, d2, (t == opTensorU8) ? 0.02f : 0.0f, zp);
        uint32_t a0 = addI32(n, m, &idx, 0);
        ins[0]=inId; ins[1]=in2; ins[2]=a0; nIn = 3;
    } else if (op == actLogistic || op == actRelu) {
        inId = addTen(n, m, &idx, t, 2, d2, sc, zp);
        outId = addTen(n, m, &idx, t, 2, d2, (op == actLogistic && t == opTensorU8) ? (1.0f / 256.0f) : sc, (op == actLogistic) ? 0 : zp);
        ins[0]=inId; nIn = 1;
    } else if (op == actSoftmax) {
        inId = addTen(n, m, &idx, t, 2, d2, sc, zp);
        NOperandType bt = { opFloat32, 0, 0, 0.0f, 0 };
        uint32_t bid = idx++; n->mAddOpnd(m, &bt); float beta = 1.0f; n->mSetVal(m, (int32_t)bid, &beta, 4);
        outId = addTen(n, m, &idx, t, 2, d2, (t == opTensorU8) ? (1.0f / 256.0f) : 0.0f, 0);
        ins[0]=inId; ins[1]=bid; nIn = 2;
    } else if (op == actMaxPool2d || op == actAvgPool2d) {
        uint32_t do4[4] = {1, 2, 2, 4};
        inId = addTen(n, m, &idx, t, 4, d4, sc, zp);
        outId = addTen(n, m, &idx, t, 4, do4, sc, zp);
        uint32_t p0 = addI32(n, m, &idx, 0), s2 = addI32(n, m, &idx, 2);
        ins[0]=inId; ins[1]=p0; ins[2]=p0; ins[3]=p0; ins[4]=p0; ins[5]=s2; ins[6]=s2; ins[7]=s2; ins[8]=s2; ins[9]=p0; nIn = 10;
    } else if (op == actTranspose) {
        uint32_t dp[1] = {2}, perm[2] = {1, 0}, d2t[2] = {8, 1};
        inId = addTen(n, m, &idx, t, 2, d2, sc, zp);
        uint32_t pid = addTen(n, m, &idx, opTensorI32, 1, dp, 0.0f, 0);
        n->mSetVal(m, (int32_t)pid, perm, 8);
        outId = addTen(n, m, &idx, t, 2, d2t, sc, zp);
        ins[0]=inId; ins[1]=pid; nIn = 2;
    }
    n->mAddOp(m, op, nIn, ins, 1, &outId);
    n->mIdIO(m, 1, &inId, 1, &outId);
    int err = n->mFinish(m);
    uint8_t sup = 0;
    if (!err) {
        const void *devs[1] = { dev };
        n->mGetSup(m, devs, 1, &sup);
    }
    n->mFree(m);
    (void)label;
    return err ? -1 : (int)sup;
}

static int cmdProbe(void) {
    NeuronApi n;
    if (neuronLoad(&n)) return 1;
    uint32_t nd = 0; n.getCnt(&nd);
    P("devices=%u\n", nd);
    for (uint32_t i = 0; i < nd; i++) {
        void *dev = 0; const char *name = 0;
        n.getDev(i, &dev); n.getName(dev, &name);
        P("dev[%u]=%s\n", i, name ? name : "unknown");
    }

    struct { const char *name; int32_t op; int32_t type; int perCh; } cases[] = {
        { "conv2d_f16",   actConv2d,    opTensorF16, 0 },
        { "conv2d_u8",    actConv2d,    opTensorU8,  0 },
        { "conv2d_perch", actConv2d,    opTensorU8,  1 },
        { "dwconv_f16",   actDwConv2d,  opTensorF16, 0 },
        { "fc_f16",       actFc,        opTensorF16, 0 },
        { "fc_u8",        actFc,        opTensorU8,  0 },
        { "add_f16",      actAdd,       opTensorF16, 0 },
        { "mul_f16",      actMul,       opTensorF16, 0 },
        { "logistic_u8",  actLogistic,  opTensorU8,  0 },
        { "relu_f16",     actRelu,      opTensorF16, 0 },
        { "maxpool_f16",  actMaxPool2d, opTensorF16, 0 },
        { "avgpool_f16",  actAvgPool2d, opTensorF16, 0 },
        { "softmax_u8",   actSoftmax,   opTensorU8,  0 },
        { "softmax_f16",  actSoftmax,   opTensorF16, 0 },
        { "transpose_f16",actTranspose, opTensorF16, 0 },
    };
    int nc = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int i = 0; i < nc; i++) {
        int sm = probeOpPair(&n, n.mdlaDev, cases[i].name, cases[i].op, cases[i].type, cases[i].perCh);
        int sd = probeOpPair(&n, n.dspDev,  cases[i].name, cases[i].op, cases[i].type, cases[i].perCh);
        P("op %-14s mdla=%d dsp=%d\n", cases[i].name, sm, sd);
    }
    RuntimeApi r;
    if (!runtimeLoad(&r) && r.getVer) {
        uint8_t ver[16] = {0};
        if (!r.getVer(ver)) P("runtime=%u.%u.%u\n", ver[0], ver[1], ver[2]);
    }
    return 0;
}

typedef struct {
    char magic[8];
    uint32_t devTarget, numOperands, numOps, numInputs, numOutputs, pad;
} GraphHdr;

typedef struct {
    int32_t type;
    uint32_t ndim;
    uint32_t dims[4];
    float scale;
    int32_t zeroPoint;
    uint32_t perChDim;
    uint32_t perChCount;
    uint32_t dataLen;
} OperandRec;

static int cmdCompile(const char *graphPath, const char *dlaPath, uint32_t l1Kb) {
    size_t gLen = 0;
    uint8_t *gBuf = readFile(graphPath, &gLen);
    if (!gBuf || gLen < sizeof(GraphHdr)) { P("bad graph file\n"); return 1; }
    GraphHdr gh; memcpy(&gh, gBuf, sizeof(gh));
    if (memcmp(gh.magic, "APUG0001", 8) != 0) { P("bad graph magic\n"); free(gBuf); return 1; }

    NeuronApi n;
    if (neuronLoad(&n)) { free(gBuf); return 1; }
    if (!n.cGetDlaSz || !n.cStoreDla) { P("no dla export sym\n"); free(gBuf); return 1; }
    void *dev = (gh.devTarget == 1) ? n.dspDev : ((gh.devTarget == 2) ? n.gpuDev : n.mdlaDev);
    if (!dev) { P("target dev missing\n"); free(gBuf); return 1; }

    double t0 = nowMs();
    void *mdl = 0, *comp = 0;
    n.mCreate(&mdl);
    size_t pos = sizeof(GraphHdr);
    void **hold = (void **)xcalloc(gh.numOperands + 1, sizeof(void *), "hold");
    uint32_t nHold = 0;

    for (uint32_t i = 0; i < gh.numOperands; i++) {
        if (pos + sizeof(OperandRec) > gLen) { P("trunc operand\n"); return 1; }
        OperandRec rec; memcpy(&rec, gBuf + pos, sizeof(rec));
        pos += sizeof(rec);
        NOperandType ot = { rec.type, rec.ndim, rec.ndim ? rec.dims : 0, rec.scale, rec.zeroPoint };
        int err = n.mAddOpnd(mdl, &ot);
        if (err) { P("addOpnd %u err=%d\n", i, err); return 1; }
        if (rec.perChCount > 0) {
            size_t sBytes = (size_t)rec.perChCount * sizeof(float);
            if (pos + sBytes > gLen) { P("trunc scales\n"); return 1; }
            float *sc = (float *)xmalloc(sBytes, "perCh");
            memcpy(sc, gBuf + pos, sBytes);
            pos += sBytes;
            hold[nHold++] = sc;
            NPerChParams pq = { rec.perChDim, rec.perChCount, sc };
            err = n.mPerCh(mdl, (int32_t)i, &pq);
            if (err) { P("perCh %u err=%d\n", i, err); return 1; }
        }
        if (rec.dataLen > 0) {
            if (pos + rec.dataLen > gLen) { P("trunc data\n"); return 1; }
            err = n.mSetVal(mdl, (int32_t)i, gBuf + pos, rec.dataLen);
            if (err) { P("setVal %u err=%d\n", i, err); return 1; }
            pos += rec.dataLen;
        }
    }

    for (uint32_t i = 0; i < gh.numOps; i++) {
        if (pos + 12 > gLen) { P("trunc op\n"); return 1; }
        int32_t opType; uint32_t inCnt, outCnt;
        memcpy(&opType, gBuf + pos, 4); memcpy(&inCnt, gBuf + pos + 4, 4); memcpy(&outCnt, gBuf + pos + 8, 4);
        pos += 12;
        if (pos + (size_t)(inCnt + outCnt) * 4 > gLen) { P("trunc op io\n"); return 1; }
        uint32_t *ins = (uint32_t *)xmalloc((size_t)(inCnt + 1) * 4, "opIn");
        uint32_t *outs = (uint32_t *)xmalloc((size_t)(outCnt + 1) * 4, "opOut");
        memcpy(ins, gBuf + pos, (size_t)inCnt * 4); pos += (size_t)inCnt * 4;
        memcpy(outs, gBuf + pos, (size_t)outCnt * 4); pos += (size_t)outCnt * 4;
        int err = n.mAddOp(mdl, opType, inCnt, ins, outCnt, outs);
        free(ins); free(outs);
        if (err) { P("addOp %u err=%d\n", i, err); return 1; }
    }

    uint32_t *gIn = (uint32_t *)xmalloc((size_t)(gh.numInputs + 1) * 4, "gIn");
    uint32_t *gOut = (uint32_t *)xmalloc((size_t)(gh.numOutputs + 1) * 4, "gOut");
    memcpy(gIn, gBuf + pos, (size_t)gh.numInputs * 4); pos += (size_t)gh.numInputs * 4;
    memcpy(gOut, gBuf + pos, (size_t)gh.numOutputs * 4);
    int err = n.mIdIO(mdl, gh.numInputs, gIn, gh.numOutputs, gOut);
    free(gIn); free(gOut);
    if (err) { P("idIO err=%d\n", err); return 1; }
    err = n.mFinish(mdl);
    if (err) { P("mFinish err=%d\n", err); return 1; }

    const void *devs[1] = { dev };
    err = n.cCreate(mdl, devs, 1, &comp);
    if (err) { P("cCreate err=%d\n", err); return 1; }
    n.cPref(comp, prefSustained);
    if (n.cL1 && l1Kb > 0) n.cL1(comp, l1Kb);
    err = n.cFinish(comp);
    if (err) { P("cFinish err=%d\n", err); return 1; }

    size_t dlaSz = 0;
    err = n.cGetDlaSz(comp, &dlaSz);
    if (err || dlaSz == 0) { P("getDlaSz err=%d sz=%zu\n", err, dlaSz); return 1; }
    void *dlaBuf = xmalloc(dlaSz, "dlaBuf");
    err = n.cStoreDla(comp, dlaBuf, dlaSz);
    if (err) { P("storeDla err=%d\n", err); return 1; }

    int fd = open(dlaPath, flagWrCreateTrunc, 0644);
    if (fd < 0 || writeAll(fd, dlaBuf, dlaSz) != 0) { P("write dla fail\n"); return 1; }
    close(fd);

    free(dlaBuf);
    n.cFree(comp); n.mFree(mdl);
    for (uint32_t i = 0; i < nHold; i++) free(hold[i]);
    free(hold); free(gBuf);
    P("compiled dev=%u ops=%u dlaBytes=%zu ms=%.2f\n", gh.devTarget, gh.numOps, dlaSz, nowMs() - t0);
    return 0;
}

static int cmdRun(const char *dlaPath, const char *inPath, const char *outPath, int iters, size_t outBytes) {
    RuntimeApi r;
    if (runtimeLoad(&r)) return 1;
    void *rt = 0;
    int err = r.create(0, &rt);
    if (err || !rt) { P("rtCreate err=%d\n", err); return 1; }
    err = r.loadFile(rt, dlaPath);
    uint8_t *dlaRaw = 0;
    if (err) {
        r.release(rt);
        size_t rSz = 0; dlaRaw = readFile(dlaPath, &rSz);
        NeuronApi n;
        if (!dlaRaw || rSz < 16 || *(uint32_t *)dlaRaw != 0x00033cedu || neuronLoad(&n) || !n.mRestore) { P("rtLoad err=%d\n", err); free(dlaRaw); return 1; }
        void *mdl = 0, *comp = 0, *exec = 0;
        err = n.mRestore(&mdl, &comp, dlaRaw, rSz);
        if (err || !comp) { P("restore err=%d\n", err); free(dlaRaw); return 1; }
        size_t inSz = 0, outSz = outBytes ? outBytes : 65536;
        uint8_t *inBuf = 0;
        if (strcmp(inPath, "-") != 0) { inBuf = readFile(inPath, &inSz); if (!inBuf) { P("read in fail\n"); free(dlaRaw); return 1; } }
        else { inSz = 1024; inBuf = (uint8_t *)xcalloc(inSz, 1, "adIn"); }
        uint8_t *outBuf = (uint8_t *)xcalloc(outSz, 1, "adOut");
        err = n.eCreate(comp, &exec);
        if (err) { P("eCreate err=%d\n", err); free(inBuf); free(outBuf); free(dlaRaw); return 1; }
        n.eSetIn(exec, 0, 0, inBuf, inSz);
        n.eSetOut(exec, 0, 0, outBuf, outSz);
        err = n.eComp(exec);
        if (err) { P("eComp err=%d\n", err); n.eFree(exec); n.cFree(comp); if (mdl) n.mFree(mdl); free(inBuf); free(outBuf); free(dlaRaw); return 1; }
        if (iters < 1) iters = 1;
        double t0 = nowMs();
        for (int i = 0; i < iters; i++) n.eComp(exec);
        double avgMs = (nowMs() - t0) / (double)iters;
        if (strcmp(outPath, "-") != 0) { int fd = open(outPath, flagWrCreateTrunc, 0644); if (fd < 0 || writeAll(fd, outBuf, outSz) != 0) return 1; close(fd); }
        n.eFree(exec); n.cFree(comp); if (mdl) n.mFree(mdl);
        free(inBuf); free(outBuf); free(dlaRaw);
        P("run inBytes=%zu outBytes=%zu iters=%d avgMs=%.3f\n", inSz, outSz, iters, avgMs);
        return 0;
    }

    size_t inSz = 0, outSz = 0;
    if (r.getSingleInSz(rt, &inSz) != 0 || inSz == 0) r.getInSz(rt, 0, &inSz);
    if (r.getSingleOutSz(rt, &outSz) != 0 || outSz == 0) r.getOutSz(rt, 0, &outSz);
    if (inSz == 0 || outSz == 0) { P("rtSize err in=%zu out=%zu\n", inSz, outSz); r.release(rt); return 1; }

    uint8_t *inBuf = (uint8_t *)xcalloc(inSz, 1, "rtIn");
    uint8_t *outBuf = (uint8_t *)xcalloc(outSz, 1, "rtOut");
    if (strcmp(inPath, "-") != 0) {
        size_t fSz = 0;
        uint8_t *raw = readFile(inPath, &fSz);
        if (!raw) { P("read in fail\n"); r.release(rt); return 1; }
        memcpy(inBuf, raw, fSz < inSz ? fSz : inSz);
        free(raw);
    }

    RtBufAttr attr = { -1 };
    err = r.setSingleIn(rt, inBuf, inSz, attr);
    if (err) err = r.setIn(rt, 0, inBuf, inSz, attr);
    if (err) { P("rtSetIn err=%d\n", err); r.release(rt); return 1; }
    err = r.setSingleOut(rt, outBuf, outSz, attr);
    if (err) err = r.setOut(rt, 0, outBuf, outSz, attr);
    if (err) { P("rtSetOut err=%d\n", err); r.release(rt); return 1; }

    err = r.infer(rt);
    if (err) { P("rtInfer err=%d\n", err); r.release(rt); return 1; }

    if (iters < 1) iters = 1;
    double t0 = nowMs();
    for (int i = 0; i < iters; i++) {
        err = r.infer(rt);
        if (err) { P("rtInfer err=%d\n", err); r.release(rt); return 1; }
    }
    double avgMs = (nowMs() - t0) / (double)iters;

    if (strcmp(outPath, "-") != 0) {
        int fd = open(outPath, flagWrCreateTrunc, 0644);
        if (fd < 0 || writeAll(fd, outBuf, outSz) != 0) { P("write out fail\n"); r.release(rt); return 1; }
        close(fd);
    }

    r.release(rt);
    free(dlaRaw); free(inBuf); free(outBuf);
    P("run inBytes=%zu outBytes=%zu iters=%d avgMs=%.3f\n", inSz, outSz, iters, avgMs);
    return 0;
}

typedef struct {
    char magic[8];
    uint32_t version, dtype, vocabSize, hiddenSize, intermediate;
    uint32_t numLayers, numHeads, numKvHeads, headDim, maxSeqLen, flags;
    float rmsNormEps, ropeTheta;
    uint32_t lmChunkSize, bosTokenId, eosTokenId, eosTokenId2, localRopeTheta;
} ChopHeader;

typedef struct { float scale; int32_t zp; } QParam;
typedef struct { const void *w; const float *scales; uint32_t rows, cols; } MatRef;
typedef struct {
    const float *inNorm, *postNorm, *postAttnSubNorm, *postFfnSubNorm, *qNorm, *kNorm, *qkvBias;
    const QParam *qp;
    MatRef wq, wk, wv, wo, wg, wu, wd;
} LayerRef;

typedef struct {
    int fd; void *base; size_t size; ChopHeader h; uint64_t modelHash;
    const uint32_t *byteIds; uint32_t nMerges;
    const uint16_t *tokLen; const char **tokStr; const uint32_t *merges;
    const __fp16 *embed; const float *finalNorm; const QParam *lmQp;
    LayerRef *layers; MatRef lmHead;
    int8_t *tiedQ; float *tiedS;
} ChopModel;

static int chopLoad(ChopModel *m, const char *path) {
    memset(m, 0, sizeof(*m));
    m->fd = open(path, flagRdOnly);
    if (m->fd < 0) { P("open fail %s\n", path); return -1; }
    int64_t fsz = lseek(m->fd, 0, seekEnd);
    if (fsz < (int64_t)sizeof(ChopHeader)) { close(m->fd); return -1; }
    m->size = (size_t)fsz;
    m->base = mmap(0, m->size, protRead, mapShared, m->fd, 0);
    if (m->base == (void *)(-1)) { close(m->fd); return -1; }

    const uint8_t *p = (const uint8_t *)m->base;
    memcpy(&m->h, p, sizeof(ChopHeader));
    if (memcmp(m->h.magic, "CHOP0001", 8) != 0 || m->h.version != 1) { P("bad chop hdr\n"); return -1; }
    m->modelHash = fnv1a64(&m->h, sizeof(ChopHeader), 14695981039346656037ULL);
    m->modelHash = fnv1a64(&m->size, sizeof(m->size), m->modelHash);
    if (m->size > 4096) m->modelHash = fnv1a64(p + m->size - 4096, 4096, m->modelHash);

    size_t off = align64(sizeof(ChopHeader));
    uint32_t v = m->h.vocabSize, h = m->h.hiddenSize, inter = m->h.intermediate;
    uint32_t qd = m->h.numHeads * m->h.headDim, kvd = m->h.numKvHeads * m->h.headDim;
    int isI8 = (m->h.dtype == 1);

    m->byteIds = (const uint32_t *)(p + off); off += 256 * sizeof(uint32_t);
    m->nMerges = *(const uint32_t *)(p + off); off += sizeof(uint32_t);
    m->tokLen = (const uint16_t *)(p + off); off += (size_t)v * sizeof(uint16_t);
    m->tokStr = (const char **)xmalloc((size_t)v * sizeof(const char *), "tokStr");
    for (uint32_t i = 0; i < v; i++) { m->tokStr[i] = (const char *)(p + off); off += m->tokLen[i]; }
    off = align64(off);
    m->merges = (const uint32_t *)(p + off);
    off = align64(off + (size_t)m->nMerges * 3 * sizeof(uint32_t));
    m->embed = (const __fp16 *)(p + off); off = align64(off + (size_t)v * h * sizeof(__fp16));
    m->finalNorm = (const float *)(p + off); off = align64(off + (size_t)h * sizeof(float));
    if (isI8) { m->lmQp = (const QParam *)(p + off); off = align64(off + 2 * sizeof(QParam)); }

    m->layers = (LayerRef *)xcalloc(m->h.numLayers, sizeof(LayerRef), "layers");
    for (uint32_t l = 0; l < m->h.numLayers; l++) {
        LayerRef *lr = &m->layers[l];
        lr->inNorm = (const float *)(p + off);   off = align64(off + (size_t)h * sizeof(float));
        lr->postNorm = (const float *)(p + off); off = align64(off + (size_t)h * sizeof(float));
        if (m->h.flags & 32) { lr->postAttnSubNorm = (const float *)(p + off); off = align64(off + (size_t)h * sizeof(float)); lr->postFfnSubNorm = (const float *)(p + off); off = align64(off + (size_t)h * sizeof(float)); }
        if (m->h.flags & 4) { lr->qNorm = (const float *)(p + off); off = align64(off + (size_t)m->h.headDim * sizeof(float)); lr->kNorm = (const float *)(p + off); off = align64(off + (size_t)m->h.headDim * sizeof(float)); }
        if (m->h.flags & 2) { lr->qkvBias = (const float *)(p + off); off = align64(off + (size_t)(qd + 2 * kvd) * sizeof(float)); }
        if (isI8) { lr->qp = (const QParam *)(p + off); off = align64(off + 12 * sizeof(QParam)); }
        MatRef *mats[7] = { &lr->wq, &lr->wk, &lr->wv, &lr->wo, &lr->wg, &lr->wu, &lr->wd };
        uint32_t dims[7][2] = { {qd,h}, {kvd,h}, {kvd,h}, {h,qd}, {inter,h}, {inter,h}, {h,inter} };
        for (int k = 0; k < 7; k++) {
            mats[k]->rows = dims[k][0]; mats[k]->cols = dims[k][1]; mats[k]->w = p + off;
            size_t el = (size_t)dims[k][0] * dims[k][1];
            if (isI8) {
                off = align64(off + el);
                mats[k]->scales = (const float *)(p + off);
                off = align64(off + (size_t)dims[k][0] * sizeof(float));
            } else {
                off = align64(off + el * sizeof(__fp16));
            }
        }
    }

    if (!(m->h.flags & 1)) {
        m->lmHead.rows = v; m->lmHead.cols = h; m->lmHead.w = p + off;
        if (isI8) { off = align64(off + (size_t)v * h); m->lmHead.scales = (const float *)(p + off); }
    } else if (isI8) {
        m->tiedQ = (int8_t *)xmalloc((size_t)v * h, "tiedQ");
        m->tiedS = (float *)xmalloc((size_t)v * sizeof(float), "tiedS");
        for (uint32_t r = 0; r < v; r++) {
            const __fp16 *row = m->embed + (size_t)r * h;
            float mx = 0.0f;
            for (uint32_t c = 0; c < h; c++) { float av = mFabsf((float)row[c]); if (av > mx) mx = av; }
            float sc = (mx > 1e-12f) ? (mx / 127.0f) : (1.0f / 127.0f), inv = 1.0f / sc;
            m->tiedS[r] = sc;
            int8_t *dst = m->tiedQ + (size_t)r * h;
            for (uint32_t c = 0; c < h; c++) {
                int32_t q = mRoundi((float)row[c] * inv);
                if (q < -127) q = -127; if (q > 127) q = 127;
                dst[c] = (int8_t)q;
            }
        }
        m->lmHead.w = m->tiedQ; m->lmHead.scales = m->tiedS; m->lmHead.rows = v; m->lmHead.cols = h;
    } else {
        m->lmHead.w = m->embed; m->lmHead.rows = v; m->lmHead.cols = h;
    }
    return 0;
}

static void chopFree(ChopModel *m) {
    free(m->tokStr); free(m->layers); free(m->tiedQ); free(m->tiedS);
    if (m->base && m->base != (void *)(-1)) munmap(m->base, m->size);
    if (m->fd >= 0) close(m->fd);
}

static void bpeMergeSpan(const ChopModel *m, uint32_t *out, int start, int *nPtr) {
    int n = *nPtr;
    while (n - start >= 2 && m->nMerges > 0) {
        uint32_t bestRank = 0xFFFFFFFFu, bestOut = 0; int bestPos = -1;
        for (int i = start; i < n - 1; i++) {
            uint32_t a = out[i], bb = out[i + 1], lim = bestRank < m->nMerges ? bestRank : m->nMerges;
            for (uint32_t r = 0; r < lim; r++) {
                if (m->merges[r * 3] == a && m->merges[r * 3 + 1] == bb) { bestRank = r; bestPos = i; bestOut = m->merges[r * 3 + 2]; break; }
            }
        }
        if (bestPos < 0) break;
        out[bestPos] = bestOut;
        memmove(&out[bestPos + 1], &out[bestPos + 2], (size_t)(n - bestPos - 2) * sizeof(uint32_t));
        n--;
    }
    *nPtr = n;
}

static int bpeEncode(const ChopModel *m, const char *text, int addBos, uint32_t *out, int maxOut) {
    int n = 0;
    if (addBos && m->h.bosTokenId < m->h.vocabSize && n < maxOut) out[n++] = m->h.bosTokenId;
    int seg = n;
    const unsigned char *s = (const unsigned char *)text;
    while (*s && n < maxOut) {
        if (*s == 60) {
            int bestT = -1; uint16_t bestL = 0;
            for (uint32_t t = 0; t < m->h.vocabSize; t++) {
                uint16_t tl = m->tokLen[t];
                if (tl >= 3 && tl <= 32 && m->tokStr[t][0] == 60 && tl > bestL) {
                    int ok = 1; for (uint16_t j = 0; j < tl; j++) if ((unsigned char)m->tokStr[t][j] != s[j]) { ok = 0; break; }
                    if (ok) { bestL = tl; bestT = (int)t; }
                }
            }
            if (bestT >= 0) { bpeMergeSpan(m, out, seg, &n); if (n < maxOut) out[n++] = (uint32_t)bestT; seg = n; s += bestL; continue; }
        }
        out[n++] = m->byteIds[*s++];
    }
    bpeMergeSpan(m, out, seg, &n);
    return n;
}

static void rmsNorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / mSqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void quantU8(uint8_t *dst, const float *src, uint32_t n, QParam qp) {
    float inv = 1.0f / qp.scale;
    for (uint32_t i = 0; i < n; i++) {
        int32_t q = mRoundi(src[i] * inv) + qp.zp;
        if (q < 0) q = 0; if (q > 255) q = 255;
        dst[i] = (uint8_t)q;
    }
}

static void dequantU8(float *dst, const uint8_t *src, uint32_t n, QParam qp) {
    for (uint32_t i = 0; i < n; i++) dst[i] = ((float)src[i] - (float)qp.zp) * qp.scale;
}

static void matvecFp16(float *out, const MatRef *mat, const float *x) {
    uint32_t rCnt = mat->rows, cCnt = mat->cols;
    const __fp16 *w = (const __fp16 *)mat->w;
    for (uint32_t r = 0; r < rCnt; r++) out[r] = dotF32F16Neon(x, w + (size_t)r * cCnt, cCnt);
}

static void matvecI8Sdot(float *out, const MatRef *mat, const float *x, int8_t *qx) {
    uint32_t rCnt = mat->rows, cCnt = mat->cols;
    float mx = 0.0f;
    for (uint32_t i = 0; i < cCnt; i++) { float a = mFabsf(x[i]); if (a > mx) mx = a; }
    if (mx < 1e-12f) { memset(out, 0, rCnt * sizeof(float)); return; }
    float xsc = mx / 127.0f, inv = 1.0f / xsc;
    for (uint32_t i = 0; i < cCnt; i++) {
        int32_t q = mRoundi(x[i] * inv);
        if (q < -127) q = -127; if (q > 127) q = 127;
        qx[i] = (int8_t)q;
    }
    const int8_t *w = (const int8_t *)mat->w;
    for (uint32_t r = 0; r < rCnt; r++)
        out[r] = (float)dotI8Sdot(w + (size_t)r * cCnt, qx, cCnt) * xsc * mat->scales[r];
}

typedef struct { void *model, *comp, *exec; void *biasPool[8]; int nBias; } SubGraph;

static void sgFree(NeuronApi *n, SubGraph *sg) {
    if (sg->exec) n->eFree(sg->exec);
    if (sg->comp) n->cFree(sg->comp);
    if (sg->model) n->mFree(sg->model);
    for (int i = 0; i < sg->nBias; i++) free(sg->biasPool[i]);
    memset(sg, 0, sizeof(*sg));
}

static uint32_t addLinear(NeuronApi *n, SubGraph *sg, uint32_t *idx, uint32_t inId, QParam inQp,
                          const void *w, uint32_t rows, uint32_t cols, const float *wScales,
                          const float *biasF32, int isI8, QParam outQp) {
    if (isI8) {
        uint32_t fd[4] = {rows,1,1,cols}, bd[1] = {rows}, od[4] = {1,1,1,rows};
        uint32_t fid = addTen(n, sg->model, idx, opTensorPerCh, 4, fd, 0.0f, 0);
        NPerChParams pq = { 0, rows, wScales };
        n->mPerCh(sg->model, (int32_t)fid, &pq);
        n->mSetVal(sg->model, (int32_t)fid, w, (size_t)rows * cols);
        uint32_t bid = addTen(n, sg->model, idx, opTensorI32, 1, bd, 0.0f, 0);
        int32_t *bi = (int32_t *)xcalloc(rows, sizeof(int32_t), "biasI32");
        if (biasF32) for (uint32_t r = 0; r < rows; r++) bi[r] = mRoundi(biasF32[r] / (inQp.scale * wScales[r]));
        sg->biasPool[sg->nBias++] = bi;
        n->mSetVal(sg->model, (int32_t)bid, bi, (size_t)rows * sizeof(int32_t));
        uint32_t oid = addTen(n, sg->model, idx, opTensorU8, 4, od, outQp.scale, outQp.zp);
        uint32_t p0 = addI32(n, sg->model, idx, 0), s1 = addI32(n, sg->model, idx, 1);
        uint32_t ins[10] = {inId, fid, bid, p0, p0, p0, p0, s1, s1, p0};
        n->mAddOp(sg->model, actConv2d, 10, ins, 1, &oid);
        return oid;
    } else {
        uint32_t fd[2] = {rows,cols}, bd[1] = {rows}, od[2] = {1,rows};
        uint32_t fid = addTen(n, sg->model, idx, opTensorF16, 2, fd, 0.0f, 0);
        n->mSetVal(sg->model, (int32_t)fid, w, (size_t)rows * cols * sizeof(__fp16));
        uint32_t bid = addTen(n, sg->model, idx, opTensorF16, 1, bd, 0.0f, 0);
        __fp16 *bf = (__fp16 *)xcalloc(rows, sizeof(__fp16), "biasF16");
        if (biasF32) for (uint32_t r = 0; r < rows; r++) bf[r] = (__fp16)biasF32[r];
        sg->biasPool[sg->nBias++] = bf;
        n->mSetVal(sg->model, (int32_t)bid, bf, (size_t)rows * sizeof(__fp16));
        uint32_t oid = addTen(n, sg->model, idx, opTensorF16, 2, od, 0.0f, 0);
        uint32_t a0 = addI32(n, sg->model, idx, 0);
        uint32_t ins[4] = {inId, fid, bid, a0};
        n->mAddOp(sg->model, actFc, 4, ins, 1, &oid);
        return oid;
    }
}

static int sgFinalize(NeuronApi *n, SubGraph *sg, const char *tag,
                      const char *cacheDir, uint64_t modelHash, uint32_t key) {
    int err = n->mFinish(sg->model);
    if (err) { P("mFinish %s err=%d\n", tag, err); return err; }
    const void *dev = n->mdlaDev;
    err = n->cCreate(sg->model, &dev, 1, &sg->comp);
    if (err) { P("cCreate %s err=%d\n", tag, err); return err; }
    n->cPref(sg->comp, prefSustained);
    if (n->cPrio && gBoost > 0) n->cPrio(sg->comp, 110);
    if (n->cL1) n->cL1(sg->comp, 1024);
    if (cacheDir && n->cCache) {
        uint8_t tok[32]; memset(tok, 0, 32);
        memcpy(tok, &key, 4); memcpy(tok + 4, &modelHash, 8);
        for (int i = 0; i < 19 && tag[i]; i++) tok[12 + i] = (uint8_t)tag[i];
        n->cCache(sg->comp, cacheDir, tok);
    }
    err = n->cFinish(sg->comp);
    if (err) { P("cFinish %s err=%d\n", tag, err); return err; }
    err = n->eCreate(sg->comp, &sg->exec);
    if (err) { P("eCreate %s err=%d\n", tag, err); return err; }
    if (n->eBoost && gBoost > 0) n->eBoost(sg->exec, (uint8_t)gBoost);
    return 0;
}

typedef struct { int layerIdx; uint64_t lastUsed; SubGraph qkv, o, ffn; } LayerSlot;

static int buildLayer(NeuronApi *n, const ChopModel *m, LayerSlot *s, uint32_t l, const char *cacheDir) {
    const LayerRef *lr = &m->layers[l];
    int isI8 = (m->h.dtype == 1);
    int32_t actT = isI8 ? opTensorU8 : opTensorF16;
    uint32_t nd = isI8 ? 4 : 2;
    uint32_t h = m->h.hiddenSize, inter = m->h.intermediate;
    uint32_t qd = m->h.numHeads * m->h.headDim, kvd = m->h.numKvHeads * m->h.headDim;
    QParam z = { 1.0f, 0 }; char tag[32];

    if (gOffload & 1) {
        uint32_t idx = 0, d4[4] = {1,1,1,h}, d2[2] = {1,h};
        n->mCreate(&s->qkv.model);
        QParam qi = isI8 ? lr->qp[0] : z;
        uint32_t inId = addTen(n, s->qkv.model, &idx, actT, nd, isI8 ? d4 : d2, qi.scale, qi.zp);
        uint32_t oq = addLinear(n, &s->qkv, &idx, inId, qi, lr->wq.w, qd, h, lr->wq.scales, lr->qkvBias, isI8, isI8 ? lr->qp[1] : z);
        uint32_t ok = addLinear(n, &s->qkv, &idx, inId, qi, lr->wk.w, kvd, h, lr->wk.scales, lr->qkvBias ? lr->qkvBias + qd : 0, isI8, isI8 ? lr->qp[2] : z);
        uint32_t ov = addLinear(n, &s->qkv, &idx, inId, qi, lr->wv.w, kvd, h, lr->wv.scales, lr->qkvBias ? lr->qkvBias + qd + kvd : 0, isI8, isI8 ? lr->qp[3] : z);
        uint32_t outs[3] = {oq, ok, ov};
        n->mIdIO(s->qkv.model, 1, &inId, 3, outs);
        makeTag(tag, "L", l, "_qkv");
        if (sgFinalize(n, &s->qkv, tag, cacheDir, m->modelHash, l * 3 + 1)) return -1;
    }
    if (gOffload & 2) {
        uint32_t idx = 0, d4[4] = {1,1,1,qd}, d2[2] = {1,qd};
        n->mCreate(&s->o.model);
        QParam qi = isI8 ? lr->qp[4] : z;
        uint32_t inId = addTen(n, s->o.model, &idx, actT, nd, isI8 ? d4 : d2, qi.scale, qi.zp);
        uint32_t oo = addLinear(n, &s->o, &idx, inId, qi, lr->wo.w, h, qd, lr->wo.scales, 0, isI8, isI8 ? lr->qp[5] : z);
        n->mIdIO(s->o.model, 1, &inId, 1, &oo);
        makeTag(tag, "L", l, "_o");
        if (sgFinalize(n, &s->o, tag, cacheDir, m->modelHash, l * 3 + 2)) return -1;
    }
    if (gOffload & 4) {
        uint32_t idx = 0, d4[4] = {1,1,1,h}, d2[2] = {1,h}, m4[4] = {1,1,1,inter}, m2[2] = {1,inter};
        n->mCreate(&s->ffn.model);
        QParam qi = isI8 ? lr->qp[6] : z, qg = isI8 ? lr->qp[7] : z, qs = isI8 ? lr->qp[8] : z;
        QParam qu = isI8 ? lr->qp[9] : z, qh = isI8 ? lr->qp[10] : z, qdo = isI8 ? lr->qp[11] : z;
        uint32_t inId = addTen(n, s->ffn.model, &idx, actT, nd, isI8 ? d4 : d2, qi.scale, qi.zp);
        const float *wgSc = lr->wg.scales;
        if (isI8 && (m->h.flags & 8)) { float *tmp = (float *)xmalloc((size_t)inter * 4, "gSc"); for (uint32_t i = 0; i < inter; i++) tmp[i] = wgSc[i] * 1.702f; s->ffn.biasPool[s->ffn.nBias++] = tmp; wgSc = tmp; }
        uint32_t og = addLinear(n, &s->ffn, &idx, inId, qi, lr->wg.w, inter, h, wgSc, 0, isI8, qg);
        uint32_t ou = addLinear(n, &s->ffn, &idx, inId, qi, lr->wu.w, inter, h, lr->wu.scales, 0, isI8, qu);
        uint32_t osig = addTen(n, s->ffn.model, &idx, actT, nd, isI8 ? m4 : m2, isI8 ? (1.0f / 256.0f) : 0.0f, 0);
        n->mAddOp(s->ffn.model, actLogistic, 1, &og, 1, &osig);
        uint32_t a0 = addI32(n, s->ffn.model, &idx, 0);
        uint32_t osilu = addTen(n, s->ffn.model, &idx, actT, nd, isI8 ? m4 : m2, qs.scale, qs.zp);
        uint32_t mi1[3] = {og, osig, a0}; n->mAddOp(s->ffn.model, actMul, 3, mi1, 1, &osilu);
        uint32_t ohid = addTen(n, s->ffn.model, &idx, actT, nd, isI8 ? m4 : m2, qh.scale, qh.zp);
        uint32_t mi2[3] = {osilu, ou, a0}; n->mAddOp(s->ffn.model, actMul, 3, mi2, 1, &ohid);
        const float *wdSc = lr->wd.scales;
        if (isI8 && (m->h.flags & 8)) { float *tmp = (float *)xmalloc((size_t)h * 4, "dSc"); for (uint32_t i = 0; i < h; i++) tmp[i] = wdSc[i] / 1.702f; s->ffn.biasPool[s->ffn.nBias++] = tmp; wdSc = tmp; }
        uint32_t odn = addLinear(n, &s->ffn, &idx, ohid, qh, lr->wd.w, h, inter, wdSc, 0, isI8, qdo);
        n->mIdIO(s->ffn.model, 1, &inId, 1, &odn);
        makeTag(tag, "L", l, "_ffn");
        if (sgFinalize(n, &s->ffn, tag, cacheDir, m->modelHash, l * 3 + 3)) return -1;
    }
    s->layerIdx = (int)l;
    return 0;
}

typedef struct {
    const ChopModel *m; int useMdla; NeuronApi napi; const char *cacheDir;
    uint32_t maxSlots; LayerSlot *slots; uint64_t tick;
    uint32_t nLmChunks, *lmRows; SubGraph *lmSgs;
    __fp16 *kCache, *vCache;
    float *x, *xn, *q, *k, *v, *attnOut, *oOut, *gate, *up, *down, *scores, *logits;
    void *ioIn, *ioOut0, *ioOut1, *ioOut2;
    int8_t *qx;
    float *ropeCos, *ropeSin, *ropeCos2, *ropeSin2;
} Engine;

static int engineInit(Engine *e, const ChopModel *m, int useMdla, uint32_t maxSlots, const char *cacheDir) {
    memset(e, 0, sizeof(*e));
    e->m = m; e->useMdla = useMdla; e->cacheDir = cacheDir;
    const ChopHeader *h = &m->h;
    uint32_t qd = h->numHeads * h->headDim, kvd = h->numKvHeads * h->headDim;
    size_t kvEl = (size_t)h->numLayers * h->maxSeqLen * kvd;
    e->kCache  = (__fp16 *)xcalloc(kvEl, sizeof(__fp16), "kCache");
    e->vCache  = (__fp16 *)xcalloc(kvEl, sizeof(__fp16), "vCache");
    e->x       = (float *)xcalloc(h->hiddenSize, sizeof(float), "x");
    e->xn      = (float *)xcalloc(h->hiddenSize, sizeof(float), "xn");
    e->q       = (float *)xcalloc(qd, sizeof(float), "q");
    e->k       = (float *)xcalloc(kvd, sizeof(float), "k");
    e->v       = (float *)xcalloc(kvd, sizeof(float), "v");
    e->attnOut = (float *)xcalloc(qd, sizeof(float), "attnOut");
    e->oOut    = (float *)xcalloc(h->hiddenSize, sizeof(float), "oOut");
    e->gate    = (float *)xcalloc(h->intermediate, sizeof(float), "gate");
    e->up      = (float *)xcalloc(h->intermediate, sizeof(float), "up");
    e->down    = (float *)xcalloc(h->hiddenSize, sizeof(float), "down");
    e->scores  = (float *)xcalloc(h->maxSeqLen, sizeof(float), "scores");
    e->logits  = (float *)xcalloc(h->vocabSize, sizeof(float), "logits");

    size_t maxd = h->vocabSize;
    if (qd > maxd) maxd = qd; if (h->hiddenSize > maxd) maxd = h->hiddenSize; if (h->intermediate > maxd) maxd = h->intermediate;
    e->ioIn   = xcalloc(maxd, sizeof(__fp16), "ioIn");
    e->ioOut0 = xcalloc(maxd, sizeof(__fp16), "ioOut0");
    e->ioOut1 = xcalloc(kvd, sizeof(__fp16), "ioOut1");
    e->ioOut2 = xcalloc(kvd, sizeof(__fp16), "ioOut2");
    e->qx     = (int8_t *)xcalloc(maxd, 1, "qx");

    uint32_t half = h->headDim / 2;
    e->ropeCos = (float *)xmalloc((size_t)h->maxSeqLen * half * sizeof(float), "ropeCos");
    e->ropeSin = (float *)xmalloc((size_t)h->maxSeqLen * half * sizeof(float), "ropeSin");
    for (uint32_t i = 0; i < half; i++) {
        float freq = 1.0f / mPowf(h->ropeTheta, (float)(2 * i) / (float)h->headDim);
        for (uint32_t p = 0; p < h->maxSeqLen; p++) {
            float s, c; mSincosf((double)p * (double)freq, &s, &c);
            e->ropeSin[(size_t)p * half + i] = s;
            e->ropeCos[(size_t)p * half + i] = c;
        }
    }
    if (h->flags & 64) {
        float th2 = h->localRopeTheta ? (float)h->localRopeTheta : 10000.0f;
        e->ropeCos2 = (float *)xmalloc((size_t)h->maxSeqLen * half * sizeof(float), "rc2");
        e->ropeSin2 = (float *)xmalloc((size_t)h->maxSeqLen * half * sizeof(float), "rs2");
        for (uint32_t i = 0; i < half; i++) {
            float freq = 1.0f / mPowf(th2, (float)(2 * i) / (float)h->headDim);
            for (uint32_t p = 0; p < h->maxSeqLen; p++) {
                float ss, cc; mSincosf((double)p * (double)freq, &ss, &cc);
                e->ropeSin2[(size_t)p * half + i] = ss; e->ropeCos2[(size_t)p * half + i] = cc;
            }
        }
    }

    if (!useMdla || gOffload == 0) { e->useMdla = 0; return 0; }
    if (neuronLoad(&e->napi) || !e->napi.mdlaDev) return -1;
    e->maxSlots = (maxSlots == 0 || maxSlots > h->numLayers) ? h->numLayers : maxSlots;
    e->slots = (LayerSlot *)xcalloc(e->maxSlots, sizeof(LayerSlot), "slots");
    for (uint32_t i = 0; i < e->maxSlots; i++) e->slots[i].layerIdx = -1;

    double t0 = nowMs();
    if (gOffload & 8) {
        int isI8 = (h->dtype == 1);
        int32_t actT = isI8 ? opTensorU8 : opTensorF16;
        uint32_t nd = isI8 ? 4 : 2, cs = h->lmChunkSize ? h->lmChunkSize : 32768;
        QParam z = { 1.0f, 0 };
        e->nLmChunks = (h->vocabSize + cs - 1) / cs;
        e->lmRows = (uint32_t *)xcalloc(e->nLmChunks, sizeof(uint32_t), "lmRows");
        e->lmSgs  = (SubGraph *)xcalloc(e->nLmChunks, sizeof(SubGraph), "lmSgs");
        uint32_t roff = 0;
        for (uint32_t c = 0; c < e->nLmChunks; c++) {
            uint32_t rows = (roff + cs <= h->vocabSize) ? cs : (h->vocabSize - roff);
            e->lmRows[c] = rows;
            uint32_t idx = 0, d4[4] = {1,1,1,h->hiddenSize}, d2[2] = {1,h->hiddenSize};
            e->napi.mCreate(&e->lmSgs[c].model);
            QParam qi = isI8 ? m->lmQp[0] : z, qo = isI8 ? m->lmQp[1] : z;
            uint32_t inId = addTen(&e->napi, e->lmSgs[c].model, &idx, actT, nd, isI8 ? d4 : d2, qi.scale, qi.zp);
            const void *wp = isI8 ? (const void *)((const int8_t *)m->lmHead.w + (size_t)roff * h->hiddenSize)
                                  : (const void *)((const __fp16 *)m->lmHead.w + (size_t)roff * h->hiddenSize);
            uint32_t oo = addLinear(&e->napi, &e->lmSgs[c], &idx, inId, qi, wp, rows, h->hiddenSize, isI8 ? m->lmHead.scales + roff : 0, 0, isI8, qo);
            e->napi.mIdIO(e->lmSgs[c].model, 1, &inId, 1, &oo);
            char tag[32]; makeTag(tag, "lm_", c, "");
            if (sgFinalize(&e->napi, &e->lmSgs[c], tag, cacheDir, m->modelHash, 10000 + c)) return -1;
            roff += rows;
        }
    }
    if ((gOffload & 7) && e->maxSlots == h->numLayers) {
        for (uint32_t l = 0; l < h->numLayers; l++) {
            if (buildLayer(&e->napi, m, &e->slots[l], l, cacheDir)) return -1;
            e->slots[l].lastUsed = ++e->tick;
        }
    }
    P("mdla ready=%.1fms offload=0x%x boost=%d hash=%08x\n", nowMs() - t0, gOffload, gBoost, (uint32_t)m->modelHash);
    return 0;
}

static LayerSlot *getSlot(Engine *e, uint32_t l) {
    for (uint32_t i = 0; i < e->maxSlots; i++)
        if (e->slots[i].layerIdx == (int)l) { e->slots[i].lastUsed = ++e->tick; return &e->slots[i]; }
    uint32_t vic = 0;
    for (uint32_t i = 1; i < e->maxSlots; i++)
        if (e->slots[i].lastUsed < e->slots[vic].lastUsed) vic = i;
    LayerSlot *s = &e->slots[vic];
    if (s->layerIdx >= 0) { sgFree(&e->napi, &s->qkv); sgFree(&e->napi, &s->o); sgFree(&e->napi, &s->ffn); }
    if (buildLayer(&e->napi, e->m, s, l, e->cacheDir)) exit(1);
    s->lastUsed = ++e->tick; return s;
}

static void packIn(Engine *e, const float *src, uint32_t n, QParam qp) {
    if (e->m->h.dtype == 1) quantU8((uint8_t *)e->ioIn, src, n, qp);
    else { __fp16 *d = (__fp16 *)e->ioIn; for (uint32_t i = 0; i < n; i++) d[i] = (__fp16)src[i]; }
}

static void unpackOut(Engine *e, float *dst, const void *src, uint32_t n, QParam qp) {
    if (e->m->h.dtype == 1) dequantU8(dst, (const uint8_t *)src, n, qp);
    else { const __fp16 *s = (const __fp16 *)src; for (uint32_t i = 0; i < n; i++) dst[i] = (float)s[i]; }
}

static float *forwardToken(Engine *e, uint32_t token, uint32_t pos) {
    const ChopModel *m = e->m; const ChopHeader *h = &m->h;
    int isI8 = (h->dtype == 1); size_t esz = isI8 ? 1 : 2;
    uint32_t hs = h->hiddenSize, inter = h->intermediate, qd = h->numHeads * h->headDim;
    uint32_t kvd = h->numKvHeads * h->headDim, kvRep = h->numHeads / h->numKvHeads;
    float attnSc = 1.0f / mSqrtf((float)h->headDim); QParam z = { 1.0f, 0 };
    uint32_t half = h->headDim / 2;
    const __fp16 *emb = m->embed + (size_t)token * hs;
    float embSc = (h->flags & 16) ? mSqrtf((float)hs) : 1.0f;
    for (uint32_t i = 0; i < hs; i++) e->x[i] = (float)emb[i] * embSc;

    for (uint32_t l = 0; l < h->numLayers; l++) {
        const LayerRef *lr = &m->layers[l];
        rmsNorm(e->xn, e->x, lr->inNorm, hs, h->rmsNormEps);

        if (e->useMdla && (gOffload & 1)) {
            LayerSlot *s = getSlot(e, l);
            packIn(e, e->xn, hs, isI8 ? lr->qp[0] : z);
            e->napi.eSetIn(s->qkv.exec, 0, 0, e->ioIn, (size_t)hs * esz);
            e->napi.eSetOut(s->qkv.exec, 0, 0, e->ioOut0, (size_t)qd * esz);
            e->napi.eSetOut(s->qkv.exec, 1, 0, e->ioOut1, (size_t)kvd * esz);
            e->napi.eSetOut(s->qkv.exec, 2, 0, e->ioOut2, (size_t)kvd * esz);
            double t0 = nowMs(); int err = e->napi.eComp(s->qkv.exec); gProf.qkv += nowMs() - t0;
            if (err) { P("eComp L%u_qkv err=%d\n", l, err); exit(1); }
            unpackOut(e, e->q, e->ioOut0, qd, isI8 ? lr->qp[1] : z);
            unpackOut(e, e->k, e->ioOut1, kvd, isI8 ? lr->qp[2] : z);
            unpackOut(e, e->v, e->ioOut2, kvd, isI8 ? lr->qp[3] : z);
        } else {
            double t0 = nowMs();
            if (isI8) { matvecI8Sdot(e->q, &lr->wq, e->xn, e->qx); matvecI8Sdot(e->k, &lr->wk, e->xn, e->qx); matvecI8Sdot(e->v, &lr->wv, e->xn, e->qx); }
            else { matvecFp16(e->q, &lr->wq, e->xn); matvecFp16(e->k, &lr->wk, e->xn); matvecFp16(e->v, &lr->wv, e->xn); }
            if (lr->qkvBias) {
                for (uint32_t i = 0; i < qd; i++)  e->q[i] += lr->qkvBias[i];
                for (uint32_t i = 0; i < kvd; i++) e->k[i] += lr->qkvBias[qd + i];
                for (uint32_t i = 0; i < kvd; i++) e->v[i] += lr->qkvBias[qd + kvd + i];
            }
            gProf.qkv += nowMs() - t0;
        }

        int useLoc = (h->flags & 64) && ((l + 1) % 6 != 0) && e->ropeCos2;
        const float *rc = (useLoc ? e->ropeCos2 : e->ropeCos) + (size_t)pos * half;
        const float *rs = (useLoc ? e->ropeSin2 : e->ropeSin) + (size_t)pos * half;
        if ((h->flags & 4) && lr->qNorm && lr->kNorm) {
            for (uint32_t hh = 0; hh < h->numHeads; hh++) rmsNorm(e->q + hh * h->headDim, e->q + hh * h->headDim, lr->qNorm, h->headDim, h->rmsNormEps);
            for (uint32_t hh = 0; hh < h->numKvHeads; hh++) rmsNorm(e->k + hh * h->headDim, e->k + hh * h->headDim, lr->kNorm, h->headDim, h->rmsNormEps);
        }
        for (uint32_t hh = 0; hh < h->numHeads; hh++) {
            float *v = e->q + hh * h->headDim;
            for (uint32_t i = 0; i < half; i++) { float x0 = v[i], x1 = v[i + half]; v[i] = x0 * rc[i] - x1 * rs[i]; v[i + half] = x0 * rs[i] + x1 * rc[i]; }
        }
        for (uint32_t hh = 0; hh < h->numKvHeads; hh++) {
            float *v = e->k + hh * h->headDim;
            for (uint32_t i = 0; i < half; i++) { float x0 = v[i], x1 = v[i + half]; v[i] = x0 * rc[i] - x1 * rs[i]; v[i + half] = x0 * rs[i] + x1 * rc[i]; }
        }

        size_t lbase = (size_t)l * h->maxSeqLen * kvd;
        __fp16 *kc = e->kCache + lbase + (size_t)pos * kvd, *vc = e->vCache + lbase + (size_t)pos * kvd;
        for (uint32_t i = 0; i < kvd; i++) { kc[i] = (__fp16)e->k[i]; vc[i] = (__fp16)e->v[i]; }

        for (uint32_t hi = 0; hi < h->numHeads; hi++) {
            uint32_t kvh = hi / kvRep; const float *qh = e->q + hi * h->headDim; float maxS = -1e30f;
            const __fp16 *kb = e->kCache + lbase + kvh * h->headDim;
            for (uint32_t t = 0; t <= pos; t++) {
                float dot = dotF32F16Neon(qh, kb + (size_t)t * kvd, h->headDim) * attnSc;
                e->scores[t] = dot; if (dot > maxS) maxS = dot;
            }
            float sum = 0.0f;
            for (uint32_t t = 0; t <= pos; t++) { float p = mExpf(e->scores[t] - maxS); e->scores[t] = p; sum += p; }
            float invS = 1.0f / sum; float *oh = e->attnOut + hi * h->headDim;
            memset(oh, 0, h->headDim * sizeof(float));
            const __fp16 *vb = e->vCache + lbase + kvh * h->headDim;
            for (uint32_t t = 0; t <= pos; t++)
                axpyF32F16Neon(oh, vb + (size_t)t * kvd, e->scores[t] * invS, h->headDim);
        }

        if (e->useMdla && (gOffload & 2)) {
            LayerSlot *s = getSlot(e, l);
            packIn(e, e->attnOut, qd, isI8 ? lr->qp[4] : z);
            e->napi.eSetIn(s->o.exec, 0, 0, e->ioIn, (size_t)qd * esz);
            e->napi.eSetOut(s->o.exec, 0, 0, e->ioOut0, (size_t)hs * esz);
            double t0 = nowMs(); int err = e->napi.eComp(s->o.exec); gProf.o += nowMs() - t0;
            if (err) { P("eComp L%u_o err=%d\n", l, err); exit(1); }
            unpackOut(e, e->oOut, e->ioOut0, hs, isI8 ? lr->qp[5] : z);
        } else {
            double t0 = nowMs();
            if (isI8) matvecI8Sdot(e->oOut, &lr->wo, e->attnOut, e->qx);
            else matvecFp16(e->oOut, &lr->wo, e->attnOut);
            gProf.o += nowMs() - t0;
        }
        if ((h->flags & 32) && lr->postAttnSubNorm) rmsNorm(e->oOut, e->oOut, lr->postAttnSubNorm, hs, h->rmsNormEps);
        for (uint32_t i = 0; i < hs; i++) e->x[i] += e->oOut[i];

        rmsNorm(e->xn, e->x, lr->postNorm, hs, h->rmsNormEps);
        if (e->useMdla && (gOffload & 4)) {
            LayerSlot *s = getSlot(e, l);
            packIn(e, e->xn, hs, isI8 ? lr->qp[6] : z);
            e->napi.eSetIn(s->ffn.exec, 0, 0, e->ioIn, (size_t)hs * esz);
            e->napi.eSetOut(s->ffn.exec, 0, 0, e->ioOut0, (size_t)hs * esz);
            double t0 = nowMs(); int err = e->napi.eComp(s->ffn.exec); gProf.ffn += nowMs() - t0;
            if (err) { P("eComp L%u_ffn err=%d\n", l, err); exit(1); }
            unpackOut(e, e->down, e->ioOut0, hs, isI8 ? lr->qp[11] : z);
        } else {
            double t0 = nowMs();
            if (isI8) { matvecI8Sdot(e->gate, &lr->wg, e->xn, e->qx); matvecI8Sdot(e->up, &lr->wu, e->xn, e->qx); }
            else { matvecFp16(e->gate, &lr->wg, e->xn); matvecFp16(e->up, &lr->wu, e->xn); }
            if (h->flags & 8) {
                for (uint32_t i = 0; i < inter; i++) { float g = e->gate[i]; float u = 0.7978845608f * (g + 0.044715f * g * g * g); e->gate[i] = 0.5f * g * (1.0f + mTanhf(u)) * e->up[i]; }
            } else {
                for (uint32_t i = 0; i < inter; i++) { float g = e->gate[i]; e->gate[i] = (g / (1.0f + mExpf(-g))) * e->up[i]; }
            }
            if (isI8) matvecI8Sdot(e->down, &lr->wd, e->gate, e->qx);
            else matvecFp16(e->down, &lr->wd, e->gate);
            gProf.ffn += nowMs() - t0;
        }
        if ((h->flags & 32) && lr->postFfnSubNorm) rmsNorm(e->down, e->down, lr->postFfnSubNorm, hs, h->rmsNormEps);
        for (uint32_t i = 0; i < hs; i++) e->x[i] += e->down[i];
    }

    rmsNorm(e->xn, e->x, m->finalNorm, hs, h->rmsNormEps);
    if (e->useMdla && (gOffload & 8)) {
        packIn(e, e->xn, hs, isI8 ? m->lmQp[0] : z);
        uint32_t off = 0;
        for (uint32_t c = 0; c < e->nLmChunks; c++) {
            uint32_t rows = e->lmRows[c];
            e->napi.eSetIn(e->lmSgs[c].exec, 0, 0, e->ioIn, (size_t)hs * esz);
            e->napi.eSetOut(e->lmSgs[c].exec, 0, 0, e->ioOut0, (size_t)rows * esz);
            double t0 = nowMs(); int err = e->napi.eComp(e->lmSgs[c].exec); gProf.lm += nowMs() - t0;
            if (err) { P("eComp lm_%u err=%d\n", c, err); exit(1); }
            unpackOut(e, e->logits + off, e->ioOut0, rows, isI8 ? m->lmQp[1] : z);
            off += rows;
        }
    } else {
        double t0 = nowMs();
        if (isI8) matvecI8Sdot(e->logits, &m->lmHead, e->xn, e->qx);
        else matvecFp16(e->logits, &m->lmHead, e->xn);
        gProf.lm += nowMs() - t0;
    }
    return e->logits;
}

static uint32_t sampleToken(const float *logits, uint32_t n, float temp, float topP) {
    if (temp <= 1e-5f) {
        uint32_t best = 0; float bv = logits[0];
        for (uint32_t i = 1; i < n; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    float maxL = logits[0];
    for (uint32_t i = 1; i < n; i++) if (logits[i] > maxL) maxL = logits[i];
    uint32_t cid[64]; float cp[64]; int k = 0;
    float invT = 1.0f / temp;
    for (uint32_t i = 0; i < n; i++) {
        float lv = (logits[i] - maxL) * invT;
        if (lv < -12.0f) continue;
        float pv = mExpf(lv);
        if (k < 64) { cid[k] = i; cp[k] = pv; k++; }
        else {
            int mn = 0; for (int j = 1; j < 64; j++) if (cp[j] < cp[mn]) mn = j;
            if (pv > cp[mn]) { cid[mn] = i; cp[mn] = pv; }
        }
    }
    if (k == 0) return 0;
    for (int i = 0; i < k - 1; i++)
        for (int j = i + 1; j < k; j++)
            if (cp[j] > cp[i]) { float tp = cp[i]; cp[i] = cp[j]; cp[j] = tp; uint32_t ti = cid[i]; cid[i] = cid[j]; cid[j] = ti; }
    float sum = 0.0f; for (int i = 0; i < k; i++) sum += cp[i];
    float cut = topP * sum, cum = 0.0f; int lim = k;
    for (int i = 0; i < k; i++) { cum += cp[i]; if (cum >= cut) { lim = i + 1; break; } }
    float r = randF32() * cum, acc = 0.0f;
    for (int i = 0; i < lim; i++) { acc += cp[i]; if (acc >= r) return cid[i]; }
    return cid[0];
}

static int cmdSelftest(void) {
    int8_t a[97], b[97];
    int32_t ref = 0;
    for (int i = 0; i < 97; i++) {
        a[i] = (int8_t)((i * 37) % 251 - 125);
        b[i] = (int8_t)((i * 53) % 241 - 120);
        ref += (int32_t)a[i] * (int32_t)b[i];
    }
    int32_t got = dotI8Sdot(a, b, 97);
    if (got != ref) { P("selftest fail sdot got=%d ref=%d\n", got, ref); return 1; }

    float q[69], o1[69], o2[69], fref = 0.0f; __fp16 k[69];
    for (int i = 0; i < 69; i++) {
        q[i] = (float)(i - 34) * 0.125f;
        k[i] = (__fp16)((float)(i % 19 - 9) * 0.25f);
        o1[i] = o2[i] = (float)i * 0.5f;
        fref += q[i] * (float)k[i];
    }
    float fgot = dotF32F16Neon(q, k, 69);
    if (mFabsf(fgot - fref) > 1e-3f) { P("selftest fail dotF16 got=%f ref=%f\n", fgot, fref); return 1; }

    axpyF32F16Neon(o1, k, 0.75f, 69);
    for (int i = 0; i < 69; i++) {
        o2[i] += 0.75f * (float)k[i];
        if (mFabsf(o1[i] - o2[i]) > 1e-3f) { P("selftest fail axpy idx=%d\n", i); return 1; }
    }
    P("selftest pass sdot=%d dotF16=%.3f axpy=ok\n", got, fgot);
    return 0;
}

static int cmdLlm(int argc, char **argv) {
    const char *modelPath = 0, *prompt = "The capital of France is";
    const char *tokCsv = 0, *backend = "cpu", *cacheDir = 0;
    uint32_t nGen = 64, maxSlots = 0;
    float temp = 0.0f, topP = 0.9f;
    int addBos = 1;

    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) modelPath = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) tokCsv = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) nGen = (uint32_t)parseInt(argv[++i]);
        else if (!strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
        else if (!strcmp(argv[i], "--offload") && i + 1 < argc) gOffload = (uint32_t)parseInt(argv[++i]);
        else if (!strcmp(argv[i], "--boost") && i + 1 < argc) gBoost = parseInt(argv[++i]);
        else if (!strcmp(argv[i], "--maxNpuLayers") && i + 1 < argc) maxSlots = (uint32_t)parseInt(argv[++i]);
        else if (!strcmp(argv[i], "--cacheDir") && i + 1 < argc) cacheDir = argv[++i];
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = parseFloat(argv[++i]);
        else if (!strcmp(argv[i], "--topP") && i + 1 < argc) topP = parseFloat(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) gRng = (uint64_t)parseInt(argv[++i]) * 6364136223846793005ULL + 1ULL;
        else if (!strcmp(argv[i], "--noBos")) addBos = 0;
    }
    if (!modelPath) { P("usage: apudrv llm -m model.chop\n"); return 1; }

    ChopModel m;
    if (chopLoad(&m, modelPath)) return 1;
    double kvMb = (double)m.h.numLayers * m.h.maxSeqLen * m.h.numKvHeads * m.h.headDim * 4.0 / 1048576.0;
    P("chop %uL H=%u I=%u heads=%u/%u hd=%u V=%u dtype=%s file=%.1fMiB kv@%u=%.1fMiB\n",
      m.h.numLayers, m.h.hiddenSize, m.h.intermediate, m.h.numHeads, m.h.numKvHeads,
      m.h.headDim, m.h.vocabSize, m.h.dtype ? "int8" : "fp16",
      (double)m.size / 1048576.0, m.h.maxSeqLen, kvMb);

    Engine e;
    if (engineInit(&e, &m, strcmp(backend, "mdla") == 0, maxSlots, cacheDir)) return 1;

    uint32_t toks[1024]; int nPrompt = 0;
    if (tokCsv) {
        const char *s = tokCsv;
        while (*s && nPrompt < 1024) { toks[nPrompt++] = (uint32_t)parseInt(s); while (*s && *s != ',') s++; if (*s == ',') s++; }
    } else nPrompt = bpeEncode(&m, prompt, addBos, toks, 1024);
    if (nPrompt <= 0) { P("empty prompt\n"); return 1; }

    float *logits = 0;
    double tp0 = nowMs();
    for (int i = 0; i < nPrompt; i++) logits = forwardToken(&e, toks[i], (uint32_t)i);
    double tp1 = nowMs();

    memset(&gProf, 0, sizeof(gProf));
    uint32_t pos = (uint32_t)nPrompt, gen = 0;
    double tg0 = nowMs();
    P("---\n");
    for (uint32_t g = 0; g < nGen && pos < m.h.maxSeqLen; g++) {
        uint32_t next = sampleToken(logits, m.h.vocabSize, temp, topP);
        if (next == m.h.eosTokenId || (m.h.eosTokenId2 < m.h.vocabSize && next == m.h.eosTokenId2)) break;
        write(1, m.tokStr[next], m.tokLen[next]);
        gen++;
        double ft0 = nowMs();
        logits = forwardToken(&e, next, pos++);
        gProf.tot += nowMs() - ft0; gProf.n++;
    }
    double tg1 = nowMs();
    P("\n---\nperf prefill=%d:%.1fms(%.2ftok/s) decode=%u:%.1fms(%.2ftok/s)\n",
      nPrompt, tp1 - tp0, nPrompt * 1000.0 / (tp1 - tp0 + 1e-6),
      gen, tg1 - tg0, gen * 1000.0 / (tg1 - tg0 + 1e-6));
    if (gProf.n > 0) {
        double d = (double)gProf.n;
        double sum = (gProf.qkv + gProf.o + gProf.ffn + gProf.lm) / d;
        P("prof total=%.2f qkv=%.2f o=%.2f ffn=%.2f lm=%.2f rest=%.2f\n",
          gProf.tot / d, gProf.qkv / d, gProf.o / d, gProf.ffn / d, gProf.lm / d, gProf.tot / d - sum);
    }
    chopFree(&m);
    return 0;
}

int main(int argc, char **argv) {
    uint64_t mask = 0xF0ULL;
    sched_setaffinity(0, sizeof(mask), &mask);
    if (argc < 2) { P("usage: apudrv probe|selftest|compile|run|llm\n"); return 1; }
    if (!strcmp(argv[1], "probe")) return cmdProbe();
    if (!strcmp(argv[1], "selftest")) return cmdSelftest();
    if (!strcmp(argv[1], "compile")) {
        if (argc < 4) { P("usage: apudrv compile graph.apug out.dla [l1Kb]\n"); return 1; }
        uint32_t l1 = (argc >= 5) ? (uint32_t)parseInt(argv[4]) : 1024;
        return cmdCompile(argv[2], argv[3], l1);
    }
    if (!strcmp(argv[1], "run")) {
        if (argc < 5) { P("usage: apudrv run model.dla in.bin|- out.bin|- [iters]\n"); return 1; }
        int iters = (argc >= 6) ? parseInt(argv[5]) : 10;
        size_t ob = (argc >= 7) ? (size_t)parseInt(argv[6]) : 0;
        return cmdRun(argv[2], argv[3], argv[4], iters, ob);
    }
    if (!strcmp(argv[1], "llm")) return cmdLlm(argc - 2, argv + 2);
    P("unknown cmd %s\n", argv[1]);
    return 1;
}

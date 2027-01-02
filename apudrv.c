#include <stdint.h>
#include <stddef.h>

extern void __libc_init(void *raw, void (*onexit)(void),
                        int (*slingshot)(int, char **, char **), void *structors);
extern void *dlopen(const char *path, int flag);
extern void *dlsym(void *handle, const char *sym);
extern const char *dlerror(void);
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
extern int64_t pread(int fd, void *buf, size_t count, int64_t offset);
extern int *__errno(void);
extern int posix_fadvise(int fd, int64_t offset, int64_t len, int advice);
extern int64_t write(int fd, const void *buf, size_t count);
typedef struct { int64_t tvSec; int64_t tvNsec; } TimeSpec;
extern int clock_gettime(int clkId, TimeSpec *tp);
extern int sched_setaffinity(int pid, size_t cpuSetSize, const void *mask);
typedef unsigned long PthreadT;
extern int pthread_create(PthreadT *tid, const void *attr, void *(*fn)(void *), void *arg);
extern int pthread_join(PthreadT tid, void **ret);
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
#define align64(x) (((size_t)(x) + 63u) & ~(size_t)63u)

enum {
    flagRdOnly = 0,
    flagWrCreateTrunc = 0x241,
    seekSet = 0,
    seekEnd = 2,
    protRead = 1,
    mapShared = 1,
    fadvDontNeed = 4,
    clkMono = 1,
    rtldNow = 2,
    futexWaitPriv = 128,
    futexWakePriv = 129,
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

static struct { double qkv, o, ffn, lm, tot, ioMs; uint32_t n; uint64_t expHit, expMiss; } gProf;
static uint32_t gOffload = 15;
static uint32_t gThreads = 4;
static uint32_t gExpertCacheMb = 1536;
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

static int preadAll(int fd, void *buf, size_t len, int64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        int64_t n = pread(fd, p + done, len - done, off + (int64_t)done);
        if (n <= 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static inline long futexSys(volatile uint32_t *uaddr, int op, uint32_t val) {
    register long x0 __asm__("x0") = (long)uaddr;
    register long x1 __asm__("x1") = (long)op;
    register long x2 __asm__("x2") = (long)val;
    register long x3 __asm__("x3") = 0;
    register long x4 __asm__("x4") = 0;
    register long x5 __asm__("x5") = 0;
    register long x8 __asm__("x8") = 98;
    __asm__ volatile("svc #0"
                     : "+r"(x0)
                     : "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x8)
                     : "memory");
    return x0;
}

typedef void (*WorkFn)(void *ctx, uint32_t tid, uint32_t nThreads);

typedef struct {
    uint32_t nThreads;
    PthreadT tids[8];
    uint32_t ids[8];
    WorkFn fn;
    void *ctx;
    volatile uint32_t gen;
    volatile uint32_t done;
    volatile uint32_t stop;
} ThreadPool;

static ThreadPool gPool = { 1 };

static void *poolWorker(void *arg) {
    uint32_t tid = *(uint32_t *)arg;
    uint64_t mask = (gPool.nThreads > 4) ? 0xFFULL : 0xF0ULL;
    sched_setaffinity(0, sizeof(mask), &mask);
    uint32_t seen = 0;
    for (;;) {
        uint32_t cur = __atomic_load_n(&gPool.gen, __ATOMIC_ACQUIRE);
        if (cur == seen) {
            for (int sp = 0; sp < 65536; sp++) {
                __asm__ volatile("yield");
                cur = __atomic_load_n(&gPool.gen, __ATOMIC_ACQUIRE);
                if (cur != seen) break;
            }
            if (cur == seen) {
                futexSys(&gPool.gen, futexWaitPriv, seen);
                continue;
            }
        }
        seen = cur;
        if (__atomic_load_n(&gPool.stop, __ATOMIC_ACQUIRE)) break;
        gPool.fn(gPool.ctx, tid, gPool.nThreads);
        __atomic_add_fetch(&gPool.done, 1u, __ATOMIC_RELEASE);
    }
    return 0;
}

static void poolInit(uint32_t nt) {
    if (nt < 1) nt = 1;
    if (nt > 8) nt = 8;
    uint64_t mask = (nt > 4) ? 0xFFULL : 0xF0ULL;
    sched_setaffinity(0, sizeof(mask), &mask);
    memset(&gPool, 0, sizeof(gPool));
    gPool.nThreads = nt;
    for (uint32_t i = 1; i < nt; i++) {
        gPool.ids[i] = i;
        if (pthread_create(&gPool.tids[i], 0, poolWorker, &gPool.ids[i]) != 0) {
            gPool.nThreads = i;
            break;
        }
    }
}

static void poolRun(WorkFn fn, void *ctx) {
    if (gPool.nThreads <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    gPool.fn = fn;
    gPool.ctx = ctx;
    __atomic_store_n(&gPool.done, 0u, __ATOMIC_RELAXED);
    __atomic_add_fetch(&gPool.gen, 1u, __ATOMIC_RELEASE);
    futexSys(&gPool.gen, futexWakePriv, 0x7FFFFFFFu);
    fn(ctx, 0, gPool.nThreads);
    uint32_t target = gPool.nThreads - 1;
    while (__atomic_load_n(&gPool.done, __ATOMIC_ACQUIRE) < target) {
        __asm__ volatile("yield");
    }
}

static void poolStop(void) {
    if (gPool.nThreads > 1) {
        __atomic_store_n(&gPool.stop, 1u, __ATOMIC_RELEASE);
        __atomic_add_fetch(&gPool.gen, 1u, __ATOMIC_RELEASE);
        futexSys(&gPool.gen, futexWakePriv, 0x7FFFFFFFu);
        for (uint32_t i = 1; i < gPool.nThreads; i++) pthread_join(gPool.tids[i], 0);
    }
    gPool.nThreads = 1;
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

static inline void dotI8Sdot2(const int8_t *w0, const int8_t *w1, const int8_t *x,
                              uint32_t n, int32_t *o0, int32_t *o1) {
    int32_t r0 = 0, r1 = 0;
    uint32_t ch32 = n >> 5, rem = n & 31u;
    if (ch32) {
        __asm__ volatile(
            "movi v0.4s, #0\n"
            "movi v1.4s, #0\n"
            "1:\n"
            "ldp  q2, q3, [%[w0]], #32\n"
            "ldp  q4, q5, [%[w1]], #32\n"
            "ldp  q6, q7, [%[x]], #32\n"
            "sdot v0.4s, v2.16b, v6.16b\n"
            "sdot v1.4s, v4.16b, v6.16b\n"
            "sdot v0.4s, v3.16b, v7.16b\n"
            "sdot v1.4s, v5.16b, v7.16b\n"
            "subs %w[ch], %w[ch], #1\n"
            "b.ne 1b\n"
            "addv s0, v0.4s\n"
            "addv s1, v1.4s\n"
            "fmov %w[r0], s0\n"
            "fmov %w[r1], s1\n"
            : [w0] "+r" (w0), [w1] "+r" (w1), [x] "+r" (x), [ch] "+r" (ch32), [r0] "=r" (r0), [r1] "=r" (r1)
            : : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory"
        );
    }
    for (uint32_t i = 0; i < rem; i++) {
        int32_t xv = (int32_t)x[i];
        r0 += (int32_t)w0[i] * xv;
        r1 += (int32_t)w1[i] * xv;
    }
    *o0 = r0;
    *o1 = r1;
}

static inline float dotQ4Q8Sdot(const uint8_t *w, const __fp16 *ws,
                                const int8_t *qx, const float *xs, uint32_t nb) {
    uint32_t bits = 0;
    if (nb) {
        __asm__ volatile(
            "movi   v16.2s, #0\n"
            "movi   v17.16b, #0x0f\n"
            "movi   v18.16b, #8\n"
            "1:\n"
            "ldr    q2, [%[w]], #16\n"
            "ldp    q0, q1, [%[qx]], #32\n"
            "ldr    h6, [%[ws]], #2\n"
            "ldr    s7, [%[xs]], #4\n"
            "and    v3.16b, v2.16b, v17.16b\n"
            "ushr   v4.16b, v2.16b, #4\n"
            "sub    v3.16b, v3.16b, v18.16b\n"
            "sub    v4.16b, v4.16b, v18.16b\n"
            "movi   v5.4s, #0\n"
            "sdot   v5.4s, v3.16b, v0.16b\n"
            "sdot   v5.4s, v4.16b, v1.16b\n"
            "addv   s5, v5.4s\n"
            "scvtf  s5, s5\n"
            "fcvt   s6, h6\n"
            "fmul   s6, s6, s7\n"
            "fmadd  s16, s5, s6, s16\n"
            "subs   %w[nb], %w[nb], #1\n"
            "b.ne   1b\n"
            "fmov   %w[bits], s16\n"
            : [w] "+r" (w), [ws] "+r" (ws), [qx] "+r" (qx), [xs] "+r" (xs), [nb] "+r" (nb), [bits] "=r" (bits)
            : : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "cc", "memory"
        );
    }
    float acc;
    memcpy(&acc, &bits, 4);
    return acc;
}

static inline void dotQ4Q8Sdot2(const uint8_t *w0, const __fp16 *ws0,
                                const uint8_t *w1, const __fp16 *ws1,
                                const int8_t *qx, const float *xs, uint32_t nb,
                                float *o0, float *o1) {
    uint32_t b0 = 0, b1 = 0;
    if (nb) {
        __asm__ volatile(
            "movi   v16.2s, #0\n"
            "movi   v19.2s, #0\n"
            "movi   v17.16b, #0x0f\n"
            "movi   v18.16b, #8\n"
            "1:\n"
            "ldr    q2, [%[w0]], #16\n"
            "ldr    q20, [%[w1]], #16\n"
            "ldp    q0, q1, [%[qx]], #32\n"
            "ldr    h6, [%[ws0]], #2\n"
            "ldr    h21, [%[ws1]], #2\n"
            "ldr    s7, [%[xs]], #4\n"
            "and    v3.16b, v2.16b, v17.16b\n"
            "ushr   v4.16b, v2.16b, #4\n"
            "and    v22.16b, v20.16b, v17.16b\n"
            "ushr   v23.16b, v20.16b, #4\n"
            "sub    v3.16b, v3.16b, v18.16b\n"
            "sub    v4.16b, v4.16b, v18.16b\n"
            "sub    v22.16b, v22.16b, v18.16b\n"
            "sub    v23.16b, v23.16b, v18.16b\n"
            "movi   v5.4s, #0\n"
            "movi   v24.4s, #0\n"
            "sdot   v5.4s, v3.16b, v0.16b\n"
            "sdot   v24.4s, v22.16b, v0.16b\n"
            "sdot   v5.4s, v4.16b, v1.16b\n"
            "sdot   v24.4s, v23.16b, v1.16b\n"
            "addv   s5, v5.4s\n"
            "addv   s24, v24.4s\n"
            "scvtf  s5, s5\n"
            "scvtf  s24, s24\n"
            "fcvt   s6, h6\n"
            "fcvt   s21, h21\n"
            "fmul   s6, s6, s7\n"
            "fmul   s21, s21, s7\n"
            "fmadd  s16, s5, s6, s16\n"
            "fmadd  s19, s24, s21, s19\n"
            "subs   %w[nb], %w[nb], #1\n"
            "b.ne   1b\n"
            "fmov   %w[b0], s16\n"
            "fmov   %w[b1], s19\n"
            : [w0] "+r" (w0), [ws0] "+r" (ws0), [w1] "+r" (w1), [ws1] "+r" (ws1),
              [qx] "+r" (qx), [xs] "+r" (xs), [nb] "+r" (nb), [b0] "=r" (b0), [b1] "=r" (b1)
            : : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "cc", "memory"
        );
    }
    memcpy(o0, &b0, 4);
    memcpy(o1, &b1, 4);
}

static inline float dotF32F32Neon(const float *a, const float *b, uint32_t n) {
    uint32_t bits = 0, ch8 = n >> 3, rem = n & 7u;
    if (ch8) {
        __asm__ volatile(
            "movi  v0.4s, #0\n"
            "movi  v1.4s, #0\n"
            "1:\n"
            "ldp   q2, q3, [%[a]], #32\n"
            "ldp   q4, q5, [%[b]], #32\n"
            "fmla  v0.4s, v2.4s, v4.4s\n"
            "fmla  v1.4s, v3.4s, v5.4s\n"
            "subs  %w[ch], %w[ch], #1\n"
            "b.ne  1b\n"
            "fadd  v0.4s, v0.4s, v1.4s\n"
            "faddp v0.4s, v0.4s, v0.4s\n"
            "faddp s0, v0.2s\n"
            "fmov  %w[bits], s0\n"
            : [a] "+r" (a), [b] "+r" (b), [ch] "+r" (ch8), [bits] "=r" (bits)
            : : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
        );
    }
    float acc;
    memcpy(&acc, &bits, 4);
    for (uint32_t i = 0; i < rem; i++) acc += a[i] * b[i];
    return acc;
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

static inline void f16ToF32Neon(float *dst, const __fp16 *src, uint32_t n) {
    uint32_t ch8 = n >> 3, rem = n & 7u;
    if (ch8) {
        __asm__ volatile(
            "1:\n"
            "ldr    q0, [%[s]], #16\n"
            "fcvtl  v1.4s, v0.4h\n"
            "fcvtl2 v2.4s, v0.8h\n"
            "stp    q1, q2, [%[d]], #32\n"
            "subs   %w[ch], %w[ch], #1\n"
            "b.ne   1b\n"
            : [d] "+r" (dst), [s] "+r" (src), [ch] "+r" (ch8)
            : : "v0", "v1", "v2", "cc", "memory"
        );
    }
    for (uint32_t i = 0; i < rem; i++) dst[i] = (float)src[i];
}

static inline void axpyF32F32Neon(float *o, const float *v, float w, uint32_t n) {
    uint32_t ch8 = n >> 3, rem = n & 7u, wb;
    memcpy(&wb, &w, 4);
    if (ch8) {
        __asm__ volatile(
            "dup   v6.4s, %w[wb]\n"
            "1:\n"
            "ldp   q0, q1, [%[v]], #32\n"
            "ldp   q2, q3, [%[o]]\n"
            "fmla  v2.4s, v0.4s, v6.4s\n"
            "fmla  v3.4s, v1.4s, v6.4s\n"
            "stp   q2, q3, [%[o]], #32\n"
            "subs  %w[ch], %w[ch], #1\n"
            "b.ne  1b\n"
            : [o] "+r" (o), [v] "+r" (v), [ch] "+r" (ch8)
            : [wb] "r" (wb)
            : "v0", "v1", "v2", "v3", "v6", "cc", "memory"
        );
    }
    for (uint32_t i = 0; i < rem; i++) o[i] += w * v[i];
}

static float expSubMaxNeon(float *p, uint32_t n, float maxS) {
    static const float kExp[11] = {
        1.44269504089f, 0.69314718056f, 0.5f, -88.0f, 88.0f,
        1.0f, 0.5f, 0.16666667f, 0.041666668f, 0.0083333338f, 0.0013888889f
    };
    const float *kc = kExp;
    uint32_t ch4 = n >> 2, rem = n & 3u, maxB, sumB = 0;
    memcpy(&maxB, &maxS, 4);
    float *cur = p;
    if (ch4) {
        __asm__ volatile(
            "dup    v16.4s, %w[mx]\n"
            "ld1r   {v17.4s}, [%[kc]], #4\n"
            "ld1r   {v18.4s}, [%[kc]], #4\n"
            "ld1r   {v19.4s}, [%[kc]], #4\n"
            "ld1r   {v20.4s}, [%[kc]], #4\n"
            "ld1r   {v21.4s}, [%[kc]], #4\n"
            "ld1r   {v22.4s}, [%[kc]], #4\n"
            "ld1r   {v23.4s}, [%[kc]], #4\n"
            "ld1r   {v24.4s}, [%[kc]], #4\n"
            "ld1r   {v25.4s}, [%[kc]], #4\n"
            "ld1r   {v26.4s}, [%[kc]], #4\n"
            "ld1r   {v27.4s}, [%[kc]], #4\n"
            "movi   v28.4s, #127\n"
            "movi   v7.4s, #0\n"
            "1:\n"
            "ldr    q0, [%[p]]\n"
            "fsub   v0.4s, v0.4s, v16.4s\n"
            "fmax   v0.4s, v0.4s, v20.4s\n"
            "fmin   v0.4s, v0.4s, v21.4s\n"
            "mov    v1.16b, v19.16b\n"
            "fmla   v1.4s, v0.4s, v17.4s\n"
            "frintm v1.4s, v1.4s\n"
            "fcvtzs v2.4s, v1.4s\n"
            "mov    v3.16b, v0.16b\n"
            "fmls   v3.4s, v1.4s, v18.4s\n"
            "mov    v4.16b, v26.16b\n"
            "fmla   v4.4s, v3.4s, v27.4s\n"
            "mov    v5.16b, v25.16b\n"
            "fmla   v5.4s, v3.4s, v4.4s\n"
            "mov    v4.16b, v24.16b\n"
            "fmla   v4.4s, v3.4s, v5.4s\n"
            "mov    v5.16b, v23.16b\n"
            "fmla   v5.4s, v3.4s, v4.4s\n"
            "mov    v4.16b, v22.16b\n"
            "fmla   v4.4s, v3.4s, v5.4s\n"
            "mov    v5.16b, v22.16b\n"
            "fmla   v5.4s, v3.4s, v4.4s\n"
            "add    v2.4s, v2.4s, v28.4s\n"
            "shl    v2.4s, v2.4s, #23\n"
            "fmul   v5.4s, v5.4s, v2.4s\n"
            "str    q5, [%[p]], #16\n"
            "fadd   v7.4s, v7.4s, v5.4s\n"
            "subs   %w[ch], %w[ch], #1\n"
            "b.ne   1b\n"
            "faddp  v7.4s, v7.4s, v7.4s\n"
            "faddp  s7, v7.2s\n"
            "fmov   %w[sb], s7\n"
            : [p] "+r" (cur), [kc] "+r" (kc), [ch] "+r" (ch4), [sb] "=r" (sumB)
            : [mx] "r" (maxB)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "cc", "memory"
        );
    }
    float sum;
    memcpy(&sum, &sumB, 4);
    for (uint32_t i = 0; i < rem; i++) {
        float ev = mExpf(cur[i] - maxS);
        cur[i] = ev;
        sum += ev;
    }
    return sum;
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
    if (!n->lib) { const char *de = dlerror(); P("dlopen adapter fail %s\n", de ? de : "?"); return -1; }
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
    if (!r->lib) { const char *de = dlerror(); P("dlopen runtime fail %s\n", de ? de : "?"); return -1; }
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
    if (err) {
        r.release(rt);
        size_t rSz = 0;
        uint8_t *dlaRaw = readFile(dlaPath, &rSz);
        NeuronApi n;
        if (!dlaRaw || rSz < 16 || *(uint32_t *)dlaRaw != 0x00033cedu || neuronLoad(&n) || !n.mRestore) {
            P("rtLoad err=%d\n", err); free(dlaRaw); return 1;
        }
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
    free(inBuf); free(outBuf);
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

typedef struct {
    uint32_t numExperts;
    uint32_t expertsPerTok;
    uint32_t moeInter;
    uint32_t sharedInter;
    uint32_t moeFlags;
    uint32_t pad0;
    uint64_t expertTableOff;
    uint64_t expertBlobOff;
} ChopExtHeader;

typedef struct { uint64_t off, size; } ExpertLoc;
typedef struct { float scale; int32_t zp; } QParam;
typedef struct { const void *w; const float *scales; const __fp16 *q4Scales; uint32_t rows, cols; } MatRef;
typedef struct {
    const float *inNorm, *postNorm, *postAttnSubNorm, *postFfnSubNorm, *qNorm, *kNorm, *qkvBias;
    const QParam *qp;
    uint32_t isMoe;
    const float *router;
    const float *sharedGate;
    MatRef wq, wk, wv, wo, wg, wu, wd, swg, swu, swd;
} LayerRef;

typedef struct {
    int fd; void *base; size_t size, mapSize; ChopHeader h; ChopExtHeader ext; uint64_t modelHash;
    const uint32_t *byteIds; uint32_t nMerges;
    const uint16_t *tokLen; const char **tokStr; const uint32_t *merges;
    const __fp16 *embed; MatRef embedQ4;
    const float *finalNorm; const QParam *lmQp;
    LayerRef *layers; MatRef lmHead;
    const ExpertLoc *expertTable;
    uint32_t moeLayerCount;
    int8_t *tiedQ; float *tiedS;
} ChopModel;

static void parseMatAt(const uint8_t *base, size_t *off, MatRef *mat,
                       uint32_t rows, uint32_t cols, uint32_t dtype) {
    mat->rows = rows;
    mat->cols = cols;
    mat->w = base + *off;
    mat->scales = 0;
    mat->q4Scales = 0;
    if (dtype == 0) {
        *off = align64(*off + (size_t)rows * cols * sizeof(__fp16));
    } else if (dtype == 1) {
        *off = align64(*off + (size_t)rows * cols);
        mat->scales = (const float *)(base + *off);
        *off = align64(*off + (size_t)rows * sizeof(float));
    } else {
        uint32_t nb = (cols + 31u) >> 5;
        *off = align64(*off + (size_t)rows * nb * 16u);
        mat->q4Scales = (const __fp16 *)(base + *off);
        *off = align64(*off + (size_t)rows * nb * sizeof(__fp16));
    }
}

static void chopFree(ChopModel *m) {
    free(m->tokStr); free(m->layers); free(m->tiedQ); free(m->tiedS);
    if (m->base && m->base != (void *)(-1)) munmap(m->base, m->mapSize);
    if (m->fd >= 0) close(m->fd);
}

static int chopLoad(ChopModel *m, const char *path) {
    memset(m, 0, sizeof(*m));
    m->fd = open(path, flagRdOnly);
    if (m->fd < 0) { P("open fail %s\n", path); return -1; }
    int64_t fsz = lseek(m->fd, 0, seekEnd);
    if (fsz < (int64_t)sizeof(ChopHeader)) { close(m->fd); return -1; }
    m->size = (size_t)fsz;
    if (preadAll(m->fd, &m->h, sizeof(ChopHeader), 0) != 0) { close(m->fd); return -1; }

    int isV2 = 0;
    if (memcmp(m->h.magic, "CHOP0001", 8) == 0 && m->h.version == 1) {
        isV2 = 0;
    } else if (memcmp(m->h.magic, "CHOP0002", 8) == 0 && m->h.version == 2) {
        isV2 = 1;
        if (m->size < sizeof(ChopHeader) + sizeof(ChopExtHeader) ||
            preadAll(m->fd, &m->ext, sizeof(ChopExtHeader), (int64_t)sizeof(ChopHeader)) != 0) {
            P("bad chop ext\n"); close(m->fd); return -1;
        }
    } else {
        P("bad chop hdr\n"); close(m->fd); return -1;
    }

    m->mapSize = m->size;
    if (isV2 && m->ext.numExperts > 0 && m->ext.expertBlobOff > 0 && m->ext.expertBlobOff <= m->size) {
        m->mapSize = (size_t)m->ext.expertBlobOff;
    }
    m->base = mmap(0, m->mapSize, protRead, mapShared, m->fd, 0);
    if (m->base == (void *)(-1)) { P("mmap fail\n"); close(m->fd); return -1; }

    const uint8_t *p = (const uint8_t *)m->base;
    m->modelHash = fnv1a64(&m->h, sizeof(ChopHeader), 14695981039346656037ULL);
    m->modelHash = fnv1a64(&m->size, sizeof(m->size), m->modelHash);
    if (m->mapSize > 4096) m->modelHash = fnv1a64(p + m->mapSize - 4096, 4096, m->modelHash);

    size_t off = isV2 ? align64(sizeof(ChopHeader) + sizeof(ChopExtHeader)) : align64(sizeof(ChopHeader));
    uint32_t v = m->h.vocabSize, h = m->h.hiddenSize, inter = m->h.intermediate;
    uint32_t qd = m->h.numHeads * m->h.headDim, kvd = m->h.numKvHeads * m->h.headDim;
    uint32_t dt = m->h.dtype;
    int isI8 = (dt == 1);

    m->byteIds = (const uint32_t *)(p + off); off += 256 * sizeof(uint32_t);
    m->nMerges = *(const uint32_t *)(p + off); off += sizeof(uint32_t);
    m->tokLen = (const uint16_t *)(p + off); off += (size_t)v * sizeof(uint16_t);
    m->tokStr = (const char **)xmalloc((size_t)v * sizeof(const char *), "tokStr");
    for (uint32_t i = 0; i < v; i++) { m->tokStr[i] = (const char *)(p + off); off += m->tokLen[i]; }
    off = align64(off);
    m->merges = (const uint32_t *)(p + off);
    off = align64(off + (size_t)m->nMerges * 3 * sizeof(uint32_t));
    if (isV2 && (m->ext.moeFlags & 4)) {
        parseMatAt(p, &off, &m->embedQ4, v, h, 2);
    } else {
        m->embed = (const __fp16 *)(p + off);
        off = align64(off + (size_t)v * h * sizeof(__fp16));
    }
    m->finalNorm = (const float *)(p + off); off = align64(off + (size_t)h * sizeof(float));
    if (isI8) { m->lmQp = (const QParam *)(p + off); off = align64(off + 2 * sizeof(QParam)); }

    m->layers = (LayerRef *)xcalloc(m->h.numLayers, sizeof(LayerRef), "layers");
    for (uint32_t l = 0; l < m->h.numLayers; l++) {
        LayerRef *lr = &m->layers[l];
        lr->inNorm = (const float *)(p + off);   off = align64(off + (size_t)h * sizeof(float));
        lr->postNorm = (const float *)(p + off); off = align64(off + (size_t)h * sizeof(float));
        if (m->h.flags & 32) {
            lr->postAttnSubNorm = (const float *)(p + off); off = align64(off + (size_t)h * sizeof(float));
            lr->postFfnSubNorm = (const float *)(p + off);  off = align64(off + (size_t)h * sizeof(float));
        }
        if (m->h.flags & 4) {
            size_t qnCnt = (m->h.flags & 128) ? qd : m->h.headDim;
            size_t knCnt = (m->h.flags & 128) ? kvd : m->h.headDim;
            lr->qNorm = (const float *)(p + off); off = align64(off + qnCnt * sizeof(float));
            lr->kNorm = (const float *)(p + off); off = align64(off + knCnt * sizeof(float));
        }
        if (m->h.flags & 2) { lr->qkvBias = (const float *)(p + off); off = align64(off + (size_t)(qd + 2 * kvd) * sizeof(float)); }
        if (isI8) { lr->qp = (const QParam *)(p + off); off = align64(off + 12 * sizeof(QParam)); }
        parseMatAt(p, &off, &lr->wq, qd, h, dt);
        parseMatAt(p, &off, &lr->wk, kvd, h, dt);
        parseMatAt(p, &off, &lr->wv, kvd, h, dt);
        parseMatAt(p, &off, &lr->wo, h, qd, dt);
        if (m->ext.numExperts == 0) {
            parseMatAt(p, &off, &lr->wg, inter, h, dt);
            parseMatAt(p, &off, &lr->wu, inter, h, dt);
            parseMatAt(p, &off, &lr->wd, h, inter, dt);
        } else {
            lr->isMoe = *(const uint32_t *)(p + off);
            off = align64(off + sizeof(uint32_t));
            if (!lr->isMoe) {
                parseMatAt(p, &off, &lr->wg, inter, h, dt);
                parseMatAt(p, &off, &lr->wu, inter, h, dt);
                parseMatAt(p, &off, &lr->wd, h, inter, dt);
            } else {
                m->moeLayerCount++;
                lr->router = (const float *)(p + off);
                off = align64(off + (size_t)m->ext.numExperts * h * sizeof(float));
                if (m->ext.sharedInter > 0) {
                    if (m->ext.moeFlags & 2) {
                        lr->sharedGate = (const float *)(p + off);
                        off = align64(off + (size_t)h * sizeof(float));
                    }
                    parseMatAt(p, &off, &lr->swg, m->ext.sharedInter, h, dt);
                    parseMatAt(p, &off, &lr->swu, m->ext.sharedInter, h, dt);
                    parseMatAt(p, &off, &lr->swd, h, m->ext.sharedInter, dt);
                }
            }
        }
    }

    if (!(m->h.flags & 1)) {
        parseMatAt(p, &off, &m->lmHead, v, h, dt);
    } else if (dt == 2 && (m->ext.moeFlags & 4)) {
        m->lmHead = m->embedQ4;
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

    if (m->ext.numExperts > 0) {
        if (m->ext.expertTableOff + (size_t)m->h.numLayers * m->ext.numExperts * sizeof(ExpertLoc) > m->mapSize) {
            P("bad exp tbl\n"); chopFree(m); return -1;
        }
        m->expertTable = (const ExpertLoc *)(p + m->ext.expertTableOff);
    }
    return 0;
}

static inline uint32_t bpeHash(uint32_t a, uint32_t b, uint32_t mask) {
    uint64_t k = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)((k * 11400714819323198485ULL) >> 32) & mask;
}

static uint32_t bpeLookup(const ChopModel *m, const uint32_t *ht, uint32_t mask, uint32_t a, uint32_t b) {
    uint32_t idx = bpeHash(a, b, mask);
    for (;;) {
        uint32_t v = ht[idx];
        if (v == 0) return 0xFFFFFFFFu;
        uint32_t r = v - 1u;
        if (m->merges[r * 3] == a && m->merges[r * 3 + 1] == b) return r;
        idx = (idx + 1u) & mask;
    }
}

static void bpeMergeSpan(const ChopModel *m, const uint32_t *ht, uint32_t mask,
                         uint32_t *out, int start, int *nPtr) {
    int n = *nPtr;
    while (n - start >= 2 && ht) {
        uint32_t bestRank = 0xFFFFFFFFu, bestOut = 0; int bestPos = -1;
        for (int i = start; i < n - 1; i++) {
            uint32_t r = bpeLookup(m, ht, mask, out[i], out[i + 1]);
            if (r < bestRank) {
                bestRank = r;
                bestPos = i;
                bestOut = m->merges[r * 3 + 2];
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
    uint32_t *ht = 0;
    uint32_t mask = 0;
    if (m->nMerges > 0) {
        uint32_t cap = 16;
        while (cap < m->nMerges * 2u) cap <<= 1;
        ht = (uint32_t *)xcalloc(cap, sizeof(uint32_t), "bpeHt");
        mask = cap - 1u;
        for (uint32_t r = 0; r < m->nMerges; r++) {
            uint32_t a = m->merges[r * 3], b = m->merges[r * 3 + 1];
            uint32_t idx = bpeHash(a, b, mask);
            int dup = 0;
            while (ht[idx] != 0) {
                uint32_t er = ht[idx] - 1u;
                if (m->merges[er * 3] == a && m->merges[er * 3 + 1] == b) { dup = 1; break; }
                idx = (idx + 1u) & mask;
            }
            if (!dup) ht[idx] = r + 1u;
        }
    }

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
            if (bestT >= 0) { bpeMergeSpan(m, ht, mask, out, seg, &n); if (n < maxOut) out[n++] = (uint32_t)bestT; seg = n; s += bestL; continue; }
        }
        out[n++] = m->byteIds[*s++];
    }
    bpeMergeSpan(m, ht, mask, out, seg, &n);
    free(ht);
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

static float quantI8Vec(int8_t *qx, const float *x, uint32_t cols) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < cols; i++) {
        float a = mFabsf(x[i]);
        if (a > mx) mx = a;
    }
    if (mx < 1e-12f) {
        memset(qx, 0, cols);
        return 0.0f;
    }
    float xsc = mx / 127.0f, inv = 1.0f / xsc;
    for (uint32_t i = 0; i < cols; i++) {
        int32_t q = mRoundi(x[i] * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        qx[i] = (int8_t)q;
    }
    return xsc;
}

static void quantQ8Blocks(int8_t *qx, float *xsc, const float *x, uint32_t cols) {
    uint32_t nb = (cols + 31u) >> 5;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b << 5;
        uint32_t cnt = (base + 32u <= cols) ? 32u : (cols - base);
        float mx = 0.0f;
        for (uint32_t i = 0; i < cnt; i++) {
            float a = mFabsf(x[base + i]);
            if (a > mx) mx = a;
        }
        if (mx < 1e-12f) {
            xsc[b] = 0.0f;
            memset(qx + base, 0, 32);
            continue;
        }
        float sc = mx / 127.0f, inv = 1.0f / sc;
        xsc[b] = sc;
        for (uint32_t i = 0; i < cnt; i++) {
            int32_t q = mRoundi(x[base + i] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            qx[base + i] = (int8_t)q;
        }
        for (uint32_t i = cnt; i < 32u; i++) qx[base + i] = 0;
    }
}

static inline float actMulOne(float g, float u, uint32_t flags) {
    if (flags & 8) {
        float t = 0.7978845608f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + mTanhf(t)) * u;
    }
    return (g / (1.0f + mExpf(-g))) * u;
}

typedef struct {
    float *out;
    const MatRef *mat;
} MvSeg;

typedef struct {
    MvSeg segs[3];
    uint32_t nSegs;
    const float *x;
    const int8_t *qx;
    const float *xsc;
    float i8Scale;
    uint32_t dtype;
} MvMultiJob;

static void mvMatSlice(float *out, const MatRef *mat, uint32_t r0, uint32_t r1,
                       const float *x, const int8_t *qx, const float *xsc,
                       float i8Scale, uint32_t dtype) {
    uint32_t cols = mat->cols;
    if (dtype == 2) {
        uint32_t nb = (cols + 31u) >> 5;
        size_t rb = (size_t)nb * 16u;
        const uint8_t *wb = (const uint8_t *)mat->w + (size_t)r0 * rb;
        const __fp16 *ws = mat->q4Scales + (size_t)r0 * nb;
        uint32_t r = r0;
        for (; r + 1 < r1; r += 2, wb += rb * 2, ws += nb * 2) {
            dotQ4Q8Sdot2(wb, ws, wb + rb, ws + nb, qx, xsc, nb, &out[r], &out[r + 1]);
        }
        if (r < r1) {
            out[r] = dotQ4Q8Sdot(wb, ws, qx, xsc, nb);
        }
    } else if (dtype == 1) {
        const int8_t *wb = (const int8_t *)mat->w + (size_t)r0 * cols;
        const float *sc = mat->scales;
        uint32_t r = r0;
        for (; r + 1 < r1; r += 2, wb += (size_t)cols * 2) {
            int32_t d0, d1;
            dotI8Sdot2(wb, wb + cols, qx, cols, &d0, &d1);
            out[r]     = (float)d0 * i8Scale * sc[r];
            out[r + 1] = (float)d1 * i8Scale * sc[r + 1];
        }
        if (r < r1) {
            out[r] = (float)dotI8Sdot(wb, qx, cols) * i8Scale * sc[r];
        }
    } else {
        const __fp16 *wb = (const __fp16 *)mat->w + (size_t)r0 * cols;
        for (uint32_t r = r0; r < r1; r++, wb += cols) {
            out[r] = dotF32F16Neon(x, wb, cols);
        }
    }
}

static void mvMultiWorker(void *ctx, uint32_t tid, uint32_t nt) {
    const MvMultiJob *j = (const MvMultiJob *)ctx;
    for (uint32_t s = 0; s < j->nSegs; s++) {
        uint32_t rows = j->segs[s].mat->rows;
        uint32_t pairs = (rows + 1u) >> 1;
        uint32_t r0 = (uint32_t)(((uint64_t)pairs * tid) / nt) << 1;
        uint32_t r1 = (uint32_t)(((uint64_t)pairs * (tid + 1u)) / nt) << 1;
        if (r0 >= rows) continue;
        if (r1 > rows) r1 = rows;
        mvMatSlice(j->segs[s].out, j->segs[s].mat, r0, r1, j->x, j->qx, j->xsc, j->i8Scale, j->dtype);
    }
}

typedef struct {
    float *out;
    const MatRef *wg;
    const MatRef *wu;
    const float *x;
    const int8_t *qx;
    const float *xsc;
    float i8Scale;
    uint32_t dtype;
    uint32_t flags;
} FfnGuJob;

static void ffnGuWorker(void *ctx, uint32_t tid, uint32_t nt) {
    const FfnGuJob *j = (const FfnGuJob *)ctx;
    uint32_t rows = j->wg->rows, cols = j->wg->cols;
    uint32_t pairs = (rows + 1u) >> 1;
    uint32_t r0 = (uint32_t)(((uint64_t)pairs * tid) / nt) << 1;
    uint32_t r1 = (uint32_t)(((uint64_t)pairs * (tid + 1u)) / nt) << 1;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;
    if (j->dtype == 2) {
        uint32_t nb = (cols + 31u) >> 5;
        size_t rb = (size_t)nb * 16u;
        const uint8_t *gwb = (const uint8_t *)j->wg->w + (size_t)r0 * rb;
        const __fp16 *gws = j->wg->q4Scales + (size_t)r0 * nb;
        const uint8_t *uwb = (const uint8_t *)j->wu->w + (size_t)r0 * rb;
        const __fp16 *uws = j->wu->q4Scales + (size_t)r0 * nb;
        uint32_t r = r0;
        for (; r + 1 < r1; r += 2, gwb += rb * 2, gws += nb * 2, uwb += rb * 2, uws += nb * 2) {
            float g0, g1, u0, u1;
            dotQ4Q8Sdot2(gwb, gws, gwb + rb, gws + nb, j->qx, j->xsc, nb, &g0, &g1);
            dotQ4Q8Sdot2(uwb, uws, uwb + rb, uws + nb, j->qx, j->xsc, nb, &u0, &u1);
            j->out[r]     = actMulOne(g0, u0, j->flags);
            j->out[r + 1] = actMulOne(g1, u1, j->flags);
        }
        if (r < r1) {
            float g0 = dotQ4Q8Sdot(gwb, gws, j->qx, j->xsc, nb);
            float u0 = dotQ4Q8Sdot(uwb, uws, j->qx, j->xsc, nb);
            j->out[r] = actMulOne(g0, u0, j->flags);
        }
    } else if (j->dtype == 1) {
        const int8_t *gwb = (const int8_t *)j->wg->w + (size_t)r0 * cols;
        const int8_t *uwb = (const int8_t *)j->wu->w + (size_t)r0 * cols;
        const float *gsc = j->wg->scales;
        const float *usc = j->wu->scales;
        float xsc = j->i8Scale;
        uint32_t r = r0;
        for (; r + 1 < r1; r += 2, gwb += (size_t)cols * 2, uwb += (size_t)cols * 2) {
            int32_t dg0, dg1, du0, du1;
            dotI8Sdot2(gwb, gwb + cols, j->qx, cols, &dg0, &dg1);
            dotI8Sdot2(uwb, uwb + cols, j->qx, cols, &du0, &du1);
            j->out[r]     = actMulOne((float)dg0 * xsc * gsc[r], (float)du0 * xsc * usc[r], j->flags);
            j->out[r + 1] = actMulOne((float)dg1 * xsc * gsc[r + 1], (float)du1 * xsc * usc[r + 1], j->flags);
        }
        if (r < r1) {
            float g0 = (float)dotI8Sdot(gwb, j->qx, cols) * xsc * gsc[r];
            float u0 = (float)dotI8Sdot(uwb, j->qx, cols) * xsc * usc[r];
            j->out[r] = actMulOne(g0, u0, j->flags);
        }
    } else {
        const __fp16 *gwb = (const __fp16 *)j->wg->w + (size_t)r0 * cols;
        const __fp16 *uwb = (const __fp16 *)j->wu->w + (size_t)r0 * cols;
        for (uint32_t r = r0; r < r1; r++, gwb += cols, uwb += cols) {
            float g0 = dotF32F16Neon(j->x, gwb, cols);
            float u0 = dotF32F16Neon(j->x, uwb, cols);
            j->out[r] = actMulOne(g0, u0, j->flags);
        }
    }
}

static float prepInput(uint32_t dtype, const float *x, uint32_t cols, int8_t *qx, float *xsc) {
    if (dtype == 2) { quantQ8Blocks(qx, xsc, x, cols); return 1.0f; }
    if (dtype == 1) return quantI8Vec(qx, x, cols);
    return 1.0f;
}

static void matvecRunPrepped(float *out, const MatRef *mat, const float *x,
                             int8_t *qx, float *xsc, float i8Scale, uint32_t dtype) {
    if (dtype == 1 && i8Scale == 0.0f) { memset(out, 0, (size_t)mat->rows * sizeof(float)); return; }
    MvMultiJob j = { {{ out, mat }}, 1, x, qx, xsc, i8Scale, dtype };
    if (mat->rows >= 64 && (uint64_t)mat->rows * mat->cols >= 262144ULL && gPool.nThreads > 1) poolRun(mvMultiWorker, &j);
    else mvMultiWorker(&j, 0, 1);
}

static void matvecRun(float *out, const MatRef *mat, const float *x,
                      int8_t *qx, float *xsc, uint32_t dtype) {
    float i8s = prepInput(dtype, x, mat->cols, qx, xsc);
    matvecRunPrepped(out, mat, x, qx, xsc, i8s, dtype);
}

static void ffnGuRunPrepped(float *out, const MatRef *wg, const MatRef *wu, const float *x,
                            int8_t *qx, float *xsc, float i8Scale, uint32_t dtype, uint32_t flags) {
    if (dtype == 1 && i8Scale == 0.0f) { memset(out, 0, (size_t)wg->rows * sizeof(float)); return; }
    FfnGuJob j = { out, wg, wu, x, qx, xsc, i8Scale, dtype, flags };
    if (wg->rows >= 64 && (uint64_t)wg->rows * wg->cols >= 131072ULL && gPool.nThreads > 1) poolRun(ffnGuWorker, &j);
    else ffnGuWorker(&j, 0, 1);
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
    int32_t key;
    uint64_t lastUsed;
    uint8_t *buf;
    MatRef wg, wu, wd;
} ExpertSlot;

typedef struct {
    uint32_t nSlots;
    size_t slotBytes;
    uint8_t *arenaRaw;
    uint8_t *arena;
    ExpertSlot *slots;
    int32_t *map;
    uint32_t totalKeys;
    uint64_t tick;
} ExpertCache;

typedef struct {
    const ChopModel *m; int useMdla; NeuronApi napi; const char *cacheDir;
    uint32_t maxSlots; LayerSlot *slots; uint64_t tick;
    uint32_t nLmChunks, *lmRows; SubGraph *lmSgs;
    __fp16 *kCache, *vCache;
    float *x, *xn, *q, *k, *v, *attnOut, *oOut, *gate, *down, *expOut, *scores, *logits;
    float *attnPart, *attnMax, *attnSum, *attnKvScratch;
    float *rLogits, *rProbs;
    void *ioIn, *ioOut0, *ioOut1, *ioOut2;
    int8_t *qx;
    float *xsc;
    float *ropeCos, *ropeSin, *ropeCos2, *ropeSin2;
    ExpertCache ec;
} Engine;

static int expertCacheInit(ExpertCache *ec, const ChopModel *m, uint32_t cacheMb) {
    memset(ec, 0, sizeof(*ec));
    if (m->ext.numExperts == 0 || m->moeLayerCount == 0) return 0;
    uint32_t totalKeys = m->h.numLayers * m->ext.numExperts;
    size_t maxSz = 0;
    uint32_t validCnt = 0;
    for (uint32_t i = 0; i < totalKeys; i++) {
        if (m->expertTable[i].size > 0) {
            validCnt++;
            if (m->expertTable[i].size > maxSz) maxSz = (size_t)m->expertTable[i].size;
        }
    }
    if (maxSz == 0 || validCnt == 0) return 0;
    ec->slotBytes = align64(maxSz);
    size_t budget = (size_t)cacheMb * 1048576u;
    uint32_t ns = (budget >= ec->slotBytes) ? (uint32_t)(budget / ec->slotBytes) : 1u;
    if (ns < 1u) ns = 1u;
    if (ns > validCnt) ns = validCnt;
    ec->nSlots = ns;
    ec->totalKeys = totalKeys;
    ec->arenaRaw = (uint8_t *)xmalloc((size_t)ns * ec->slotBytes + 63u, "expArena");
    ec->arena = (uint8_t *)align64((size_t)ec->arenaRaw);
    ec->slots = (ExpertSlot *)xcalloc(ns, sizeof(ExpertSlot), "expSlots");
    ec->map = (int32_t *)xmalloc((size_t)totalKeys * sizeof(int32_t), "expMap");
    for (uint32_t i = 0; i < totalKeys; i++) ec->map[i] = -1;
    for (uint32_t i = 0; i < ns; i++) {
        ec->slots[i].key = -1;
        ec->slots[i].buf = ec->arena + (size_t)i * ec->slotBytes;
    }
    return 0;
}

static ExpertSlot *expertGet(Engine *e, uint32_t l, uint32_t ei) {
    ExpertCache *ec = &e->ec;
    const ChopModel *m = e->m;
    uint32_t key = l * m->ext.numExperts + ei;
    int32_t hit = ec->map[key];
    if (hit >= 0) {
        gProf.expHit++;
        ec->slots[hit].lastUsed = ++ec->tick;
        return &ec->slots[hit];
    }
    gProf.expMiss++;
    uint32_t vic = 0;
    for (uint32_t i = 1; i < ec->nSlots; i++) {
        if (ec->slots[i].lastUsed < ec->slots[vic].lastUsed) vic = i;
    }
    ExpertSlot *s = &ec->slots[vic];
    if (s->key >= 0) ec->map[s->key] = -1;
    ExpertLoc loc = m->expertTable[key];
    double t0 = nowMs();
    if (loc.size == 0 || loc.size > ec->slotBytes ||
        preadAll(m->fd, s->buf, (size_t)loc.size, (int64_t)loc.off) != 0) {
        P("pread exp L%u E%u fail fd=%d off=%llu sz=%llu slot=%zu file=%zu errno=%d\n", l, ei, m->fd, (unsigned long long)loc.off, (unsigned long long)loc.size, ec->slotBytes, m->size, *__errno());
        exit(1);
    }
    posix_fadvise(m->fd, (int64_t)loc.off, (int64_t)loc.size, fadvDontNeed);
    gProf.ioMs += nowMs() - t0;
    size_t off = 0;
    uint32_t hs = m->h.hiddenSize, mi = m->ext.moeInter, dt = m->h.dtype;
    parseMatAt(s->buf, &off, &s->wg, mi, hs, dt);
    parseMatAt(s->buf, &off, &s->wu, mi, hs, dt);
    parseMatAt(s->buf, &off, &s->wd, hs, mi, dt);
    s->key = (int32_t)key;
    s->lastUsed = ++ec->tick;
    ec->map[key] = (int32_t)vic;
    return s;
}

static int engineInit(Engine *e, const ChopModel *m, int useMdla, uint32_t maxSlots, const char *cacheDir) {
    memset(e, 0, sizeof(*e));
    e->m = m; e->useMdla = useMdla; e->cacheDir = cacheDir;
    const ChopHeader *h = &m->h;
    uint32_t qd = h->numHeads * h->headDim, kvd = h->numKvHeads * h->headDim;
    uint32_t ffnMax = h->intermediate;
    if (m->ext.moeInter > ffnMax) ffnMax = m->ext.moeInter;
    if (m->ext.sharedInter > ffnMax) ffnMax = m->ext.sharedInter;
    uint32_t nt = gPool.nThreads ? gPool.nThreads : 1u;
    uint32_t kvRep = h->numHeads / h->numKvHeads;
    uint32_t scStride = (h->maxSeqLen + nt - 1u) / nt + 1u;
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
    e->gate    = (float *)xcalloc(ffnMax, sizeof(float), "gate");
    e->down    = (float *)xcalloc(h->hiddenSize, sizeof(float), "down");
    e->expOut  = (float *)xcalloc(h->hiddenSize, sizeof(float), "expOut");
    e->scores        = (float *)xcalloc((size_t)nt * kvRep * scStride, sizeof(float), "scores");
    e->attnPart      = (float *)xcalloc((size_t)nt * qd, sizeof(float), "attnPart");
    e->attnMax       = (float *)xcalloc((size_t)nt * h->numHeads, sizeof(float), "attnMax");
    e->attnSum       = (float *)xcalloc((size_t)nt * h->numHeads, sizeof(float), "attnSum");
    e->attnKvScratch = (float *)xcalloc((size_t)nt * h->headDim, sizeof(float), "attnKv");
    e->logits  = (float *)xcalloc(h->vocabSize, sizeof(float), "logits");
    if (m->ext.numExperts > 0) {
        e->rLogits = (float *)xcalloc(m->ext.numExperts, sizeof(float), "rLogits");
        e->rProbs  = (float *)xcalloc(m->ext.numExperts, sizeof(float), "rProbs");
        expertCacheInit(&e->ec, m, gExpertCacheMb);
    }

    size_t maxd = h->vocabSize;
    if (qd > maxd) maxd = qd;
    if (h->hiddenSize > maxd) maxd = h->hiddenSize;
    if (ffnMax > maxd) maxd = ffnMax;
    size_t maxdPad = align64(maxd + 32u);
    e->ioIn   = xcalloc(maxd, sizeof(__fp16), "ioIn");
    e->ioOut0 = xcalloc(maxd, sizeof(__fp16), "ioOut0");
    e->ioOut1 = xcalloc(kvd, sizeof(__fp16), "ioOut1");
    e->ioOut2 = xcalloc(kvd, sizeof(__fp16), "ioOut2");
    e->qx     = (int8_t *)xcalloc(maxdPad, 1, "qx");
    e->xsc    = (float *)xcalloc(maxdPad >> 5, sizeof(float), "xsc");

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

    if (useMdla && (h->dtype == 2 || m->ext.numExperts > 0)) {
        P("mdla skip q4/moe\n");
        e->useMdla = 0;
        return 0;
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

static void engineFree(Engine *e) {
    if (e->slots) {
        for (uint32_t i = 0; i < e->maxSlots; i++) {
            if (e->slots[i].layerIdx >= 0) {
                sgFree(&e->napi, &e->slots[i].qkv);
                sgFree(&e->napi, &e->slots[i].o);
                sgFree(&e->napi, &e->slots[i].ffn);
            }
        }
        free(e->slots);
    }
    if (e->lmSgs) {
        for (uint32_t c = 0; c < e->nLmChunks; c++) sgFree(&e->napi, &e->lmSgs[c]);
        free(e->lmSgs);
    }
    free(e->lmRows);
    free(e->kCache); free(e->vCache);
    free(e->x); free(e->xn); free(e->q); free(e->k); free(e->v);
    free(e->attnOut); free(e->oOut); free(e->gate); free(e->down); free(e->expOut);
    free(e->scores); free(e->attnPart); free(e->attnMax); free(e->attnSum); free(e->attnKvScratch); free(e->logits); free(e->rLogits); free(e->rProbs);
    free(e->ioIn); free(e->ioOut0); free(e->ioOut1); free(e->ioOut2);
    free(e->qx); free(e->xsc);
    free(e->ropeCos); free(e->ropeSin); free(e->ropeCos2); free(e->ropeSin2);
    free(e->ec.arenaRaw); free(e->ec.slots); free(e->ec.map);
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

typedef struct {
    Engine *e;
    size_t lbase;
    uint32_t pos, kvd, kvRep, nHeads, nKvHeads, headDim, scStride;
    float attnSc;
} AttnJob;

static void attnWorker(void *ctx, uint32_t tid, uint32_t nt) {
    const AttnJob *j = (const AttnJob *)ctx;
    Engine *e = j->e;
    uint32_t len = j->pos + 1u;
    uint32_t t0 = (uint32_t)(((uint64_t)len * tid) / nt);
    uint32_t t1 = (uint32_t)(((uint64_t)len * (tid + 1u)) / nt);
    uint32_t nHeads = j->nHeads, hd = j->headDim, qd = nHeads * hd;
    if (t0 >= t1) {
        for (uint32_t hi = 0; hi < nHeads; hi++) {
            e->attnMax[(size_t)tid * nHeads + hi] = -1e30f;
            e->attnSum[(size_t)tid * nHeads + hi] = 0.0f;
        }
        return;
    }
    uint32_t chunkLen = t1 - t0;
    uint32_t kvRep = j->kvRep, nKv = j->nKvHeads, kvd = j->kvd;
    float *partBase = (nt == 1u) ? e->attnOut : (e->attnPart + (size_t)tid * qd);
    memset(partBase, 0, (size_t)qd * sizeof(float));
    float *kvBuf = e->attnKvScratch + (size_t)tid * hd;
    float *scBase = e->scores + (size_t)tid * kvRep * j->scStride;
    for (uint32_t kvh = 0; kvh < nKv; kvh++) {
        uint32_t hStart = kvh * kvRep;
        const __fp16 *kb = e->kCache + j->lbase + (size_t)kvh * hd;
        const __fp16 *vb = e->vCache + j->lbase + (size_t)kvh * hd;
        for (uint32_t r0 = 0; r0 < kvRep; r0 += 64u) {
            uint32_t rCnt = kvRep - r0;
            if (rCnt > 64u) rCnt = 64u;
            float lMax[64];
            for (uint32_t r = 0; r < rCnt; r++) lMax[r] = -1e30f;
            for (uint32_t t = t0; t < t1; t++) {
                f16ToF32Neon(kvBuf, kb + (size_t)t * kvd, hd);
                uint32_t dt = t - t0;
                for (uint32_t r = 0; r < rCnt; r++) {
                    float dot = dotF32F32Neon(e->q + (size_t)(hStart + r0 + r) * hd, kvBuf, hd) * j->attnSc;
                    scBase[(size_t)r * chunkLen + dt] = dot;
                    if (dot > lMax[r]) lMax[r] = dot;
                }
            }
            for (uint32_t r = 0; r < rCnt; r++) {
                float s = expSubMaxNeon(scBase + (size_t)r * chunkLen, chunkLen, lMax[r]);
                uint32_t hi = hStart + r0 + r;
                e->attnMax[(size_t)tid * nHeads + hi] = lMax[r];
                e->attnSum[(size_t)tid * nHeads + hi] = s;
            }
            for (uint32_t t = t0; t < t1; t++) {
                f16ToF32Neon(kvBuf, vb + (size_t)t * kvd, hd);
                uint32_t dt = t - t0;
                for (uint32_t r = 0; r < rCnt; r++) {
                    float *oh = partBase + (size_t)(hStart + r0 + r) * hd;
                    axpyF32F32Neon(oh, kvBuf, scBase[(size_t)r * chunkLen + dt], hd);
                }
            }
        }
    }
}

static void attnRun(Engine *e, size_t lbase, uint32_t pos, float attnSc) {
    const ChopHeader *h = &e->m->h;
    uint32_t nHeads = h->numHeads, nKv = h->numKvHeads, hd = h->headDim;
    uint32_t kvd = nKv * hd, kvRep = nHeads / nKv, qd = nHeads * hd;
    uint32_t nt = (pos >= 32u && gPool.nThreads > 1u) ? gPool.nThreads : 1u;
    uint32_t len = pos + 1u;
    uint32_t scStride = (len + nt - 1u) / nt;
    AttnJob aj = { e, lbase, pos, kvd, kvRep, nHeads, nKv, hd, scStride, attnSc };
    if (nt > 1u) {
        poolRun(attnWorker, &aj);
        for (uint32_t hi = 0; hi < nHeads; hi++) {
            float gMax = -1e30f;
            for (uint32_t tid = 0; tid < nt; tid++) {
                if (e->attnSum[(size_t)tid * nHeads + hi] > 0.0f && e->attnMax[(size_t)tid * nHeads + hi] > gMax) {
                    gMax = e->attnMax[(size_t)tid * nHeads + hi];
                }
            }
            float gSum = 0.0f, w[8];
            for (uint32_t tid = 0; tid < nt; tid++) {
                float s = e->attnSum[(size_t)tid * nHeads + hi];
                if (s > 0.0f) {
                    float wt = mExpf(e->attnMax[(size_t)tid * nHeads + hi] - gMax);
                    w[tid] = wt;
                    gSum += s * wt;
                } else {
                    w[tid] = 0.0f;
                }
            }
            float invG = 1.0f / gSum;
            float *oh = e->attnOut + (size_t)hi * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (uint32_t tid = 0; tid < nt; tid++) {
                if (w[tid] > 0.0f) {
                    axpyF32F32Neon(oh, e->attnPart + (size_t)tid * qd + (size_t)hi * hd, w[tid] * invG, hd);
                }
            }
        }
    } else {
        attnWorker(&aj, 0u, 1u);
        for (uint32_t hi = 0; hi < nHeads; hi++) {
            float invS = 1.0f / e->attnSum[hi];
            float *oh = e->attnOut + (size_t)hi * hd;
            for (uint32_t i = 0; i < hd; i++) oh[i] *= invS;
        }
    }
}

static float *forwardToken(Engine *e, uint32_t token, uint32_t pos) {
    const ChopModel *m = e->m; const ChopHeader *h = &m->h;
    uint32_t dt = h->dtype;
    int isI8 = (dt == 1); size_t esz = isI8 ? 1 : 2;
    uint32_t hs = h->hiddenSize, qd = h->numHeads * h->headDim;
    uint32_t kvd = h->numKvHeads * h->headDim;
    float attnSc = 1.0f / mSqrtf((float)h->headDim); QParam z = { 1.0f, 0 };
    uint32_t half = h->headDim / 2;
    float embSc = (h->flags & 16) ? mSqrtf((float)hs) : 1.0f;
    if (m->ext.moeFlags & 4) {
        uint32_t nb = (hs + 31u) >> 5;
        const uint8_t *wb = (const uint8_t *)m->embedQ4.w + (size_t)token * nb * 16u;
        const __fp16 *ws = m->embedQ4.q4Scales + (size_t)token * nb;
        for (uint32_t b = 0; b < nb; b++) {
            float sc = (float)ws[b] * embSc;
            const uint8_t *bp = wb + (size_t)b * 16u;
            for (uint32_t j = 0; j < 16u; j++) {
                uint32_t i0 = (b << 5) + j, i1 = i0 + 16u;
                uint8_t bv = bp[j];
                if (i0 < hs) e->x[i0] = (float)((int)(bv & 0x0Fu) - 8) * sc;
                if (i1 < hs) e->x[i1] = (float)((int)(bv >> 4) - 8) * sc;
            }
        }
    } else {
        const __fp16 *emb = m->embed + (size_t)token * hs;
        for (uint32_t i = 0; i < hs; i++) e->x[i] = (float)emb[i] * embSc;
    }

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
            float i8s = prepInput(dt, e->xn, hs, e->qx, e->xsc);
            if (dt == 1 && i8s == 0.0f) {
                memset(e->q, 0, (size_t)qd * sizeof(float));
                memset(e->k, 0, (size_t)kvd * sizeof(float));
                memset(e->v, 0, (size_t)kvd * sizeof(float));
            } else {
                MvMultiJob qkvJob = {
                    { { e->q, &lr->wq }, { e->k, &lr->wk }, { e->v, &lr->wv } },
                    3, e->xn, e->qx, e->xsc, i8s, dt
                };
                if (gPool.nThreads > 1) poolRun(mvMultiWorker, &qkvJob);
                else mvMultiWorker(&qkvJob, 0, 1);
            }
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
            if (h->flags & 128) {
                rmsNorm(e->q, e->q, lr->qNorm, qd, h->rmsNormEps);
                rmsNorm(e->k, e->k, lr->kNorm, kvd, h->rmsNormEps);
            } else {
                for (uint32_t hh = 0; hh < h->numHeads; hh++) rmsNorm(e->q + hh * h->headDim, e->q + hh * h->headDim, lr->qNorm, h->headDim, h->rmsNormEps);
                for (uint32_t hh = 0; hh < h->numKvHeads; hh++) rmsNorm(e->k + hh * h->headDim, e->k + hh * h->headDim, lr->kNorm, h->headDim, h->rmsNormEps);
            }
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

        attnRun(e, lbase, pos, attnSc);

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
            matvecRun(e->oOut, &lr->wo, e->attnOut, e->qx, e->xsc, dt);
            gProf.o += nowMs() - t0;
        }
        if ((h->flags & 32) && lr->postAttnSubNorm) rmsNorm(e->oOut, e->oOut, lr->postAttnSubNorm, hs, h->rmsNormEps);
        for (uint32_t i = 0; i < hs; i++) e->x[i] += e->oOut[i];

        rmsNorm(e->xn, e->x, lr->postNorm, hs, h->rmsNormEps);
        if (lr->isMoe) {
            double t0 = nowMs();
            uint32_t nExp = m->ext.numExperts, topK = m->ext.expertsPerTok;
            if (topK > 64) topK = 64;
            if (topK > nExp) topK = nExp;
            float maxR = -1e30f;
            for (uint32_t ei = 0; ei < nExp; ei++) {
                float acc = dotF32F32Neon(lr->router + (size_t)ei * hs, e->xn, hs);
                e->rLogits[ei] = acc;
                if (acc > maxR) maxR = acc;
            }
            float pSum = 0.0f;
            for (uint32_t ei = 0; ei < nExp; ei++) {
                float p = mExpf(e->rLogits[ei] - maxR);
                e->rProbs[ei] = p;
                pSum += p;
            }
            float invP = 1.0f / (pSum + 1e-20f);
            for (uint32_t ei = 0; ei < nExp; ei++) e->rProbs[ei] *= invP;

            uint32_t topIdx[64];
            float topW[64];
            for (uint32_t j = 0; j < topK; j++) {
                uint32_t best = 0;
                float bv = -1.0f;
                for (uint32_t ei = 0; ei < nExp; ei++) {
                    if (e->rProbs[ei] > bv) { bv = e->rProbs[ei]; best = ei; }
                }
                topIdx[j] = best;
                topW[j] = bv;
                e->rProbs[best] = -2.0f;
            }
            if ((m->ext.moeFlags & 1) && topK > 1) {
                float wSum = 0.0f;
                for (uint32_t j = 0; j < topK; j++) wSum += topW[j];
                float invW = 1.0f / (wSum + 1e-20f);
                for (uint32_t j = 0; j < topK; j++) topW[j] *= invW;
            }

            float i8sXn = prepInput(dt, e->xn, hs, e->qx, e->xsc);
            memset(e->down, 0, (size_t)hs * sizeof(float));
            for (uint32_t j = 0; j < topK; j++) {
                ExpertSlot *es = expertGet(e, l, topIdx[j]);
                ffnGuRunPrepped(e->gate, &es->wg, &es->wu, e->xn, e->qx, e->xsc, i8sXn, dt, h->flags);
                matvecRun(e->expOut, &es->wd, e->gate, e->qx, e->xsc, dt);
                float ew = topW[j];
                for (uint32_t i = 0; i < hs; i++) e->down[i] += ew * e->expOut[i];
                if (j + 1 < topK || m->ext.sharedInter > 0) i8sXn = prepInput(dt, e->xn, hs, e->qx, e->xsc);
            }
            if (m->ext.sharedInter > 0) {
                ffnGuRunPrepped(e->gate, &lr->swg, &lr->swu, e->xn, e->qx, e->xsc, i8sXn, dt, h->flags);
                matvecRun(e->expOut, &lr->swd, e->gate, e->qx, e->xsc, dt);
                float sw = 1.0f;
                if ((m->ext.moeFlags & 2) && lr->sharedGate) {
                    float gd = dotF32F32Neon(lr->sharedGate, e->xn, hs);
                    sw = 1.0f / (1.0f + mExpf(-gd));
                }
                for (uint32_t i = 0; i < hs; i++) e->down[i] += sw * e->expOut[i];
            }
            gProf.ffn += nowMs() - t0;
        } else if (e->useMdla && (gOffload & 4)) {
            LayerSlot *s = getSlot(e, l);
            packIn(e, e->xn, hs, isI8 ? lr->qp[6] : z);
            e->napi.eSetIn(s->ffn.exec, 0, 0, e->ioIn, (size_t)hs * esz);
            e->napi.eSetOut(s->ffn.exec, 0, 0, e->ioOut0, (size_t)hs * esz);
            double t0 = nowMs(); int err = e->napi.eComp(s->ffn.exec); gProf.ffn += nowMs() - t0;
            if (err) { P("eComp L%u_ffn err=%d\n", l, err); exit(1); }
            unpackOut(e, e->down, e->ioOut0, hs, isI8 ? lr->qp[11] : z);
        } else {
            double t0 = nowMs();
            float i8s = prepInput(dt, e->xn, hs, e->qx, e->xsc);
            ffnGuRunPrepped(e->gate, &lr->wg, &lr->wu, e->xn, e->qx, e->xsc, i8s, dt, h->flags);
            matvecRun(e->down, &lr->wd, e->gate, e->qx, e->xsc, dt);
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
        matvecRun(e->logits, &m->lmHead, e->xn, e->qx, e->xsc, dt);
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
    int8_t a[97], b[97], c[97];
    int32_t ref = 0, ref2 = 0;
    for (int i = 0; i < 97; i++) {
        a[i] = (int8_t)((i * 37) % 251 - 125);
        b[i] = (int8_t)((i * 53) % 241 - 120);
        c[i] = (int8_t)((i * 29) % 233 - 116);
        ref += (int32_t)a[i] * (int32_t)b[i];
        ref2 += (int32_t)c[i] * (int32_t)b[i];
    }
    int32_t got = dotI8Sdot(a, b, 97);
    if (got != ref) { P("selftest fail sdot got=%d ref=%d\n", got, ref); return 1; }
    int32_t g0 = 0, g1 = 0;
    dotI8Sdot2(a, c, b, 97, &g0, &g1);
    if (g0 != ref || g1 != ref2) { P("selftest fail sdot2\n"); return 1; }
    const uint32_t R = 67, C = 96, NB = 3;
    uint8_t qw[R * NB * 16], qw2[R * NB * 16];
    __fp16 qws[R * NB], qws2[R * NB];
    int8_t iw[R * C];
    float isc[R], x[C], y[R], yf[R];
    int8_t qxb[C];
    float xsc[NB];
    for (uint32_t i = 0; i < C; i++) x[i] = (float)((int)(i * 19u) % 31 - 15) * 0.125f;
    for (uint32_t r = 0; r < R; r++) {
        isc[r] = 0.02f + 0.005f * (float)(r % 9);
        for (uint32_t i = 0; i < C; i++) iw[r * C + i] = (int8_t)(((int)(r * 13 + i * 7) % 127) - 63);
        for (uint32_t blk = 0; blk < NB; blk++) {
            qws[r * NB + blk] = (__fp16)(0.05f + 0.01f * (float)((r + blk) % 7));
            qws2[r * NB + blk] = (__fp16)(0.04f + 0.01f * (float)((r * 2 + blk) % 5));
            for (uint32_t j = 0; j < 16; j++) {
                uint8_t lo = (uint8_t)((r * 3 + blk * 5 + j) & 15);
                uint8_t hi = (uint8_t)((r * 7 + blk * 2 + j + 4) & 15);
                qw[r * NB * 16 + blk * 16 + j] = (uint8_t)(lo | (hi << 4));
                uint8_t lo2 = (uint8_t)((r * 5 + blk * 3 + j + 1) & 15);
                uint8_t hi2 = (uint8_t)((r * 11 + blk * 7 + j + 2) & 15);
                qw2[r * NB * 16 + blk * 16 + j] = (uint8_t)(lo2 | (hi2 << 4));
            }
        }
    }
    MatRef qm = { qw, 0, qws, R, C };
    MatRef qm2 = { qw2, 0, qws2, R, C };
    MatRef im = { iw, isc, 0, R, C };
    poolInit(4);
    matvecRun(y, &qm, x, qxb, xsc, 2);
    float i8s = prepInput(2, x, C, qxb, xsc);
    ffnGuRunPrepped(yf, &qm, &qm2, x, qxb, xsc, i8s, 2, 0);
    float yi[R];
    matvecRun(yi, &im, x, qxb, xsc, 1);
    quantQ8Blocks(qxb, xsc, x, C);
    float q4Err = 0.0f, guErr = 0.0f;
    for (uint32_t r = 0; r < R; r++) {
        float ev = 0.0f, eu = 0.0f;
        for (uint32_t blk = 0; blk < NB; blk++) {
            int32_t ac1 = 0, ac2 = 0;
            for (uint32_t j = 0; j < 16; j++) {
                uint8_t b1 = qw[r * NB * 16 + blk * 16 + j];
                uint8_t b2 = qw2[r * NB * 16 + blk * 16 + j];
                ac1 += ((int32_t)(b1 & 15) - 8) * (int32_t)qxb[blk * 32 + j];
                ac1 += ((int32_t)(b1 >> 4) - 8) * (int32_t)qxb[blk * 32 + 16 + j];
                ac2 += ((int32_t)(b2 & 15) - 8) * (int32_t)qxb[blk * 32 + j];
                ac2 += ((int32_t)(b2 >> 4) - 8) * (int32_t)qxb[blk * 32 + 16 + j];
            }
            ev += (float)ac1 * (float)qws[r * NB + blk] * xsc[blk];
            eu += (float)ac2 * (float)qws2[r * NB + blk] * xsc[blk];
        }
        float d1 = mFabsf(y[r] - ev);
        float d2 = mFabsf(yf[r] - actMulOne(ev, eu, 0));
        if (d1 > q4Err) q4Err = d1;
        if (d2 > guErr) guErr = d2;
    }
    if (q4Err > 1e-3f || guErr > 1e-3f) { poolStop(); P("selftest fail q4=%f gu=%f\n", q4Err, guErr); return 1; }
    float i8Err = 0.0f;
    float ixsc = quantI8Vec(qxb, x, C);
    for (uint32_t r = 0; r < R; r++) {
        int32_t ac = 0;
        for (uint32_t i = 0; i < C; i++) ac += (int32_t)iw[r * C + i] * (int32_t)qxb[i];
        float d = mFabsf(yi[r] - (float)ac * ixsc * isc[r]);
        if (d > i8Err) i8Err = d;
    }
    if (i8Err > 1e-3f) { poolStop(); P("selftest fail i8=%f\n", i8Err); return 1; }
    float q[69], o1[69], o2[69], ftmp[69], f32ref = 0.0f; __fp16 k[69];
    for (int i = 0; i < 69; i++) {
        q[i] = (float)(i - 34) * 0.125f;
        k[i] = (__fp16)((float)(i % 19 - 9) * 0.25f);
        o1[i] = o2[i] = (float)i * 0.5f;
        f32ref += q[i] * o1[i];
    }
    f16ToF32Neon(ftmp, k, 69);
    for (int i = 0; i < 69; i++) {
        if (mFabsf(ftmp[i] - (float)k[i]) > 1e-5f) { poolStop(); P("selftest fail f16 idx=%d\n", i); return 1; }
    }
    float f32got = dotF32F32Neon(q, o1, 69);
    if (mFabsf(f32got - f32ref) > 1e-2f) { poolStop(); P("selftest fail dotF32 got=%f ref=%f\n", f32got, f32ref); return 1; }
    axpyF32F32Neon(o1, ftmp, 0.75f, 69);
    for (int i = 0; i < 69; i++) {
        o2[i] += 0.75f * (float)k[i];
        if (mFabsf(o1[i] - o2[i]) > 1e-3f) { poolStop(); P("selftest fail axpy idx=%d\n", i); return 1; }
    }
    float ex1[37], ex2[37], exMax = -1e30f, exRefSum = 0.0f;
    for (int i = 0; i < 37; i++) {
        ex1[i] = ex2[i] = (float)(i - 20) * 0.35f;
        if (ex1[i] > exMax) exMax = ex1[i];
    }
    float exGotSum = expSubMaxNeon(ex1, 37, exMax);
    for (int i = 0; i < 37; i++) {
        float ev = mExpf(ex2[i] - exMax);
        exRefSum += ev;
        if (mFabsf(ex1[i] - ev) > 1e-5f) { poolStop(); P("selftest fail exp idx=%d\n", i); return 1; }
    }
    if (mFabsf(exGotSum - exRefSum) > 1e-4f) { poolStop(); P("selftest fail expSum\n"); return 1; }
    const uint32_t tNH = 12, tNKV = 2, tHD = 64, tPos = 67, tSeq = 128;
    uint32_t tKvd = tNKV * tHD, tQd = tNH * tHD, tKvRep = tNH / tNKV;
    ChopModel tm;
    memset(&tm, 0, sizeof(tm));
    tm.h.numHeads = tNH; tm.h.numKvHeads = tNKV; tm.h.headDim = tHD; tm.h.maxSeqLen = tSeq;
    Engine te;
    memset(&te, 0, sizeof(te));
    te.m = &tm;
    uint32_t tNt = gPool.nThreads ? gPool.nThreads : 1u;
    uint32_t tScStride = (tSeq + tNt - 1u) / tNt + 1u;
    te.kCache = (__fp16 *)xcalloc((size_t)tSeq * tKvd, sizeof(__fp16), "tK");
    te.vCache = (__fp16 *)xcalloc((size_t)tSeq * tKvd, sizeof(__fp16), "tV");
    te.q = (float *)xcalloc(tQd, sizeof(float), "tQ");
    te.attnOut = (float *)xcalloc(tQd, sizeof(float), "tOut");
    te.scores = (float *)xcalloc((size_t)tNt * tKvRep * tScStride, sizeof(float), "tSc");
    te.attnPart = (float *)xcalloc((size_t)tNt * tQd, sizeof(float), "tPart");
    te.attnMax = (float *)xcalloc((size_t)tNt * tNH, sizeof(float), "tMax");
    te.attnSum = (float *)xcalloc((size_t)tNt * tNH, sizeof(float), "tSum");
    te.attnKvScratch = (float *)xcalloc((size_t)tNt * tHD, sizeof(float), "tKvS");
    for (uint32_t i = 0; i < tQd; i++) te.q[i] = (float)((int)(i * 11u) % 23 - 11) * 0.1f;
    for (uint32_t t = 0; t <= tPos; t++) {
        for (uint32_t i = 0; i < tKvd; i++) {
            te.kCache[(size_t)t * tKvd + i] = (__fp16)((float)((int)((t * 7u + i * 3u) % 29u) - 14) * 0.08f);
            te.vCache[(size_t)t * tKvd + i] = (__fp16)((float)((int)((t * 5u + i * 13u) % 31u) - 15) * 0.07f);
        }
    }
    float tSc = 1.0f / mSqrtf((float)tHD);
    attnRun(&te, 0, tPos, tSc);
    float attnErr = 0.0f;
    float *refSc = (float *)xmalloc((size_t)(tPos + 1u) * sizeof(float), "tRefSc");
    float *refOh = (float *)xmalloc((size_t)tHD * sizeof(float), "tRefOh");
    for (uint32_t hi = 0; hi < tNH; hi++) {
        uint32_t kvh = hi / tKvRep;
        float mx = -1e30f, sm = 0.0f;
        for (uint32_t t = 0; t <= tPos; t++) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < tHD; d++) dot += te.q[hi * tHD + d] * (float)te.kCache[(size_t)t * tKvd + kvh * tHD + d];
            dot *= tSc;
            refSc[t] = dot;
            if (dot > mx) mx = dot;
        }
        for (uint32_t t = 0; t <= tPos; t++) { refSc[t] = mExpf(refSc[t] - mx); sm += refSc[t]; }
        memset(refOh, 0, (size_t)tHD * sizeof(float));
        for (uint32_t t = 0; t <= tPos; t++) {
            float w = refSc[t] / sm;
            for (uint32_t d = 0; d < tHD; d++) refOh[d] += w * (float)te.vCache[(size_t)t * tKvd + kvh * tHD + d];
        }
        for (uint32_t d = 0; d < tHD; d++) {
            float diff = mFabsf(te.attnOut[hi * tHD + d] - refOh[d]);
            if (diff > attnErr) attnErr = diff;
        }
    }
    free(refSc); free(refOh);
    free(te.kCache); free(te.vCache); free(te.q); free(te.attnOut);
    free(te.scores); free(te.attnPart); free(te.attnMax); free(te.attnSum); free(te.attnKvScratch);
    poolStop();
    if (attnErr > 1e-4f) { P("selftest fail attn=%f\n", attnErr); return 1; }
    P("selftest pass sdot=%d q4Err=%.5f guErr=%.5f i8Err=%.5f attnErr=%.5f axpy=ok\n", got, q4Err, guErr, i8Err, attnErr);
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
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) gThreads = (uint32_t)parseInt(argv[++i]);
        else if (!strcmp(argv[i], "--expertCacheMb") && i + 1 < argc) gExpertCacheMb = (uint32_t)parseInt(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = parseFloat(argv[++i]);
        else if (!strcmp(argv[i], "--topP") && i + 1 < argc) topP = parseFloat(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) gRng = (uint64_t)parseInt(argv[++i]) * 6364136223846793005ULL + 1ULL;
        else if (!strcmp(argv[i], "--noBos")) addBos = 0;
    }
    if (!modelPath) { P("usage: apudrv llm -m model.chop\n"); return 1; }

    ChopModel m;
    if (chopLoad(&m, modelPath)) return 1;
    const char *dtName = (m.h.dtype == 2) ? "q4" : (m.h.dtype == 1 ? "int8" : "fp16");
    double kvMb = (double)m.h.numLayers * m.h.maxSeqLen * m.h.numKvHeads * m.h.headDim * 4.0 / 1048576.0;
    P("chop v%u %uL H=%u I=%u heads=%u/%u hd=%u V=%u dtype=%s file=%.1fMiB map=%.1fMiB kv@%u=%.1fMiB thr=%u",
      m.h.version, m.h.numLayers, m.h.hiddenSize, m.h.intermediate, m.h.numHeads, m.h.numKvHeads,
      m.h.headDim, m.h.vocabSize, dtName, (double)m.size / 1048576.0, (double)m.mapSize / 1048576.0,
      m.h.maxSeqLen, kvMb, gThreads);
    if (m.ext.numExperts > 0) {
        P(" moe=%u/%u mi=%u si=%u", m.ext.expertsPerTok, m.ext.numExperts, m.ext.moeInter, m.ext.sharedInter);
    }
    P("\n");

    poolInit(gThreads);
    Engine e;
    if (engineInit(&e, &m, strcmp(backend, "mdla") == 0, maxSlots, cacheDir)) {
        poolStop();
        chopFree(&m);
        return 1;
    }

    uint32_t *toks = (uint32_t *)xmalloc((size_t)m.h.maxSeqLen * sizeof(uint32_t), "toks");
    int nPrompt = 0;
    if (tokCsv) {
        const char *s = tokCsv;
        while (*s && nPrompt < (int)m.h.maxSeqLen) { toks[nPrompt++] = (uint32_t)parseInt(s); while (*s && *s != ',') s++; if (*s == ',') s++; }
    } else nPrompt = bpeEncode(&m, prompt, addBos, toks, (int)m.h.maxSeqLen);
    if (nPrompt <= 0) { P("empty prompt\n"); free(toks); engineFree(&e); poolStop(); chopFree(&m); return 1; }

    float *logits = 0;
    double tp0 = nowMs();
    for (int i = 0; i < nPrompt; i++) logits = forwardToken(&e, toks[i], (uint32_t)i);
    double tp1 = nowMs();
    free(toks);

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
    if (m.ext.numExperts > 0) {
        P("moe slots=%u cache=%.1fMiB hit=%lu miss=%lu ioMs=%.1f\n",
          e.ec.nSlots, (double)e.ec.nSlots * (double)e.ec.slotBytes / 1048576.0,
          (unsigned long)gProf.expHit, (unsigned long)gProf.expMiss, gProf.ioMs);
    }
    engineFree(&e);
    poolStop();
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
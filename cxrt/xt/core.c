/* xt 的宿主内核：一个 C 文件，不依赖任何库（除 libm 的数学函数）。
 *
 * 设计约定（与 cxrt/xt/kernel.py 的纯 Python 回退逐条对应，两边必须给出逐位相同的
 * 结果，测试才对得上）：
 *
 *   - 元素一律以 double 读入、以 double 计算、写回时一次性舍入到目标类型；
 *   - 指针是裸字节地址，间距是**字节**间距，负数表示倒着走（flip 就是这么来的）；
 *   - 多维循环是最朴素的 odometer，没有分块、没有 SIMD——这一层的目标是「对」，
 *     而 GEMM 另有专门的分块版本；
 *   - bf16 的窄化用「加 0x7FFF 再按第 16 位补一位」，与 cxrt.dtypes.bf16_bits
 *     和内核 CxScalar<uint16_t> 是同一套位运算，所以能按位对拍。
 *
 * 导出用 plain C 符号（MinGW 在 -shared 下默认全导出，Linux 的可见性也是默认），
 * 所以 Python 侧只需要 ctypes，不需要写一个绑定层。
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* AVX2 只在 `-mavx2` 编出来的那份里开；SSE2 档走下面同一套函数体的标量尾巴。 */
#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* pthread 只在 POSIX 上有；Windows（本机开发用 MinGW）走单线程，语义不变。 */
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#define XT_HAVE_THREADS 1
#else
#define XT_HAVE_THREADS 0
#endif

/* 二元算子码；与 kernel.py 的 B_* 常量一一对应。 */
enum {
    B_ADD = 0, B_SUB, B_MUL, B_DIV, B_POW, B_MAX, B_MIN, B_FLOORDIV, B_MOD,
    B_LT, B_LE, B_GT, B_GE, B_EQ, B_NE
};

/* 一元算子码；与 kernel.py 的 U_* 常量一一对应。 */
enum {
    U_NEG = 0, U_ABS, U_EXP, U_LOG, U_SQRT, U_RSQRT, U_TANH, U_SIN, U_COS,
    U_SIGMOID, U_SILU, U_GELU, U_RELU, U_ROUND, U_FLOOR, U_CEIL, U_RECIP,
    U_CLAMP_MIN, U_CLAMP_MAX, U_ERF
};

/* 归约算子码；与 kernel.py 的 R_* 一一对应。 */
enum { R_SUM = 0, R_MEAN, R_MAX, R_MIN, R_PROD, R_ARGMAX, R_ARGMIN };

/* dtype 码；与 xt/dtype.py 的 HType.code 一一对应，也与内核 ABI 对齐。 */
enum {
    DT_F32 = 0, DT_BF16 = 1, DT_I8 = 2, DT_I32 = 3, DT_I64 = 4, DT_U8 = 5,
    DT_U16 = 6, DT_U32 = 7, DT_F16 = 8, DT_F64 = 9, DT_BOOL = 10, DT_I16 = 11
};

/*  类型读写 */

static uint16_t xt_f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((bits >> 16) | 1u);              /* NaN：保住载荷 */
    }
    return (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

static double xt_bf16_to_f64(uint16_t bits) {
    uint32_t wide = ((uint32_t)bits) << 16;
    float value;
    memcpy(&value, &wide, 4);
    return (double)value;
}

/* fp16 的编解码按 IEEE 754 手写：bit 容器是 uint16，指数 5 位、尾数 10 位。 */
static double xt_f16_to_f64(uint16_t bits) {
    int sign = (bits & 0x8000u) ? -1 : 1;
    int exponent = (bits >> 10) & 0x1F;
    int mantissa = bits & 0x3FFu;
    if (exponent == 0x1F) {
        return mantissa ? NAN : sign * INFINITY;
    }
    if (exponent == 0) {
        return sign * mantissa * ldexp(1.0, -24);
    }
    return sign * (1.0 + mantissa / 1024.0) * ldexp(1.0, exponent - 15);
}

static uint16_t xt_f64_to_f16(double value) {
    if (isnan(value)) {
        return 0x7E00u;
    }
    int negative = signbit(value) ? 1 : 0;
    double magnitude = fabs(value);
    if (magnitude > 65504.0 || magnitude == INFINITY) {
        return (uint16_t)((negative ? 0x8000u : 0u) | 0x7C00u);
    }
    if (magnitude < ldexp(1.0, -14)) {                      /* 次正规 / 归零 */
        double scaled = magnitude * ldexp(1.0, 24);
        int rounded = (int)nearbyint(scaled);
        return (uint16_t)((negative ? 0x8000u : 0u) | (uint16_t)rounded);
    }
    int exponent = 0;
    double mantissa = magnitude;
    while (mantissa >= 2.0) {
        mantissa *= 0.5;
        exponent += 1;
    }
    while (mantissa < 1.0) {
        mantissa *= 2.0;
        exponent -= 1;
    }
    int frac = (int)nearbyint((mantissa - 1.0) * 1024.0);
    if (frac == 1024) {
        frac = 0;
        exponent += 1;
    }
    if (exponent > 15) {
        return (uint16_t)((negative ? 0x8000u : 0u) | 0x7C00u);
    }
    return (uint16_t)((negative ? 0x8000u : 0u) | ((exponent + 15) << 10) | frac);
}

static double xt_load(int dt, const void *base, long long byteoff) {
    const char *p = (const char *)base + byteoff;
    switch (dt) {
    case DT_F32: return (double)*(const float *)p;
    case DT_BF16: return xt_bf16_to_f64(*(const uint16_t *)p);
    case DT_I8: return (double)*(const int8_t *)p;
    case DT_I32: return (double)*(const int32_t *)p;
    case DT_I64: return (double)*(const int64_t *)p;
    case DT_U8: return (double)*(const uint8_t *)p;
    case DT_U16: return (double)*(const uint16_t *)p;
    case DT_U32: return (double)*(const uint32_t *)p;
    case DT_F16: return xt_f16_to_f64(*(const uint16_t *)p);
    case DT_F64: return *(const double *)p;
    case DT_BOOL: return *(const uint8_t *)p ? 1.0 : 0.0;
    case DT_I16: return (double)*(const int16_t *)p;
    default: return (double)*(const uint8_t *)p;
    }
}

static void xt_store(int dt, void *base, long long byteoff, double value) {
    char *p = (char *)base + byteoff;
    switch (dt) {
    case DT_F32: *(float *)p = (float)value; break;
    case DT_BF16: *(uint16_t *)p = xt_f32_to_bf16((float)value); break;
    case DT_I8: *(int8_t *)p = (int8_t)(long long)value; break;
    case DT_I32: *(int32_t *)p = (int32_t)(long long)value; break;
    case DT_I64: *(int64_t *)p = (int64_t)value; break;
    case DT_U8: *(uint8_t *)p = (uint8_t)(long long)value; break;
    case DT_U16: *(uint16_t *)p = (uint16_t)(long long)value; break;
    case DT_U32: *(uint32_t *)p = (uint32_t)(long long)value; break;
    case DT_F16: *(uint16_t *)p = xt_f64_to_f16(value); break;
    case DT_F64: *(double *)p = value; break;
    case DT_BOOL: *(uint8_t *)p = value != 0.0 ? 1 : 0; break;
    case DT_I16: *(int16_t *)p = (int16_t)(long long)value; break;
    default: *(uint8_t *)p = value != 0.0; break;
    }
}

/* 算子 */

static long long xt_itemsize(int dt) {
    switch (dt) {
    case DT_F32: return 4;
    case DT_BF16: return 2;
    case DT_I8: return 1;
    case DT_I32: return 4;
    case DT_I64: return 8;
    case DT_U8: return 1;
    case DT_U16: return 2;
    case DT_U32: return 4;
    case DT_F16: return 2;
    case DT_F64: return 8;
    case DT_BOOL: return 1;
    case DT_I16: return 2;
    default: return 1;
    }
}

static double xt_binary(int op, double a, double b) {
    switch (op) {
    case B_ADD: return a + b;
    case B_SUB: return a - b;
    case B_MUL: return a * b;
    case B_DIV: return a / b;
    case B_POW: return pow(a, b);
    case B_MAX: return a > b ? a : b;
    case B_MIN: return a < b ? a : b;
    case B_FLOORDIV: return floor(a / b);
    case B_MOD: return a - floor(a / b) * b;
    case B_LT: return a < b ? 1.0 : 0.0;
    case B_LE: return a <= b ? 1.0 : 0.0;
    case B_GT: return a > b ? 1.0 : 0.0;
    case B_GE: return a >= b ? 1.0 : 0.0;
    case B_EQ: return a == b ? 1.0 : 0.0;
    case B_NE: return a != b ? 1.0 : 0.0;
    default: return 0.0;
    }
}

static double xt_unary(int op, double x, double arg) {
    switch (op) {
    case U_NEG: return -x;
    case U_ABS: return fabs(x);
    case U_EXP: return exp(x);
    case U_LOG: return log(x);
    case U_SQRT: return sqrt(x);
    case U_RSQRT: return 1.0 / sqrt(x);
    case U_TANH: return tanh(x);
    case U_SIN: return sin(x);
    case U_COS: return cos(x);
    case U_SIGMOID: return 1.0 / (1.0 + exp(-x));
    case U_SILU: return x / (1.0 + exp(-x));
    case U_GELU: {                                            /* tanh 近似 */
        double c = 0.7978845608028654;                        /* sqrt(2/pi) */
        return 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
    }
    case U_RELU: return x > 0.0 ? x : 0.0;
    case U_ROUND: return nearbyint(x);
    case U_FLOOR: return floor(x);
    case U_CEIL: return ceil(x);
    case U_RECIP: return 1.0 / x;
    case U_CLAMP_MIN: return x < arg ? arg : x;
    case U_CLAMP_MAX: return x > arg ? arg : x;
    case U_ERF: return erf(x);
    default: return x;
    }
}

/* 遍历 */

/* 多维 odometer：每个操作数各自记一个字节偏移，按最后一维最快推进。 */
#define XT_MAXDIM 8

typedef struct {
    int ndim;
    long long shape[XT_MAXDIM];
    long long index[XT_MAXDIM];
} xt_odometer;

static void xt_odo_init(xt_odometer *o, int ndim, const long long *shape) {
    o->ndim = ndim;
    for (int i = 0; i < ndim; i++) {
        o->shape[i] = shape[i];
        o->index[i] = 0;
    }
}

/* 推进一格；返回 0 表示走完了。`steps` 是每个操作数每维的字节步长。 */
static int xt_odo_next(xt_odometer *o, int nops, const long long *const *steps,
                       long long *offsets) {
    for (int d = o->ndim - 1; d >= 0; d--) {
        o->index[d] += 1;
        for (int k = 0; k < nops; k++) {
            offsets[k] += steps[k][d];
        }
        if (o->index[d] < o->shape[d]) {
            return 1;
        }
        o->index[d] = 0;
        for (int k = 0; k < nops; k++) {
            offsets[k] -= steps[k][d] * o->shape[d];
        }
    }
    return 0;
}

/* 出口 */

/* 二元逐元素。`a_is_tensor` / `b_is_tensor` 为 0 时用标量 `sa` / `sb`。 */
int xt_eltwise(int op, int dto, int dta, int dtb, int a_is_tensor, int b_is_tensor,
               void *dst, const void *a, const void *b, int ndim,
               const long long *shape, const long long *sdo, const long long *sda,
               const long long *sdb, double sa, double sb) {
    if (ndim > XT_MAXDIM) {
        return -1;
    }
    xt_odometer odo;
    xt_odo_init(&odo, ndim, shape);
    const long long *steps[3] = {sdo, sda, sdb};
    long long offsets[3] = {0, 0, 0};
    long long total = 1;
    for (int i = 0; i < ndim; i++) {
        total *= shape[i];
    }
    for (long long count = 0; count < total; count++) {
        double va = a_is_tensor ? xt_load(dta, a, offsets[1]) : sa;
        double vb = b_is_tensor ? xt_load(dtb, b, offsets[2]) : sb;
        xt_store(dto, dst, offsets[0], xt_binary(op, va, vb));
        if (!xt_odo_next(&odo, 3, steps, offsets)) {
            break;
        }
    }
    return 0;
}

/* 一元逐元素；`arg` 供 clamp / 幂等算子带一个参数。 */
int xt_unary_op(int op, int dto, int dta, void *dst, const void *a, int ndim,
                const long long *shape, const long long *sdo, const long long *sda,
                double arg) {
    if (ndim > XT_MAXDIM) {
        return -1;
    }
    xt_odometer odo;
    xt_odo_init(&odo, ndim, shape);
    const long long *steps[2] = {sdo, sda};
    long long offsets[2] = {0, 0};
    long long total = 1;
    for (int i = 0; i < ndim; i++) {
        total *= shape[i];
    }
    for (long long count = 0; count < total; count++) {
        xt_store(dto, dst, offsets[0], xt_unary(op, xt_load(dta, a, offsets[1]), arg));
        if (!xt_odo_next(&odo, 2, steps, offsets)) {
            break;
        }
    }
    return 0;
}

/* 带类型转换的 strided→strided 拷贝。写入时按目标类型一次性舍入。
 *
 * 同类型且尾部连续时走 ``memcpy``：这是权重落地、缓存切片赋值、补边搬运的公共路径，
 * 逐元素 ``xt_load``/``xt_store`` 会把它拖到 ~100 MB/s 量级（4 GiB 的 bf16 拷贝要 20 s）。
 * 尾部「连续段」= 从最后一维往前，两个操作数都紧密相邻的那些维；前面剩下的维用
 * odometer 走，每段一次 memcpy，语义与逐元素完全等价。 */
int xt_copy_cast(int dto, int dta, void *dst, const void *a, int ndim,
                 const long long *shape, const long long *sdo, const long long *sda) {
    if (ndim > XT_MAXDIM) {
        return -1;
    }
    if (dto == dta && ndim > 0) {
        const long long item = xt_itemsize(dto);
        int tail = ndim;
        long long run = 1;
        while (tail > 0 && sdo[tail - 1] == item && sda[tail - 1] == item) {
            run *= shape[tail - 1];
            tail--;
        }
        if (tail == 0) {
            memcpy(dst, a, (size_t)(run * item));
            return 0;
        }
        if (run > 1) {
            xt_odometer odo;
            xt_odo_init(&odo, tail, shape);
            const long long *steps[2] = {sdo, sda};
            long long offsets[2] = {0, 0};
            long long outer = 1;
            for (int i = 0; i < tail; i++) {
                outer *= shape[i];
            }
            for (long long count = 0; count < outer; count++) {
                memcpy((char *)dst + offsets[0], (const char *)a + offsets[1],
                       (size_t)(run * item));
                if (!xt_odo_next(&odo, 2, steps, offsets)) {
                    break;
                }
            }
            return 0;
        }
    }
    xt_odometer odo;
    xt_odo_init(&odo, ndim, shape);
    const long long *steps[2] = {sdo, sda};
    long long offsets[2] = {0, 0};
    long long total = 1;
    for (int i = 0; i < ndim; i++) {
        total *= shape[i];
    }
    for (long long count = 0; count < total; count++) {
        xt_store(dto, dst, offsets[0], xt_load(dta, a, offsets[1]));
        if (!xt_odo_next(&odo, 2, steps, offsets)) {
            break;
        }
    }
    return 0;
}

/* 沿一维归约。输出形状是「去掉该维」后的形状，步长由调用方给好；被归约的那一维
 * 长度 `red_len`、字节步长 `red_stride`（可以为负）。 */
int xt_reduce_op(int op, int dto, int dta, void *dst, const void *a, int ndim,
                 const long long *shape, const long long *sdo, const long long *sda,
                 long long red_len, long long red_stride) {
    if (ndim > XT_MAXDIM) {
        return -1;
    }
    xt_odometer odo;
    xt_odo_init(&odo, ndim, shape);
    const long long *steps[2] = {sdo, sda};
    long long offsets[2] = {0, 0};
    long long total = 1;
    for (int i = 0; i < ndim; i++) {
        total *= shape[i];
    }
    for (long long count = 0; count < total; count++) {
        const long long base_a = offsets[1];
        double acc = 0.0;
        long long best_at = 0;
        double best = 0.0;
        for (long long i = 0; i < red_len; i++) {
            double v = xt_load(dta, a, base_a + i * red_stride);
            if (op == R_SUM || op == R_MEAN) {
                acc += v;
            } else if (op == R_PROD) {
                acc = (i == 0) ? v : acc * v;
            } else if (op == R_MAX || op == R_ARGMAX) {
                if (i == 0 || v > best) {
                    best = v;
                    best_at = i;
                }
            } else if (op == R_MIN || op == R_ARGMIN) {
                if (i == 0 || v < best) {
                    best = v;
                    best_at = i;
                }
            }
        }
        double result;
        switch (op) {
        case R_SUM: result = acc; break;
        case R_MEAN: result = red_len ? acc / (double)red_len : 0.0; break;
        case R_PROD: result = acc; break;
        case R_MAX: result = best; break;
        case R_MIN: result = best; break;
        case R_ARGMAX: result = (double)best_at; break;
        case R_ARGMIN: result = (double)best_at; break;
        default: result = acc; break;
        }
        xt_store(dto, dst, offsets[0], result);
        if (!xt_odo_next(&odo, 2, steps, offsets)) {
            break;
        }
    }
    return 0;
}

/* 沿一维累加：每个输出元素是「从该维起点到当前位置」的和。 */
int xt_cumsum_op(int dto, int dta, void *dst, const void *a, int ndim,
                 const long long *shape, const long long *sdo, const long long *sda,
                 long long red_len, long long red_stride) {
    if (ndim > XT_MAXDIM) {
        return -1;
    }
    xt_odometer odo;
    xt_odo_init(&odo, ndim, shape);
    const long long *steps[2] = {sdo, sda};
    long long offsets[2] = {0, 0};
    long long total = 1;
    for (int i = 0; i < ndim; i++) {
        total *= shape[i];
    }
    for (long long count = 0; count < total; count++) {
        const long long base_a = offsets[1];
        double acc = 0.0;
        for (long long i = 0; i < red_len; i++) {
            acc += xt_load(dta, a, base_a + i * red_stride);
            xt_store(dto, dst, offsets[0] + i * red_stride, acc);
        }
        if (!xt_odo_next(&odo, 2, steps, offsets)) {
            break;
        }
    }
    return 0;
}

/* 行主序 GEMM：`[m, k] × [k, n] -> [m, n]`，三个操作数都按「字节行距 + 字节列距」
 * 寻址，所以转置视图不需要先变成连续。这是**通用**实现（任意 dtype/布局，double 累加、
 * 写回一次舍入）；常见布局走下面的 ``xt_mm_try_fast``（f32 axpy 内层，能向量化）。
 *
 * 分块只是为了缓存友好：按 64 列切一段 N，内层对 k 遍历。A 的一行先展开成 double
 * 放在 buf 里，所以内层每个 (p, j) 只读一次 B。
 *
 * 并行：行多（prefill，``m`` 是 token 数）就按行切，行少（decode，``m == 1``）就
 * 按列切——两种切法都不改变任何输出元素的累加顺序，所以结果与线程数无关。 */
typedef struct {
    int dta, dtb, dto;
    void *c;
    const void *a, *b;
    long long n, k;
    long long a0, a1, b0, b1, c0, c1;
    long long rstart, rend;
    long long jstart, jend;
} xt_mm_job;

static void xt_mm_rows(const xt_mm_job *job, double *buf) {
    const long long block = 64;
    for (long long i = job->rstart; i < job->rend; i++) {
        const long long arow = i * job->a0;
        const long long crow = i * job->c0;
        for (long long p = 0; p < job->k; p++) {
            buf[p] = xt_load(job->dta, job->a, arow + p * job->a1);
        }
        for (long long j0 = job->jstart; j0 < job->jend; j0 += block) {
            long long jend = j0 + block < job->jend ? j0 + block : job->jend;
            for (long long j = j0; j < jend; j++) {
                double acc = 0.0;
                const long long bcol = j * job->b1;
                for (long long p = 0; p < job->k; p++) {
                    acc += buf[p] * xt_load(job->dtb, job->b, bcol + p * job->b0);
                }
                xt_store(job->dto, job->c, crow + j * job->c1, acc);
            }
        }
    }
}

/* —— 快路径：把循环翻成 axpy，累加器换成 f32 ——
 *
 * 旧内层是「for j: acc += buf[p] * load(B[p][j])」：一个输出一个 double 累加器，
 * B 每读一个元素都过一遍带 switch 的 ``xt_load``，编译器无从向量化。
 *
 * 快路径不改数学定义（仍 ``C[i][j] = sum_p a[i][p] * b[p][j]``，p 仍从小到大），
 * 只把两层循环对调：``for p: a = arow[p]; for j: crow[j] += a * b[p][j]``。内层对 j
 * 连续、累加器留在 L1 里，SSE2 的四路向量化就能吃下来。
 *
 * 代价是累加从 double 变 f32：结果不再与旧版逐位相同（`docs/XT.md` 记了这条口径）。
 * 但每个输出元素的累加顺序仍与线程切分无关，所以 ``XT_THREADS=1`` 与 ``16`` 依然
 * 逐位一致。
 *
 * 只在 B、C 的最后一维连续、且两者是 bf16/f32 时才走：别的布局（转置视图、量化栈）
 * 仍回旧路径。返回 1 表示算完了。 */
/* 快路径的栈缓冲上限：k 与单线程负责的列宽都在这个尺寸以内就不用 malloc。
 * 64 KiB 的栈上临时量是安全的（默认线程栈 8 MiB），对 decode 的每头投影绰绰有余。 */
#define XT_SMALL_K 4096
#define XT_SMALL_SPAN 8192

static inline float xt_ld_bf16(const void *base, long long byteoff) {
    uint32_t wide = ((uint32_t)(*(const uint16_t *)((const char *)base + byteoff))) << 16;
    float value;
    memcpy(&value, &wide, 4);
    return value;
}

static inline float xt_ld_f32(const void *base, long long byteoff) {
    return *(const float *)((const char *)base + byteoff);
}

static int xt_mm_try_fast(const xt_mm_job *job) {
    const long long esz_b = xt_itemsize(job->dtb);
    const long long esz_c = xt_itemsize(job->dto);
    if (job->k <= 0 || job->jend <= job->jstart) {
        return 0;
    }
    if (job->b1 != esz_b || job->c1 != esz_c) {
        return 0;
    }
    if (!((job->dtb == DT_BF16 || job->dtb == DT_F32)
          && (job->dto == DT_BF16 || job->dto == DT_F32))) {
        return 0;
    }
    const long long span = job->jend - job->jstart;
    /* 小矩阵用栈上的定长缓冲：linear attention 的每头投影只有 64×64×128，一次 decode
     * 有几千个这样的小 mm，`malloc`/`free` 本身就成了可见开销。 */
    float arow_small[XT_SMALL_K];
    float crow_small[XT_SMALL_SPAN];
    float *arow = arow_small;
    float *crow = crow_small;
    if (job->k > XT_SMALL_K || span > XT_SMALL_SPAN) {
        arow = (float *)malloc((size_t)job->k * sizeof(float));
        crow = (float *)malloc((size_t)span * sizeof(float));
        if (arow == NULL || crow == NULL) {
            free(arow);
            free(crow);
            return 0;
        }
    }
    const int b_bf16 = job->dtb == DT_BF16;
    const long long jshift = job->jstart * esz_b;
    for (long long i = job->rstart; i < job->rend; i++) {
        const long long arow_off = i * job->a0;
        const long long crow_off = i * job->c0;
        for (long long p = 0; p < job->k; p++) {
            arow[p] = (float)xt_load(job->dta, job->a, arow_off + p * job->a1);
        }
        for (long long j = 0; j < span; j++) {
            crow[j] = 0.0f;
        }
        if (b_bf16) {
            for (long long p = 0; p < job->k; p++) {
                const float av = arow[p];
                const long long base = jshift + p * job->b0;
                for (long long j = 0; j < span; j++) {
                    crow[j] += av * xt_ld_bf16(job->b, base + j * esz_b);
                }
            }
        } else {
            for (long long p = 0; p < job->k; p++) {
                const float av = arow[p];
                const long long base = jshift + p * job->b0;
                for (long long j = 0; j < span; j++) {
                    crow[j] += av * xt_ld_f32(job->b, base + j * esz_b);
                }
            }
        }
        for (long long j = 0; j < span; j++) {
            xt_store(job->dto, job->c, crow_off + (job->jstart + j) * job->c1,
                     (double)crow[j]);
        }
    }
    if (arow != arow_small) {
        free(arow);
    }
    if (crow != crow_small) {
        free(crow);
    }
    return 1;
}

#if XT_HAVE_THREADS
static void *xt_mm_worker(void *arg) {
    xt_mm_job *job = (xt_mm_job *)arg;
    if (job->k <= 0) {
        return NULL;
    }
    if (xt_mm_try_fast(job)) {
        return NULL;
    }
    double *buf = (double *)malloc((size_t)job->k * sizeof(double));
    if (buf == NULL) {
        return NULL;                                   /* 退化成不算，调用方会发现全 0 */
    }
    xt_mm_rows(job, buf);
    free(buf);
    return NULL;
}

static long long xt_thread_count(void) {
    static long long cached = 0;
    if (cached > 0) {
        return cached;
    }
    long long want = 16;
    const char *env = getenv("XT_THREADS");
    if (env != NULL && env[0] != '\0') {
        long long parsed = atoll(env);
        if (parsed > 0) {
            want = parsed;
        }
    }
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 0 && cpus < want) {
        want = cpus;
    }
    cached = want;
    return cached;
}
#endif

/* 把 [0, total) 按 parts 份切开，返回第 index 份的 [begin, end) 写进 out。 */
static void xt_split(long long total, long long parts, long long index,
                     long long *begin, long long *end) {
    long long share = (total + parts - 1) / parts;
    *begin = index * share;
    *end = *begin + share < total ? *begin + share : total;
    if (*begin > total) {
        *begin = total;
    }
    if (*end < *begin) {
        *end = *begin;
    }
}

/* 每个线程至少摊到多少字节的 B 才值得开线程；``XT_MM_SPLIT_BYTES=0`` 表示不设门槛
 * （永远按 span 切满，老行为），便于做 A/B。 */
static long long xt_mm_split_bytes(void) {
    static long long cached = -1;
    if (cached >= 0) {
        return cached;
    }
    long long want = 262144;
    const char *env = getenv("XT_MM_SPLIT_BYTES");
    if (env != NULL && env[0] != '\0') {
        long long parsed = atoll(env);
        if (parsed >= 0) {
            want = parsed;
        }
    }
    cached = want;
    return cached;
}

/* 真正干活：按行或按列切，返回用掉的线程数（0 表示没有并行）。
 *
 * 开不开线程按**要读的 B 有多少字节**算，而不是按乘加数：decode 的 GEMV 只有
 * 1×2048×1024（2 M 次乘加），但它的代价全在把 4 MB 权重从内存拖上来——按乘加数判会
 * 判成单线程，实测 occamy decode 直接慢一倍（18.7 s → 34.7 s）。反过来，linear
 * attention 的每头投影是 64×64×128（0.5 M 次乘加、B 只有 16 KB），16 个 pthread 的
 * 建立/回收比算它本身还贵。
 *
 * 门槛默认「每个线程至少摊到 256 KB 的 B」：16 KB 的小矩阵一块线程都不开，
 * 4 MB 的专家权重切满 16 份。``XT_MM_SPLIT_BYTES`` 可改，``0`` 是永不设门槛。 */
static long long xt_mm_dispatch(xt_mm_job job, long long m, long long n) {
#if XT_HAVE_THREADS
    long long threads = xt_thread_count();
    const long long per = xt_mm_split_bytes();
    if (per > 0) {
        const long long bbytes = n * (job.k > 0 ? job.k : 1) * xt_itemsize(job.dtb);
        const long long worth = bbytes / per;
        if (threads > worth) {
            threads = worth;
        }
    }
    int by_rows = m >= 2 && m >= threads / 2;
    long long span = by_rows ? m : n;
    if (threads > span) {
        threads = span;
    }
    if (threads > 1) {
        pthread_t *tids = (pthread_t *)calloc((size_t)threads, sizeof(pthread_t));
        xt_mm_job *jobs = (xt_mm_job *)calloc((size_t)threads, sizeof(xt_mm_job));
        if (tids != NULL && jobs != NULL) {
            long long started = 0;
            long long t;
            /* 前 threads-1 份交给新建线程，最后一份留在调用线程上跑完再 join。 */
            for (t = 0; t + 1 < threads; t++) {
                jobs[t] = job;
                if (by_rows) {
                    xt_split(m, threads, t, &jobs[t].rstart, &jobs[t].rend);
                } else {
                    xt_split(n, threads, t, &jobs[t].jstart, &jobs[t].jend);
                }
                if (jobs[t].rstart >= jobs[t].rend || jobs[t].jstart >= jobs[t].jend) {
                    continue;                          /* 除不尽时的空份 */
                }
                if (pthread_create(&tids[started], NULL, xt_mm_worker, &jobs[t]) == 0) {
                    started++;
                } else {
                    xt_mm_worker(&jobs[t]);              /* 建不起线程就就地算 */
                }
            }
            jobs[t] = job;
            if (by_rows) {
                xt_split(m, threads, t, &jobs[t].rstart, &jobs[t].rend);
            } else {
                xt_split(n, threads, t, &jobs[t].jstart, &jobs[t].jend);
            }
            if (jobs[t].rstart < jobs[t].rend && jobs[t].jstart < jobs[t].jend) {
                xt_mm_worker(&jobs[t]);
            }
            for (long long k = 0; k < started; k++) {
                pthread_join(tids[k], NULL);
            }
            free(jobs);
            free(tids);
            return threads;
        }
        free(jobs);
        free(tids);
    }
#endif
    return 0;
}

int xt_mm_op(int dta, int dtb, int dto, void *c, const void *a, const void *b,
             long long m, long long n, long long k,
             long long a0, long long a1, long long b0, long long b1,
             long long c0, long long c1) {
    xt_mm_job job;
    job.dta = dta;
    job.dtb = dtb;
    job.dto = dto;
    job.c = c;
    job.a = a;
    job.b = b;
    job.n = n;
    job.k = k;
    job.a0 = a0;
    job.a1 = a1;
    job.b0 = b0;
    job.b1 = b1;
    job.c0 = c0;
    job.c1 = c1;
    job.rstart = 0;
    job.rend = m;
    job.jstart = 0;
    job.jend = n;
    if (k <= 0 || m <= 0 || n <= 0) {
        return 0;
    }
    if (xt_mm_dispatch(job, m, n) > 0) {
        return 0;
    }
    if (xt_mm_try_fast(&job)) {
        return 0;
    }
    double *buf = (double *)malloc((size_t)k * sizeof(double));
    if (buf == NULL) {
        return -2;
    }
    xt_mm_rows(&job, buf);
    free(buf);
    return 0;
}

/* 逐元素填一个常数（任意步长视图都行，``fill`` 与补边都走它）。
 *
 * 尾部连续段（最后一维的步长就是元素大小，往前连着几维都紧密相邻）按「一段一次」写：
 * 常数 0 直接 ``memset``（``zeros`` 与补边的主要形态），f32/bf16 走定长循环让编译器
 * 向量化，其它 dtype 才逐元素 ``xt_store``。语义与逐元素完全等价，包括 ``-0.0``：
 * 它 ``== 0.0`` 但符号位不同，所以 memset 前要排掉负零。 */
int xt_fill_op(int dto, void *dst, int ndim, const long long *shape,
               const long long *sdo, double value) {
    if (ndim > XT_MAXDIM) {
        return -1;
    }
    const long long item = xt_itemsize(dto);
    int tail = ndim;
    long long run = 1;
    while (tail > 0 && sdo[tail - 1] == item) {
        run *= shape[tail - 1];
        tail--;
    }
    if (ndim > 0 && run > 1) {
        const int zero = value == 0.0 && !signbit(value);
        const float fvalue = (float)value;
        const uint16_t bvalue = xt_f32_to_bf16(fvalue);
        if (tail == 0) {
            char *p = (char *)dst;
            if (zero) {
                memset(p, 0, (size_t)(run * item));
            } else if (dto == DT_F32) {
                float *q = (float *)p;
                for (long long j = 0; j < run; j++) {
                    q[j] = fvalue;
                }
            } else if (dto == DT_BF16) {
                uint16_t *q = (uint16_t *)p;
                for (long long j = 0; j < run; j++) {
                    q[j] = bvalue;
                }
            } else {
                for (long long j = 0; j < run; j++) {
                    xt_store(dto, p, j * item, value);
                }
            }
            return 0;
        }
        xt_odometer odo;
        xt_odo_init(&odo, tail, shape);
        const long long *steps[1] = {sdo};
        long long offsets[1] = {0};
        long long outer = 1;
        for (int i = 0; i < tail; i++) {
            outer *= shape[i];
        }
        for (long long count = 0; count < outer; count++) {
            char *p = (char *)dst + offsets[0];
            if (zero) {
                memset(p, 0, (size_t)(run * item));
            } else if (dto == DT_F32) {
                float *q = (float *)p;
                for (long long j = 0; j < run; j++) {
                    q[j] = fvalue;
                }
            } else if (dto == DT_BF16) {
                uint16_t *q = (uint16_t *)p;
                for (long long j = 0; j < run; j++) {
                    q[j] = bvalue;
                }
            } else {
                for (long long j = 0; j < run; j++) {
                    xt_store(dto, p, j * item, value);
                }
            }
            if (!xt_odo_next(&odo, 1, steps, offsets)) {
                break;
            }
        }
        return 0;
    }
    xt_odometer odo;
    xt_odo_init(&odo, ndim, shape);
    const long long *steps[1] = {sdo};
    long long offsets[1] = {0};
    long long total = 1;
    for (int i = 0; i < ndim; i++) {
        total *= shape[i];
    }
    for (long long count = 0; count < total; count++) {
        xt_store(dto, dst, offsets[0], value);
        if (!xt_odo_next(&odo, 1, steps, offsets)) {
            break;
        }
    }
    return 0;
}

/* 三操作数选择：``dst = cond ? a : b``，三个操作数各自按自己的步长广播。
 * 标量用 ``*_is_tensor == 0`` 表示，值放在 ``sa`` / ``sb`` 里。 */
int xt_select_op(int dtc, int dto, int dta, int dtb,
                 int a_is_tensor, int b_is_tensor,
                 void *dst, const void *a, const void *b, const void *cond, int ndim,
                 const long long *shape, const long long *sdo, const long long *sda,
                 const long long *sdb, const long long *sdc, double sa, double sb) {
    if (ndim > XT_MAXDIM) {
        return -1;
    }
    xt_odometer odo;
    xt_odo_init(&odo, ndim, shape);
    const long long *steps[4] = {sdo, sda, sdb, sdc};
    long long offsets[4] = {0, 0, 0, 0};
    long long total = 1;
    for (int i = 0; i < ndim; i++) {
        total *= shape[i];
    }
    for (long long count = 0; count < total; count++) {
        int take_a = xt_load(dtc, cond, offsets[3]) != 0.0;
        double va = a_is_tensor ? xt_load(dta, a, offsets[1]) : sa;
        double vb = b_is_tensor ? xt_load(dtb, b, offsets[2]) : sb;
        xt_store(dto, dst, offsets[0], take_a ? va : vb);
        if (!xt_odo_next(&odo, 4, steps, offsets)) {
            break;
        }
    }
    return 0;
}

/* int8 权重的按行反量化：``dst[r, c] = bf16(f32(q[r, c] * scale[r]))``。
 *
 * 这一条单独开出来只为一件事：把「4B 权重的 int8 → bf16」从三步（读成 f32、乘标尺、
 * 再窄化）压成一步。中间那个 f32 张量有 4 GiB，走三步等于多搬 12 GiB 内存，而这一步
 * 每次起进程都要跑一遍。
 *
 * 逐位口径与「先 f32 乘、再 f32→bf16 舍入」完全一致：两个 f32 相乘的精确结果最多 48
 * 位有效数，double 能精确表示，所以在 double 里乘完再舍入到 f32，与直接做 f32 乘法
 * 得到的是同一个位型；最后交给 ``xt_store`` 做 f32→bf16 的 RNE 舍入。 */
typedef struct {
    int dtq, dts, dto;
    void *dst;
    const void *q, *scale;
    long long cols, q0, q1, s0, d0, d1;
    long long start, end;
} xt_dequant_job;

/* 快路径：q 是 int8、目标 bf16/f32、两侧行都连续（``q1==1``、``d1==1``）。

这一条是把一亿个元素的反量化从 2 秒压到 0.3 秒的关键：原来的逐元素版本每个元素都要
走一次 ``xt_load``/``xt_store`` 的 switch、走一遍 double 乘法、最后 `memcpy` 拼 bf16，
8 个元素才推进一行 cache line。向量化版本一条指令吃 8 个 int8，bf16 的 RNE 也是在整数
域里做的（和 ``xt_f32_to_bf16`` 同一个公式），所以输出与逐元素版本**逐位相同**。

数值等价性说明：``xt_load(i8)`` 是精确的 double 整数，``scale`` 是精确的 float，逐元素
版本先乘成 double（精确、最多 48 位有效）再舍入到 float，等价于一次 f32 乘法；这里
``_mm256_mul_ps`` 也正是「一次 f32 乘法、一次 RNE」，两边同一个位型。 */
#if defined(__AVX2__)
static void xt_bf16_pack8(uint16_t *dst, __m256 v) {
    __m256i u = _mm256_castps_si256(v);
    __m256i mag = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));
    __m256i bad = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7F800000));
    if (!_mm256_testz_si256(bad, bad)) {
        /* 有 NaN/inf 的通道：交给逐元素那条，保住载荷（``|1`` 的那一手）。 */
        uint32_t lane[8];
        _mm256_storeu_si256((__m256i *)lane, u);
        for (int k = 0; k < 8; k++) {
            float f;
            memcpy(&f, &lane[k], 4);
            dst[k] = xt_f32_to_bf16(f);
        }
        return;
    }
    __m256i add = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF),
                                   _mm256_and_si256(_mm256_srli_epi32(u, 16),
                                                    _mm256_set1_epi32(1)));
    __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, add), 16);
    __m128i lo = _mm256_castsi256_si128(r);
    __m128i hi = _mm256_extracti128_si256(r, 1);
    _mm_storeu_si128((__m128i *)dst, _mm_packus_epi32(lo, hi));
}

static void xt_dequant_row_bf16(unsigned char *dst, const signed char *q,
                                long long cols, float scale) {
    __m256 s = _mm256_set1_ps(scale);
    long long c = 0;
    for (; c + 8 <= cols; c += 8) {
        __m128i bytes = _mm_loadl_epi64((const __m128i *)(q + c));
        __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), s);
        xt_bf16_pack8((uint16_t *)(dst + (size_t)c * 2u), v);
    }
    for (; c < cols; c++) {
        float f = (float)q[c] * scale;
        ((uint16_t *)dst)[c] = xt_f32_to_bf16(f);
    }
}

static void xt_dequant_row_f32(unsigned char *dst, const signed char *q,
                               long long cols, float scale) {
    __m256 s = _mm256_set1_ps(scale);
    long long c = 0;
    for (; c + 8 <= cols; c += 8) {
        __m128i bytes = _mm_loadl_epi64((const __m128i *)(q + c));
        __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), s);
        _mm256_storeu_ps((float *)(dst + (size_t)c * 4u), v);
    }
    for (; c < cols; c++) {
        ((float *)dst)[c] = (float)q[c] * scale;
    }
}
#endif

/* 标量专用版本：SSE2 档与 `__AVX2__` 未定义时用。省掉 switch 也值钱——编译器因此
 * 能把内层展开成定长流水，比通用 ``xt_load``/``xt_store`` 快两三倍。 */
static void xt_dequant_row_scalar(unsigned char *dst, const signed char *q,
                                  long long cols, float scale, int dto) {
    if (dto == DT_BF16) {
        for (long long c = 0; c < cols; c++) {
            ((uint16_t *)dst)[c] = xt_f32_to_bf16((float)q[c] * scale);
        }
    } else {
        for (long long c = 0; c < cols; c++) {
            ((float *)dst)[c] = (float)q[c] * scale;
        }
    }
}

static void xt_dequant_rows(const xt_dequant_job *job) {
    const long long qis = xt_itemsize(job->dtq);
    const long long dis = xt_itemsize(job->dto);
    /* 行连续才走快路径：q1/d1 是元素步长（这里按字节比，连续即「步长 = 元素宽」）。 */
    const int fast = (job->dtq == DT_I8 && (job->dto == DT_BF16 || job->dto == DT_F32)
                      && job->q1 == qis && job->d1 == dis
                      && job->q0 == job->cols * qis && job->d0 == job->cols * dis);
    for (long long r = job->start; r < job->end; r++) {
        const float scale = (float)xt_load(job->dts, job->scale, r * job->s0);
        const char *qrow = (const char *)job->q + r * job->q0;
        char *drow = (char *)job->dst + r * job->d0;
        if (fast) {
#if defined(__AVX2__)
            if (job->dto == DT_BF16) {
                xt_dequant_row_bf16((unsigned char *)drow, (const signed char *)qrow,
                                    job->cols, scale);
            } else {
                xt_dequant_row_f32((unsigned char *)drow, (const signed char *)qrow,
                                   job->cols, scale);
            }
#else
            xt_dequant_row_scalar((unsigned char *)drow, (const signed char *)qrow,
                                  job->cols, scale, job->dto);
#endif
            continue;
        }
        for (long long c = 0; c < job->cols; c++) {
            double value = xt_load(job->dtq, job->q, r * job->q0 + c * job->q1);
            double product = (double)(float)((double)(float)value * (double)scale);
            xt_store(job->dto, job->dst, r * job->d0 + c * job->d1, product);
        }
    }
}

static void *xt_dequant_worker(void *arg) {
    xt_dequant_rows((const xt_dequant_job *)arg);
    return NULL;
}

int xt_dequant_op(int dtq, int dts, int dto, void *dst, const void *q, const void *scale,
                  long long rows, long long cols, long long q0, long long q1,
                  long long s0, long long d0, long long d1) {
    xt_dequant_job job;
    job.dtq = dtq;
    job.dts = dts;
    job.dto = dto;
    job.dst = dst;
    job.q = q;
    job.scale = scale;
    job.cols = cols;
    job.q0 = q0;
    job.q1 = q1;
    job.s0 = s0;
    job.d0 = d0;
    job.d1 = d1;
    job.start = 0;
    job.end = rows;
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
#if XT_HAVE_THREADS
    long long threads = xt_thread_count();
    if (threads > rows) {
        threads = rows;
    }
    if (threads > 1) {
        pthread_t *tids = (pthread_t *)calloc((size_t)threads, sizeof(pthread_t));
        xt_dequant_job *jobs =
            (xt_dequant_job *)calloc((size_t)threads, sizeof(xt_dequant_job));
        if (tids != NULL && jobs != NULL) {
            long long started = 0;
            long long t;
            for (t = 0; t + 1 < threads; t++) {
                jobs[t] = job;
                xt_split(rows, threads, t, &jobs[t].start, &jobs[t].end);
                if (jobs[t].start >= jobs[t].end) {
                    continue;
                }
                if (pthread_create(&tids[started], NULL, xt_dequant_worker,
                                   &jobs[t]) == 0) {
                    started++;
                } else {
                    xt_dequant_rows(&jobs[t]);
                }
            }
            jobs[t] = job;
            xt_split(rows, threads, t, &jobs[t].start, &jobs[t].end);
            if (jobs[t].start < jobs[t].end) {
                xt_dequant_rows(&jobs[t]);
            }
            for (long long k = 0; k < started; k++) {
                pthread_join(tids[k], NULL);
            }
            free(jobs);
            free(tids);
            return 0;
        }
        free(jobs);
        free(tids);
    }
#endif
    xt_dequant_rows(&job);
    return 0;
}

/* —— nk 布局的点积 GEMM：``C[i][j] = (sum_p A[i][p] * B[j][p]) * scale[j]`` ——
 *
 * ``B`` 是 ``[n, k]``、K 连续，也就是 checkpoint 的原生排布（``QWeight.wq`` 的形状）。
 * 为什么单开一条而不复用 ``xt_mm_op``：``x @ W.t()`` 在 xt 里是「B 的最后一维不连续」，
 * 只能落回 double 累加 + 逐元素 ``xt_load`` 的通用路径（每个元素一次 switch，编译器
 * 无从向量化）。nk 布局下 A 与 B 两侧都是连续的，内层是一次干净的 SIMD 点积；
 * 若 B 是 int8 加每行一个 fp32 标尺，标尺在点积算完之后只乘一次——这正是 W8A16 的
 * 融合反量化，省掉「先反量化出 2 GB bf16、再读回来」那一整趟。
 *
 * 数值口径：f32 累加，每个输出元素由单线程从头算完，所以 ``XT_THREADS=1`` 与 ``16``
 * 逐位相同；但向量宽度不同的两档（SSE2 四路 vs AVX2 八路）归约顺序不同，末位可能不一致，
 * 与 Python 回退（double）也不逐位相同——这条与 ``xt_mm_try_fast`` 同属 GEMM 例外。 */
typedef struct {
    int dta, dtb, dts, dto;
    void *c;
    const void *a, *b, *scale;
    long long n, k;
    long long a0, a1, b0, b1, c0, c1, s0;
    int has_scale;
    long long rstart, rend, jstart, jend;
} xt_nk_job;

/* 非 AVX2 档的点积：dtype 在循环外就定好，循环体里是 typed 指针 + 四路部分和。
 * 之前这里是 double + 每元素一次 ``xt_load``（一次 switch），单行 GEMV 实测 23 ms，
 * 比 AVX2 档慢 20 倍——SSE2 档不该付这个代价。四个部分和最后按固定顺序合并，所以
 * 同一档位上线程数/切分方式都不影响结果。 */
#define XT_NK_4X(LOADA, LOADB)                                   \
    for (; p + 4 <= k; p += 4) {                                 \
        p0 += LOADA(p + 0) * LOADB(p + 0);                       \
        p1 += LOADA(p + 1) * LOADB(p + 1);                       \
        p2 += LOADA(p + 2) * LOADB(p + 2);                       \
        p3 += LOADA(p + 3) * LOADB(p + 3);                       \
    }                                                            \
    for (; p < k; p++) {                                         \
        p0 += LOADA(p) * LOADB(p);                               \
    }

#define XT_A_BF16(q) xt_ld_bf16(a, (q) * 2LL)
#define XT_A_F32(q) xt_ld_f32(a, (q) * 4LL)
#define XT_B_I8(q) ((float)bi8[q])
#define XT_B_BF16(q) xt_ld_bf16(b, (q) * 2LL)
#define XT_B_F32(q) xt_ld_f32(b, (q) * 4LL)

static inline float xt_dot_nk_typed(const char *a, int dta, const char *b, int dtb,
                                    long long k) {
    const signed char *bi8 = (const signed char *)b;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    long long p = 0;
    if (dta == DT_BF16) {
        if (dtb == DT_I8) {
            XT_NK_4X(XT_A_BF16, XT_B_I8)
        } else if (dtb == DT_BF16) {
            XT_NK_4X(XT_A_BF16, XT_B_BF16)
        } else {
            XT_NK_4X(XT_A_BF16, XT_B_F32)
        }
    } else {
        if (dtb == DT_I8) {
            XT_NK_4X(XT_A_F32, XT_B_I8)
        } else if (dtb == DT_BF16) {
            XT_NK_4X(XT_A_F32, XT_B_BF16)
        } else {
            XT_NK_4X(XT_A_F32, XT_B_F32)
        }
    }
    return (p0 + p1) + (p2 + p3);
}

#undef XT_NK_4X
#undef XT_A_BF16
#undef XT_A_F32
#undef XT_B_I8
#undef XT_B_BF16
#undef XT_B_F32

/* 一个输出元素：A 的第 ``ai`` 行（字节起点 ``abase``）与 B 的第 ``j`` 行做点积。 */
static inline float xt_dot_nk(const char *a, long long a1, int dta,
                              const char *b, long long b1, int dtb, long long k) {
#if defined(__AVX2__)
    if (a1 == (dta == DT_BF16 ? 2 : 4) && b1 == xt_itemsize(dtb)
        && (dtb == DT_I8 || dtb == DT_BF16 || dtb == DT_F32)) {
        __m256 acc = _mm256_setzero_ps();
        long long p = 0;
        const int a_bf16 = dta == DT_BF16;
        for (; p + 8 <= k; p += 8) {
            __m256 av;
            if (a_bf16) {
                __m128i half = _mm_loadu_si128((const __m128i *)(a + p * 2LL));
                av = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(half), 16));
            } else {
                av = _mm256_loadu_ps((const float *)(a + p * 4LL));
            }
            __m256 bv;
            if (dtb == DT_I8) {
                bv = _mm256_cvtepi32_ps(
                    _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(b + p))));
            } else if (dtb == DT_BF16) {
                __m128i half = _mm_loadu_si128((const __m128i *)(b + p * 2LL));
                bv = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(half), 16));
            } else {
                bv = _mm256_loadu_ps((const float *)(b + p * 4LL));
            }
            acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
        }
        /* 固定的成对归约，别再让编译器按档位自己改顺序。 */
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        float total = _mm_cvtss_f32(s1);
        for (; p < k; p++) {
            float av;
            if (a_bf16) {
                av = xt_ld_bf16(a, p * 2LL);
            } else {
                av = xt_ld_f32(a, p * 4LL);
            }
            float bv = dtb == DT_I8 ? (float)((const signed char *)b)[p]
                     : dtb == DT_BF16 ? xt_ld_bf16(b, p * 2LL)
                     : xt_ld_f32(b, p * 4LL);
            total += av * bv;
        }
        return total;
    }
#endif
    {
        /* 紧凑布局（A 与 B 的行内都按元素宽度走）走定宽循环；任意步长时退回通用读。 */
        if (a1 == (dta == DT_BF16 ? 2LL : 4LL) && b1 == xt_itemsize(dtb)
            && (dta == DT_BF16 || dta == DT_F32)
            && (dtb == DT_I8 || dtb == DT_BF16 || dtb == DT_F32)) {
            return xt_dot_nk_typed(a, dta, b, dtb, k);
        }
        double acc = 0.0;
        for (long long p = 0; p < k; p++) {
            acc += xt_load(dta, a, p * a1) * xt_load(dtb, b, p * b1);
        }
        return (float)acc;
    }
}

static void xt_nk_rows(const xt_nk_job *job) {
    for (long long i = job->rstart; i < job->rend; i++) {
        const char *arow = (const char *)job->a + i * job->a0;
        const long long crow = i * job->c0;
        for (long long j = job->jstart; j < job->jend; j++) {
            const char *brow = (const char *)job->b + j * job->b0;
            float acc = xt_dot_nk(arow, job->a1, job->dta, brow, job->b1, job->dtb,
                                  job->k);
            if (job->has_scale) {
                acc *= *(const float *)((const char *)job->scale + j * job->s0);
            }
            xt_store(job->dto, job->c, crow + j * job->c1, (double)acc);
        }
    }
}

static void *xt_nk_worker(void *arg) {
    xt_nk_rows((const xt_nk_job *)arg);
    return NULL;
}

#define XT_NK_MAX_JOBS 64

int xt_mm_nk_op(int dta, int dtb, int dts, int dto, void *c, const void *a,
                const void *b, const void *scale, long long m, long long n, long long k,
                long long a0, long long a1, long long b0, long long b1,
                long long c0, long long c1, long long s0, int has_scale) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return 0;
    }
    xt_nk_job job;
    job.dta = dta;
    job.dtb = dtb;
    job.dts = dts;
    job.dto = dto;
    job.c = c;
    job.a = a;
    job.b = b;
    job.scale = scale;
    job.n = n;
    job.k = k;
    job.a0 = a0;
    job.a1 = a1;
    job.b0 = b0;
    job.b1 = b1;
    job.c0 = c0;
    job.c1 = c1;
    job.s0 = s0;
    job.has_scale = has_scale && scale != NULL;
    job.rstart = 0;
    job.rend = m;
    job.jstart = 0;
    job.jend = n;
#if XT_HAVE_THREADS
    long long threads = xt_thread_count();
    const long long per = xt_mm_split_bytes();
    if (per > 0) {
        const long long bbytes = n * k * xt_itemsize(dtb);
        const long long worth = bbytes / per;
        if (threads > worth) {
            threads = worth;
        }
    }
    const int by_rows = m >= 2 && m >= threads / 2;
    long long span = by_rows ? m : n;
    if (threads > span) {
        threads = span;
    }
    if (threads > 1 && threads <= XT_NK_MAX_JOBS) {
        pthread_t tids[XT_NK_MAX_JOBS];
        xt_nk_job jobs[XT_NK_MAX_JOBS];
        long long started = 0;
        long long t;
        for (t = 0; t + 1 < threads; t++) {
            jobs[t] = job;
            if (by_rows) {
                xt_split(m, threads, t, &jobs[t].rstart, &jobs[t].rend);
            } else {
                xt_split(n, threads, t, &jobs[t].jstart, &jobs[t].jend);
            }
            if (jobs[t].rstart >= jobs[t].rend || jobs[t].jstart >= jobs[t].jend) {
                continue;
            }
            if (pthread_create(&tids[started], NULL, xt_nk_worker, &jobs[t]) == 0) {
                started++;
            } else {
                xt_nk_rows(&jobs[t]);
            }
        }
        jobs[t] = job;
        if (by_rows) {
            xt_split(m, threads, t, &jobs[t].rstart, &jobs[t].rend);
        } else {
            xt_split(n, threads, t, &jobs[t].jstart, &jobs[t].jend);
        }
        if (jobs[t].rstart < jobs[t].rend && jobs[t].jstart < jobs[t].jend) {
            xt_nk_rows(&jobs[t]);
        }
        for (long long hit = 0; hit < started; hit++) {
            pthread_join(tids[hit], NULL);
        }
        return 0;
    }
#endif
    xt_nk_rows(&job);
    return 0;
}




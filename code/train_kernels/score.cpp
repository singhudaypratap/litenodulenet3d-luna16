// Scores 32x32x32 cubes with the small separable network (batch norm already folded into the convolutions), one cube at
// a time so that everything stays in the processor cache. Single thread, float32. Layout: planar, one n x n x n block
// per channel. Convolutions: 3x3x3 with padding 1 (zeros after normalisation), then ReLU. Stride-2 layers read the even
// and odd positions of a row from two separate arrays.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

struct Buf {
    float* p;
    explicit Buf(size_t n) : p((float*)_mm_malloc(n * sizeof(float), 64)) { std::memset(p, 0, n * sizeof(float)); }
    ~Buf() { _mm_free(p); }
    Buf(const Buf&) = delete;
};
static inline int64_t cs(int64_t n) {
    return n * n * n + 16;
}  // distance between channels; the 16 extra values keep channels from sharing cache sets
template <int VL>
struct Vt {
    typedef float T __attribute__((vector_size(VL * 4), aligned(4)));
};

// One output row of a depthwise convolution. l, m, r: the left, middle and right neighbours of every output position,
// for the first of 3 x 3 input rows; stepd, steph: distance to the next slice and row.
template <int VL>
static inline void row3(const float* const l[3], const float* const m[3], const float* const r[3], int64_t hl,
                        int64_t hm, const float* w, float b, float* y) {
    typedef typename Vt<VL>::T V;
    const V zero{};
    V a0 = zero + b, a1 = zero, a2 = zero;
    for (int kd = 0; kd < 3; kd++)
        for (int kh = 0; kh < 3; kh++) {
            const float* q = w + kd * 9 + kh * 3;
            a0 += *(const V*)(l[kd] + kh * hl) * q[0];
            a1 += *(const V*)(m[kd] + kh * hm) * q[1];
            a2 += *(const V*)(r[kd] + kh * hl) * q[2];
        }
    a0 += a1 + a2;
    *(V*)y = a0 > zero ? a0 : zero;
}

// Depthwise convolution, n^3 -> (n / s)^3 per channel, VL = n / s. t: work space whose border rows are zero.
template <int VL, int s>
static void depthwise(const float* in, float* out, int64_t C, const float* W, const float* b, float* t) {
    const int64_t n = VL * s, A = n + 2, PM = s == 1 ? VL + 8 : VL, PO = VL + 8;
    float *M = t, *O = t + A * A * PM;
    std::memset(t, 0, A * A * (PM + PO) * sizeof(float));
    for (int64_t c = 0; c < C; c++) {
        const float *x = in + c * cs(n), *w = W + 27 * c;
        float* y = out + c * cs(VL);
        for (int64_t d = 0; d < n; d++)
            for (int64_t h = 0; h < n; h++) {
                const float* r = x + (d * n + h) * n;
                const int64_t k = (d + 1) * A + h + 1;
                if (s == 1)
                    std::memcpy(M + k * PM + 1, r, VL * 4);  // M: a row with a zero on each side
                else
                    for (int q = 0; q < VL; q++) {
                        M[k * PM + q] = r[2 * q];
                        O[k * PO + 1 + q] = r[2 * q + 1];
                    }
            }
        for (int64_t d = 0; d < VL; d++)
            for (int64_t h = 0; h < VL; h++) {
                const float *l[3], *m[3], *r[3];
                for (int kd = 0; kd < 3; kd++) {
                    const int64_t k = (s * d + kd) * A + s * h;
                    l[kd] = s == 1 ? M + k * PM : O + k * PO;
                    m[kd] = s == 1 ? M + k * PM + 1 : M + k * PM;
                    r[kd] = l[kd] + (s == 1 ? 2 : 1);
                }
                row3<VL>(l, m, r, s == 1 ? PM : PO, PM, w, b[c], y + (d * VL + h) * VL);
            }
    }
}

// 1x1x1 convolution and ReLU: out[o] = relu(b[o] + sum_i in[i] W[o][i]); n^3 is a multiple of 16.
static void pointwise(const float* in, float* out, int64_t n, int64_t I, int64_t O, const float* W, const float* b) {
    const int64_t n3 = n * n * n, S = cs(n);
    const __m512 zero = _mm512_setzero_ps();
    for (int64_t z = 0; z < n3; z += 16)
        for (int64_t o = 0; o < O; o += 8) {
            __m512 a[8];
            for (int j = 0; j < 8; j++) a[j] = _mm512_set1_ps(b[o + j]);
            for (int64_t i = 0; i < I; i++) {
                const __m512 x = _mm512_loadu_ps(in + i * S + z);
                for (int j = 0; j < 8; j++) a[j] = _mm512_fmadd_ps(x, _mm512_set1_ps(W[(o + j) * I + i]), a[j]);
            }
            for (int j = 0; j < 8; j++) _mm512_storeu_ps(out + (o + j) * S + z, _mm512_max_ps(zero, a[j]));
        }
}

// First convolution (1 -> 8 channels, 32^3) together with the first depthwise convolution (stride 2, 16^3): only four
// slices of the 32^3 maps exist at a time. p: input with a border of one zero, 34 rows of length 64 per slice. ring:
// slices [slot][channel][34 rows]: 16 even values, then a zero and 16 odd values (row length 48).
static void first_two(const float* p, float* out, const float* W, const float* b, const float* dW, const float* db,
                      float* ring) {
    const int64_t A = 34, P = 64, Q = 48, CH = A * Q, SL = 8 * CH;
    const __m512 zero = _mm512_setzero_ps();
    alignas(64) float w[27 * 8];
    for (int k = 0; k < 27; k++)
        for (int c = 0; c < 8; c++) w[k * 8 + c] = W[c * 27 + k];
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
                  odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
    std::memset(ring, 0, SL * sizeof(float));  // slot 0 = the zero slice before the cube
    for (int64_t e = 0; e < 16; e++) {
        for (int64_t d = 2 * e; d < 2 * e + 2; d++) {
            float* slot = ring + ((d + 1) & 3) * SL;
            for (int64_t h = 0; h < 32; h++) {
                __m512 a[2][8];
                for (int v = 0; v < 2; v++) {
                    for (int c = 0; c < 8; c++) a[v][c] = _mm512_set1_ps(b[c]);
                    for (int kd = 0; kd < 3; kd++)
                        for (int kh = 0; kh < 3; kh++)
                            for (int kw = 0; kw < 3; kw++) {
                                const __m512 x = _mm512_loadu_ps(p + ((d + kd) * A + h + kh) * P + 16 * v + kw);
                                const float* q = w + (kd * 9 + kh * 3 + kw) * 8;
                                for (int c = 0; c < 8; c++) a[v][c] = _mm512_fmadd_ps(x, _mm512_set1_ps(q[c]), a[v][c]);
                            }
                    for (int c = 0; c < 8; c++) a[v][c] = _mm512_max_ps(zero, a[v][c]);
                }
                for (int c = 0; c < 8; c++) {
                    float* r = slot + c * CH + (h + 1) * Q;
                    _mm512_store_ps(r, _mm512_permutex2var_ps(a[0][c], even, a[1][c]));
                    _mm512_storeu_ps(r + 17, _mm512_permutex2var_ps(a[0][c], odd, a[1][c]));
                }
            }
        }
        for (int c = 0; c < 8; c++)
            for (int64_t h = 0; h < 16; h++) {
                const float *l[3], *m[3], *r[3];
                for (int kd = 0; kd < 3; kd++) {
                    m[kd] = ring + ((2 * e + kd) & 3) * SL + c * CH + 2 * h * Q;
                    l[kd] = m[kd] + 16;
                    r[kd] = m[kd] + 17;
                }
                row3<16>(l, m, r, Q, Q, dW + 27 * c, db[c], out + c * cs(16) + (e * 16 + h) * 16);
            }
    }
}

// w: all weights in the order stem W(8x27), b(8); per block depthwise W(I x 27), b(I), pointwise W(O x I), b(O); final
// W(2x64), b(2). z: two logits per cube. row(m, d, h, r) writes the 32 values of row (d, h) of cube m to r.
template <class Row>
static int score(int64_t n, const float* w, int64_t n_weights, float* z, Row row) {
    static const int ch[6] = {8, 16, 32, 32, 64, 64};
    const float *Ws = w, *bs = Ws + 216, *q = bs + 8, *dW[5], *db[5], *pW[5], *pb[5];
    for (int i = 0; i < 5; i++) {
        const int I = ch[i], O = ch[i + 1];
        dW[i] = q;
        q += 27 * I;
        db[i] = q;
        q += I;
        pW[i] = q;
        q += O * I;
        pb[i] = q;
        q += O;
    }
    const float *fW = q, *fb = q + 128;
    if (fb + 2 - w != n_weights) return 1;
    Buf p(34 * 34 * 64), a(16 * cs(16) + 64), c(16 * cs(16) + 64), t(18 * 18 * 32), ring(4 * 8 * 34 * 48);
    for (int64_t m = 0; m < n; m++) {
        for (int64_t d = 0; d < 32; d++)
            for (int64_t h = 0; h < 32; h++) row(m, d, h, p.p + ((d + 1) * 34 + h + 1) * 64 + 1);
        first_two(p.p, c.p, Ws, bs, dW[0], db[0], ring.p);
        pointwise(c.p, a.p, 16, 8, 16, pW[0], pb[0]);
        depthwise<8, 2>(a.p, c.p, 16, dW[1], db[1], t.p);
        pointwise(c.p, a.p, 8, 16, 32, pW[1], pb[1]);
        depthwise<8, 1>(a.p, c.p, 32, dW[2], db[2], t.p);
        pointwise(c.p, a.p, 8, 32, 32, pW[2], pb[2]);
        depthwise<4, 2>(a.p, c.p, 32, dW[3], db[3], t.p);
        pointwise(c.p, a.p, 4, 32, 64, pW[3], pb[3]);
        depthwise<4, 1>(a.p, c.p, 64, dW[4], db[4], t.p);
        pointwise(c.p, a.p, 4, 64, 64, pW[4], pb[4]);
        double g[64];
        for (int k = 0; k < 64; k++) {
            double s = 0;
            for (int i = 0; i < 64; i++) s += a.p[k * cs(4) + i];
            g[k] = s / 64;
        }
        for (int o = 0; o < 2; o++) {
            double s = fb[o];
            for (int k = 0; k < 64; k++) s += g[k] * fW[o * 64 + k];
            z[2 * m + o] = (float)s;
        }
    }
    return 0;
}

// u: stored 8-bit cubes, normalised here to (u / 255 - mean) / sd.
extern "C" int score_cubes(const uint8_t* u, int64_t n, const float* w, int64_t n_weights, float mean, float sd,
                           float* z) {
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = ((float)i / 255.0f - mean) / sd;
    return score(n, w, n_weights, z, [&](int64_t m, int64_t d, int64_t h, float* r) {
        const uint8_t* s = u + ((m * 32 + d) * 32 + h) * 32;
        for (int i = 0; i < 32; i++) r[i] = lut[s[i]];
    });
}

// x: cubes that are already normalised (the teacher network of Mean Teacher and FixMatch).
extern "C" int score_floats(const float* x, int64_t n, const float* w, int64_t n_weights, float* z) {
    return score(n, w, n_weights, z, [&](int64_t m, int64_t d, int64_t h, float* r) {
        std::memcpy(r, x + ((m * 32 + d) * 32 + h) * 32, 32 * 4);
    });
}

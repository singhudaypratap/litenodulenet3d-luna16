// The first layers of LiteNoduleNet3D while training, forward and backward: 3x3x3 convolution (1 -> 8 channels, padding
// 1), batch norm, ReLU, depthwise 3x3x3 convolution (stride 2, padding 1), for cubes of 32^3 float32 values. Single
// thread. Same formulas as PyTorch's layers one after the other. The work is done cube by cube, so that the 8 x 32^3
// maps stay in the processor cache; only the output y of the first convolution is kept in memory for the backward pass.
// A row of 32 values is stored as its 16 even positions followed by its 16 odd positions, which is what a stride-2
// convolution needs. Sums are single precision within a cube and double precision over the cubes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
typedef __m512 V;
static const int64_t CH = 32 * 32 * 32, CUBE = 8 * CH, P = 64, Q = 48,
                     SLICE = 34 * Q;  // P: row length of the padded input; Q: row length of a rectified map: 16 even
                                      // values, a zero, 16 odd values
struct Buf {
    float* p;
    explicit Buf(size_t n) : p((float*)_mm_malloc(n * 4, 64)) { std::memset(p, 0, n * 4); }
    ~Buf() { _mm_free(p); }
    Buf(const Buf&) = delete;
};
static inline V set(float a) { return _mm512_set1_ps(a); }
static inline V fma(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
static inline double sum(V v) {
    return _mm512_reduce_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v))) +
           _mm512_reduce_add_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)));
}

// y = first convolution of one cube. p: input with a border of zeros, natural order; w: weights as [tap][channel].
static void stem(const float* p, const float* w, float* y) {
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
                  odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
    for (int64_t d = 0; d < 32; d++)
        for (int64_t h = 0; h < 32; h++) {
            V a[2][8];
            for (int v = 0; v < 2; v++) {
                for (int c = 0; c < 8; c++) a[v][c] = _mm512_setzero_ps();
                for (int kd = 0; kd < 3; kd++)
                    for (int kh = 0; kh < 3; kh++)
                        for (int kw = 0; kw < 3; kw++) {
                            const V x = _mm512_loadu_ps(p + ((d + kd) * 34 + h + kh) * P + 16 * v + kw);
                            const float* q = w + (kd * 9 + kh * 3 + kw) * 8;
                            for (int c = 0; c < 8; c++) a[v][c] = fma(x, set(q[c]), a[v][c]);
                        }
            }
            for (int c = 0; c < 8; c++) {
                float* r = y + c * CH + (d * 32 + h) * 32;
                _mm512_store_ps(r, _mm512_permutex2var_ps(a[0][c], even, a[1][c]));
                _mm512_store_ps(r + 16, _mm512_permutex2var_ps(a[0][c], odd, a[1][c]));
            }
        }
}

// One slice of one map after batch norm and ReLU, with a border of zeros. y: 32 rows of 32.
static inline void rectify(const float* y, V a, V b, float* r) {
    const V zero = _mm512_setzero_ps();
    for (int64_t h = 0; h < 32; h++) {
        _mm512_store_ps(r + (h + 1) * Q, _mm512_max_ps(zero, fma(_mm512_load_ps(y + h * 32), a, b)));
        _mm512_storeu_ps(r + (h + 1) * Q + 17, _mm512_max_ps(zero, fma(_mm512_load_ps(y + h * 32 + 16), a, b)));
    }
}

// x: N cubes of 32^3; ws, wd: weights 8 x 27 of the two convolutions; gamma, beta: scale and shift of the batch norm.
// y: N x CUBE, kept for the backward pass. out: N x 16^3 x 8 (channels last). ab: scale and shift applied to y.
extern "C" int first_forward(const float* x, const float* ws, const float* gamma, const float* beta, const float* wd,
                             double eps, int64_t N, float* y, float* out, float* mean_out, float* var_out, float* ab) {
    if (((uintptr_t)y & 63) || N < 1) return 1;
    Buf p(34 * 34 * P), t(CUBE), ring(4 * SLICE), o(8 * 4096);
    alignas(64) float w[27 * 8];
    for (int k = 0; k < 27; k++)
        for (int c = 0; c < 8; c++) w[k * 8 + c] = ws[c * 27 + k];
    double s1[8] = {0}, s2[8] = {0};
    float m0[8];
    const double n = (double)N * CH;
    for (int64_t i = 0; i < N; i++) {
        for (int64_t d = 0; d < 32; d++)
            for (int64_t h = 0; h < 32; h++)
                std::memcpy(p.p + ((d + 1) * 34 + h + 1) * P + 1, x + i * CH + (d * 32 + h) * 32, 32 * 4);
        stem(p.p, w, t.p);
        for (int c = 0; c < 8; c++) {
            const float* q = t.p + c * CH;
            if (i == 0) {
                double s = 0;
                for (int64_t j = 0; j < CH; j++) s += q[j];
                m0[c] = (float)(s / CH);
            }  // moments around the first cube's mean: no cancellation
            const V m = set(m0[c]);
            for (int64_t b = 0; b < CH; b += 1024) {
                V u[4], v[4];
                for (int l = 0; l < 4; l++) u[l] = v[l] = _mm512_setzero_ps();
                for (int64_t j = b; j < b + 1024; j += 64)
                    for (int l = 0; l < 4; l++) {
                        const V e = _mm512_sub_ps(_mm512_load_ps(q + j + 16 * l), m);
                        u[l] = _mm512_add_ps(u[l], e);
                        v[l] = fma(e, e, v[l]);
                    }
                for (int l = 0; l < 4; l++) {
                    s1[c] += sum(u[l]);
                    s2[c] += sum(v[l]);
                }
            }
        }
        for (int64_t j = 0; j < CUBE; j += 16) _mm512_stream_ps(y + i * CUBE + j, _mm512_load_ps(t.p + j));
    }
    _mm_sfence();
    for (int c = 0; c < 8; c++) {
        const double e = s1[c] / n, mean = m0[c] + e, var = std::max(0.0, s2[c] / n - e * e),
                     k = gamma[c] / std::sqrt(var + eps);
        mean_out[c] = (float)mean;
        var_out[c] = (float)var;
        ab[c] = (float)k;
        ab[8 + c] = (float)(beta[c] - mean * k);
    }
    for (int64_t i = 0; i < N; i++) {
        for (int c = 0; c < 8; c++) {
            const float *q = y + i * CUBE + c * CH, *k = wd + 27 * c;
            const V a = set(ab[c]), b = set(ab[8 + c]);
            std::memset(ring.p, 0,
                        SLICE * 4);  // slot 0: the zero slice before the cube; slice d is in slot (d + 1) mod 4
            for (int64_t e = 0; e < 16; e++) {
                for (int64_t d = 2 * e; d < 2 * e + 2; d++) rectify(q + d * 1024, a, b, ring.p + ((d + 1) & 3) * SLICE);
                for (int64_t h = 0; h < 16; h++) {
                    V r0 = _mm512_setzero_ps(), r1 = r0, r2 = r0;
                    for (int kd = 0; kd < 3; kd++)
                        for (int kh = 0; kh < 3; kh++) {
                            const float *r = ring.p + ((2 * e + kd) & 3) * SLICE + (2 * h + kh) * Q,
                                        *f = k + kd * 9 + kh * 3;
                            r0 = fma(_mm512_loadu_ps(r + 16), set(f[0]), r0);
                            r1 = fma(_mm512_load_ps(r), set(f[1]), r1);
                            r2 = fma(_mm512_loadu_ps(r + 17), set(f[2]), r2);
                        }
                    _mm512_store_ps(o.p + c * 4096 + (e * 16 + h) * 16, _mm512_add_ps(r1, _mm512_add_ps(r0, r2)));
                }
            }
        }
        float* z = out + i * 4096 * 8;
        for (int64_t j = 0; j < 4096; j++)
            for (int c = 0; c < 8; c++) z[j * 8 + c] = o.p[c * 4096 + j];
    }
    return 0;
}

// go: gradient of the loss with respect to out (channels last). Returns the gradients of ws, gamma, beta and wd.
// With g = gradient at the batch-norm output, the gradient at y is k (g - mean(g) - (y - mean) sum(g (y - mean)) / (n
// (var + eps))), k = gamma / sqrt(var + eps). The gradient of ws is its correlation with x, so the three terms are
// correlated with x separately (A, B, D below) and combined at the end; the maps are read from memory once.
extern "C" int first_backward(const float* x, const float* y, const float* go, const float* gamma, const float* wd,
                              double eps, int64_t N, const float* mean, const float* var, const float* ab, float* gws,
                              float* ggamma, float* gbeta, float* gwd) {
    Buf X(34 * 34 * P), ring(4 * SLICE), G(8 * 256 * 32), g(1024), z(1024);
    double A[8][27] = {{0}}, D[8][27] = {{0}}, W[8][27] = {{0}}, B[27] = {0}, sg[8] = {0}, sgx[8] = {0};
    const V zero = _mm512_setzero_ps();
    for (int64_t i = 0; i < N; i++) {
        for (int64_t d = 0; d < 32; d++)
            for (int64_t h = 0; h < 32; h++) {
                const float* r = x + i * CH + (d * 32 + h) * 32;
                float* q = X.p + ((d + 1) * 34 + h + 1) * P;
                double s = 0;
                for (int w = 0; w < 16; w++) {
                    q[1 + w] = r[2 * w];
                    q[33 + w] = r[2 * w + 1];
                    s += (double)r[2 * w] + r[2 * w + 1];
                }  // even values at 1..16, odd values at 33..48, zeros around both
                const double b[3] = {s - r[31], s, s - r[0]};
                for (int kd = 0; kd < 3; kd++)
                    if (!((kd == 0 && d == 31) || (kd == 2 && d == 0)))
                        for (int kh = 0; kh < 3; kh++)
                            if (!((kh == 0 && h == 31) || (kh == 2 && h == 0)))
                                for (int kw = 0; kw < 3; kw++) B[kd * 9 + kh * 3 + kw] += b[kw];
            }
        {
            const float* q = go + i * 4096 * 8;
            for (int64_t j = 0; j < 256; j++)
                for (int w = 0; w < 16; w++)
                    for (int c = 0; c < 8; c++) G.p[(c * 256 + j) * 32 + w] = q[(j * 16 + w) * 8 + c];
        }  // 16 values and a zero per row
        for (int c = 0; c < 8; c++) {
            const float *q = y + i * CUBE + c * CH, *gc = G.p + c * 256 * 32, *k = wd + 27 * c;
            const V a = set(ab[c]), b = set(ab[8 + c]), m = set(mean[c]);
            V va[27], vd[27], vw[27], ug[2] = {zero, zero}, ux[2] = {zero, zero};
            for (int j = 0; j < 27; j++) va[j] = vd[j] = vw[j] = zero;
            std::memset(ring.p, 0, SLICE * 4);
            for (int64_t e = 0; e < 16; e++) {
                for (int64_t d = 2 * e; d < 2 * e + 2; d++)
                    rectify(q + d * 1024, a, b, ring.p + ((d + 1) & 3) * SLICE);  // gradient of the depthwise weights
                for (int kd = 0; kd < 3; kd++)
                    for (int kh = 0; kh < 3; kh++) {
                        V t[6];
                        for (V& v : t) v = zero;
                        const float* r = ring.p + ((2 * e + kd) & 3) * SLICE + kh * Q;
                        for (int64_t h = 0; h < 16; h += 2)
                            for (int u = 0; u < 2; u++) {
                                const V f = _mm512_load_ps(gc + (e * 16 + h + u) * 32);
                                const float* s = r + 2 * (h + u) * Q;
                                t[u] = fma(f, _mm512_loadu_ps(s + 16), t[u]);
                                t[2 + u] = fma(f, _mm512_load_ps(s), t[2 + u]);
                                t[4 + u] = fma(f, _mm512_loadu_ps(s + 17), t[4 + u]);
                            }
                        V* o = vw + kd * 9 + kh * 3;
                        for (int j = 0; j < 3; j++) o[j] = _mm512_add_ps(o[j], _mm512_add_ps(t[2 * j], t[2 * j + 1]));
                    }
            }
            for (int64_t d = 0; d < 32; d++) {
                for (int64_t h = 0; h < 32; h++) {
                    V E = zero, O = zero;  // gradient at the ReLU output, from every output row that saw this input row
                    for (int kd = 0; kd < 3; kd++) {
                        const int64_t td = d - kd + 1;
                        if ((td & 1) || td < 0 || td > 30) continue;
                        for (int kh = 0; kh < 3; kh++) {
                            const int64_t th = h - kh + 1;
                            if ((th & 1) || th < 0 || th > 30) continue;
                            const float *f = gc + (td / 2 * 16 + th / 2) * 32, *v = k + kd * 9 + kh * 3;
                            const V u = _mm512_load_ps(f);
                            E = fma(u, set(v[1]), E);
                            O = fma(u, set(v[2]), O);
                            O = fma(_mm512_loadu_ps(f + 1), set(v[0]), O);
                        }
                    }
                    const V ye = _mm512_load_ps(q + (d * 32 + h) * 32), yo = _mm512_load_ps(q + (d * 32 + h) * 32 + 16),
                            de = _mm512_sub_ps(ye, m), dd = _mm512_sub_ps(yo, m);
                    E = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(fma(ye, a, b), zero, _CMP_GT_OQ), E);
                    O = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(fma(yo, a, b), zero, _CMP_GT_OQ), O);
                    ug[0] = _mm512_add_ps(ug[0], E);
                    ug[1] = _mm512_add_ps(ug[1], O);
                    ux[0] = fma(E, de, ux[0]);
                    ux[1] = fma(O, dd, ux[1]);
                    _mm512_store_ps(g.p + h * 32, E);
                    _mm512_store_ps(g.p + h * 32 + 16, O);
                    _mm512_store_ps(z.p + h * 32, de);
                    _mm512_store_ps(z.p + h * 32 + 16, dd);
                }
                for (int kd = 0; kd < 3; kd++)
                    for (int kh = 0; kh < 3; kh++) {
                        V t[12];
                        for (V& v : t) v = zero;
                        const float* r =
                            X.p + ((d + kd) * 34 + kh) * P;  // correlation with the input: tap kw of an even position
                                                             // 2w is x[2w + kw - 1], of an odd position x[2w + kw]
                        for (int64_t h = 0; h < 32; h++, r += P) {
                            const V xe = _mm512_loadu_ps(r + 1), xe1 = _mm512_loadu_ps(r + 2),
                                    xo1 = _mm512_load_ps(r + 32), xo = _mm512_loadu_ps(r + 33),
                                    ge = _mm512_load_ps(g.p + h * 32), gd = _mm512_load_ps(g.p + h * 32 + 16),
                                    de = _mm512_load_ps(z.p + h * 32), dd = _mm512_load_ps(z.p + h * 32 + 16);
                            t[0] = fma(ge, xo1, t[0]);
                            t[1] = fma(gd, xe, t[1]);
                            t[2] = fma(ge, xe, t[2]);
                            t[3] = fma(gd, xo, t[3]);
                            t[4] = fma(ge, xo, t[4]);
                            t[5] = fma(gd, xe1, t[5]);
                            t[6] = fma(de, xo1, t[6]);
                            t[7] = fma(dd, xe, t[7]);
                            t[8] = fma(de, xe, t[8]);
                            t[9] = fma(dd, xo, t[9]);
                            t[10] = fma(de, xo, t[10]);
                            t[11] = fma(dd, xe1, t[11]);
                        }
                        const int j = kd * 9 + kh * 3;
                        for (int l = 0; l < 3; l++) {
                            va[j + l] = _mm512_add_ps(va[j + l], _mm512_add_ps(t[2 * l], t[2 * l + 1]));
                            vd[j + l] = _mm512_add_ps(vd[j + l], _mm512_add_ps(t[6 + 2 * l], t[7 + 2 * l]));
                        }
                    }
            }
            for (int j = 0; j < 27; j++) {
                A[c][j] += sum(va[j]);
                D[c][j] += sum(vd[j]);
                W[c][j] += sum(vw[j]);
            }
            sg[c] += sum(ug[0]) + sum(ug[1]);
            sgx[c] += sum(ux[0]) + sum(ux[1]);
        }
    }
    const double n = (double)N * CH;
    for (int c = 0; c < 8; c++) {
        const double inv = 1.0 / std::sqrt((double)var[c] + eps), k = gamma[c] * inv;
        gbeta[c] = (float)sg[c];
        ggamma[c] = (float)(sgx[c] * inv);
        for (int j = 0; j < 27; j++) {
            gws[c * 27 + j] = (float)(k * (A[c][j] - sg[c] / n * B[j] - sgx[c] * inv * inv / n * D[c][j]));
            gwd[c * 27 + j] = (float)W[c][j];
        }
    }
    return 0;
}

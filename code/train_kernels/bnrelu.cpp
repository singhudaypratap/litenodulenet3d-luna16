// Batch normalisation + ReLU for channels-last float32 tensors, single thread, with as few passes over memory as
// possible. Same formulas as PyTorch's BatchNorm3d (training mode) followed by ReLU; partial sums are single precision
// over short blocks and double precision above that. x: rows x C (rows = N*D*H*W, C = channels, last dimension
// contiguous). C is 8 or a multiple of 16 up to 256, so lane l of 16-float vector v belongs to channel (16 v + l) mod
// C.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
static const int64_t BLOCK = 256;  // vectors per channel group in one block of single-precision partial sums
static inline bool supported(int64_t n, int64_t C) { return n % 16 == 0 && (C == 8 || C % 16 == 0) && C <= 256; }
static inline void add(double* s, __m512 v, int64_t p, int64_t C) {
    alignas(64) float t[16];
    _mm512_store_ps(t, v);
    for (int l = 0; l < 16; l++) s[(16 * p + l) % C] += t[l];
}

extern "C" int bnrelu_forward(const float* x, float* out, int64_t rows, int64_t C, const float* weight,
                              const float* bias, double eps, float* mean_out, float* var_out) {
    const int64_t n = rows * C;
    if (!supported(n, C)) return 1;
    const int64_t nv = n / 16, per = C == 8 ? 1 : C / 16;
    alignas(64) float m0[256], fa[256], fb[256];
    double s1[256] = {0}, s2[256] = {0};
    // Pass 1: first and second moments around m0, the mean of the first rows (shifted moments: no cancellation when the
    // mean is large).
    const int64_t r0 = std::min<int64_t>(rows, 1024);
    double d0[256] = {0};
    for (int64_t r = 0; r < r0; r++)
        for (int64_t c = 0; c < C; c++) d0[c] += x[r * C + c];
    for (int64_t q = 0; q < 16 * per; q++) m0[q] = (float)(d0[q % C] / r0);
    for (int64_t a = 0; a < nv; a += BLOCK * per) {
        const int64_t b = std::min(nv, a + BLOCK * per);
        __m512 u[16], w[16];
        for (int64_t p = 0; p < per; p++) u[p] = w[p] = _mm512_setzero_ps();
        for (int64_t v = a; v < b; v += per)
            for (int64_t p = 0; p < per; p++) {
                const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(x + 16 * (v + p)), _mm512_load_ps(m0 + 16 * p));
                u[p] = _mm512_add_ps(u[p], d);
                w[p] = _mm512_fmadd_ps(d, d, w[p]);
            }
        for (int64_t p = 0; p < per; p++) {
            add(s1, u[p], p, C);
            add(s2, w[p], p, C);
        }
    }
    for (int64_t c = 0; c < C; c++) {
        const double e = s1[c] / rows, mean = m0[c] + e, var = std::max(0.0, s2[c] / rows - e * e);
        mean_out[c] = (float)mean;
        var_out[c] = (float)var;
        const double k = weight[c] / std::sqrt(var + eps);
        for (int64_t q = c; q < 16 * per; q += C) {
            fa[q] = (float)k;
            fb[q] = (float)(bias[c] - mean * k);
        }
    }
    // Pass 2: normalise and rectify. Streaming stores avoid reading the output into the cache first; only for tensors
    // much larger than the cache.
    const __m512 zero = _mm512_setzero_ps();
    const bool stream = n > (1 << 20) && ((uintptr_t)out & 63) == 0;
    for (int64_t v = 0; v < nv; v += per)
        for (int64_t p = 0; p < per; p++) {
            const __m512 r =
                _mm512_max_ps(zero, _mm512_fmadd_ps(_mm512_loadu_ps(x + 16 * (v + p)), _mm512_load_ps(fa + 16 * p),
                                                    _mm512_load_ps(fb + 16 * p)));
            if (stream)
                _mm512_stream_ps(out + 16 * (v + p), r);
            else
                _mm512_storeu_ps(out + 16 * (v + p), r);
        }
    if (stream) _mm_sfence();
    return 0;
}

// go: gradient of the loss with respect to the ReLU output. The mask is recomputed from x (same expression as above),
// so the output is not read again.
extern "C" int bnrelu_backward(const float* go, const float* x, float* gx, int64_t rows, int64_t C, const float* weight,
                               const float* bias, double eps, const float* mean, const float* var, const float* fa_,
                               const float* fb_, float* gweight, float* gbias) {
    const int64_t n = rows * C;
    if (!supported(n, C)) return 1;
    const int64_t nv = n / 16, per = C == 8 ? 1 : C / 16;
    const __m512 zero = _mm512_setzero_ps();
    double sg[256] = {0}, sgx[256] = {0};
    alignas(64) float M[256], A[256], B[256], K1[256], K2[256], K3[256];
    for (int64_t q = 0; q < 16 * per; q++) {
        M[q] = mean[q % C];
        A[q] = fa_[q % C];
        B[q] = fb_[q % C];
    }
    auto grad = [&](int64_t v, int64_t p, __m512 X) {
        const __mmask16 on = _mm512_cmp_ps_mask(
            _mm512_fmadd_ps(X, _mm512_load_ps(A + 16 * p), _mm512_load_ps(B + 16 * p)), zero, _CMP_GT_OQ);
        return _mm512_maskz_loadu_ps(on, go + 16 * (v + p));
    };
    for (int64_t a = 0; a < nv; a += BLOCK * per) {
        const int64_t b = std::min(nv, a + BLOCK * per);
        __m512 u[16], w[16];
        for (int64_t p = 0; p < per; p++) u[p] = w[p] = zero;
        for (int64_t v = a; v < b; v += per)
            for (int64_t p = 0; p < per; p++) {
                const __m512 X = _mm512_loadu_ps(x + 16 * (v + p)), g = grad(v, p, X);
                u[p] = _mm512_add_ps(u[p], g);
                w[p] = _mm512_fmadd_ps(g, _mm512_sub_ps(X, _mm512_load_ps(M + 16 * p)), w[p]);
            }
        for (int64_t p = 0; p < per; p++) {
            add(sg, u[p], p, C);
            add(sgx, w[p], p, C);
        }
    }
    // d loss / d x = weight / std * (g - mean(g) - (x - mean) * sum(g (x - mean)) / (rows (var + eps)))
    for (int64_t c = 0; c < C; c++) {
        const double inv = 1.0 / std::sqrt((double)var[c] + eps), k = weight[c] * inv,
                     k3 = k * sgx[c] * inv * inv / rows;
        gbias[c] = (float)sg[c];
        gweight[c] = (float)(sgx[c] * inv);
        for (int64_t q = c; q < 16 * per; q += C) {
            K1[q] = (float)k;
            K3[q] = (float)k3;
            K2[q] = (float)(k * sg[c] / rows);
        }
    }
    const bool stream = n > (1 << 20) && ((uintptr_t)gx & 63) == 0;
    for (int64_t v = 0; v < nv; v += per)
        for (int64_t p = 0; p < per; p++) {
            const __m512 X = _mm512_loadu_ps(x + 16 * (v + p));
            __m512 r = _mm512_fmsub_ps(grad(v, p, X), _mm512_load_ps(K1 + 16 * p), _mm512_load_ps(K2 + 16 * p));
            r = _mm512_fnmadd_ps(_mm512_sub_ps(X, _mm512_load_ps(M + 16 * p)), _mm512_load_ps(K3 + 16 * p), r);
            if (stream)
                _mm512_stream_ps(gx + 16 * (v + p), r);
            else
                _mm512_storeu_ps(gx + 16 * (v + p), r);
        }
    if (stream) _mm_sfence();
    return 0;
}

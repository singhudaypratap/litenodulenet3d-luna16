// Gradient of a depthwise 3x3x3 convolution (padding 1, stride 1 or 2, no bias) for channels-last float32 tensors,
// single thread. y[n,d,h,w,c] = sum_k x[n, s d + kd - 1, s h + kh - 1, s w + kw - 1, c] * weight[c,kd,kh,kw], zero
// outside x. C is 8 or a multiple of 16. gw is summed in single precision within one cube and in double precision over
// the cubes.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

template <int VL>
static void run(const float* x, const float* gy, const float* weight, float* gx, float* gw, int64_t N, int64_t C,
                const int64_t* I, const int64_t* O, int64_t s) {
    typedef float V __attribute__((vector_size(VL * 4), aligned(4)));
    const int64_t per = C / VL, WI = I[2], WO = O[2], rowi = WI * C, rowo = WO * C;
    auto ld = [](const float* p) { return *(const V*)p; };
    std::vector<float> wt(27 * C);
    for (int64_t c = 0; c < C; c++)
        for (int k = 0; k < 27; k++) wt[k * C + c] = weight[c * 27 + k];
    std::vector<double> total(27 * C, 0.0);
    std::vector<float> part(27 * C);
    alignas(64) float buf[32 * 256];
    for (int64_t n = 0; n < N; n++) {
        const float *xn = x + n * I[0] * I[1] * rowi, *gn = gy + n * O[0] * O[1] * rowo;
        float* on = gx + n * I[0] * I[1] * rowi;
        std::fill(part.begin(), part.end(), 0.f);
        // gradient of the weights: correlation of x with gy
        for (int64_t d = 0; d < O[0]; d++)
            for (int64_t h = 0; h < O[1]; h++) {
                const float* g = gn + (d * O[1] + h) * rowo;
                for (int kd = 0; kd < 3; kd++) {
                    const int64_t di = s * d + kd - 1;
                    if (di < 0 || di >= I[0]) continue;
                    for (int kh = 0; kh < 3; kh++) {
                        const int64_t hi = s * h + kh - 1;
                        if (hi < 0 || hi >= I[1]) continue;
                        const float* xr = xn + (di * I[1] + hi) * rowi;
                        float* a = part.data() + (kd * 9 + kh * 3) * C;
                        for (int64_t p = 0; p < per; p++) {
                            V a0 = ld(a + p * VL), a1 = ld(a + C + p * VL), a2 = ld(a + 2 * C + p * VL);
                            for (int64_t w = 0; w < WO; w++) {
                                const V G = ld(g + w * C + p * VL);
                                const float* q = xr + (s * w) * C + p * VL;
                                if (w > 0) a0 += G * ld(q - C);
                                a1 += G * ld(q);
                                if (s * w + 1 < WI) a2 += G * ld(q + C);
                            }
                            *(V*)(a + p * VL) = a0;
                            *(V*)(a + C + p * VL) = a1;
                            *(V*)(a + 2 * C + p * VL) = a2;
                        }
                    }
                }
            }
        for (int64_t q = 0; q < 27 * C; q++) total[q] += part[q];
        // gradient of the input, one input row at a time: every output row that saw it adds its share
        for (int64_t di = 0; di < I[0]; di++)
            for (int64_t hi = 0; hi < I[1]; hi++) {
                std::memset(buf, 0, rowi * sizeof(float));
                for (int kd = 0; kd < 3; kd++) {
                    const int64_t td = di - kd + 1;
                    if (td < 0 || td % s || td / s >= O[0]) continue;
                    for (int kh = 0; kh < 3; kh++) {
                        const int64_t th = hi - kh + 1;
                        if (th < 0 || th % s || th / s >= O[1]) continue;
                        const float* g = gn + ((td / s) * O[1] + th / s) * rowo;
                        for (int kw = 0; kw < 3; kw++) {
                            const float* k = wt.data() + (kd * 9 + kh * 3 + kw) * C;
                            const int64_t w0 = kw == 0 ? 1 : 0,
                                          w1 = std::min(WO, (WI - kw) / s + 1);  // s w + kw - 1 in [0, WI)
                            for (int64_t p = 0; p < per; p++) {
                                const V K = ld(k + p * VL);
                                float* b = buf + (kw - 1) * C + p * VL;
                                const float* gp = g + p * VL;
                                for (int64_t w = w0; w < w1; w++) *(V*)(b + s * w * C) += ld(gp + w * C) * K;
                            }
                        }
                    }
                }
                std::memcpy(on + (di * I[1] + hi) * rowi, buf, rowi * sizeof(float));
            }
    }
    for (int64_t c = 0; c < C; c++)
        for (int k = 0; k < 27; k++) gw[c * 27 + k] = (float)total[k * C + c];
}

extern "C" int dw3_backward(const float* x, const float* gy, const float* weight, float* gx, float* gw, int64_t N,
                            int64_t C, const int64_t* I, const int64_t* O, int64_t s) {
    if (!(C == 8 || C % 16 == 0) || C > 256 || I[2] > 32 || !(s == 1 || s == 2)) return 1;
    for (int a = 0; a < 3; a++)
        if (O[a] != (I[a] - 1) / s + 1) return 2;
    if (C == 8)
        run<8>(x, gy, weight, gx, gw, N, C, I, O, s);
    else
        run<16>(x, gy, weight, gx, gw, N, C, I, O, s);
    return 0;
}

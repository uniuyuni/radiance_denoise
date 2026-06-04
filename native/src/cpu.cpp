// CPU backend: OpenMP separable box filter + guided filter, perceptual pipeline.
// Mirrors radiance_denoise/perceptual.py. Buffers are float32 (the eventual GPU
// data type); reductions use double for stability. This is the provisional
// reference implementation — correctness first, micro-optimization later.
#include "rdn/denoise.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace rdn {
namespace {

constexpr double S3 = 1.7320508075688772;  // sqrt(3)
constexpr double S2 = 1.4142135623730951;  // sqrt(2)
constexpr double S6 = 2.449489742783178;   // sqrt(6)

using Buf = std::vector<float>;

// Border-normalized box mean over a (2r+1)^2 window. Separable: horizontal sum
// then vertical sum, divided once by the true (clamped) window area. O(N).
void box_filter(const Buf& x, Buf& out, int H, int W, int r) {
    Buf hsum((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < H; ++i) {
        const float* xr = &x[(size_t)i * W];
        float* hr = &hsum[(size_t)i * W];
        std::vector<double> c(W + 1);
        c[0] = 0.0;
        for (int j = 0; j < W; ++j) c[j + 1] = c[j] + xr[j];
        for (int j = 0; j < W; ++j) {
            int lo = j - r < 0 ? 0 : j - r;
            int hi = j + r > W - 1 ? W - 1 : j + r;
            hr[j] = (float)(c[hi + 1] - c[lo]);
        }
    }
    out.resize((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < W; ++j) {
        int clo = j - r < 0 ? 0 : j - r;
        int chi = j + r > W - 1 ? W - 1 : j + r;
        int cols = chi - clo + 1;
        std::vector<double> c(H + 1);
        c[0] = 0.0;
        for (int i = 0; i < H; ++i) c[i + 1] = c[i] + hsum[(size_t)i * W + j];
        for (int i = 0; i < H; ++i) {
            int lo = i - r < 0 ? 0 : i - r;
            int hi = i + r > H - 1 ? H - 1 : i + r;
            double s = c[hi + 1] - c[lo];
            int cnt = (hi - lo + 1) * cols;
            out[(size_t)i * W + j] = (float)(s / cnt);
        }
    }
}

// Guided filter (He, Sun & Tang 2010): edge-preserving smoothing of P guided by I.
void guided_filter(const Buf& I, const Buf& P, Buf& out, int H, int W, int r, float eps) {
    size_t N = (size_t)H * W;
    Buf II(N), IP(N);
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)N; ++k) {
        II[k] = I[k] * I[k];
        IP[k] = I[k] * P[k];
    }
    Buf mI, mP, cI, cIP;
    box_filter(I, mI, H, W, r);
    box_filter(P, mP, H, W, r);
    box_filter(II, cI, H, W, r);
    box_filter(IP, cIP, H, W, r);
    Buf a(N), b(N);
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)N; ++k) {
        float var = cI[k] - mI[k] * mI[k];
        float cov = cIP[k] - mI[k] * mP[k];
        float ak = cov / (var + eps);
        a[k] = ak;
        b[k] = mP[k] - ak * mI[k];
    }
    Buf ma, mb;
    box_filter(a, ma, H, W, r);
    box_filter(b, mb, H, W, r);
    out.resize(N);
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)N; ++k) out[k] = ma[k] * I[k] + mb[k];
}

double median_copy(Buf v) {
    size_t n = v.size();
    if (n == 0) return 0.0;
    size_t m = n / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double hi = v[m];
    if (n % 2 == 1) return hi;
    double lo = *std::max_element(v.begin(), v.begin() + m);
    return 0.5 * (lo + hi);
}

double percentile_copy(Buf v, double q) {
    size_t n = v.size();
    if (n == 0) return 0.0;
    double rank = q * (double)(n - 1);
    size_t lo = (size_t)std::floor(rank);
    double frac = rank - (double)lo;
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    double a = v[lo];
    if (lo + 1 >= n) return a;
    double b = *std::min_element(v.begin() + lo + 1, v.end());
    return a + frac * (b - a);
}

// Robust noise std in the perceptual luma: MAD of the finest a-trous detail band
// (y - box_filter(y, r=1)), matching perceptual.py::_perceptual_noise.
double perceptual_noise(const Buf& y, int H, int W) {
    Buf sm;
    box_filter(y, sm, H, W, 1);
    Buf band((size_t)H * W);
    for (size_t k = 0; k < band.size(); ++k) band[k] = y[k] - sm[k];
    double med = median_copy(band);
    Buf dev(band.size());
    for (size_t k = 0; k < band.size(); ++k) dev[k] = (float)std::fabs((double)band[k] - med);
    return 1.4826 * median_copy(dev) + 1e-12;
}

}  // namespace

void denoise_cpu(const float* in, float* out, int H, int W, int C, const Params& p) {
    size_t N = (size_t)H * W;
    float gamma = p.gamma;
    float inv_gamma = 1.0f / gamma;

    // auto white = 99.5th percentile of the mean of the first min(C,3) channels.
    float white = p.white;
    int luma_ch = C < 3 ? C : 3;
    if (!(white > 0.0f)) {
        Buf lm(N);
        for (size_t k = 0; k < N; ++k) {
            double s = 0.0;
            for (int c = 0; c < luma_ch; ++c) s += in[k * C + c];
            lm[k] = (float)(s / luma_ch);
        }
        white = (float)percentile_copy(lm, 0.995) + 1e-8f;
    }

    // forward perceptual transform, per channel
    std::vector<Buf> P(C, Buf(N));
    for (size_t k = 0; k < N; ++k)
        for (int c = 0; c < C; ++c) {
            float v = in[k * C + c];
            P[c][k] = std::pow((v < 0.0f ? 0.0f : v) / white, inv_gamma);
        }

    std::vector<Buf> PD = P;  // denoised perceptual channels (default: passthrough)

    if (C >= 3) {
        Buf y(N), c1(N), c2(N);
        for (size_t k = 0; k < N; ++k) {
            double d0 = P[0][k], d1 = P[1][k], d2 = P[2][k];
            y[k] = (float)((d0 + d1 + d2) / S3);
            c1[k] = (float)((d0 - d2) / S2);
            c2[k] = (float)((d0 - 2.0 * d1 + d2) / S6);
        }
        double sig = perceptual_noise(y, H, W);
        float lum_eps = (float)std::pow(std::max(p.luminance, 0.0f) / 50.0 * sig, 2.0) + 1e-12f;
        float col_eps = (float)std::pow(std::max(p.color, 0.0f) / 50.0 * 3.0 * sig, 2.0) + 1e-12f;

        Buf yd, c1d, c2d;
        guided_filter(y, y, yd, H, W, p.lum_radius, lum_eps);
        guided_filter(yd, c1, c1d, H, W, p.color_radius, col_eps);
        guided_filter(yd, c2, c2d, H, W, p.color_radius, col_eps);

        for (size_t k = 0; k < N; ++k) {
            double Y = yd[k], A = c1d[k], B = c2d[k];
            PD[0][k] = (float)(Y / S3 + A / S2 + B / S6);
            PD[1][k] = (float)(Y / S3 - 2.0 * B / S6);
            PD[2][k] = (float)(Y / S3 - A / S2 + B / S6);
        }
    } else {
        Buf yd;
        Buf sm;
        box_filter(P[0], sm, H, W, 1);
        Buf band(N);
        for (size_t k = 0; k < N; ++k) band[k] = P[0][k] - sm[k];
        double med = median_copy(band);
        Buf dev(N);
        for (size_t k = 0; k < N; ++k) dev[k] = (float)std::fabs((double)band[k] - med);
        double sig = 1.4826 * median_copy(dev) + 1e-12;
        float lum_eps = (float)std::pow(std::max(p.luminance, 0.0f) / 50.0 * sig, 2.0) + 1e-12f;
        guided_filter(P[0], P[0], yd, H, W, p.lum_radius, lum_eps);
        PD[0] = yd;
    }

    // inverse perceptual transform -> linear
    for (size_t k = 0; k < N; ++k)
        for (int c = 0; c < C; ++c) {
            float v = PD[c][k];
            out[k * C + c] = std::pow(v < 0.0f ? 0.0f : v, gamma) * white;
        }
}

}  // namespace rdn

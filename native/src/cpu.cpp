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

// "Full strength" guided-filter regularizers in units of the perceptual noise
// std; luminance/color (0..100) then linearly blend toward this full denoise.
constexpr double LUM_K = 2.0;
constexpr double COL_K = 6.0;

using Buf = std::vector<float>;

// Border-normalized box mean over a (2r+1)^2 window. Separable: horizontal sum
// then vertical sum, divided once by the true (clamped) window area. O(N), no
// per-row allocation -- a sliding running sum (add entering, drop leaving).
void box_filter(const Buf& x, Buf& out, int H, int W, int r, Buf& hsum) {
    hsum.resize((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < H; ++i) {
        const float* xr = &x[(size_t)i * W];
        float* hr = &hsum[(size_t)i * W];
        double s = 0.0;
        int hi0 = r < W - 1 ? r : W - 1;
        for (int k = 0; k <= hi0; ++k) s += xr[k];
        for (int j = 0; j < W; ++j) {
            hr[j] = (float)s;
            int add = j + 1 + r;
            if (add < W) s += xr[add];
            int rem = j - r;
            if (rem >= 0) s -= xr[rem];
        }
    }
    out.resize((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < W; ++j) {
        int clo = j - r < 0 ? 0 : j - r;
        int chi = j + r > W - 1 ? W - 1 : j + r;
        int cols = chi - clo + 1;
        double s = 0.0;
        int hi0 = r < H - 1 ? r : H - 1;
        for (int k = 0; k <= hi0; ++k) s += hsum[(size_t)k * W + j];
        for (int i = 0; i < H; ++i) {
            int rlo = i - r < 0 ? 0 : i - r;
            int rhi = i + r > H - 1 ? H - 1 : i + r;
            out[(size_t)i * W + j] = (float)(s / ((double)(rhi - rlo + 1) * cols));
            int add = i + 1 + r;
            if (add < H) s += hsum[(size_t)add * W + j];
            int rem = i - r;
            if (rem >= 0) s -= hsum[(size_t)rem * W + j];
        }
    }
}

void box_filter(const Buf& x, Buf& out, int H, int W, int r) {
    Buf hsum;
    box_filter(x, out, H, W, r, hsum);
}

inline int ds_dim(int n, int s) { return (n + s - 1) / s; }

// Nearest-neighbour downsample (pick every s-th sample).
void downsample_nn(const Buf& x, Buf& out, int H, int W, int s, int& Ho, int& Wo) {
    Ho = ds_dim(H, s);
    Wo = ds_dim(W, s);
    out.resize((size_t)Ho * Wo);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < Ho; ++i) {
        int si = i * s < H - 1 ? i * s : H - 1;
        for (int j = 0; j < Wo; ++j) {
            int sj = j * s < W - 1 ? j * s : W - 1;
            out[(size_t)i * Wo + j] = x[(size_t)si * W + sj];
        }
    }
}

// Bilinear upsample of a low-res map (sample k <-> full position k*s) to (H,W).
void upsample_bilinear(const Buf& x, int Ho, int Wo, Buf& out, int H, int W, int s) {
    out.resize((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < H; ++i) {
        double fy = (double)i / s;
        int y0 = (int)fy;
        double wy = fy - y0;
        int y1 = y0 + 1 < Ho ? y0 + 1 : Ho - 1;
        if (y0 > Ho - 1) y0 = Ho - 1;
        for (int j = 0; j < W; ++j) {
            double fx = (double)j / s;
            int x0 = (int)fx;
            double wx = fx - x0;
            int x1 = x0 + 1 < Wo ? x0 + 1 : Wo - 1;
            if (x0 > Wo - 1) x0 = Wo - 1;
            double v00 = x[(size_t)y0 * Wo + x0], v01 = x[(size_t)y0 * Wo + x1];
            double v10 = x[(size_t)y1 * Wo + x0], v11 = x[(size_t)y1 * Wo + x1];
            double top = v00 + (v01 - v00) * wx, bot = v10 + (v11 - v10) * wx;
            out[(size_t)i * W + j] = (float)(top + (bot - top) * wy);
        }
    }
}

// Guided filter (He, Sun & Tang 2010). With s>1 it is the Fast Guided Filter
// (He & Sun 2015): a/b statistics computed on an s-subsampled grid, then a,b
// bilinearly upsampled and applied against the full-res guide -- O(N/s^2) box
// work with full-res edges. s<=1 is the exact filter (used for numpy parity).
void guided_filter(const Buf& I, const Buf& P, Buf& out, int H, int W, int r, float eps, int s) {
    size_t N = (size_t)H * W;
    if (s <= 1) {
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
        return;
    }

    int Hs, Ws;
    Buf Is, Ps;
    downsample_nn(I, Is, H, W, s, Hs, Ws);
    downsample_nn(P, Ps, H, W, s, Hs, Ws);
    size_t Ns = (size_t)Hs * Ws;
    int rs = (r + s / 2) / s;
    if (rs < 1) rs = 1;

    Buf II(Ns), IP(Ns);
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)Ns; ++k) {
        II[k] = Is[k] * Is[k];
        IP[k] = Is[k] * Ps[k];
    }
    Buf mI, mP, cI, cIP;
    box_filter(Is, mI, Hs, Ws, rs);
    box_filter(Ps, mP, Hs, Ws, rs);
    box_filter(II, cI, Hs, Ws, rs);
    box_filter(IP, cIP, Hs, Ws, rs);
    Buf a(Ns), b(Ns);
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)Ns; ++k) {
        float var = cI[k] - mI[k] * mI[k];
        float cov = cIP[k] - mI[k] * mP[k];
        float ak = cov / (var + eps);
        a[k] = ak;
        b[k] = mP[k] - ak * mI[k];
    }
    Buf mas, mbs;
    box_filter(a, mas, Hs, Ws, rs);
    box_filter(b, mbs, Hs, Ws, rs);
    Buf ma, mb;
    upsample_bilinear(mas, Hs, Ws, ma, H, W, s);
    upsample_bilinear(mbs, Hs, Ws, mb, H, W, s);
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

// Stride for subsampling global statistics (~64k samples); 1 == exact (all px).
int sample_step(int H, int W, bool exact) {
    if (exact) return 1;
    int s = (int)std::lround(std::sqrt((double)H * W / 65536.0));
    return s < 1 ? 1 : s;
}

// Robust noise std in the perceptual luma: MAD of the finest a-trous detail band
// (y - box_filter(y, r=1)), matching perceptual.py::_perceptual_noise. The median
// is taken over a strided sample (a global statistic; step==1 reproduces numpy).
double perceptual_noise(const Buf& y, int H, int W, int step) {
    Buf sm;
    box_filter(y, sm, H, W, 1);
    std::vector<float> band;
    band.reserve(((size_t)(H + step - 1) / step) * ((W + step - 1) / step));
    for (int i = 0; i < H; i += step)
        for (int j = 0; j < W; j += step) {
            size_t k = (size_t)i * W + j;
            band.push_back(y[k] - sm[k]);
        }
    double med = median_copy(band);
    for (auto& v : band) v = (float)std::fabs((double)v - med);
    return 1.4826 * median_copy(band) + 1e-12;
}

}  // namespace

void denoise_cpu(const float* in, float* out, int H, int W, int C, const Params& p) {
    size_t N = (size_t)H * W;
    float gamma = p.gamma;
    float inv_gamma = 1.0f / gamma;

    int stat_step = sample_step(H, W, p.subsample <= 1);

    // auto white = 99.5th percentile of the mean of the first min(C,3) channels
    // (over a strided sample; step==1 reproduces numpy exactly).
    float white = p.white;
    int luma_ch = C < 3 ? C : 3;
    if (!(white > 0.0f)) {
        std::vector<float> lm;
        lm.reserve(((size_t)(H + stat_step - 1) / stat_step) * ((W + stat_step - 1) / stat_step));
        for (int i = 0; i < H; i += stat_step)
            for (int j = 0; j < W; j += stat_step) {
                size_t k = (size_t)i * W + j;
                double s = 0.0;
                for (int c = 0; c < luma_ch; ++c) s += in[k * C + c];
                lm.push_back((float)(s / luma_ch));
            }
        white = (float)percentile_copy(lm, 0.995) + 1e-8f;
    }
    float inv_white = 1.0f / white;

    // forward perceptual transform, per channel
    std::vector<Buf> P(C, Buf(N));
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)N; ++k)
        for (int c = 0; c < C; ++c) {
            float v = in[(size_t)k * C + c];
            P[c][k] = std::pow((v < 0.0f ? 0.0f : v) * inv_white, inv_gamma);
        }

    std::vector<Buf> PD = P;  // denoised perceptual channels (default: passthrough)

    if (C >= 3) {
        Buf y(N), c1(N), c2(N);
#pragma omp parallel for schedule(static)
        for (long k = 0; k < (long)N; ++k) {
            double d0 = P[0][k], d1 = P[1][k], d2 = P[2][k];
            y[k] = (float)((d0 + d1 + d2) / S3);
            c1[k] = (float)((d0 - d2) / S2);
            c2[k] = (float)((d0 - 2.0 * d1 + d2) / S6);
        }
        double sig = perceptual_noise(y, H, W, stat_step);
        // Fixed full-strength filters; luminance/color (0..100) linearly blend
        // toward them (see perceptual.py / SPEC: chroma eps can't meter strength).
        float lum_eps = (float)std::pow(LUM_K * sig, 2.0) + 1e-12f;
        float col_eps = (float)std::pow(COL_K * sig, 2.0) + 1e-12f;
        float tl = std::max(p.luminance, 0.0f) / 100.0f;
        float tc = std::max(p.color, 0.0f) / 100.0f;

        int chroma_s = p.subsample < 1 ? 1 : p.subsample;
        int luma_s = chroma_s <= 1 ? 1 : chroma_s / 2;  // luma carries detail -> gentler
        Buf yf, c1f, c2f, yd(N);
        guided_filter(y, y, yf, H, W, p.lum_radius, lum_eps, luma_s);
#pragma omp parallel for schedule(static)
        for (long k = 0; k < (long)N; ++k) yd[k] = y[k] + tl * (yf[k] - y[k]);
        guided_filter(yd, c1, c1f, H, W, p.color_radius, col_eps, chroma_s);
        guided_filter(yd, c2, c2f, H, W, p.color_radius, col_eps, chroma_s);

#pragma omp parallel for schedule(static)
        for (long k = 0; k < (long)N; ++k) {
            double Y = yd[k];
            double A = c1[k] + tc * (c1f[k] - c1[k]);
            double B = c2[k] + tc * (c2f[k] - c2[k]);
            PD[0][k] = (float)(Y / S3 + A / S2 + B / S6);
            PD[1][k] = (float)(Y / S3 - 2.0 * B / S6);
            PD[2][k] = (float)(Y / S3 - A / S2 + B / S6);
        }
    } else {
        Buf yf;
        double sig = perceptual_noise(P[0], H, W, stat_step);
        float lum_eps = (float)std::pow(LUM_K * sig, 2.0) + 1e-12f;
        float tl = std::max(p.luminance, 0.0f) / 100.0f;
        int luma_s = p.subsample <= 1 ? 1 : p.subsample / 2;
        guided_filter(P[0], P[0], yf, H, W, p.lum_radius, lum_eps, luma_s);
        const Buf& p0 = P[0];
#pragma omp parallel for schedule(static)
        for (long k = 0; k < (long)N; ++k) PD[0][k] = p0[k] + tl * (yf[k] - p0[k]);
    }

    // inverse perceptual transform -> linear
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)N; ++k)
        for (int c = 0; c < C; ++c) {
            float v = PD[c][k];
            out[(size_t)k * C + c] = std::pow(v < 0.0f ? 0.0f : v, gamma) * white;
        }
}

}  // namespace rdn

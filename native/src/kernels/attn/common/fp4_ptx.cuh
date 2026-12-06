#pragma once

#include "kernels/attn/common/ptx.cuh"
#include "kernels/linear/nvfp4_format.h"

#include <cute/arch/mma_sm120.hpp>

#include <cstdint>

namespace h3::attn::fp4 {

inline constexpr float k_e2m1_max = 6.0f;
inline constexpr float k_ue4m3_max = 448.0f;
inline constexpr float k_s2_denom = 4.0f * k_ue4m3_max;
inline constexpr float k_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
inline constexpr float k_log2_e2m1_max = 2.58496250072f;
inline constexpr float k_log2_ue4m3_max = 8.80735492206f;
inline constexpr float k_fp4_rescale_tau = 0.75f;
inline constexpr float k_fp4_shift = 10.64f;
inline constexpr float k_fp8_rescale_tau = 0.75f;
inline constexpr int k_row_bytes = 64;
inline constexpr int k_vt_row_bytes = 32;

template <int Id, int Count>
__device__ __forceinline__ void bar_sync() {
  asm volatile("bar.sync %0, %1;" ::"n"(Id), "n"(Count) : "memory");
}

template <int Id, int Count>
__device__ __forceinline__ void bar_arrive() {
  asm volatile("bar.arrive %0, %1;" ::"n"(Id), "n"(Count) : "memory");
}

__device__ __forceinline__ float ex2_fma(float x) {
  constexpr float k_round_bias = 12582912.0f;
  const float xc = fmaxf(x, -127.0f);
  const float z = __fadd_rn(xc, k_round_bias);
  const float n = __fadd_rn(z, -k_round_bias);
  const float f = xc - n;
  const float p = fmaf(fmaf(fmaf(0.05506377f, f, 0.24234578f), f, 0.69325556f), f, 0.99994607f);
  const float s = __uint_as_float((__float_as_uint(z) + 127u) << 23);
  return p * s;
}

__device__ __forceinline__ std::uint8_t log_sf_ue4m3(float u, float& log2_sf, float& sf_val) {
  const bool valid = u >= -6.0f;
  const float uc = fminf(fmaxf(u, -6.0f), k_log2_ue4m3_max);
  const float kf = floorf(uc);
  const float f = uc - kf;
  const int m = __float2int_rn(fmaf(fmaf(2.65167199f, f, 5.30996113f), f, 0.0f));
  const int code = min(((static_cast<int>(kf) + 7) << 3) + m, 0x7E);
  sf_val = valid ? __uint_as_float(static_cast<std::uint32_t>(code + 960) << 20) : 0.0f;
  const float t = static_cast<float>(code & 7) * 0.125f;
  const float l2m = fmaf(fmaf(fmaf(0.17940648f, t, -0.60327842f), t, 1.42735946f), t, 0.0f);
  log2_sf = valid ? (static_cast<float>((code >> 3) - 7) + l2m) : 0.0f;
  return valid ? static_cast<std::uint8_t>(code) : 0u;
}

// Self-inverse 6-bit permutation matching Q*K^T m16n8 output slots to P*V m16n8k64 A registers without shuffles.
__host__ __device__ constexpr int slot_fp4(int k) {
  return (((k >> 5) << 2) | ((k >> 1) & 3)) * 8 + (((k >> 3) & 3) << 1) + (k & 1);
}

// XOR swizzle of 16-byte chunks for 32-byte rows (2 chunks/row; 4 rows span 128B).
__device__ __forceinline__ std::uint32_t swizzle32(int r, int c) {
  return static_cast<std::uint32_t>(r * 32 + ((c ^ ((r >> 2) & 1)) << 4));
}

// SM120 m16n8k64 scale_vec::4X (tidA=0, tidB=0): A row = (lane>>2) + (lane&1)*8, B row = lane>>2.
__device__ __forceinline__ int sf_a_row(int lane) { return (lane >> 2) + (lane & 1) * 8; }
__device__ __forceinline__ int sf_b_row(int lane) { return lane >> 2; }

__device__ __forceinline__ void mma_nvfp4(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                          std::uint32_t b1, std::uint32_t sfa, std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  using MmaAtom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cute::float_e2m1_t, cute::float_e2m1_t, float,
                                                                cute::float_ue4m3_t, 16>;
  MmaAtom::fma(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1, d[0], d[1], d[2], d[3], sfa, sfb);
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
  (void)sfa;
  (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ std::uint16_t pack_e2m1x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint16_t out;
  asm("{\n"
      ".reg .b8 b0, b1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "mov.b16 %0, {b0, b1};\n"
      "}\n"
      : "=h"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
  return out;
#else
  (void)f0;
  (void)f1;
  (void)f2;
  (void)f3;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t pack_e2m1x8(float f0, float f1, float f2, float f3, float f4, float f5,
                                                     float f6, float f7) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t out;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
#else
  (void)f0;
  (void)f1;
  (void)f2;
  (void)f3;
  (void)f4;
  (void)f5;
  (void)f6;
  (void)f7;
  __trap();
  return 0u;
#endif
}

using linear::nvfp4::decode_ue4m3;
using linear::nvfp4::encode_ue4m3;

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void decode_e2m1x4(std::uint16_t w, float (&out)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t h0, h1;
  asm("{\n"
      ".reg .b8 b0, b1;\n"
      "mov.b16 {b0, b1}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "}\n"
      : "=r"(h0), "=r"(h1)
      : "h"(w));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  out[0] = f0.x, out[1] = f0.y, out[2] = f1.x, out[3] = f1.y;
#else
  out[0] = linear::nvfp4::decode_e2m1(w & 0xFu);
  out[1] = linear::nvfp4::decode_e2m1((w >> 4) & 0xFu);
  out[2] = linear::nvfp4::decode_e2m1((w >> 8) & 0xFu);
  out[3] = linear::nvfp4::decode_e2m1((w >> 12) & 0xFu);
#endif
}

__device__ __forceinline__ void unrotate(float (&x)[4], int lane) {
  constexpr std::uint64_t lo = 0x9E3779B97F4A7C15ull, hi = 0xBF58476D1CE4E5B9ull;
  float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
  x[0] = a + c, x[1] = b + d, x[2] = a - c, x[3] = b - d;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y = __shfl_xor_sync(0xffffffffu, x[i], o);
      x[i] = lane & o ? y - x[i] : x[i] + y;
    }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = 4 * lane + i;
    const float v = x[i] * 0.08838834764831845f;
    x[i] = ((col < 64 ? lo >> col : hi >> (col - 64)) & 1) ? -v : v;
  }
}

__device__ __forceinline__ std::uint16_t quantize_row_128(const float (&x)[4], float s2, std::uint32_t& sf0_out,
                                                          std::uint32_t& sf1_out) {
  float bmax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
  const float inv_s2 = s2 > 0.f ? rcp_approx(s2) : 0.f;
  const std::uint8_t sf6 = encode_ue4m3(bmax * (inv_s2 * (1.f / 6.0f)));
  const std::uint8_t sf4 = encode_ue4m3(bmax * (inv_s2 * (1.f / 4.0f)));
  const float eff6 = decode_ue4m3(sf6) * s2;
  const float inv6 = eff6 > 0.f ? rcp_approx(eff6) : 0.f;
  std::uint16_t q_best = pack_e2m1x4(x[0] * inv6, x[1] * inv6, x[2] * inv6, x[3] * inv6);
  std::uint8_t sf_best = sf6;
  if (sf4 != sf6) {
    const float eff4 = decode_ue4m3(sf4) * s2;
    const float inv4 = eff4 > 0.f ? rcp_approx(eff4) : 0.f;
    const std::uint16_t q4 = pack_e2m1x4(x[0] * inv4, x[1] * inv4, x[2] * inv4, x[3] * inv4);
    float d6[4], d4[4];
    decode_e2m1x4(q_best, d6);
    decode_e2m1x4(q4, d4);
    float e6 = 0.f, e4 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float r6 = fmaf(d6[i], eff6, -x[i]);
      const float r4 = fmaf(d4[i], eff4, -x[i]);
      e6 = fmaf(r6, r6, e6);
      e4 = fmaf(r4, r4, e4);
    }
    e6 += __shfl_xor_sync(0xffffffffu, e6, 1);
    e6 += __shfl_xor_sync(0xffffffffu, e6, 2);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 1);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 2);
    if (e4 < e6) {
      q_best = q4;
      sf_best = sf4;
    }
  }
  const std::uint32_t s0 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 0);
  const std::uint32_t s1 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 4);
  const std::uint32_t s2b = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 8);
  const std::uint32_t s3 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 12);
  const std::uint32_t s4 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 16);
  const std::uint32_t s5 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 20);
  const std::uint32_t s6 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 24);
  const std::uint32_t s7 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 28);
  sf0_out = s0 | (s1 << 8) | (s2b << 16) | (s3 << 24);
  sf1_out = s4 | (s5 << 8) | (s6 << 16) | (s7 << 24);
  return q_best;
}

__device__ __forceinline__ void store_row_64(std::uint8_t* dst, std::uint16_t q4, int lane) {
  const std::uint32_t hi = __shfl_xor_sync(0xffffffffu, std::uint32_t(q4), 1);
  if ((lane & 1) == 0) *reinterpret_cast<std::uint32_t*>(dst + 2 * lane) = std::uint32_t(q4) | (hi << 16);
}

struct PackedP {
  std::uint32_t a[4];
  std::uint8_t sf0_lo, sf0_hi, sf1_lo, sf1_hi;
};

__device__ __forceinline__ void scores_nvfp4(std::uint32_t kt, const std::uint32_t* ks0, const std::uint32_t* ks1,
                                             const std::uint32_t (&qa)[2][4], const std::uint32_t (&sfa)[2], int lane,
                                             float (&t)[8][4]) {
  const int sfb_l = sf_b_row(lane);
  const std::uint32_t k_off0 = ptx::swizzle64((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  std::uint32_t kb0[4], kb1[4];
  ptx::ldsm4(kb0, kt + k_off0);
  ptx::ldsm4(kb1, kt + (k_off0 ^ 32u));
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int n0 = 2 * ni2, n1 = n0 + 1;
    t[n0][0] = t[n0][1] = t[n0][2] = t[n0][3] = 0.f;
    t[n1][0] = t[n1][1] = t[n1][2] = t[n1][3] = 0.f;
    const std::uint32_t sfb0_0 = ks0[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1_0 = ks0[ni2 * 16 + 8 + sfb_l];
    const std::uint32_t sfb0_1 = ks1[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1_1 = ks1[ni2 * 16 + 8 + sfb_l];
    mma_nvfp4(t[n0], qa[0], kb0[0], kb0[1], sfa[0], sfb0_0);
    mma_nvfp4(t[n1], qa[0], kb0[2], kb0[3], sfa[0], sfb1_0);
    mma_nvfp4(t[n0], qa[1], kb1[0], kb1[1], sfa[1], sfb0_1);
    mma_nvfp4(t[n1], qa[1], kb1[2], kb1[3], sfa[1], sfb1_1);
    if (ni2 + 1 < 4) {
      const std::uint32_t nxt = k_off0 + std::uint32_t((ni2 + 1) * 16 * k_row_bytes);
      ptx::ldsm4(kb0, kt + nxt);
      ptx::ldsm4(kb1, kt + (nxt ^ 32u));
    }
  }
}

__device__ __forceinline__ std::uint32_t exp_pack8_log(const float (&t)[8][4], int n0, int e_off, float qe,
                                                       float ref_b, float sf_val, float& sum_acc) {
  const float q0 = ptx::ex2(fmaf(t[n0 + 0][e_off + 0], qe, ref_b));
  const float q1 = ex2_fma(fmaf(t[n0 + 0][e_off + 1], qe, ref_b));
  const float q2 = ptx::ex2(fmaf(t[n0 + 1][e_off + 0], qe, ref_b));
  const float q3 = ex2_fma(fmaf(t[n0 + 1][e_off + 1], qe, ref_b));
  const float q4 = ptx::ex2(fmaf(t[n0 + 2][e_off + 0], qe, ref_b));
  const float q5 = ex2_fma(fmaf(t[n0 + 2][e_off + 1], qe, ref_b));
  const float q6 = ptx::ex2(fmaf(t[n0 + 3][e_off + 0], qe, ref_b));
  const float q7 = ex2_fma(fmaf(t[n0 + 3][e_off + 1], qe, ref_b));
  sum_acc = fmaf((q0 + q1) + (q2 + q3) + (q4 + q5) + (q6 + q7), sf_val, sum_acc);
  return pack_e2m1x8(q0, q1, q2, q3, q4, q5, q6, q7);
}

__device__ __forceinline__ bool softmax_pack_fp4(const float (&t)[8][4], const float (&q_eff)[2], bool live0,
                                                 bool live1, float pv_tau, float (&m)[2], float (&l)[2],
                                                 float (&o)[16][4], PackedP& out) {
  float b0_lo = fmaxf(fmaxf(fmaxf(t[0][0], t[0][1]), fmaxf(t[1][0], t[1][1])),
                      fmaxf(fmaxf(t[2][0], t[2][1]), fmaxf(t[3][0], t[3][1])));
  float b0_hi = fmaxf(fmaxf(fmaxf(t[4][0], t[4][1]), fmaxf(t[5][0], t[5][1])),
                      fmaxf(fmaxf(t[6][0], t[6][1]), fmaxf(t[7][0], t[7][1])));
  float b1_lo = fmaxf(fmaxf(fmaxf(t[0][2], t[0][3]), fmaxf(t[1][2], t[1][3])),
                      fmaxf(fmaxf(t[2][2], t[2][3]), fmaxf(t[3][2], t[3][3])));
  float b1_hi = fmaxf(fmaxf(fmaxf(t[4][2], t[4][3]), fmaxf(t[5][2], t[5][3])),
                      fmaxf(fmaxf(t[6][2], t[6][3]), fmaxf(t[7][2], t[7][3])));
  b0_lo = fmaxf(b0_lo, __shfl_xor_sync(0xffffffffu, b0_lo, 1));
  b0_hi = fmaxf(b0_hi, __shfl_xor_sync(0xffffffffu, b0_hi, 1));
  b1_lo = fmaxf(b1_lo, __shfl_xor_sync(0xffffffffu, b1_lo, 1));
  b1_hi = fmaxf(b1_hi, __shfl_xor_sync(0xffffffffu, b1_hi, 1));

  float top0 = fmaxf(b0_lo, b0_hi);
  float top1 = fmaxf(b1_lo, b1_hi);
  top0 = fmaxf(top0, __shfl_xor_sync(0xffffffffu, top0, 2)) * q_eff[0];
  top1 = fmaxf(top1, __shfl_xor_sync(0xffffffffu, top1, 2)) * q_eff[1];
  if (!__any_sync(0xffffffffu, (live0 && top0 > m[0] + pv_tau) || (live1 && top1 > m[1] + pv_tau))) return false;

  const bool up0 = live0 && (top0 > m[0] + k_fp4_rescale_tau);
  const bool up1 = live1 && (top1 > m[1] + k_fp4_rescale_tau);
  if (__any_sync(0xffffffffu, up0 || up1)) {
    const float a0 = up0 ? ptx::ex2(m[0] - top0) : 1.f;
    const float a1 = up1 ? ptx::ex2(m[1] - top1) : 1.f;
    m[0] = up0 ? top0 : m[0];
    m[1] = up1 ? top1 : m[1];
    l[0] *= a0;
    l[1] *= a1;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o[nt][0] *= a0, o[nt][1] *= a0;
      o[nt][2] *= a1, o[nt][3] *= a1;
    }
  }

  const float ref0 = live0 ? (k_fp4_shift - m[0]) : -3.0e38f;
  const float ref1 = live1 ? (k_fp4_shift - m[1]) : -3.0e38f;
  float l2_0l, s_0l, l2_0h, s_0h, l2_1l, s_1l, l2_1h, s_1h;
  out.sf0_lo = log_sf_ue4m3(fmaf(b0_lo, q_eff[0], ref0 - k_log2_e2m1_max), l2_0l, s_0l);
  out.sf0_hi = log_sf_ue4m3(fmaf(b0_hi, q_eff[0], ref0 - k_log2_e2m1_max), l2_0h, s_0h);
  out.sf1_lo = log_sf_ue4m3(fmaf(b1_lo, q_eff[1], ref1 - k_log2_e2m1_max), l2_1l, s_1l);
  out.sf1_hi = log_sf_ue4m3(fmaf(b1_hi, q_eff[1], ref1 - k_log2_e2m1_max), l2_1h, s_1h);

  float sum0 = 0.f, sum1 = 0.f;
  out.a[0] = exp_pack8_log(t, 0, 0, q_eff[0], ref0 - l2_0l, s_0l, sum0);
  out.a[1] = exp_pack8_log(t, 0, 2, q_eff[1], ref1 - l2_1l, s_1l, sum1);
  out.a[2] = exp_pack8_log(t, 4, 0, q_eff[0], ref0 - l2_0h, s_0h, sum0);
  out.a[3] = exp_pack8_log(t, 4, 2, q_eff[1], ref1 - l2_1h, s_1h, sum1);
  l[0] += sum0;
  l[1] += sum1;
  return true;
}

__device__ __forceinline__ void accumulate_pv_fp4(const PackedP& p, std::uint32_t v_base, const std::uint32_t* vsf,
                                                  int lane, float (&o)[16][4]) {
  const std::uint32_t v_off0 = swizzle32((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  std::uint32_t vb[2][4];
  ptx::ldsm4(vb[0], v_base + v_off0);

  const int t4 = lane & 3;
  const std::uint32_t my_lo = (t4 & 1) ? std::uint32_t(p.sf1_lo) : std::uint32_t(p.sf0_lo);
  const std::uint32_t my_hi = (t4 & 1) ? std::uint32_t(p.sf1_hi) : std::uint32_t(p.sf0_hi);
  const std::uint32_t ot_lo = __shfl_xor_sync(0xffffffffu, my_lo, 2);
  const std::uint32_t ot_hi = __shfl_xor_sync(0xffffffffu, my_hi, 2);
  const std::uint32_t b0 = (t4 & 2) ? ot_lo : my_lo;
  const std::uint32_t b1 = (t4 & 2) ? my_lo : ot_lo;
  const std::uint32_t b2 = (t4 & 2) ? ot_hi : my_hi;
  const std::uint32_t b3 = (t4 & 2) ? my_hi : ot_hi;
  const std::uint32_t sfa_p = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

  const int sfb_l = sf_b_row(lane);
#pragma unroll
  for (int ni2 = 0; ni2 < 8; ++ni2) {
    const int cur = ni2 & 1;
    if (ni2 + 1 < 8) ptx::ldsm4(vb[cur ^ 1], v_base + v_off0 + std::uint32_t((ni2 + 1) * 16 * k_vt_row_bytes));
    const std::uint32_t sfb0 = vsf[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1 = vsf[ni2 * 16 + 8 + sfb_l];
    mma_nvfp4(o[2 * ni2], p.a, vb[cur][0], vb[cur][1], sfa_p, sfb0);
    mma_nvfp4(o[2 * ni2 + 1], p.a, vb[cur][2], vb[cur][3], sfa_p, sfb1);
  }
}

__device__ __forceinline__ void unpack_row_128(const std::uint8_t* codes, std::uint32_t sf0, std::uint32_t sf1,
                                               float s2, int lane, float (&out)[4]) {
  const std::uint16_t w = *reinterpret_cast<const std::uint16_t*>(codes + 2 * lane);
  const int blk = lane >> 2;
  const std::uint8_t sf = static_cast<std::uint8_t>(((blk < 4 ? sf0 : sf1) >> ((blk & 3) * 8)) & 0xFFu);
  const float eff = decode_ue4m3(sf) * s2;
  decode_e2m1x4(w, out);
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] *= eff;
}

}

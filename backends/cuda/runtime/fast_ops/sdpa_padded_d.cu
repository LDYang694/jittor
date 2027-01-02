// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled SM80+ TensorCore 4D SDPA forward kernels for general head
// dimensions 1 <= D <= 160 (FP16 / BF16), zero-padded in shared memory to
// D_PAD in {64, 128, 160} so non-64/128 head dims (e.g. D=40/48/72/80/96/160)
// execute on TensorCores without extra global-memory padding copies.
#include "common.cuh"

namespace jittor {
namespace fast_ops_detail {
namespace {

__device__ __forceinline__ float sdpa_pad_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float sdpa_pad_expf(float x) {
    return sdpa_pad_exp2f(x * 1.44269504088896340736f);
}

__device__ __forceinline__ float sdpa_pad_center(float top) {
    return top == -CUDART_INF_F ? 0.0f : top;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 sdpa_pad_ld8_u16(const uint16_t* ptr) {
    uint4 out;
    uint16_t* dst = reinterpret_cast<uint16_t*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = ptr[i];
    return out;
}

__device__ __forceinline__ void sdpa_pad_cp16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}

template <bool IS_BF16>
__device__ __forceinline__ void sdpa_pad_mma(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    if constexpr (IS_BF16) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ void sdpa_pad_ldm4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void sdpa_pad_ldm4_t(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Self-inverse bank-conflict-free swizzle across 8-element (16-byte) chunks.
// For D_PAD=160 (20 chunks), [0..15] uses 8-chunk XOR and [16..19] uses
// 4-chunk XOR so every chunk stays strictly within [0..N_CHUNKS-1].
template <int D_PAD>
__device__ __forceinline__ int sdpa_pad_swz(int row, int col_chunk) {
    if constexpr (D_PAD == 160) {
        if (col_chunk < 16) return (col_chunk ^ (row & 7)) * 8;
        return (16 | ((col_chunk & 3) ^ (row & 3))) * 8;
    } else {
        return (col_chunk ^ (row & 7)) * 8;
    }
}
#endif

template <bool IS_BF16, bool IS_CAUSAL, bool SEQ_MAJOR, int D_PAD>
__global__ __launch_bounds__(128, D_PAD == 64 ? 4 : (D_PAD == 128 ? 3 : 2))
void k_sdpa_fwd_16f_padded(
    const uint16_t* __restrict__ Q, int64_t qsb, int64_t qsh, int64_t qss,
    const uint16_t* __restrict__ K, int64_t ksb, int64_t ksh, int64_t kss,
    const uint16_t* __restrict__ V, int64_t vsb, int64_t vsh, int64_t vss,
    uint16_t* __restrict__ O,
    int H, int group_size, int Lq, int Lk, int D, float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int N_CHUNKS = D_PAD / 8;
    constexpr int N_K16 = D_PAD / 16;
    constexpr int N_O8 = D_PAD / 8;
    static_assert((BN * N_CHUNKS) % 128 == 0, "tile chunks must divide 128 threads");

    const int q_tiles = (Lq + BM - 1) / BM;
    const int bh_count = static_cast<int>(gridDim.x / static_cast<unsigned>(q_tiles));
    const int tile = static_cast<int>(blockIdx.x / static_cast<unsigned>(bh_count));
    const int bh = static_cast<int>(
        blockIdx.x - static_cast<unsigned>(tile) * static_cast<unsigned>(bh_count));
    const int q_block = (IS_CAUSAL ? (q_tiles - 1 - tile) : tile) * BM;
    const int b = bh / H;
    const int h = bh - b * H;
    const int h_kv = (group_size == 1) ? h : (h / group_size);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = q_block + warp * 16 + (lane >> 2);
    const int col = (lane & 3) * 2;
    const int kend = IS_CAUSAL ? min(Lk, q_block + BM) : Lk;

    const uint16_t* qb = Q + static_cast<int64_t>(b) * qsb + static_cast<int64_t>(h) * qsh;
    const uint16_t* kb = K + static_cast<int64_t>(b) * ksb + static_cast<int64_t>(h_kv) * ksh;
    const uint16_t* vb = V + static_cast<int64_t>(b) * vsb + static_cast<int64_t>(h_kv) * vsh;

    __shared__ __align__(16) uint16_t sq[BM * D_PAD];
    __shared__ __align__(16) uint16_t sk[BN * D_PAD];
    __shared__ __align__(16) uint16_t sv[BN * D_PAD];

    auto load = [&](const uint16_t* src, int64_t ss, int start, int length, uint16_t* dst) {
        constexpr int ITERS = (BN * N_CHUNKS) / 128;
        const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) && ((ss & 7LL) == 0);
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            const int idx = tid + i * 128;
            const int r = idx / N_CHUNKS;
            const int chunk = idx - r * N_CHUNKS;
            const int c0 = chunk * 8;
            uint16_t* dp = dst + r * D_PAD + sdpa_pad_swz<D_PAD>(r, chunk);
            if (start + r < length && c0 < D) {
                const uint16_t* gp = src + static_cast<int64_t>(start + r) * ss + c0;
                if (c0 + 8 <= D) {
                    if (aligned) {
                        sdpa_pad_cp16(dp, gp);
                    } else {
                        *reinterpret_cast<uint4*>(dp) = sdpa_pad_ld8_u16(gp);
                    }
                } else {
                    uint4 packed = make_uint4(0, 0, 0, 0);
                    uint16_t* tmp = reinterpret_cast<uint16_t*>(&packed);
                    const int rem = D - c0;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        if (u < rem) tmp[u] = gp[u];
                    }
                    *reinterpret_cast<uint4*>(dp) = packed;
                }
            } else {
                *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    load(qb, qss, q_block, Lq, sq);
    load(qb, qss, q_block + BN, Lq, sq + BN * D_PAD);
    asm volatile("cp.async.commit_group;\n");
    load(kb, kss, 0, Lk, sk);
    asm volatile("cp.async.commit_group;\n");

    float o[N_O8][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l[2] = {0.0f, 0.0f};

    for (int k0 = 0; k0 < kend; k0 += BN) {
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        load(vb, vss, k0, Lk, sv);
        asm volatile("cp.async.commit_group;\n");

        float s[4][4] = {};
        #pragma unroll
        for (int d = 0; d < N_K16; ++d) {
            if (d * 16 >= D) break;
            uint32_t q0, q1, q2, q3;
            const int qr = warp * 16 + (lane & 15);
            sdpa_pad_ldm4(q0, q1, q2, q3,
                          sq + qr * D_PAD + sdpa_pad_swz<D_PAD>(qr, d * 2 + (lane >> 4)));
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const int r = j * 8 + (lane & 15);
                uint32_t b0, b1, b2, b3;
                sdpa_pad_ldm4(b0, b2, b1, b3,
                              sk + r * D_PAD + sdpa_pad_swz<D_PAD>(r, d * 2 + (lane >> 4)));
                sdpa_pad_mma<IS_BF16>(s[j][0], s[j][1], s[j][2], s[j][3],
                                      q0, q1, q2, q3, b0, b1);
                sdpa_pad_mma<IS_BF16>(s[j + 1][0], s[j + 1][1], s[j + 1][2], s[j + 1][3],
                                      q0, q1, q2, q3, b2, b3);
            }
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (k0 + BN < kend) {
            load(kb, kss, k0 + BN, Lk, sk);
            asm volatile("cp.async.commit_group;\n");
        }

        uint32_t p[4][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int limit = IS_CAUSAL ? min(Lk, row + i * 8 + 1) : Lk;
            float top = m[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = k0 + j * 8 + col;
                #pragma unroll
                for (int z = 0; z < 2; ++z) {
                    float& score = s[j][i * 2 + z];
                    score = __fmul_rn(score, scale);
                    if (c + z >= limit) score = -CUDART_INF_F;
                    top = ::fmaxf(top, score);
                }
            }
            top = ::fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
            top = ::fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
            const float center = sdpa_pad_center(top);
            const float alpha = sdpa_pad_expf(m[i] - center);
            m[i] = top;
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p0 = sdpa_pad_expf(s[j][i * 2] - center);
                const float p1 = sdpa_pad_expf(s[j][i * 2 + 1] - center);
                p[j][i] = pack_pair_16f<IS_BF16>(p0, p1);
                sum += p0 + p1;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            l[i] = ::fmaf(l[i], alpha, sum);
            #pragma unroll
            for (int j = 0; j < N_O8; ++j) {
                if (j * 8 >= D) break;
                o[j][i * 2] *= alpha;
                o[j][i * 2 + 1] *= alpha;
            }
        }

        #pragma unroll
        for (int t = 0; t < 4; t += 2) {
            const int r = t * 8 + (lane & 15);
            #pragma unroll
            for (int j = 0; j < N_O8; j += 2) {
                if (j * 8 >= D) break;
                uint32_t b0, b1, b2, b3;
                sdpa_pad_ldm4_t(b0, b1, b2, b3,
                                sv + r * D_PAD + sdpa_pad_swz<D_PAD>(r, j + (lane >> 4)));
                sdpa_pad_mma<IS_BF16>(o[j][0], o[j][1], o[j][2], o[j][3],
                                      p[t][0], p[t][1], p[t + 1][0], p[t + 1][1], b0, b1);
                sdpa_pad_mma<IS_BF16>(o[j + 1][0], o[j + 1][1], o[j + 1][2], o[j + 1][3],
                                      p[t][0], p[t][1], p[t + 1][0], p[t + 1][1], b2, b3);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = row + i * 8;
        if (r < Lq) {
            const int64_t off = SEQ_MAJOR
                ? ((static_cast<int64_t>(b) * Lq + r) * H + h) * D
                : (static_cast<int64_t>(bh) * Lq + r) * D;
            const float inv = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
            #pragma unroll
            for (int j = 0; j < N_O8; ++j) {
                const int c = j * 8 + col;
                if (c >= D) break;
                if (c + 1 < D) {
                    const uint32_t packed = pack_pair_16f<IS_BF16>(
                        o[j][2 * i] * inv, o[j][2 * i + 1] * inv);
                    uint16_t* dst = O + off + c;
                    if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0) {
                        *reinterpret_cast<uint32_t*>(dst) = packed;
                    } else {
                        dst[0] = static_cast<uint16_t>(packed & 0xffffu);
                        dst[1] = static_cast<uint16_t>(packed >> 16);
                    }
                } else {
                    const uint32_t packed = pack_pair_16f<IS_BF16>(o[j][2 * i] * inv, 0.0f);
                    O[off + c] = static_cast<uint16_t>(packed & 0xffffu);
                }
            }
        }
    }
#else
    (void)Q; (void)qsb; (void)qsh; (void)qss;
    (void)K; (void)ksb; (void)ksh; (void)kss;
    (void)V; (void)vsb; (void)vsh; (void)vss;
    (void)O; (void)H; (void)group_size; (void)Lq; (void)Lk; (void)D; (void)scale;
#endif
}

template <bool IS_BF16, bool IS_CAUSAL, bool SEQ_MAJOR>
static inline void launch_sdpa_fwd_16f_padded_d(
    const void* q, const void* k, const void* v, void* out,
    int64_t bh, int Hq, int group_size, int Lq, int Lk, int D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    float scale, cudaStream_t st
) {
    const int64_t q_tiles = (Lq + 63) / 64;
    const dim3 grid(static_cast<unsigned int>(bh * q_tiles));
    if (D <= 64) {
        k_sdpa_fwd_16f_padded<IS_BF16, IS_CAUSAL, SEQ_MAJOR, 64><<<grid, 128, 0, st>>>(
            static_cast<const uint16_t*>(q), q_sb, q_sh, q_ss,
            static_cast<const uint16_t*>(k), k_sb, k_sh, k_ss,
            static_cast<const uint16_t*>(v), v_sb, v_sh, v_ss,
            static_cast<uint16_t*>(out),
            Hq, group_size, Lq, Lk, D, scale);
    } else if (D <= 128) {
        k_sdpa_fwd_16f_padded<IS_BF16, IS_CAUSAL, SEQ_MAJOR, 128><<<grid, 128, 0, st>>>(
            static_cast<const uint16_t*>(q), q_sb, q_sh, q_ss,
            static_cast<const uint16_t*>(k), k_sb, k_sh, k_ss,
            static_cast<const uint16_t*>(v), v_sb, v_sh, v_ss,
            static_cast<uint16_t*>(out),
            Hq, group_size, Lq, Lk, D, scale);
    } else {
        k_sdpa_fwd_16f_padded<IS_BF16, IS_CAUSAL, SEQ_MAJOR, 160><<<grid, 128, 0, st>>>(
            static_cast<const uint16_t*>(q), q_sb, q_sh, q_ss,
            static_cast<const uint16_t*>(k), k_sb, k_sh, k_ss,
            static_cast<const uint16_t*>(v), v_sb, v_sh, v_ss,
            static_cast<uint16_t*>(out),
            Hq, group_size, Lq, Lk, D, scale);
    }
}

} // namespace

void launch_sdpa_fwd_16f_padded(
    const void* q, const void* k, const void* v, void* out,
    int64_t bh, int Hq, int group_size, int Lq, int Lk, int D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    float scale, bool is_bf16, bool is_causal, bool seq_major, cudaStream_t st
) {
    if (!is_bf16) {
        if (is_causal) {
            if (seq_major) launch_sdpa_fwd_16f_padded_d<false, true, true>(q, k, v, out, bh, Hq, group_size, Lq, Lk, D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else           launch_sdpa_fwd_16f_padded_d<false, true, false>(q, k, v, out, bh, Hq, group_size, Lq, Lk, D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        } else {
            if (seq_major) launch_sdpa_fwd_16f_padded_d<false, false, true>(q, k, v, out, bh, Hq, group_size, Lq, Lk, D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else           launch_sdpa_fwd_16f_padded_d<false, false, false>(q, k, v, out, bh, Hq, group_size, Lq, Lk, D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        }
    } else {
        if (is_causal) {
            if (seq_major) launch_sdpa_fwd_16f_padded_d<true, true, true>(q, k, v, out, bh, Hq, group_size, Lq, Lk, D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else           launch_sdpa_fwd_16f_padded_d<true, true, false>(q, k, v, out, bh, Hq, group_size, Lq, Lk, D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        } else {
            if (seq_major) launch_sdpa_fwd_16f_padded_d<true, false, true>(q, k, v, out, bh, Hq, group_size, Lq, Lk, D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else           launch_sdpa_fwd_16f_padded_d<true, false, false>(q, k, v, out, bh, Hq, group_size, Lq, Lk, D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        }
    }
}

} // namespace fast_ops_detail
} // namespace jittor

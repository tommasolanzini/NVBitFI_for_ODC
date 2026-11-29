/*
 * W4 attention: one causal multi-head attention block, fp16, sequence 256, model 256,
 * 4 heads of d = 64 (docs/workloads-v2-design.md).
 *
 *  gemm_wmma (x2): QKV = X * Wqkv and Y = O * Wo on the Tensor Cores, one warp per
 *                  16x16 tile, fp32 accumulation, fp16 output
 *  attn:           one warp per (16 query rows, head): S = Q K^T (HMMA) for the key blocks
 *                  up to the diagonal, causal mask, row softmax with warp shuffles and
 *                  exp (MUFU), P in fp16, O = P V (HMMA)
 *
 *  residual:       Y = X + P, element-wise in half2 (HADD2)
 *
 * Stages kept (S5): QKV, O, P. S9: attn threads count the key blocks they processed.
 */
#include "../v2common/harness.h"
#include <mma.h>
using namespace nvcuda;

#define S 256
#define DM 256
#define HEADS 4
#define D 64

// C[M][N] = A[M][K] * B[K][N], all row-major half; one warp per 16x16 tile
__global__ void gemm_wmma(const half *A, const half *B, half *C, int M, int N, int K)
{
	__shared__ __align__(128) float st[4][16][16];
	const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
	const int t = blockIdx.x * 4 + warp;
	const int tn = N / 16;
	if (t >= (M / 16) * tn) return;
	const int r0 = (t / tn) * 16, c0 = (t % tn) * 16;
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
	wmma::fill_fragment(acc, 0.f);
	for (int k = 0; k < K; k += 16) {
		wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
		wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
		wmma::load_matrix_sync(a, A + r0 * K + k, K);
		wmma::load_matrix_sync(b, B + k * N + c0, N);
		wmma::mma_sync(acc, a, b, acc);
	}
	wmma::store_matrix_sync(&st[warp][0][0], acc, 16, wmma::mem_row_major);
	__syncwarp();
	for (int i = lane; i < 256; i += 32) C[(r0 + i / 16) * N + c0 + i % 16] = __float2half(st[warp][i / 16][i % 16]);
}

// QKV: [S][3*DM], Q at column h*D, K at DM + h*D, V at 2*DM + h*D. O: [S][DM].
__global__ void attn(const half *QKV, half *O, float scale, unsigned *cnt)
{
	__shared__ __align__(128) float Ss[16][S + 4];
	__shared__ __align__(128) half Ps[16][S + 8];
	const int qb = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
	const int ld = 3 * DM;
	const half *Q = QKV + qb * 16 * ld + h * D;
	unsigned blocks = 0;
	for (int kb = 0; kb <= qb; kb++) {
		wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
		wmma::fill_fragment(s, 0.f);
		for (int k = 0; k < D; k += 16) {
			wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q;
			wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kt;
			wmma::load_matrix_sync(q, Q + k, ld);
			wmma::load_matrix_sync(kt, QKV + kb * 16 * ld + DM + h * D + k, ld);
			wmma::mma_sync(s, q, kt, s);
		}
		wmma::store_matrix_sync(&Ss[0][kb * 16], s, S + 4, wmma::mem_row_major);
		blocks++;
	}
	__syncwarp();
	const int lim = (qb + 1) * 16; // keys of the computed blocks
	for (int r = 0; r < 16; r++) {
		const int qi = qb * 16 + r;
		float m = -INFINITY;
		for (int j = lane; j < lim; j += 32) {
			const float v = j <= qi ? Ss[r][j] * scale : -INFINITY; // causal mask
			Ss[r][j] = v;
			m = fmaxf(m, v);
		}
		for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
		float sum = 0.f;
		for (int j = lane; j < lim; j += 32) {
			const float e = __expf(Ss[r][j] - m);
			Ss[r][j] = e;
			sum += e;
		}
		for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
		const float inv = __frcp_rn(sum);
		for (int j0 = 0; j0 < lim; j0 += 32) { // the whole warp iterates: full-mask vote
			const int j = j0 + lane;
			// lanes holding a key past the diagonal write an exact zero
			const unsigned live = __ballot_sync(0xffffffffu, j <= qi);
			if (j < lim) Ps[r][j] = (live >> lane) & 1 ? __float2half(Ss[r][j] * inv) : __float2half(0.f);
		}
	}
	__syncwarp();
	for (int c = 0; c < D; c += 16) {
		wmma::fragment<wmma::accumulator, 16, 16, 16, float> o;
		wmma::fill_fragment(o, 0.f);
		for (int k = 0; k < lim; k += 16) {
			wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p;
			wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v;
			wmma::load_matrix_sync(p, &Ps[0][k], S + 8);
			wmma::load_matrix_sync(v, QKV + k * ld + 2 * DM + h * D + c, ld);
			wmma::mma_sync(o, p, v, o);
		}
		wmma::store_matrix_sync(&Ss[0][0], o, S + 4, wmma::mem_row_major);
		__syncwarp();
		for (int i = lane; i < 256; i += 32) O[(qb * 16 + i / 16) * DM + h * D + c + i % 16] = __float2half(Ss[i / 16][i % 16]);
		__syncwarp();
	}
	cnt[(blockIdx.y * gridDim.x + blockIdx.x) * 32 + lane] = blocks;
}

// Two elements per thread
__global__ void residual(const half *X, const half *P, half *Y, int count)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (2 * i >= count) return;
	reinterpret_cast<half2 *>(Y)[i] = __hadd2(reinterpret_cast<const half2 *>(X)[i], reinterpret_cast<const half2 *>(P)[i]);
}

int main()
{
	fi::Harness hs("attention");
	fi::Rng rng(31337u);
	std::vector<half> x(S * DM), wqkv(DM * 3 * DM), wo(DM * DM);
	for (auto &v : x) v = __float2half(rng.unit());
	for (auto &v : wqkv) v = __float2half(rng.unit() * 0.125f);
	for (auto &v : wo) v = __float2half(rng.unit() * 0.125f);
	half *px = (half *)hs.alloc("X", fi::INPUT, x.size() * 2, 2, x.data());
	half *pq = (half *)hs.alloc("Wqkv", fi::WEIGHT, wqkv.size() * 2, 2, wqkv.data());
	half *pw = (half *)hs.alloc("Wo", fi::WEIGHT, wo.size() * 2, 2, wo.data());
	half *qkv = (half *)hs.alloc("QKV", fi::INTER, S * 3 * DM * 2, 2);
	half *o = (half *)hs.alloc("O", fi::INTER, S * DM * 2, 2);
	half *pj = (half *)hs.alloc("P", fi::INTER, S * DM * 2, 2);
	half *y = (half *)hs.alloc("Y", fi::OUTPUT, S * DM * 2, 2);
	unsigned *cnt = (unsigned *)hs.alloc("cnt_attn", fi::HARNESS, (S / 16) * HEADS * 32 * 4, 4);
	hs.final_output("Y");
	hs.run([&]() {
		FI_LAUNCH(hs, gemm_wmma, (S / 16) * (3 * DM / 16) / 4, 128, 0, px, pq, qkv, S, 3 * DM, DM);
		FI_LAUNCH(hs, attn, dim3(S / 16, HEADS), 32, 0, qkv, o, 0.125f, cnt);
		FI_LAUNCH(hs, gemm_wmma, (S / 16) * (DM / 16) / 4, 128, 0, o, pw, pj, S, DM, DM);
		FI_LAUNCH(hs, residual, (S * DM / 2 + 255) / 256, 256, 0, px, pj, y, S * DM);
	});
	return 0;
}

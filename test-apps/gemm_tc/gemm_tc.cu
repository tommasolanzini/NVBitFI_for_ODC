/*
 * W2 gemm_tc: D = alpha * A * B + beta * C, fp16 inputs, fp32 accumulation on the
 * Tensor Cores (WMMA m16n16k16 -> HMMA), fp16 output (docs/workloads-v2-design.md).
 *
 *  gemm_tc_main:   one CTA = 4 warps = a 32x32 tile of AB; A and B tiles staged in shared
 *                  memory with cp.async (LDGSTS), double buffered over k; the k loop has a
 *                  runtime bound (uniform loop). Result in fp32 in shared, then written
 *                  as fp32 AB to the intermediate buffer
 *  gemm_tc_epilogue: D = alpha * AB + beta * C in half2 (HFMA2, F2FP packing)
 *  fi_abft_sums, fi_abft_proj: harness (S10), as in gemm_smem, from the fp16 inputs
 *
 * S9: every thread of gemm_tc_main stores the number of k-steps it ran.
 */
#include "../v2common/harness.h"
#include <mma.h>
#include <cuda_pipeline.h>
using namespace nvcuda;

#define N 256
#define BT 32 // CTA tile
#define BKT 32 // k tile

__global__ void gemm_tc_main(const half *A, const half *B, float *AB, int n, int ktiles, unsigned *cnt)
{
	__shared__ __align__(128) half As[2][BT][BKT + 8];
	__shared__ __align__(128) half Bs[2][BKT][BT + 8];
	__shared__ __align__(128) float Cs[BT][BT + 4];
	const int warp = threadIdx.x / 32;
	const int wr = (warp / 2) * 16, wc = (warp % 2) * 16;
	const int row0 = blockIdx.y * BT, col0 = blockIdx.x * BT;
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
	wmma::fill_fragment(acc, 0.f);
	// 128 threads copy 32x32 halves of A and B: 8 halves (16 B) per thread per matrix
	const int lr = threadIdx.x / 4, lc = (threadIdx.x % 4) * 8;
	auto stage = [&](int buf, int kt) {
		__pipeline_memcpy_async(&As[buf][lr][lc], &A[(row0 + lr) * n + kt * BKT + lc], 16);
		__pipeline_memcpy_async(&Bs[buf][lr][lc], &B[(kt * BKT + lr) * n + col0 + lc], 16);
		__pipeline_commit();
	};
	unsigned steps = 0;
	stage(0, 0);
	for (int kt = 0; kt < ktiles; kt++) {
		const int cur = kt & 1;
		if (kt + 1 < ktiles) {
			stage(cur ^ 1, kt + 1);
			__pipeline_wait_prior(1);
		} else {
			__pipeline_wait_prior(0);
		}
		__syncthreads();
		for (int k = 0; k < BKT; k += 16) {
			wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
			wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
			wmma::load_matrix_sync(a, &As[cur][wr][k], BKT + 8);
			wmma::load_matrix_sync(b, &Bs[cur][k][wc], BT + 8);
			wmma::mma_sync(acc, a, b, acc);
		}
		__syncthreads();
		steps++;
	}
	wmma::store_matrix_sync(&Cs[wr][wc], acc, BT + 4, wmma::mem_row_major);
	__syncthreads();
	for (int i = threadIdx.x; i < BT * BT; i += blockDim.x) {
		const int r = i / BT, c = i % BT;
		AB[(row0 + r) * n + col0 + c] = Cs[r][c];
	}
	cnt[(blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x] = steps;
}

// Two elements per thread, in half2
__global__ void gemm_tc_epilogue(const float *AB, const half *C, half *D, float alpha, float beta, int count)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (2 * i >= count) return;
	const half2 ab = __floats2half2_rn(AB[2 * i], AB[2 * i + 1]);
	const half2 c = reinterpret_cast<const half2 *>(C)[i];
	const half2 al = __float2half2_rn(alpha), be = __float2half2_rn(beta);
	reinterpret_cast<half2 *>(D)[i] = __hfma2(al, ab, __hmul2(be, c));
}

__global__ void fi_abft_sums(const half *A, const half *B, double *u, int n)
{
	const int k = blockIdx.x * blockDim.x + threadIdx.x;
	if (k >= n) return;
	double ca = 0, rb = 0;
	for (int i = 0; i < n; i++) {
		ca += (double)__half2float(A[i * n + k]);
		rb += (double)__half2float(B[k * n + i]);
	}
	u[k] = ca;
	u[n + k] = rb;
}

__global__ void fi_abft_proj(const half *A, const half *B, const double *u, double *rc, int n)
{
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= n) return;
	double r = 0, c = 0;
	for (int k = 0; k < n; k++) {
		r += u[k] * (double)__half2float(B[k * n + j]);
		c += (double)__half2float(A[j * n + k]) * u[n + k];
	}
	rc[j] = r;
	rc[n + j] = c;
}

int main()
{
	fi::Harness h("gemm_tc");
	static half ha[N * N], hb[N * N], hc[N * N];
	fi::Rng rng(777u);
	for (int i = 0; i < N * N; i++) ha[i] = __float2half(rng.unit());
	for (int i = 0; i < N * N; i++) hb[i] = __float2half(rng.unit());
	for (int i = 0; i < N * N; i++) hc[i] = __float2half(rng.unit());
	const int tiles = N / BT;
	half *a = (half *)h.alloc("A", fi::INPUT, sizeof(ha), 2, ha);
	half *b = (half *)h.alloc("B", fi::INPUT, sizeof(hb), 2, hb);
	half *c = (half *)h.alloc("Cin", fi::INPUT, sizeof(hc), 2, hc);
	float *ab = (float *)h.alloc("AB", fi::INTER, N * N * 4, 4);
	half *d = (half *)h.alloc("D", fi::OUTPUT, sizeof(ha), 2);
	unsigned *cnt = (unsigned *)h.alloc("cnt_main", fi::HARNESS, tiles * tiles * 128 * 4, 4);
	double *u = (double *)h.alloc("abft_u", fi::HARNESS, 2 * N * 8, 8);
	double *rc = (double *)h.alloc("abft_rc", fi::HARNESS, 2 * N * 8, 8);
	h.final_output("D");
	h.run([&]() {
		FI_LAUNCH(h, gemm_tc_main, dim3(tiles, tiles), 128, 0, a, b, ab, N, N / BKT, cnt);
		FI_LAUNCH(h, gemm_tc_epilogue, (N * N / 2 + 255) / 256, 256, 0, ab, c, d, 0.5f, 0.25f, N * N);
		FI_LAUNCH(h, fi_abft_sums, (N + 127) / 128, 128, 0, a, b, u, N);
		FI_LAUNCH(h, fi_abft_proj, (N + 127) / 128, 128, 0, a, b, u, rc, N);
	});
	return 0;
}

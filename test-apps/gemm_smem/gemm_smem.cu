/*
 * W1 gemm_smem: C = A * B, fp32, 64x64 tiles staged in shared memory, 4x4 register
 * blocking (docs/workloads-v2-design.md, section 2.2).
 *
 *  gemm_tile:      the full 64x64 tiles (256 threads, each a 4x4 block of C)
 *  gemm_edge:      the elements outside the full tiles (N is not a multiple of 64),
 *                  one thread per element, bounds checks
 *  fi_abft_sums,
 *  fi_abft_proj:   harness (S10): column sums of A and row sums of B, then
 *                  r = (1^T A) B and c = A (B 1) in fp64, read from the device inputs
 *
 * S9: every thread of the GEMM kernels stores the number of k-steps it ran.
 */
#include "../v2common/harness.h"

#define N 288
#define TS 64
#define BK 16

__global__ void gemm_tile(const float *A, const float *B, float *C, int n, int ktiles, unsigned *cnt)
{
	__shared__ float As[BK][TS + 1];
	__shared__ float Bs[BK][TS];
	const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
	const int row0 = blockIdx.y * TS, col0 = blockIdx.x * TS;
	float acc[4][4] = {};
	unsigned steps = 0;
	for (int kt = 0; kt < ktiles; kt++) {
		// 256 threads load a 64x16 tile of A and a 16x64 tile of B
		for (int i = threadIdx.x; i < TS * BK; i += blockDim.x) {
			const int r = i / BK, k = i % BK;
			As[k][r] = A[(row0 + r) * n + kt * BK + k];
			const int kb = i / TS, c = i % TS;
			Bs[kb][c] = B[(kt * BK + kb) * n + col0 + c];
		}
		__syncthreads();
		for (int k = 0; k < BK; k++) {
			float a[4], b[4];
			for (int i = 0; i < 4; i++) a[i] = As[k][ty * 4 + i];
			for (int j = 0; j < 4; j++) b[j] = Bs[k][tx * 4 + j];
			for (int i = 0; i < 4; i++)
				for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
		}
		__syncthreads();
		steps++;
	}
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++) C[(row0 + ty * 4 + i) * n + col0 + tx * 4 + j] = acc[i][j];
	cnt[(blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x] = steps;
}

// Elements with row >= full or col >= full
__global__ void gemm_edge(const float *A, const float *B, float *C, int n, int full, unsigned *cnt)
{
	const int t = blockIdx.x * blockDim.x + threadIdx.x;
	const int edge = n - full;
	const int strip = full * edge; // right strip: rows < full, cols >= full
	const int total = n * n - full * full;
	if (t >= total) return;
	int r, c;
	if (t < strip) {
		r = t / edge;
		c = full + t % edge;
	} else {
		r = full + (t - strip) / n;
		c = (t - strip) % n;
	}
	float acc = 0.f;
	unsigned steps = 0;
	for (int k = 0; k < n; k++) {
		acc = fmaf(A[r * n + k], B[k * n + c], acc);
		steps++;
	}
	C[r * n + c] = acc;
	cnt[t] = steps;
}

__global__ void fi_abft_sums(const float *A, const float *B, double *u, int n)
{
	const int k = blockIdx.x * blockDim.x + threadIdx.x;
	if (k >= n) return;
	double ca = 0, rb = 0;
	for (int i = 0; i < n; i++) {
		ca += (double)A[i * n + k];
		rb += (double)B[k * n + i];
	}
	u[k] = ca;
	u[n + k] = rb;
}

__global__ void fi_abft_proj(const float *A, const float *B, const double *u, double *rc, int n)
{
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= n) return;
	double r = 0, c = 0;
	for (int k = 0; k < n; k++) {
		r += u[k] * (double)B[k * n + j];
		c += (double)A[j * n + k] * u[n + k];
	}
	rc[j] = r;
	rc[n + j] = c;
}

int main()
{
	fi::Harness h("gemm_smem");
	static float ha[N * N], hb[N * N];
	fi::Rng rng(12345u);
	for (int i = 0; i < N * N; i++) ha[i] = rng.unit();
	for (int i = 0; i < N * N; i++) hb[i] = rng.unit();
	const int full = (N / TS) * TS, tiles = N / TS, edge_elems = N * N - full * full;
	const int tile_threads = tiles * tiles * 256;
	float *a = (float *)h.alloc("A", fi::INPUT, sizeof(ha), 4, ha);
	float *b = (float *)h.alloc("B", fi::INPUT, sizeof(hb), 4, hb);
	float *c = (float *)h.alloc("C", fi::OUTPUT, sizeof(ha), 4);
	unsigned *cnt_tile = (unsigned *)h.alloc("cnt_tile", fi::HARNESS, tile_threads * 4, 4);
	unsigned *cnt_edge = (unsigned *)h.alloc("cnt_edge", fi::HARNESS, edge_elems * 4, 4);
	double *u = (double *)h.alloc("abft_u", fi::HARNESS, 2 * N * 8, 8);
	double *rc = (double *)h.alloc("abft_rc", fi::HARNESS, 2 * N * 8, 8);
	h.final_output("C");
	h.run([&]() {
		FI_LAUNCH(h, gemm_tile, dim3(tiles, tiles), 256, 0, a, b, c, N, N / BK, cnt_tile);
		FI_LAUNCH(h, gemm_edge, (edge_elems + 127) / 128, 128, 0, a, b, c, N, full, cnt_edge);
		FI_LAUNCH(h, fi_abft_sums, (N + 127) / 128, 128, 0, a, b, u, N);
		FI_LAUNCH(h, fi_abft_proj, (N + 127) / 128, 128, 0, a, b, u, rc, N);
	});
	return 0;
}

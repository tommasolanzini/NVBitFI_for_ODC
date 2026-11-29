/*
 * W5 spmv: power method on a sparse matrix, y = A x, CSR, fp64 values, 32k rows with
 * power-law row lengths (graph-like), 4 iterations (docs/workloads-v2-design.md).
 *
 *  spmv_scalar:  one thread per short row (<= 32 non-zeros), from a list of rows
 *  spmv_vector:  one warp per long row, shuffle reduction in a fixed order
 *  norm_partial: per CTA sum of y^2 (fp64), warp shuffles, fixed order
 *  norm_scale:   one CTA: sum of the partials in order, sqrt, x = y / |y|
 *
 * The indirect loads through col_idx are the crash path of addr/int faults. Every
 * iteration writes its own y and x (S5), so the input x0 is never overwritten (S7).
 * S9: the threads of the spmv kernels store the non-zeros they processed.
 */
#include "../v2common/harness.h"
#include <math.h>

#define ROWS 32768
#define ITERS 4
#define LONG_ROW 32
#define NB 64 // CTAs of norm_partial

__global__ void spmv_scalar(const int *rows, int nrows, const int *rp, const int *ci, const double *val, const double *x, double *y, unsigned *cnt)
{
	const int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= nrows) return;
	const int r = rows[t];
	double s = 0.0;
	unsigned n = 0;
	for (int k = rp[r]; k < rp[r + 1]; k++) {
		s = fma(val[k], x[ci[k]], s);
		n++;
	}
	y[r] = s;
	cnt[t] = n;
}

__global__ void spmv_vector(const int *rows, int nrows, const int *rp, const int *ci, const double *val, const double *x, double *y, unsigned *cnt)
{
	const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
	if (w >= nrows) return;
	const int r = rows[w];
	double s = 0.0;
	unsigned n = 0;
	for (int k = rp[r] + lane; k < rp[r + 1]; k += 32) {
		s = fma(val[k], x[ci[k]], s);
		n++;
	}
	for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
	if (lane == 0) y[r] = s;
	cnt[w * 32 + lane] = n;
}

__global__ void norm_partial(const double *y, int n, double *part)
{
	__shared__ double sh[8];
	double s = 0.0;
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s = fma(y[i], y[i], s);
	for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
	if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = s;
	__syncthreads();
	if (threadIdx.x == 0) {
		double t = 0.0;
		for (int w = 0; w < blockDim.x / 32; w++) t += sh[w];
		part[blockIdx.x] = t;
	}
}

__global__ void norm_scale(const double *y, const double *part, int nparts, double *x, int n, double *norm)
{
	__shared__ double inv;
	if (threadIdx.x == 0) {
		double t = 0.0;
		for (int i = 0; i < nparts; i++) t += part[i];
		const double nr = sqrt(t);
		*norm = nr;
		inv = 1.0 / nr;
	}
	__syncthreads();
	for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = y[i] * inv;
}

int main()
{
	fi::Harness h("spmv");
	fi::Rng rng(2718u);
	std::vector<int> rp(ROWS + 1), ci, short_rows, long_rows;
	std::vector<double> val;
	rp[0] = 0;
	for (int r = 0; r < ROWS; r++) {
		const double u = (rng.next() % 65535 + 1) / 65536.0;
		int len = 2 + (int)(2.0 / pow(u, 0.75));
		if (len > 512) len = 512;
		for (int k = 0; k < len; k++) {
			ci.push_back(rng.next() % ROWS);
			val.push_back((double)rng.unit());
		}
		rp[r + 1] = (int)ci.size();
		(len > LONG_ROW ? long_rows : short_rows).push_back(r);
	}
	std::vector<double> x0(ROWS);
	for (auto &v : x0) v = 1.0 / sqrt((double)ROWS);
	const int nnz = (int)ci.size(), ns = (int)short_rows.size(), nl = (int)long_rows.size();
	int *prp = (int *)h.alloc("row_ptr", fi::WEIGHT, rp.size() * 4, 4, rp.data());
	int *pci = (int *)h.alloc("col_idx", fi::WEIGHT, ci.size() * 4, 4, ci.data());
	double *pval = (double *)h.alloc("values", fi::WEIGHT, val.size() * 8, 8, val.data());
	int *psr = (int *)h.alloc("short_rows", fi::WEIGHT, ns * 4, 4, short_rows.data());
	int *plr = (int *)h.alloc("long_rows", fi::WEIGHT, nl * 4, 4, long_rows.data());
	double *px0 = (double *)h.alloc("x0", fi::INPUT, ROWS * 8, 8, x0.data());
	double *y[ITERS], *x[ITERS + 1];
	x[0] = px0;
	char name[32];
	for (int i = 0; i < ITERS; i++) {
		snprintf(name, sizeof(name), "y%d", i + 1);
		y[i] = (double *)h.alloc(name, fi::INTER, ROWS * 8, 8);
		snprintf(name, sizeof(name), "x%d", i + 1);
		x[i + 1] = (double *)h.alloc(name, i + 1 == ITERS ? fi::OUTPUT : fi::INTER, ROWS * 8, 8);
	}
	double *part = (double *)h.alloc("partials", fi::INTER, ITERS * NB * 8, 8);
	double *norms = (double *)h.alloc("norms", fi::OUTPUT, ITERS * 8, 8);
	unsigned *cs = (unsigned *)h.alloc("cnt_scalar", fi::HARNESS, ITERS * ns * 4, 4);
	unsigned *cv = (unsigned *)h.alloc("cnt_vector", fi::HARNESS, ITERS * nl * 32 * 4, 4);
	h.final_output("x4");
	h.final_output("norms");
	printf("rows %d nnz %d long rows %d\n", ROWS, nnz, nl);
	h.run([&]() {
		for (int i = 0; i < ITERS; i++) {
			FI_LAUNCH(h, spmv_scalar, (ns + 127) / 128, 128, 0, psr, ns, prp, pci, pval, x[i], y[i], cs + i * ns);
			FI_LAUNCH(h, spmv_vector, (nl * 32 + 127) / 128, 128, 0, plr, nl, prp, pci, pval, x[i], y[i], cv + i * nl * 32);
			FI_LAUNCH(h, norm_partial, NB, 256, 0, y[i], ROWS, part + i * NB);
			FI_LAUNCH(h, norm_scale, 1, 256, 0, y[i], part + i * NB, NB, x[i + 1], ROWS, norms + i);
		}
	});
	return 0;
}

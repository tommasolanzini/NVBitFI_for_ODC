/*
 * W6 stencil2d: Jacobi sweeps of a 9-point stencil on a 512x512 fp32 grid, 8 iterations
 * (docs/workloads-v2-design.md).
 *
 *  stencil:  interior points; 32x8 tile plus a halo of radius r (kernel parameter) in shared
 *            memory, coefficients in __constant__ (LDC), loops over the taps with runtime
 *            bounds (uniform loop control), bounds and halo checks
 *  boundary: the border points keep the value of the input (Dirichlet)
 *
 * Ping-pong between two kept buffers (S5); the input grid is never overwritten (S7).
 * S9: every stencil thread stores the taps it applied, summed over the iterations of a pass.
 */
#include "../v2common/harness.h"

#define NX 512
#define NY 512
#define TX 32
#define TY 8
#define RMAX 2
#define ITERS 8

__constant__ float c_coef[(2 * RMAX + 1) * (2 * RMAX + 1)];

__global__ void stencil(const float *in, float *out, int nx, int ny, int r, unsigned *cnt, int first)
{
	__shared__ float tile[TY + 2 * RMAX][TX + 2 * RMAX];
	const int gx = blockIdx.x * TX + threadIdx.x, gy = blockIdx.y * TY + threadIdx.y;
	const int w = TX + 2 * r, hgt = TY + 2 * r;
	for (int i = threadIdx.y * TX + threadIdx.x; i < w * hgt; i += TX * TY) {
		const int ty = i / w, tx = i % w;
		const int y = blockIdx.y * TY + ty - r, x = blockIdx.x * TX + tx - r;
		tile[ty][tx] = (x >= 0 && x < nx && y >= 0 && y < ny) ? in[y * nx + x] : 0.f;
	}
	__syncthreads();
	if (gx < r || gy < r || gx >= nx - r || gy >= ny - r) return; // border: boundary kernel
	float s = 0.f;
	unsigned taps = 0;
	for (int dy = -r; dy <= r; dy++) {
		for (int dx = -r; dx <= r; dx++) {
			s = fmaf(c_coef[(dy + r) * (2 * r + 1) + dx + r], tile[threadIdx.y + r + dy][threadIdx.x + r + dx], s);
			taps++;
		}
	}
	out[gy * nx + gx] = s;
	const int t = (blockIdx.y * gridDim.x + blockIdx.x) * TX * TY + threadIdx.y * TX + threadIdx.x;
	cnt[t] = first ? taps : cnt[t] + taps;
}

// Border points: copy of the input grid
__global__ void boundary(const float *u0, float *out, int nx, int ny, int r)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	const int per_row = 2 * r * nx; // r rows at the top and r at the bottom
	const int rows_part = 2 * r * (ny - 2 * r); // r columns left and right of the other rows
	int x, y;
	if (i < per_row) {
		y = i / nx;
		y = y < r ? y : ny - 2 * r + y;
		x = i % nx;
	} else if (i < per_row + rows_part) {
		const int j = i - per_row;
		y = r + j / (2 * r);
		x = j % (2 * r);
		x = x < r ? x : nx - 2 * r + x;
	} else {
		return;
	}
	out[y * nx + x] = u0[y * nx + x];
}

int main()
{
	fi::Harness h("stencil2d");
	fi::Rng rng(99u);
	std::vector<float> u0(NX * NY);
	for (auto &v : u0) v = rng.unit();
	// 3x3 weights summing to 1, exact in binary
	float coef[(2 * RMAX + 1) * (2 * RMAX + 1)] = {0.0625f, 0.125f, 0.0625f, 0.125f, 0.25f, 0.125f, 0.0625f, 0.125f, 0.0625f};
	const int r = 1;
	float *pu = (float *)h.alloc("u0", fi::INPUT, u0.size() * 4, 4, u0.data());
	float *ga = (float *)h.alloc("grid_a", fi::INTER, u0.size() * 4, 4);
	float *gb = (float *)h.alloc("grid_b", fi::OUTPUT, u0.size() * 4, 4);
	const dim3 grid(NX / TX, NY / TY), block(TX, TY);
	unsigned *cnt = (unsigned *)h.alloc("cnt_stencil", fi::HARNESS, NX * NY * 4, 4);
	h.add_const("coef", c_coef, coef, sizeof(coef));
	h.final_output("grid_b");
	const int nb = 2 * r * NX + 2 * r * (NY - 2 * r);
	h.run([&]() {
		const float *src = pu;
		for (int it = 0; it < ITERS; it++) {
			float *dst = it % 2 ? gb : ga;
			FI_LAUNCH(h, stencil, grid, block, 0, src, dst, NX, NY, r, cnt, it == 0);
			FI_LAUNCH(h, boundary, (nb + 255) / 256, 256, 0, pu, dst, NX, NY, r);
			src = dst;
		}
	});
	return 0;
}

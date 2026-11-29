/*
 * W7 reduce: sum, sum of squares and max of 1M fp32 values, fp64 accumulation,
 * deterministic (docs/workloads-v2-design.md).
 *
 *  reduce_partial: fixed grid of 80 CTAs x 256 threads, grid-stride loop with a runtime
 *                  bound, warp shuffles (SHFL), warp partials in shared memory, one partial
 *                  triple per CTA; a vote counts the lanes that saw a negative value
 *  reduce_final:   one warp over the CTA partials in a fixed order
 *
 * No floating-point atomics: the result is bit-exact. S9: every thread stores its
 * loop iterations.
 */
#include "../v2common/harness.h"

#define NELEM (1 << 20)
#define NB 80
#define NT 256

__global__ void reduce_partial(const float *x, int n, double *part, unsigned *negs, unsigned *cnt)
{
	__shared__ double ssum[NT / 32], ssq[NT / 32];
	__shared__ float smax[NT / 32];
	__shared__ unsigned sneg[NT / 32];
	double s = 0.0, q = 0.0;
	float m = -INFINITY;
	unsigned it = 0, neg = 0;
	// The whole warp runs every iteration (uniform trip count): full-mask vote and shuffles
	for (int base = blockIdx.x * blockDim.x; base < n; base += gridDim.x * blockDim.x) {
		const int i = base + threadIdx.x;
		const bool in = i < n;
		const float v = in ? x[i] : 0.f;
		if (in) {
			s += (double)v;
			q = fma((double)v, (double)v, q);
			m = fmaxf(m, v);
			it++;
		}
		neg += __popc(__ballot_sync(0xffffffffu, in && v < 0.f)) > 16;
	}
	for (int o = 16; o > 0; o >>= 1) {
		s += __shfl_down_sync(0xffffffffu, s, o);
		q += __shfl_down_sync(0xffffffffu, q, o);
		m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
	}
	const int w = threadIdx.x / 32;
	if (threadIdx.x % 32 == 0) {
		ssum[w] = s;
		ssq[w] = q;
		smax[w] = m;
		sneg[w] = neg;
	}
	__syncthreads();
	if (threadIdx.x == 0) {
		double ts = 0.0, tq = 0.0;
		float tm = -INFINITY;
		unsigned tn = 0;
		for (int k = 0; k < NT / 32; k++) {
			ts += ssum[k];
			tq += ssq[k];
			tm = fmaxf(tm, smax[k]);
			tn += sneg[k];
		}
		part[3 * blockIdx.x] = ts;
		part[3 * blockIdx.x + 1] = tq;
		part[3 * blockIdx.x + 2] = (double)tm;
		negs[blockIdx.x] = tn;
	}
	cnt[blockIdx.x * blockDim.x + threadIdx.x] = it;
}

// One warp: lane l sums partials l, l+32, ... then a shuffle tree
__global__ void reduce_final(const double *part, int nparts, double *out)
{
	const int lane = threadIdx.x;
	double s = 0.0, q = 0.0, m = -INFINITY;
	for (int i = lane; i < nparts; i += 32) {
		s += part[3 * i];
		q += part[3 * i + 1];
		m = fmax(m, part[3 * i + 2]);
	}
	for (int o = 16; o > 0; o >>= 1) {
		s += __shfl_down_sync(0xffffffffu, s, o);
		q += __shfl_down_sync(0xffffffffu, q, o);
		m = fmax(m, __shfl_down_sync(0xffffffffu, m, o));
	}
	if (lane == 0) {
		out[0] = s;
		out[1] = q;
		out[2] = m;
		out[3] = q / nparts - (s / nparts) * (s / nparts); // a derived value: fp64 divide
	}
}

int main()
{
	fi::Harness h("reduce");
	fi::Rng rng(1618u);
	std::vector<float> x(NELEM);
	for (auto &v : x) v = rng.unit();
	float *px = (float *)h.alloc("x", fi::INPUT, x.size() * 4, 4, x.data());
	double *part = (double *)h.alloc("partials", fi::INTER, 3 * NB * 8, 8);
	unsigned *negs = (unsigned *)h.alloc("negs", fi::INTER, NB * 4, 4);
	double *out = (double *)h.alloc("result", fi::OUTPUT, 4 * 8, 8);
	unsigned *cnt = (unsigned *)h.alloc("cnt_partial", fi::HARNESS, NB * NT * 4, 4);
	h.final_output("result");
	h.run([&]() {
		FI_LAUNCH(h, reduce_partial, NB, NT, 0, px, NELEM, part, negs, cnt);
		FI_LAUNCH(h, reduce_final, 1, 32, 0, part, NB, out);
	});
	return 0;
}

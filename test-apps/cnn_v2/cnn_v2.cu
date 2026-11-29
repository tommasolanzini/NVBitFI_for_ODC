/*
 * W3 cnn_v2: small CNN inference, batch 32, 32x32x3 images (docs/workloads-v2-design.md).
 *
 *  conv_tc (x3):  3x3 convolution, padding 1, as an implicit GEMM on the Tensor Cores:
 *                 im2col tile gathered in shared memory (integer indexing, bounds checks),
 *                 fp16 inputs, fp32 accumulation, epilogue with the folded BatchNorm
 *                 scale/bias from __constant__ (LDC) and ReLU, fp16 output (NHWC)
 *  maxpool (x3):  2x2 max in half2 (HMNMX2)
 *  layernorm:     per image over 1024 features, warp shuffles, rsqrt (MUFU), gamma/beta
 *                 from __constant__
 *  fc:            1024 -> 10, fp32, one warp per (image, class)
 *  softmax:       exp (MUFU) and reciprocal, one warp per image
 *
 * Launch labels of the templates are "voidconv_tc<K>": the name NVBit gives (demangled,
 * spaces removed), which mem_plan.kernel_short_name matches against the timing.
 *
 * Every stage output is kept (S5). S9: the conv threads count their k-steps, the
 * layernorm threads their loop iterations.
 */
#include "../v2common/harness.h"
#include <mma.h>
using namespace nvcuda;

#define BATCH 32
#define CLASSES 10
#define FEAT 1024
#define MT 64 // output pixels per CTA

__constant__ float c_scale[16 + 32 + 64];
__constant__ float c_bias[16 + 32 + 64];
__constant__ float c_gamma[FEAT];
__constant__ float c_beta[FEAT];
__constant__ float c_fc_bias[CLASSES];

// X: [B][H][W][C] half, Wt: [kd][K] half (kd = (r*3+s)*C + c, zero rows up to kdp),
// Y: [B][H][W][K] half. M = B*H*W, multiple of MT.
template <int K>
__global__ void conv_tc(const half *X, const half *Wt, half *Y, int H, int Wd, int C, int kdp, int coff, unsigned *cnt)
{
	__shared__ __align__(128) half As[MT][16 + 8];
	__shared__ __align__(128) half Bs[16][K + 8];
	__shared__ __align__(128) float Cs[MT][K + 4];
	const int warp = threadIdx.x / 32;
	const int m0 = blockIdx.x * MT;
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[K / 16];
	for (int j = 0; j < K / 16; j++) wmma::fill_fragment(acc[j], 0.f);
	const int kdr = 9 * C;
	unsigned steps = 0;
	for (int k0 = 0; k0 < kdp; k0 += 16) {
		for (int i = threadIdx.x; i < MT * 16; i += blockDim.x) {
			const int m = m0 + i / 16, kk = k0 + i % 16;
			half v = __float2half(0.f);
			if (kk < kdr) {
				const int rs = kk / C, c = kk % C;
				const int b = m / (H * Wd), y = (m / Wd) % H + rs / 3 - 1, x = m % Wd + rs % 3 - 1;
				if (y >= 0 && y < H && x >= 0 && x < Wd) v = X[((b * H + y) * Wd + x) * C + c];
			}
			As[i / 16][i % 16] = v;
		}
		for (int i = threadIdx.x; i < 16 * K; i += blockDim.x) Bs[i / K][i % K] = Wt[(k0 + i / K) * K + i % K];
		__syncthreads();
		wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
		wmma::load_matrix_sync(a, &As[warp * 16][0], 16 + 8);
		for (int j = 0; j < K / 16; j++) {
			wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
			wmma::load_matrix_sync(bf, &Bs[0][j * 16], K + 8);
			wmma::mma_sync(acc[j], a, bf, acc[j]);
		}
		__syncthreads();
		steps++;
	}
	for (int j = 0; j < K / 16; j++) wmma::store_matrix_sync(&Cs[warp * 16][j * 16], acc[j], K + 4, wmma::mem_row_major);
	__syncthreads();
	for (int i = threadIdx.x; i < MT * K; i += blockDim.x) {
		const int m = i / K, k = i % K;
		const float v = fmaf(Cs[m][k], c_scale[coff + k], c_bias[coff + k]);
		Y[(m0 + m) * K + k] = __float2half(fmaxf(v, 0.f));
	}
	cnt[blockIdx.x * blockDim.x + threadIdx.x] = steps;
}

// 2x2 max pool, NHWC, two channels per thread
__global__ void maxpool(const half *X, half *Y, int H, int Wd, int C)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	const int c2 = C / 2, Ho = H / 2, Wo = Wd / 2;
	if (i >= BATCH * Ho * Wo * c2) return;
	const int c = i % c2, x = (i / c2) % Wo, y = (i / c2 / Wo) % Ho, b = i / c2 / Wo / Ho;
	const half2 *in = reinterpret_cast<const half2 *>(X);
	auto at = [&](int yy, int xx) { return in[((b * H + yy) * Wd + xx) * c2 + c]; };
	const half2 m = __hmax2(__hmax2(at(2 * y, 2 * x), at(2 * y, 2 * x + 1)), __hmax2(at(2 * y + 1, 2 * x), at(2 * y + 1, 2 * x + 1)));
	reinterpret_cast<half2 *>(Y)[i] = m;
}

__device__ float block_sum(float v, float *sh)
{
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
	__syncthreads();
	float s = 0.f;
	for (int w = 0; w < blockDim.x / 32; w++) s += sh[w];
	__syncthreads();
	return s;
}

// One CTA (256 threads) per image
__global__ void layernorm(const half *X, float *Y, int feat, unsigned *cnt)
{
	__shared__ float sh[8];
	const half *x = X + blockIdx.x * feat;
	float s = 0.f;
	unsigned it = 0;
	for (int i = threadIdx.x; i < feat; i += blockDim.x) {
		s += __half2float(x[i]);
		it++;
	}
	const float mean = block_sum(s, sh) / feat;
	float q = 0.f;
	for (int i = threadIdx.x; i < feat; i += blockDim.x) {
		const float d = __half2float(x[i]) - mean;
		q = fmaf(d, d, q);
		it++;
	}
	const float inv = rsqrtf(block_sum(q, sh) / feat + 1e-5f);
	for (int i = threadIdx.x; i < feat; i += blockDim.x) {
		Y[blockIdx.x * feat + i] = fmaf((__half2float(x[i]) - mean) * inv, c_gamma[i], c_beta[i]);
		it++;
	}
	cnt[blockIdx.x * blockDim.x + threadIdx.x] = it;
}

// One warp per (image, class)
__global__ void fc(const float *X, const float *Wfc, float *logits, int feat)
{
	const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
	if (w >= BATCH * CLASSES) return;
	const int b = w / CLASSES, k = w % CLASSES;
	float s = 0.f;
	for (int i = lane; i < feat; i += 32) s = fmaf(X[b * feat + i], Wfc[k * feat + i], s);
	for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
	if (lane == 0) logits[w] = s + c_fc_bias[k];
}

// One warp per image
__global__ void softmax(const float *logits, float *probs)
{
	const int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
	if (b >= BATCH) return;
	const float v = lane < CLASSES ? logits[b * CLASSES + lane] : -INFINITY;
	float m = v;
	for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
	const float e = lane < CLASSES ? __expf(v - m) : 0.f;
	float s = e;
	for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
	if (lane < CLASSES) probs[b * CLASSES + lane] = e * __frcp_rn(s);
}

static std::vector<half> weights(fi::Rng &rng, int C, int K, int kdp, float scale)
{
	std::vector<half> w(kdp * K, __float2half(0.f));
	for (int i = 0; i < 9 * C * K; i++) w[i] = __float2half(rng.unit() * scale);
	return w;
}

int main()
{
	fi::Harness h("cnn_v2");
	fi::Rng rng(4242u);
	std::vector<half> img(BATCH * 32 * 32 * 3);
	for (auto &v : img) v = __float2half(rng.unit());
	const int kdp1 = 32, kdp2 = 144, kdp3 = 288;
	std::vector<half> w1 = weights(rng, 3, 16, kdp1, 0.5f), w2 = weights(rng, 16, 32, kdp2, 0.25f), w3 = weights(rng, 32, 64, kdp3, 0.125f);
	std::vector<float> wfc(CLASSES * FEAT);
	for (auto &v : wfc) v = rng.unit() * 0.0625f;
	float scale[112], bias[112], gamma[FEAT], beta[FEAT], fcb[CLASSES];
	for (int i = 0; i < 112; i++) { scale[i] = 1.f + rng.unit() * 0.25f; bias[i] = rng.unit() * 0.125f; }
	for (int i = 0; i < FEAT; i++) { gamma[i] = 1.f + rng.unit() * 0.125f; beta[i] = rng.unit() * 0.0625f; }
	for (int i = 0; i < CLASSES; i++) fcb[i] = rng.unit() * 0.125f;

	half *x = (half *)h.alloc("images", fi::INPUT, img.size() * 2, 2, img.data());
	half *pw1 = (half *)h.alloc("w1", fi::WEIGHT, w1.size() * 2, 2, w1.data());
	half *pw2 = (half *)h.alloc("w2", fi::WEIGHT, w2.size() * 2, 2, w2.data());
	half *pw3 = (half *)h.alloc("w3", fi::WEIGHT, w3.size() * 2, 2, w3.data());
	float *pwfc = (float *)h.alloc("wfc", fi::WEIGHT, wfc.size() * 4, 4, wfc.data());
	half *a1 = (half *)h.alloc("act1", fi::INTER, BATCH * 32 * 32 * 16 * 2, 2);
	half *p1 = (half *)h.alloc("pool1", fi::INTER, BATCH * 16 * 16 * 16 * 2, 2);
	half *a2 = (half *)h.alloc("act2", fi::INTER, BATCH * 16 * 16 * 32 * 2, 2);
	half *p2 = (half *)h.alloc("pool2", fi::INTER, BATCH * 8 * 8 * 32 * 2, 2);
	half *a3 = (half *)h.alloc("act3", fi::INTER, BATCH * 8 * 8 * 64 * 2, 2);
	half *p3 = (half *)h.alloc("pool3", fi::INTER, BATCH * 4 * 4 * 64 * 2, 2);
	float *ln = (float *)h.alloc("ln", fi::INTER, BATCH * FEAT * 4, 4);
	float *lg = (float *)h.alloc("logits", fi::INTER, BATCH * CLASSES * 4, 4);
	float *pr = (float *)h.alloc("probs", fi::OUTPUT, BATCH * CLASSES * 4, 4);
	const int m1 = BATCH * 32 * 32 / MT, m2 = BATCH * 16 * 16 / MT, m3 = BATCH * 8 * 8 / MT;
	unsigned *c1 = (unsigned *)h.alloc("cnt_conv1", fi::HARNESS, m1 * 128 * 4, 4);
	unsigned *c2 = (unsigned *)h.alloc("cnt_conv2", fi::HARNESS, m2 * 128 * 4, 4);
	unsigned *c3 = (unsigned *)h.alloc("cnt_conv3", fi::HARNESS, m3 * 128 * 4, 4);
	unsigned *cl = (unsigned *)h.alloc("cnt_ln", fi::HARNESS, BATCH * 256 * 4, 4);
	h.add_const("scale", c_scale, scale, sizeof(scale));
	h.add_const("bias", c_bias, bias, sizeof(bias));
	h.add_const("gamma", c_gamma, gamma, sizeof(gamma));
	h.add_const("beta", c_beta, beta, sizeof(beta));
	h.add_const("fc_bias", c_fc_bias, fcb, sizeof(fcb));
	h.final_output("probs");
	auto pool_grid = [](int H, int C) { return (BATCH * (H / 2) * (H / 2) * C / 2 + 255) / 256; };
	h.run([&]() {
		h.launch("voidconv_tc<16>", [&]() { conv_tc<16><<<m1, 128>>>(x, pw1, a1, 32, 32, 3, kdp1, 0, c1); });
		FI_LAUNCH(h, maxpool, pool_grid(32, 16), 256, 0, a1, p1, 32, 32, 16);
		h.launch("voidconv_tc<32>", [&]() { conv_tc<32><<<m2, 128>>>(p1, pw2, a2, 16, 16, 16, kdp2, 16, c2); });
		FI_LAUNCH(h, maxpool, pool_grid(16, 32), 256, 0, a2, p2, 16, 16, 32);
		h.launch("voidconv_tc<64>", [&]() { conv_tc<64><<<m3, 128>>>(p2, pw3, a3, 8, 8, 32, kdp3, 48, c3); });
		FI_LAUNCH(h, maxpool, pool_grid(8, 64), 256, 0, a3, p3, 8, 8, 64);
		FI_LAUNCH(h, layernorm, BATCH, 256, 0, p3, ln, FEAT, cl);
		FI_LAUNCH(h, fc, BATCH * CLASSES * 32 / 128, 128, 0, ln, pwfc, lg, FEAT);
		FI_LAUNCH(h, softmax, BATCH, 32, 0, lg, pr);
	});
	return 0;
}

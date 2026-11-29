// S11 feasibility (pilot cell P7): a kernel that faults on purpose, to check whether a CUDA
// lightweight coredump is written, with and without an NVBit tool, and what it contains.
//   ./crash oob | misaligned
#include <stdio.h>
#include <string.h>
#include <cuda_runtime.h>

__global__ void fault(float *p, int mode)
{
	const int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t == 37) {
		if (mode == 0) p[1 << 28] = 1.f; // far out of the allocation: MMU fault
		else *(float *)((char *)p + 2) = 1.f; // misaligned
	}
}

int main(int argc, char **argv)
{
	float *p;
	cudaMalloc(&p, 4096);
	fault<<<2, 64>>>(p, argc > 1 && !strcmp(argv[1], "misaligned"));
	cudaError_t e = cudaDeviceSynchronize();
	printf("Error: fault failed: %s\n", cudaGetErrorString(e));
	return e == cudaSuccess ? 0 : 1;
}

// Shared harness of the v2 workloads (docs/workloads-v2-design.md, section 3).
//
// Every observable signature is produced here, by the workload, never by a tool:
// a beam run produces the same files.
//
//   S1 sentinel    every non-input buffer is filled with a NaN payload before each pass
//   S2 inputs      inputs, weights and __constant__ data are read back after each pass and
//                  compared with the host copy (words and bits changed)
//   S3 canaries    each buffer is [256 B canary][data][256 B canary] in one cudaMalloc
//   S4 events      one cudaEvent after each kernel; only "last kernel completed" is a feature
//   S5 stages      intermediates are kept and written; no host sync between kernels
//   S6 alloc log   alloc.json: base and size of every allocation, before the first kernel
//   S7 passes      after a wrong final output: pass 2 on the same buffers, then pass 3
//                  after reloading inputs, weights and constants
//   S9, S10        iteration counters and ABFT vectors are ordinary HARNESS buffers of
//                  the workload; kernels named fi_* are harness code
//
// Files in the working directory:
//   alloc.json                   S6
//   output_<buffer>.bin          pass 1, every non-input buffer (final outputs, stages, harness)
//   harness.json                 per pass: progress, wrong words per buffer (if a golden
//                                exists), input/constant/canary changes; persistence class
// stdout holds only fixed text (it is compared with the golden): "<name> v2" and "done".
//
// Environment:
//   APP_DIR          directory of golden_output_<buffer>.bin (no golden: no re-execution)
//   FI_FORCE_PASSES  1: run passes 2 and 3 also when pass 1 is correct (gate of T1)
//   FI_TIMING        N: every launch runs N times with a sync and prints
//                    "LAUNCH <kernel> <i> <us>" on stderr (kernel durations for the memory
//                    plan, replaces tests/kernel_timing/repeat_<app>); no re-execution
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <string>
#include <vector>

namespace fi {

static const size_t CANARY = 256; // bytes on each side of a buffer
static const uint32_t SENT32 = 0x7FBADBADu; // fp32 quiet NaN with a payload: never produced by arithmetic
static const uint16_t SENT16 = 0x7E5Au;     // fp16 NaN with a payload
static const uint64_t SENT64 = 0x7FF4BADBADBADBADull;

enum Role { INPUT, WEIGHT, INTER, OUTPUT, HARNESS };
static const char *ROLE_NAMES[] = {"input", "weight", "inter", "output", "harness"};

struct Buf {
	std::string name;
	Role role;
	size_t bytes;
	int elem; // bytes per element: sentinel width
	char *raw; // start of the allocation (front canary)
	char *dev; // data
	std::vector<char> host; // INPUT/WEIGHT: the values uploaded
	std::vector<uint32_t> canary; // expected canary words, front then back
};

struct Const {
	std::string name;
	const void *symbol;
	std::vector<char> host;
};

static inline double now_us()
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static inline uint32_t canary_word(int id, size_t i)
{
	uint32_t x = 0xCA000000u ^ ((uint32_t)id << 16) ^ (uint32_t)i;
	x ^= x >> 13;
	x *= 0x9E3779B1u;
	return x ^ (x >> 16);
}

struct Harness {
	std::string name;
	std::vector<Buf> bufs;
	std::vector<Const> consts;
	std::vector<std::string> finals; // buffers that decide the outcome (SDC)
	std::vector<std::string> launched; // kernel names of the current pass, in order
	std::vector<cudaEvent_t> events;
	volatile uint32_t *progress = nullptr; // host-mapped: kernels completed in this pass
	CUdeviceptr progress_dev = 0;
	bool mem_ops = false;
	int pass = 0;
	int timing = 0;
	bool force = false;
	std::string golden_dir;
	std::string json; // harness.json, built pass by pass
	bool have_golden = false;

	explicit Harness(const char *n) : name(n)
	{
		setbuf(stdout, NULL);
		const char *d = getenv("APP_DIR");
		golden_dir = d ? d : ".";
		timing = getenv("FI_TIMING") ? atoi(getenv("FI_TIMING")) : 0;
		force = getenv("FI_FORCE_PASSES") && atoi(getenv("FI_FORCE_PASSES")) && !timing;
		printf("%s v2\n", n);
		check("init", cudaFree(0));
		check("progress", cudaHostAlloc((void **)&progress, 4, cudaHostAllocMapped));
		*progress = 0;
		void *pd;
		check("progress", cudaHostGetDevicePointer(&pd, (void *)progress, 0));
		progress_dev = (CUdeviceptr)pd;
		// Stream memory operations are core in CUDA 12 (the _V1 attribute reads 0): try one write
		mem_ops = cuStreamWriteValue32(0, progress_dev, 0, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS &&
			cudaDeviceSynchronize() == cudaSuccess;
	}

	void check(const char *what, cudaError_t e)
	{
		if (e != cudaSuccess) crash(what, e);
	}

	// Error path: the context may be dead, only host memory is read
	[[noreturn]] void crash(const char *what, cudaError_t e)
	{
		const unsigned done = progress ? *progress : 0;
		FILE *f = fopen("harness.json", "w");
		if (f) {
			fprintf(f, "{\"version\": 2, \"workload\": \"%s\", \"crash\": {\"pass\": %d, \"progress\": %u, \"kernels\": [", name.c_str(), pass, done);
			for (size_t i = 0; i < launched.size(); i++) fprintf(f, "%s\"%s\"", i ? ", " : "", launched[i].c_str());
			fprintf(f, "], \"error\": \"%s\", \"mem_ops\": %d}, \"passes\": [%s]}\n", cudaGetErrorString(e), mem_ops, json.c_str());
			fclose(f);
		}
		printf("Error: %s failed: %s\n", what, cudaGetErrorString(e));
		exit(1);
	}

	Buf &find(const std::string &n)
	{
		for (auto &b : bufs)
			if (b.name == n) return b;
		fprintf(stderr, "no buffer %s\n", n.c_str());
		exit(2);
	}

	// One allocation per buffer: [canary][data][canary]
	void *alloc(const char *n, Role role, size_t bytes, int elem, const void *init = nullptr)
	{
		Buf b;
		b.name = n;
		b.role = role;
		b.bytes = bytes;
		b.elem = elem;
		check("cudaMalloc", cudaMalloc((void **)&b.raw, bytes + 2 * CANARY));
		b.dev = b.raw + CANARY;
		const int id = (int)bufs.size();
		for (size_t i = 0; i < 2 * CANARY / 4; i++) b.canary.push_back(canary_word(id, i));
		check("canary", cudaMemcpy(b.raw, b.canary.data(), CANARY, cudaMemcpyHostToDevice));
		check("canary", cudaMemcpy(b.dev + bytes, b.canary.data() + CANARY / 4, CANARY, cudaMemcpyHostToDevice));
		if (role == INPUT || role == WEIGHT) {
			b.host.assign((const char *)init, (const char *)init + bytes);
		}
		bufs.push_back(b);
		return b.dev;
	}

	void add_const(const char *n, const void *symbol, const void *host, size_t bytes)
	{
		Const c;
		c.name = n;
		c.symbol = symbol;
		c.host.assign((const char *)host, (const char *)host + bytes);
		consts.push_back(c);
	}

	void final_output(const char *n) { finals.push_back(n); }

	// S6: written once, before the first kernel
	void write_alloc_log()
	{
		FILE *f = fopen("alloc.json", "w");
		fprintf(f, "{\"workload\": \"%s\", \"canary\": %zu, \"buffers\": [", name.c_str(), CANARY);
		for (size_t i = 0; i < bufs.size(); i++) {
			const Buf &b = bufs[i];
			fprintf(f, "%s\n {\"name\": \"%s\", \"role\": \"%s\", \"base\": %llu, \"data\": %llu, \"bytes\": %zu, \"elem\": %d, \"final\": %d}",
				i ? "," : "", b.name.c_str(), ROLE_NAMES[b.role], (unsigned long long)(uintptr_t)b.raw,
				(unsigned long long)(uintptr_t)b.dev, b.bytes, b.elem, is_final(b.name));
		}
		fprintf(f, "\n], \"constants\": [");
		for (size_t i = 0; i < consts.size(); i++) {
			void *p = nullptr;
			cudaGetSymbolAddress(&p, consts[i].symbol);
			fprintf(f, "%s{\"name\": \"%s\", \"data\": %llu, \"bytes\": %zu}", i ? ", " : "", consts[i].name.c_str(),
				(unsigned long long)(uintptr_t)p, consts[i].host.size());
		}
		fprintf(f, "]}\n");
		fclose(f);
	}

	bool is_final(const std::string &n) const
	{
		for (auto &f : finals)
			if (f == n) return true;
		return false;
	}

	void upload()
	{
		for (auto &b : bufs)
			if (b.role == INPUT || b.role == WEIGHT) check("upload", cudaMemcpy(b.dev, b.host.data(), b.bytes, cudaMemcpyHostToDevice));
		for (auto &c : consts) check("upload constant", cudaMemcpyToSymbol(c.symbol, c.host.data(), c.host.size()));
	}

	// S1: sentinel in every buffer the pass writes
	void fill_sentinels()
	{
		for (auto &b : bufs) {
			if (b.role == INPUT || b.role == WEIGHT) continue;
			std::vector<char> s(b.bytes);
			for (size_t i = 0; i + b.elem <= b.bytes; i += b.elem) {
				if (b.elem == 2) memcpy(&s[i], &SENT16, 2);
				else if (b.elem == 8) memcpy(&s[i], &SENT64, 8);
				else memcpy(&s[i], &SENT32, 4);
			}
			check("sentinel", cudaMemcpy(b.dev, s.data(), b.bytes, cudaMemcpyHostToDevice));
		}
	}

	void begin_pass(int p)
	{
		pass = p;
		launched.clear();
		for (auto e : events) cudaEventDestroy(e);
		events.clear();
		*progress = 0;
		fill_sentinels();
		check("sync", cudaDeviceSynchronize());
	}

	// After each kernel launch: S4 event and the progress word (a stream write, no host sync)
	void launched_kernel(const char *k)
	{
		launched.push_back(k);
		cudaError_t e = cudaGetLastError();
		if (e != cudaSuccess) crash(k, e);
		cudaEvent_t ev;
		cudaEventCreate(&ev);
		cudaEventRecord(ev);
		events.push_back(ev);
		if (mem_ops) cuStreamWriteValue32(0, progress_dev, (cuuint32_t)launched.size(), CU_STREAM_WRITE_VALUE_DEFAULT);
	}

	template <typename F>
	void launch(const char *k, F f)
	{
		if (timing) {
			for (int i = 0; i < timing; i++) {
				const double t0 = now_us();
				f();
				cudaDeviceSynchronize();
				fprintf(stderr, "LAUNCH %s %d %.1f\n", k, i, now_us() - t0);
			}
			launched_kernel(k);
			return;
		}
		f();
		launched_kernel(k);
	}

	std::vector<char> read(const Buf &b)
	{
		std::vector<char> h(b.bytes);
		check("read back", cudaMemcpy(h.data(), b.dev, b.bytes, cudaMemcpyDeviceToHost));
		return h;
	}

	static bool load_file(const std::string &path, std::vector<char> &out)
	{
		FILE *f = fopen(path.c_str(), "rb");
		if (!f) return false;
		fseek(f, 0, SEEK_END);
		out.resize(ftell(f));
		fseek(f, 0, SEEK_SET);
		const bool ok = fread(out.data(), 1, out.size(), f) == out.size();
		fclose(f);
		return ok;
	}

	static void write_file(const std::string &path, const std::vector<char> &v)
	{
		FILE *f = fopen(path.c_str(), "wb");
		if (!f || fwrite(v.data(), 1, v.size(), f) != v.size() || fclose(f) != 0) {
			printf("Error: cannot write %s\n", path.c_str());
			exit(1);
		}
	}

	// Words (4 B) that differ, and the bits changed
	static void diff_words(const char *a, const char *b, size_t bytes, long &words, long &bits, long &first, long &maxbits)
	{
		words = bits = maxbits = 0;
		first = -1;
		for (size_t i = 0; i + 4 <= bytes; i += 4) {
			uint32_t x, y;
			memcpy(&x, a + i, 4);
			memcpy(&y, b + i, 4);
			if (x != y) {
				const long c = __builtin_popcount(x ^ y);
				if (first < 0) first = (long)(i / 4);
				words++;
				bits += c;
				if (c > maxbits) maxbits = c;
			}
		}
	}

	// Ends the pass: sync, read everything back. Returns true if the final outputs equal
	// the golden (or there is no golden).
	bool end_pass()
	{
		const double t0 = now_us();
		check(launched.empty() ? "sync" : launched.back().c_str(), cudaDeviceSynchronize());
		std::string p = "\n {\"pass\": " + std::to_string(pass) + ", \"progress\": " + std::to_string(*progress) +
			", \"kernels\": " + std::to_string(launched.size()) + ", \"event_ms\": [";
		for (size_t i = 0; i < events.size(); i++) {
			float ms = 0;
			if (i) cudaEventElapsedTime(&ms, events[i - 1], events[i]);
			p += (i ? ", " : "") + std::to_string(ms);
		}
		p += "], \"wrong\": {";
		bool correct = true, first = true;
		for (auto &b : bufs) {
			if (b.role == INPUT || b.role == WEIGHT) continue;
			std::vector<char> h = read(b);
			if (pass == 1) write_file("output_" + b.name + ".bin", h);
			std::vector<char> g;
			if (!load_file(golden_dir + "/golden_output_" + b.name + ".bin", g) || g.size() != h.size()) continue;
			have_golden = true;
			long words, bits, fw, mb;
			diff_words(h.data(), g.data(), h.size(), words, bits, fw, mb);
			if (is_final(b.name) && words) correct = false;
			p += std::string(first ? "" : ", ") + "\"" + b.name + "\": " + std::to_string(words);
			first = false;
		}
		p += "}, \"inputs\": {";
		first = true;
		for (auto &b : bufs) {
			if (b.role != INPUT && b.role != WEIGHT) continue;
			std::vector<char> h = read(b);
			long words, bits, fw, mb;
			diff_words(h.data(), b.host.data(), b.bytes, words, bits, fw, mb);
			if (!words) continue;
			p += std::string(first ? "" : ", ") + "\"" + b.name + "\": {\"words\": " + std::to_string(words) + ", \"bits\": " +
				std::to_string(bits) + ", \"max_bits\": " + std::to_string(mb) + ", \"first\": " + std::to_string(fw) + "}";
			first = false;
		}
		for (auto &c : consts) {
			std::vector<char> h(c.host.size());
			check("read constant", cudaMemcpyFromSymbol(h.data(), c.symbol, h.size()));
			long words, bits, fw, mb;
			diff_words(h.data(), c.host.data(), h.size(), words, bits, fw, mb);
			if (!words) continue;
			p += std::string(first ? "" : ", ") + "\"const:" + c.name + "\": {\"words\": " + std::to_string(words) + ", \"bits\": " +
				std::to_string(bits) + ", \"max_bits\": " + std::to_string(mb) + ", \"first\": " + std::to_string(fw) + "}";
			first = false;
		}
		p += "}, \"canaries\": [";
		first = true;
		for (auto &b : bufs) {
			std::vector<uint32_t> front(CANARY / 4), back(CANARY / 4);
			check("read canary", cudaMemcpy(front.data(), b.raw, CANARY, cudaMemcpyDeviceToHost));
			check("read canary", cudaMemcpy(back.data(), b.dev + b.bytes, CANARY, cudaMemcpyDeviceToHost));
			for (size_t i = 0; i < CANARY / 4; i++) {
				// distance in words from the edge of the data: 1 = adjacent word
				const uint32_t xf = front[i] ^ b.canary[i], xb = back[i] ^ b.canary[CANARY / 4 + i];
				if (xf) {
					p += std::string(first ? "" : ", ") + "{\"buffer\": \"" + b.name + "\", \"side\": \"before\", \"distance\": " +
						std::to_string(CANARY / 4 - i) + ", \"bits\": " + std::to_string(__builtin_popcount(xf)) + "}";
					first = false;
				}
				if (xb) {
					p += std::string(first ? "" : ", ") + "{\"buffer\": \"" + b.name + "\", \"side\": \"after\", \"distance\": " +
						std::to_string(i + 1) + ", \"bits\": " + std::to_string(__builtin_popcount(xb)) + "}";
					first = false;
				}
			}
		}
		char tail[96];
		snprintf(tail, sizeof(tail), "], \"correct\": %s, \"readback_ms\": %.1f}", correct ? "true" : "false", (now_us() - t0) / 1000);
		p += tail;
		json += (json.empty() ? "" : ",") + p;
		return correct;
	}

	// S7. run_pass(): launches the kernels of one pass (begin_pass/end_pass are done here).
	template <typename F>
	void run(F run_pass)
	{
		write_alloc_log();
		upload();
		begin_pass(1);
		run_pass();
		const bool ok1 = end_pass();
		std::string persistence = "none";
		if ((!ok1 && have_golden && !timing) || force) {
			begin_pass(2); // same device buffers: no upload
			run_pass();
			const bool ok2 = end_pass();
			persistence = ok1 ? "none" : ok2 ? "transient" : "persistent";
			if (!ok2 || force) {
				upload(); // inputs, weights, constants reloaded
				begin_pass(3);
				run_pass();
				const bool ok3 = end_pass();
				if (!ok1 && !ok2) persistence = ok3 ? "persistent_memory" : "persistent_beyond";
			}
		}
		FILE *f = fopen("harness.json", "w");
		fprintf(f, "{\"version\": 2, \"workload\": \"%s\", \"crash\": null, \"mem_ops\": %d, \"golden\": %s, \"persistence\": \"%s\", \"passes\": [%s]}\n",
			name.c_str(), mem_ops, have_golden ? "true" : "false", persistence.c_str(), json.c_str());
		fclose(f);
		printf("done\n");
	}
};

// Deterministic input generator: values k/1024 in [-1, 1] (exact in fp16 and fp32)
struct Rng {
	uint32_t s;
	explicit Rng(uint32_t seed) : s(seed) {}
	uint32_t next()
	{
		s = s * 1664525u + 1013904223u;
		return s >> 8;
	}
	float unit() { return (float)((int)(next() % 2049u) - 1024) / 1024.f; }
};

} // namespace fi

// Launch through the harness: FI_LAUNCH(h, kernel, grid, block, shmem, args...)
#define FI_LAUNCH(h, k, g, b, s, ...) (h).launch(#k, [&]() { k<<<(g), (b), (s)>>>(__VA_ARGS__); })

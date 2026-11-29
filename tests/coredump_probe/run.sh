#!/bin/bash
# P7: lightweight coredump with and without NVBit (the profiler as the tool: it instruments
# every kernel, as the injector does for its target). Results in results.txt.
cd "$(dirname "$0")"
nvcc -O2 -lineinfo -arch=sm_120 crash.cu -o crash || exit 1
: > results.txt
for tool in none profiler; do
	for mode in oob misaligned; do
		d=out-$tool-$mode; rm -rf $d; mkdir -p $d
		# absolute path: the command runs in $d, where a relative path does not resolve (the first
		# version of this probe, 2026-11-27, never loaded NVBit because of that)
		pre=""; [ $tool = profiler ] && pre="LD_PRELOAD=$(cd ../.. && pwd)/profiler/profiler.so"
		( cd $d && env NOBANNER=1 CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 \
			CUDA_COREDUMP_FILE=$PWD/core.%p $pre ../crash $mode > stdout.txt 2> stderr.txt; echo "exit $?" > exit.txt )
		core=$(ls $d/core.* 2>/dev/null | head -1)
		echo "== $tool $mode: $(cat $d/exit.txt), core: ${core:-none} $( [ -n "$core" ] && stat -c %s $core) bytes" >> results.txt
		if [ -n "$core" ]; then
			cuda-gdb -batch -ex "target cudacore $core" -ex "info cuda kernels" -ex "x/i \$pc" ./crash >> results.txt 2>&1
		fi
	done
done
cat results.txt

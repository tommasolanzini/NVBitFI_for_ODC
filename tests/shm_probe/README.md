# Shared memory probe

Checks what the shared memory modes of `mem_injector` rely on (RTX PRO 1000 Blackwell, 20 SMs). Raw data: `logs/shm-probe-2026-11-04/` (git-ignored).

## Run

```bash
make -C tests/shm_probe
cd tests/shm_probe
./shm_probe atomic
./shm_probe occupancy
PROBE_MODE=addr LD_PRELOAD=$PWD/tool/probe_tool.so ./shm_probe known
PROBE_MODE=xor_atomic PROBE_OFFSET=1024 LD_PRELOAD=$PWD/tool/probe_tool.so ./shm_probe toolxor
```

Set `ACK_CTX_INIT_LIMITATION=1` and `NOBANNER=1` for the runs with the tool.

## Results

* `atomicXor` on shared memory (`ATOMS`) is atomic, also from tool code: 0 lost updates, against 100% with a plain read-modify-write.
* The address NVBit gives for LDS/STS is an offset in the CTA window; `__cvta_shared_to_generic` from tool code reaches the window of the calling CTA only. Beyond the window: `Out Of Range Address`.
* 102400 bytes per SM are available to shared memory (not the 128 KiB of the specs). The driver reserves the first 1024 bytes of every window: application data start at offset 1024, and `min(24, floor(102400 / (S + 1024)))` gives the CTAs per SM.
* Flips in the reserved KiB had no effect in one test; it is counted apart and not injected.

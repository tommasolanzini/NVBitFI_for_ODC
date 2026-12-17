# L1 copies and atomics executed in L2

Question: after one thread flips a word in global memory with `atomicXor` (as `mem_injector` does), which threads still read the old value?

## Run

```bash
make && ./l1_probe 20
```

80 CTAs on all 20 SMs read the word, one thread flips it, all reread it 8 times. Raw data of 2026-11-03: `logs/l1-probe-2026-11-03/l1_probe.json`.

## Results (RTX PRO 1000 Blackwell, driver 580.178.04)

* The L1 copies of the other SMs are not updated: 389120 of 409600 rereads returned the old value, on 19 of 20 SMs. The SM that issued the atomic sees the new value.
* Stale copies end with eviction, a fence by the reader, a volatile load, or the end of the kernel. An atomic on another word does not clear them.
* So a flip between kernels (mode a) leaves no stale copy, and code measuring staleness must not use fences or volatile loads in the readers.

Limits: one word, one working set, one wait length.

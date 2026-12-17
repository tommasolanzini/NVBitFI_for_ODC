# Memory descriptor probe

Question: is the memory descriptor (`desc[UR]` of `LDG.E`/`STG.E`, loaded by `LDCU.64 ... c[0x0][0x358]`) a cache policy, so that a flip changes timing and not output? NVIDIA does not document it.

## Run

```bash
make
python3 sweep.py 5 out.json
```

`desc_probe` runs one warp with 1M loads and stores per thread; `desc_tool.so` XORs a mask into that `LDCU.64` only. `sweep.py` tries each of the 64 bits and all at once, on 64 KiB, 1 MiB and 256 MiB working sets. Results of 2026-11-03 (RTX PRO 1000 Blackwell, driver 580.178.04): `logs/desc-probe-2026-11-03/` (git-ignored).

## Results

| Flipped bit (of 64) | Effect |
|---|---|
| bit 61 (UR7 bit 29) | 64 KiB set 3 times slower (same as 1 MiB), output unchanged: looks like an L1 bypass |
| bit 59 (UR7 bit 27) | crash, `illegal instruction` (Xid 13, 43) |
| the other 62 | no effect on this access pattern (not proven harmless) |

The descriptor never changes the address. A Masked injection on these registers means "output unchanged", not "no effect": the label does not capture the slowdown.

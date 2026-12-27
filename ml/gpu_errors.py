# CUDA error messages and Xid codes read as features on both GPUs: execution exceptions, the same
# in fault injection and under beam, with platform-neutral names.

CUDA_ERRORS = {"an illegal memory access was encountered": "illegal_address",
	"an illegal instruction was encountered": "illegal_instruction",
	"misaligned address": "misaligned",
	"operation not supported on global/shared address space": "unsupported_space"}
XIDS = {31: "mmu_fault", 13: "sm_exception", 43: "channel_stopped"}

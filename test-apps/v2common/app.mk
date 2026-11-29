# Common rules of the v2 workloads. The app Makefile sets TARGET and includes this file.
ARCH ?= 120 # sm_120 = Blackwell RTX / RTX PRO
NVFLAGS ?= -O2 -std=c++17 -lineinfo

all: $(TARGET)

$(TARGET): $(TARGET).cu ../v2common/harness.h
	nvcc $(NVFLAGS) -arch=sm_$(strip $(ARCH)) $< -o $@ -lcuda

# Reference outputs of a run without injection. No golden exists while it runs, so no
# re-execution. finals.txt: the buffers that decide the outcome (sdc_check.sh).
golden: $(TARGET)
	rm -f golden_* output_*.bin finals.txt
	APP_DIR=. ./$(TARGET) > golden_stdout.txt 2> golden_stderr.txt
	for f in output_*.bin; do mv $$f golden_$$f; done
	mv harness.json golden_harness.json
	mv alloc.json golden_alloc.json
	python3 -c "import json; print('\n'.join(b['name'] for b in json.load(open('golden_alloc.json'))['buffers'] if b['final']))" > finals.txt

# SASS with line info, for the static census (P1) and the harness PC tags (T9)
sass: $(TARGET)
	cuobjdump -sass $(TARGET) > $(TARGET).sass

clean:
	rm -f $(TARGET) *.bin stdout.txt stderr.txt harness.json alloc.json

.PHONY: all golden clean sass

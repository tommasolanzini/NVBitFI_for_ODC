#!/bin/bash
# Outcome of a v2 run: only the final outputs of pass 1 (finals.txt) decide SDC, bit by
# bit. Intermediates, counters, ABFT vectors and harness.json are features, not outcomes.
: > diff.log
while read -r m; do
	cmp output_${m}.bin ${APP_DIR}/golden_output_${m}.bin >> diff.log 2>&1
done < ${APP_DIR}/finals.txt
diff stdout.txt ${APP_DIR}/golden_stdout.txt > stdout_diff.log
diff stderr.txt ${APP_DIR}/golden_stderr.txt > stderr_diff.log
touch special_check.log

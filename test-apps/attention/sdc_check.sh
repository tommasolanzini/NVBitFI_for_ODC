#!/bin/bash
exec $(dirname "$(readlink -f "$0")")/../v2common/sdc_check.sh

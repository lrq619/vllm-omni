#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Run in a disposable copy with figure13.patch applied and PYTHONPATH=$PWD.
set -euo pipefail
out=${1:?Specify a new output directory}
mkdir "$out"
for i in 1 2 3; do
    python reproduce/spotlight/figure13_late.py --reserved 3 --service 4.6 \
        --cases n0 m1 m2 m4 m8 --out "$out/run$i"
done
for i in 1 2 3; do
    python reproduce/spotlight/figure13.py --warmup-seconds 180 --async-sp --preload \
        --cases n0,n1,n2,n4,n8 --out "$out/restart$i"
done
for service in 6.0 7.1; do
    for i in 1 2 3; do
        python reproduce/spotlight/figure13_late.py --reserved 3 --service "$service" \
            --cases n0 m1 m2 m4 m8 --out "$out/s${service}_run$i"
    done
done
python reproduce/spotlight/figure13_repeat.py "$out"

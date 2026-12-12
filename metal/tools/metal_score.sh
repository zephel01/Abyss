#!/bin/bash
# abyss-metal --score against ~/abyss-bench/ref/*.top20 (STAGE1.ja.md, correctness criteria 1 and 2).
# usage: metal_score.sh <out dir> [extra abyss-metal args]
B=$(cd "$(dirname "$0")/../.." && pwd)/build-metal
R=~/abyss-bench/ref
M=${ABYSS_MODEL:-~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}   # ABYSS_MODEL: another quant (e.g. UD-IQ2_XXS)
E=~/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
o=$1; shift; mkdir -p $o
# --from: the first scored row predicts ids[from]; kl: 528 ids, 511 rows -> 17; gen: the prompt length
for t in kl_code:17 kl_en:17 kl_ja:17 kl_md:17 gen_ja:64 gen_code:77 gen_p4k:4028; do
  n=${t%%:*}; c=${t##*:}
  r=$($B/abyss-metal --model $M --ple $E --score --ids $R/$n.ids --from $c --ref $R/$n.top20 --out $o/$n.top20 --rows $o/$n.rows "$@" 2>$o/$n.err)
  echo "$n $r" | tee -a $o/summary.txt
done

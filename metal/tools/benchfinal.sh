#!/bin/zsh
# final: benchfinal.sh <out name> name=ENV:VAL[,ENV:VAL] ...  run under caffeinate; before every round wait until
# therm is 0 and pmset -g therm has no warning (checked every 30 s, up to 30 min), then 3 interleaved rounds as benchv.sh
W=~/abyss-bench/stage1
A=~/Abyss/build-metal/abyss-metal
M=~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=~/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
T=$W/therm
O=$W/$1.tsv; shift
typeset -A envs; cfgs=()
for s in "$@"; do cfgs+=(${s%%=*}); envs[${s%%=*}]=${s#*=}; done
echo "round\tprompt\tcfg\tgpu_ms\ttok_s\tmd5\ttherm0\ttherm1\tapps\tpmset\twait_s" > $O
for r in 1 2 3; do
  w=0
  while :; do
    t=$($T); pm=$(pmset -g therm | grep -v '^Note: No' | grep -qi 'warning\|limit' && echo warn || echo ok)
    [ "$t" = 0 ] && [ $pm = ok ] && break
    [ $w -ge 1800 ] && break
    sleep 30; w=$((w+30))
  done
  order=($cfgs); [ $((r % 2)) -eq 0 ] && order=(${(Oa)cfgs})
  for x in ${=PROMPTS:-ja:64 code:77 p4k:4028}; do n=${x%%:*}; f=${x##*:}
    for c in $order; do
      apps=$( (pgrep -xq "Google Chrome" && echo -n chrome); (pgrep -xq MSTeams && echo -n +teams); true)
      t0=$($T)
      pm=$(pmset -g therm | grep -v '^Note: No' | grep -qi 'warning\|limit' && echo warn || echo ok)
      ev=(); for kv in ${(s:,:)envs[$c]}; do [ -n "$kv" ] && ev+=("${kv%%:*}=${kv#*:}"); done
      out=$(env $ev $A --model $M --ple $E --gen ${GEN:-256} --ids ~/abyss-bench/ref/gen_$n.ids --from $f --max-context 8192 2>&1)
      line=$(echo $out | grep '^GEN')
      echo "$r\t$n\t$c\t$(echo $line | awk '{for(i=1;i<NF;i++) if($i=="gpu") print $(i+1)}')\t$(echo $line | awk '{for(i=1;i<NF;i++) if($i=="decode") print $(i+1)}')\t$(echo $line | awk '{for(i=1;i<NF;i++) if($i=="md5") print substr($(i+1),1,8)}')\t$t0\t$($T)\t${apps:-none}\t$pm\t$w" >> $O
    done
  done
done
echo done >> $O

#!/usr/bin/env bash
set -euo pipefail
# Always create a clean, separate output tree.
cd "$(dirname "$0")"
here=$PWD
dest=$(mktemp -d)
echo "Scratch output $dest"
cp -R milan cesnet replay *.pt runtime.py "$dest/"
cd "$dest"
case "${1:-}" in
 milan)
 cd milan
 mkdir raw
 ln -s "${2:?absolute HDF5 path}" raw/TelecomItalia-telecommunications-service_provider-10_minutes.h5
 python prep.py
 for mu in 0 10;do for s in 31 32 33 34 35;do
  MU=$mu LOADS=1.6,1.7,1.8 python mec_fix.py "$s" test "test_fix/mu${mu}_s$s.json"
 done;done
 python ci_mec_fix.py; python table_mec_fix.py;;
 cesnet|replay)
 mkdir raw
 ln -s "${2:?absolute institutions.tar.gz path}" raw/institutions.tar.gz
 python cesnet/prep.py
 if [[ $1 == cesnet ]];then
  for s in 14 15 16;do python cesnet/edge_ckd.py "$s" "../s$s";done
  python cesnet/eval_ckd.py test 5679 cesnet/eval.json s14.pt s15.pt s16.pt
  python cesnet/ci.py cesnet/eval.json
 else
  cd replay
  for s in 14 15 16;do
   for l in 2.5 3.0 3.5;do python replay.py "$s" "$l" test;done
   for g in test dev;do for script in probe match small;do python "$script.py" "$s" 3.5 "$g";done;done
  done
  python summarize.py >metrics.json; python costs.py >costs.json; python plot.py
 fi;;
 *) echo 'Choose milan, cesnet, or replay';exit 2;;
esac

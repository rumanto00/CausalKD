#!/usr/bin/env bash
# Repeat the shared-cell test (Fig. 3, Tables S8 and S9) from scratch.   bash rerun.sh [SEED ...]   default: 51 to 60
# One seed trains all networks and runs all conditions in about 10 minutes on one core. Results go to rerun_out/; the stored ones stay.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p rerun_out; cp cell_v5/{test5.py,core.py,linklaw.npz,LOCK_CELL_V5.sha256,PREREG_CELL_V5.md,analyze_v5.py} rerun_out/; cd rerun_out
s=("$@"); [ ${#s[@]} -eq 0 ] && s=($(seq 51 60))
for k in "${s[@]}"; do python3 test5.py "$k" "v$k.json" test; python3 - "$k" <<'P'
import json,sys
k=sys.argv[1]; a,b=json.load(open(f"v{k}.json")),json.load(open(f"../cell_v5/v{k}.json")); g=lambda r,c,m: 100*sum(r[c][m]["cell"])/sum(r[c][m]["cell_abs"])
print("seed",k,"identical to the stored file:",a==b); [print("  %-6s CausalKD gain %.3f%% stored %.3f%%"%(c,g(a,c,"ckd"),g(b,c,"ckd"))) for c in("U8","U16","U32")]
P
done
ls v5[1-9].json v60.json 2>/dev/null | wc -l | grep -qx 10 && python3 analyze_v5.py || echo "analysis needs all ten seeds"

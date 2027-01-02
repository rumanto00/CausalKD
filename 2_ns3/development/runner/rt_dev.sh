# three more Munich user drops for development, resumable: a trace folder appears only when complete
cd /path/to/work/results/lena/dev8
for s in 4 5 6; do [ -d rt/m$s ] || { rm -rf tmp/m$s; python3 /path/to/work/ns3/dev/rt.py $s tmp/m$s 32 30 52 munich > tmp/m$s.log 2>&1 && grep -q ^done tmp/m$s.log && mv tmp/m$s rt/m$s; }; done; ls rt

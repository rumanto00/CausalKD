export LD_LIBRARY_PATH=/path/to/work/ns3/siolena/build/lib
E=$(mktemp); /path/to/work/ns3/siolena/build/contrib/nr/examples/ns3.44-ckd-cell-optimized "$@" >/dev/null 2>$E || { echo FAIL "$@"; head -c 300 $E; }; rm -f $E

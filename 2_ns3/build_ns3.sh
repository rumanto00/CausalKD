#!/usr/bin/env bash
# Get SioLENA at the commit used in the paper, apply our changes and build the cell program.
#   bash build_ns3.sh DEST        DEST: a new folder, e.g. ~/siolena
# Needs git, g++ 11 or later, cmake 3.13 or later, ninja, Eigen 3, GSL, SQLite (Ubuntu: libeigen3-dev libgsl-dev libsqlite3-dev).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); dest=${1:?name a new folder}
[ -e "$dest" ] && { echo "$dest exists"; exit 1; }
git clone https://github.com/usnistgov/siolena "$dest"; cd "$dest"; git checkout cc25f66
git apply "$here/lena_changes/siolena_cc25f66.patch"
cp "$here"/lena_changes/ckd-cell.cc "$here"/lena_changes/ckd-multi.cc contrib/nr/examples/; cp "$here"/lena_changes/nr-ckd-hook.h contrib/nr/model/
cp "$here"/random_trial_cost/ckd-explore.cc contrib/nr/examples/; sed -i 's/^    ckd-multi$/    ckd-multi\n    ckd-explore/' contrib/nr/examples/CMakeLists.txt
# CMake is called directly because the ns3 launcher of this version does not start with Python 3.14
cmake -S . -B cmake-cache -G Ninja -DCMAKE_BUILD_TYPE=release -DNS3_ASSERT=OFF -DNS3_LOG=OFF -DNS3_WARNINGS_AS_ERRORS=OFF -DNS3_NATIVE_OPTIMIZATIONS=ON -DNS3_EXAMPLES=ON -DNS3_TESTS=OFF -DNS3_PYTHON_BINDINGS=OFF -DNS3_EIGEN=ON "-DNS3_ENABLED_MODULES=nr;flow-monitor"
ninja -C cmake-cache ckd-cell ckd-explore
echo "Now: export CKD_NS3=$PWD"

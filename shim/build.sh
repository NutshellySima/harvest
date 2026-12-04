#!/usr/bin/env bash
# Build the preload helpers (no CUDA headers needed). Usage: bash shim/build.sh
# Each library is built under a temporary name and renamed into place, so a process that has the old one preloaded (an
# experiment running on another card of the same machine) keeps its copy, and two builds at once cannot interleave.
cd "$(dirname "$0")" && gcc -O2 -fPIC -shared -o libhostflag.so.$$ hostflag.c -ldl && mv -f libhostflag.so.$$ libhostflag.so \
  && gcc -O2 -fPIC -shared -o libtimeslice.so.$$ timeslice.c -ldl && mv -f libtimeslice.so.$$ libtimeslice.so \
  && echo "built $(pwd)/libhostflag.so $(pwd)/libtimeslice.so" || { rm -f libhostflag.so.$$ libtimeslice.so.$$; exit 1; }

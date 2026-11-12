#!/bin/bash
# Compile LarixML. Produces native (-march=native) and generic x86-64 binaries,
# each in a double- and a single-precision (CLV storage) variant. run.sh picks
# the native build if it runs on this host; the double binary re-executes the
# "-f" (float) variant by itself when the estimated memory is too large.
cd "$(dirname "$0")"
mkdir -p bin
CXX=${CXX:-g++}
FLAGS="-O3 -std=c++17 -fopenmp-simd -pthread -fno-math-errno"
STATIC="-static-libstdc++ -static-libgcc"
# fallback if static libstdc++ is unavailable: link dynamically, with an rpath
# to the compiler's own libstdc++ (the system one may be older)
LIBDIR=$(dirname "$($CXX -print-file-name=libstdc++.so 2>/dev/null)")
build() {  # name extra-flags
  if [ -z "$LARIX_NO_STATIC" ] && $CXX $FLAGS $STATIC $2 -o bin/$1.tmp src/larix.cpp 2>bin/$1.log; then
    mv bin/$1.tmp bin/$1
  elif $CXX $FLAGS $2 -Wl,-rpath,"$LIBDIR" -o bin/$1.tmp src/larix.cpp; then
    mv bin/$1.tmp bin/$1
  else
    echo "build of $1 failed" >&2
    cat bin/$1.log >&2
  fi
}
build larix-native "-march=native" &
build larix-native-f "-march=native -DLARIX_FLOAT" &
build larix-generic "" &
build larix-generic-f "-DLARIX_FLOAT" &
wait
if [ ! -x bin/larix-generic ]; then echo "LarixML build failed" >&2; exit 1; fi
exit 0

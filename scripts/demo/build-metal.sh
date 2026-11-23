#!/bin/bash
# Temporary Nix shell only; no profile/system installation.
set -eu
cd "$HOME/tiny-eyes-demo"
if [ ! -d llama.cpp-metal ]; then
  git clone --local --branch b9190 llama.cpp llama.cpp-metal
fi
[ "$(git -C llama.cpp-metal rev-parse HEAD)" = "$(git -C llama.cpp rev-parse b9190)" ]
nix shell nixpkgs#cmake --command cmake -S llama.cpp-metal -B llama.cpp-metal/build \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_NUMBER=9190 -DLLAMA_BUILD_COMMIT=b64739e -DCMAKE_C_COMPILER="$(xcrun --find clang)" \
  -DCMAKE_CXX_COMPILER="$(xcrun --find clang++)" \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_CURL=OFF \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_WEBUI=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF
nix shell nixpkgs#cmake --command nice -n 10 cmake --build llama.cpp-metal/build \
  --target llama-server llama-bench llama-cli -j 2
llama.cpp-metal/build/bin/llama-server --list-devices

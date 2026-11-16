export LD_PRELOAD=/usr/lib64/libcuda.so
guix shell --pure --preserve=^LD_PRELOAD -D mini-chameleon-cuda bash gcc-toolchain  -- cmake --build build/cuda_release -j

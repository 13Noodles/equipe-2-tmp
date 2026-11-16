export LD_PRELOAD=/usr/lib64/libcuda.so
guix shell --pure -D mini-chameleon-cuda bash gcc-toolchain -- bash -c '
    rm -rf build/cuda_debug compile_commands.json
    mkdir -p build/cuda_debug
    cmake . -B build/cuda_debug/ -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=Debug -DENABLE_CUDA=ON
    ln -s build/cuda_debug/compile_commands.json .
'

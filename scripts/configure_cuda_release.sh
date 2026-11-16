guix shell --pure -D mini-chameleon-cuda bash gcc-toolchain -- bash -c '
    rm -rf build/cuda_release compile_commands.json
    mkdir -p build/cuda_release
    cmake . -B build/cuda_release/ -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON
    ln -s build/cuda_release/compile_commands.json .
'

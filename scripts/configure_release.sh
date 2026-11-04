guix shell --container -D mini-chameleon bash gcc-toolchain -- bash -c '
    rm -rf build/release compile_commands.json
    mkdir -p build/release
    cmake . -B build/release/ -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=Release -DENABLE_STARPU=ON
    ln -s build/release/compile_commands.json .
'

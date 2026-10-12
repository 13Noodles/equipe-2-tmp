
guix shell --container -D mini-chameleon bash gcc-toolchain -- bash -c '
    rm -rf build/debug compile_commands.json
    mkdir -p build/debug
    cmake . -B build/debug/ -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_STARPU=ON
    ln -s build/debug/compile_commands.json .
'

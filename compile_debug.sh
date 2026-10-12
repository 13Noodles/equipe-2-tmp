#!/usr/bin/env bash
#SBATCH -C bora
#SBATCH --exclusive
#SBATCH --nodes=1

guix shell --container -D mini-chameleon bash gcc-toolchain -- cmake --build build/debug -j

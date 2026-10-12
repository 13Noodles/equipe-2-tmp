#!/usr/bin/env bash
#SBATCH -C bora
#SBATCH --exclusive

script="$1"
shift
args="$@"

guix shell --container -D mini-chameleon bash gcc-toolchain -- bash $script $args

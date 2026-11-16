#!/usr/bin/env bash

# With dgemm's openmp's tiled version
# Compare GFLops with tile sizes
# Value fixed during exec: Matrix size, number of threads

# example: ./bench/dgemm_tiled_omp_tilesize.sh 100 10 8 16 16 102 4
# then plot with perf_dgemm_omp_tiled_tilezise.py

N=$1
iter_number=$2
nbthreads=$3
tilesize_mini=$4
tilesize_step=$5
tilesize_maxi=$6
filename_end="dgemm_tiled_omp_notrans_tilesize_${N}.csv"
perf_exec_path="./build/debug/testings/perf_dgemm"
result_path="./results"
mkdir -p $result_path
output_path="$result_path/${filename_end}"

variants=("omp-t" "vendor")

echo "output path: $output_path"
echo "variant,iteration,nb_threads,M,N,K,b,GFLOPS" > $output_path


tsize=$tilesize_mini
while [ "$tsize" -lt "$tilesize_maxi" ];
do
    export OMP_NUM_THREADS=$nbthreads
    export OPENBLAS_NUM_THREADS=$nbthreads
    for idx in "${!variants[@]}"
    do
        i=0

        while [ "$i" -lt "$iter_number" ];
        do
            printf "${variants[$idx]},$i,${OMP_NUM_THREADS},%s\n" $(./$perf_exec_path -v ${variants[$idx]} -M $N -N $N -K $N -b $tsize) >> $output_path
            # printf "${variants[$idx]},$i,${OMP_NUM_THREADS},%s\n" $(./$perf_exec_path -v ${variants[$idx]} -M $N -N $N -K $N)
            i=$((i + 1))
        done
    done
    echo "tiles with size $tsize $N done"
    tsize=$((tsize + tilesize_step))
done

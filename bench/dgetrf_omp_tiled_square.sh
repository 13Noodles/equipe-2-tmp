#!/usr/bin/env bash
N_start=$1
N_end=$2
N_step=$3
iter_number=$4

filename_end="dgetrf_omp_tiled_square_${N_start}_${N_end}_${N_step}_${iter_number}.csv"
perf_exec_path="./build/release/testings/perf_dgetrf"
result_path="./results"
mkdir -p $result_path

N=$N_start

variants_non_tiled=("bloc" "omp-rec" "vendor")
variants_tiled=("omp-t-for" "omp-t-tasks")
tasks_tilesizes=(32 64 128)

echo "variant,iteration,M,N,GFLOPS" > "$result_path/${filename_end}"

while [ "$N" -le "$N_end" ];
do

    for idx in "${!variants_non_tiled[@]}"
    do

        i=0
        while [ "$i" -lt "$iter_number" ];
        do
            printf "${variants_non_tiled[$idx]},$i,%s\n" $(./$perf_exec_path -v ${variants_non_tiled[$idx]} -M $N -N $N) >> "$result_path/${filename_end}"

            i=$((i + 1))
        done
    done

    for idx in "${!variants_tiled[@]}"
    do
        for idx_tile in "${!tasks_tilesizes[@]}"
        do
            i=0
            while [ "$i" -lt "$iter_number" ];
            do
                printf "${variants_tiled[$idx]}-${tasks_tilesizes[$idx_tile]},$i,%s\n" $(./$perf_exec_path -v ${variants_tiled[$idx]} -M $N -N $N -b ${tasks_tilesizes[$idx_tile]}) >> "$result_path/${filename_end}"

                i=$((i + 1))
            done
        done
    done

    echo "Size $N done"
    N=$((N + N_step))
done

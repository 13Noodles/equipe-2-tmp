#!/usr/bin/env bash
N_start=$1
N_end=$2
N_step=$3
iter_number=$4

filename_end="dgetrf_omp_square_${N_start}_${N_end}_${N_step}_${iter_number}.csv"
perf_exec_path="./build/debug/testings/perf_dgetrf"
result_path="./results"
mkdir -p $result_path

N=$N_start

# omp-tasks is not included here
variants=("dgetf2" "bloc" "omp-rec" "vendor")
tasks_tilesizes=(8 16 32 64)

echo "variant,iteration,M,N,GFLOPS" > "$result_path/${filename_end}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

while [ "$N" -le "$N_end" ];
do

    for idx in "${!variants[@]}"
    do

        i=0
        while [ "$i" -lt "$iter_number" ];
        do
            printf "${variants[$idx]},$i,%s\n" $(./$perf_exec_path -v ${variants[$idx]} -M $N -N $N) >> "$result_path/${filename_end}"

            i=$((i + 1))
        done
    done

    for idx in "${!tasks_tilesizes[@]}"
    do

        i=0
        while [ "$i" -lt "$iter_number" ];
        do
            printf "omp-tasks-${tasks_tilesizes[$idx]},$i,%s\n" $(DGETRF_OMP_TILESIZE=${tasks_tilesizes[$idx]} ./$perf_exec_path -v omp-tasks -M $N -N $N) >> "$result_path/${filename_end}"

            i=$((i + 1))
        done
    done

    echo "Size $N done"
    N=$((N + N_step))
done

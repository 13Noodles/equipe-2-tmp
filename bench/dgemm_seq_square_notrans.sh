#!/usr/bin/env bash
N_start=$1
N_end=$2
N_step=$3
iter_number=$4

filename_end="dgemm_seq_square_notrans_${N_start}_${N_end}_${N_step}.csv"
perf_exec_path="./build/release/testings/perf_dgemm"
result_path="./results"
mkdir -p $result_path

N=$N_start

variants=("seq_ijk" "seq_ikj" "seq_jik" "seq_jki" "seq_kij" "seq_kji" "vendor")

echo "variant,iteration,M,N,K,GFLOPS" > "$result_path/${filename_end}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

while [ "$N" -le "$N_end" ];
do

    for idx in "${!variants[@]}"
    do
        i=0

        while [ "$i" -lt "$iter_number" ];
        do
            printf "${variants[$idx]},$i,%s\n" $(./$perf_exec_path -v ${variants[$idx]} -M $N -N $N -K $N) >> "$result_path/${filename_end}"

            i=$((i + 1))
        done
    done

    echo "Size $N done"
    N=$((N + N_step))
done

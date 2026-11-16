#!/usr/bin/env bash
N_start=$1
N_end=$2
N_step=$3
iter_number=$4
threads_mini=$5
threads_step=$6
threads_maxi=$7

filename_end="dgemm_tiled_omp_notrans_${N_start}_${N_end}_${N_step}.csv"
perf_exec_path="./build/debug/testings/perf_dgemm"
result_path="./results"
mkdir -p $result_path

N=$N_start

variants=("omp-t" "vendor")

echo "variant,iteration,M,N,K,b,NTHREADS,GFLOPS" > "$result_path/${filename_end}"


while [ "$N" -le "$N_end" ];
do
    nbthreads=$threads_mini
    while [ "$nbthreads" -lt "$threads_maxi" ];
    do
        export OMP_NUM_THREADS=$nbthreads
        export OPENBLAS_NUM_THREADS=$nbthreads
        for idx in "${!variants[@]}"
        do
            i=0

            while [ "$i" -lt "$iter_number" ];
            do
                printf "${variants[$idx]},$i,${OMP_NUM_THREADS},%s\n" $(./$perf_exec_path -v ${variants[$idx]} -M $N -N $N -K $N) >> "$result_path/${filename_end}"
                i=$((i + 1))
            done
        done
        echo "$nbthreads threads for size $N done"
        nbthreads=$((nbthreads + threads_step))
    done
    echo "Size $N done"
    N=$((N + N_step))
done

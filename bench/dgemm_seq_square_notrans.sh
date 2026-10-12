#!/usr/bin/env bash
N_start=$1
N_end=$2
N_step=$3

filename_end="dgemm_seq_square_notrans_${N_start}_${N_end}_${N_step}.csv"
perf_exec_path="./build/debug/testings/perf_dgemm"
result_path="./results"
mkdir -p $result_path

N=$N_start

echo "M,N,K,GFLOPS" > "$result_path/ijk_${filename_end}"
echo "M,N,K,GFLOPS" > "$result_path/ikj_${filename_end}"
echo "M,N,K,GFLOPS" > "$result_path/jki_${filename_end}"
echo "M,N,K,GFLOPS" > "$result_path/jik_${filename_end}"
echo "M,N,K,GFLOPS" > "$result_path/kij_${filename_end}"
echo "M,N,K,GFLOPS" > "$result_path/kji_${filename_end}"
echo "M,N,K,GFLOPS" > "$result_path/vendor_${filename_end}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

while [ "$N" -le "$N_end" ];
do
    ./$perf_exec_path -v seq_ijk -M $N -N $N -K $N >> "$result_path/ijk_${filename_end}"
    ./$perf_exec_path -v seq_ikj -M $N -N $N -K $N >> "$result_path/ikj_${filename_end}"
    ./$perf_exec_path -v seq_jik -M $N -N $N -K $N >> "$result_path/jik_${filename_end}"
    ./$perf_exec_path -v seq_jki -M $N -N $N -K $N >> "$result_path/jki_${filename_end}"
    ./$perf_exec_path -v seq_kij -M $N -N $N -K $N >> "$result_path/kij_${filename_end}"
    ./$perf_exec_path -v seq_kji -M $N -N $N -K $N >> "$result_path/kji_${filename_end}"
    ./$perf_exec_path -v vendor -M $N -N $N -K $N >> "$result_path/vendor_${filename_end}"

    echo "Size $N done"
    N=$((N + N_step))
done

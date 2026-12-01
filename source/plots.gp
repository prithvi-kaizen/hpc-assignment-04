# plots.gp -- gnuplot script for Assignment 4
# Run: gnuplot -e "dotN='1000000000'" plots.gp
if (!exists("dotN")) dotN = '1000000000'

set terminal pngcairo size 1000,650 enhanced font "Arial,12"
set grid
TH = "32 64 128 256"
filt(f,col,t) = sprintf("< awk '!/^#/ && $%d==%s' %s", col, t, f)

# ======== threads x blocks plots (GPU only, and CPU+GPU at the best split) ========
set logscale x 2
set xtics (1,2,4,8,16,32,64)
set xrange [0.8:80]
set xlabel "Number of blocks"
set key top left

# GPU-only: columns threads blocks avg_kernel avg_total sp_kernel sp_total
do for [name in "matpow_gpu_n4096 matpow_gpu_n8192 dot_gpu_N".dotN] {
    f = "results/".name.".dat"
    set output "plots/".name."_speedup.png"
    set title "Speedup (kernel time) -- ".name noenhanced
    set ylabel "Speedup = T_{seq} / T_{GPU kernel}"
    plot for [t in TH] filt(f,1,t) using 2:5 with linespoints lw 2 pt 7 title t." threads/block"

    set output "plots/".name."_speedup_total.png"
    set title "Speedup incl. host-device copies -- ".name noenhanced
    set ylabel "Speedup = T_{seq} / T_{GPU total}"
    plot for [t in TH] filt(f,1,t) using 2:6 with linespoints lw 2 pt 7 title t." threads/block"

    set output "plots/".name."_time.png"
    set title "Kernel time -- ".name noenhanced
    set ylabel "Average kernel time (ms)"
    set logscale y
    plot for [t in TH] filt(f,1,t) using 2:3 with linespoints lw 2 pt 7 title t." threads/block"
    unset logscale y
}

# CPU+GPU at best split: columns cpu_pct threads blocks avg_total speedup gpu cpu seq
do for [name in "matpow_hetero_n4096 matpow_hetero_n8192 dot_hetero_N".dotN] {
    f = "results/".name."_tb.dat"
    set output "plots/".name."_tb_speedup.png"
    set title "CPU+GPU speedup vs blocks (best CPU share) -- ".name noenhanced
    set ylabel "Speedup = T_{seq} / T_{total}"
    plot for [t in TH] filt(f,2,t) using 3:5 with linespoints lw 2 pt 7 title t." threads/block"

    set output "plots/".name."_tb_time.png"
    set title "CPU+GPU total time vs blocks (best CPU share) -- ".name noenhanced
    set ylabel "Average total time (ms)"
    set logscale y
    plot for [t in TH] filt(f,2,t) using 3:4 with linespoints lw 2 pt 7 title t." threads/block"
    unset logscale y
}

# ======== CPU share sweep (256 threads x 64 blocks) ========
unset logscale x
set xtics 0,10,100
set xrange [-2:102]
set xlabel "CPU share X (%)   [GPU share Y = 100 - X]"
set key top right
do for [name in "matpow_hetero_n4096 matpow_hetero_n8192 dot_hetero_N".dotN] {
    f = "results/".name."_split.dat"
    set output "plots/".name."_split_time.png"
    set title "CPU+GPU run time vs CPU share -- ".name noenhanced
    set ylabel "Time (ms)"
    set logscale y
    plot f using 1:4 with linespoints lw 2 pt 7 title "total", \
         f using 1:6 with linespoints lw 2 pt 5 title "GPU part (kernels + copies)", \
         f using 1:7 with linespoints lw 2 pt 9 title "CPU part (OpenMP)"
    unset logscale y
    set output "plots/".name."_split_speedup.png"
    set title "CPU+GPU speedup vs CPU share -- ".name noenhanced
    set ylabel "Speedup = T_{seq} / T_{total}"
    plot f using 1:5 with linespoints lw 2 pt 7 title "speedup"
}

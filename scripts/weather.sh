#!/usr/bin/env bash
set -e

run_horizon() {
  local pred_len=$1
  local dp=$2
  local bs=$3
  local lr=$4
  local revin=$5
  python -u run.py \
    --is_training 1 \
    --model_id weather_96_${pred_len} \
    --model SpecVarNet \
    --data custom \
    --root_path ./dataset/weather/ \
    --data_path weather.csv \
    --features M \
    --freq h \
    --seq_len 96 \
    --pred_len ${pred_len} \
    --enc_in 21 \
    --cycle 144 \
    --d_model 128 \
    --d_ff 256 \
    --e_layers 1 \
    --n_heads 4 \
    --dropout ${dp} \
    --use_revin ${revin} \
    --batch_size ${bs} \
    --learning_rate ${lr} \
    --train_epochs 30 \
    --patience 5 \
    --loss wl1 \
    --loss_alpha 0.5 \
    --random_seed 2024
}

run_horizon 96 0.3 64 0.001 1
run_horizon 192 0.5 256 0.003 0
run_horizon 336 0.5 256 0.003 0
run_horizon 720 0.5 256 0.003 0

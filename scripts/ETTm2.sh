#!/usr/bin/env bash
set -e

run_horizon() {
  local pred_len=$1
  local bs=$2
  local lr=$3
  python -u run.py \
    --is_training 1 \
    --model_id ETTm2_96_${pred_len} \
    --model SpecVarNet \
    --data ETTm2 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTm2.csv \
    --features M \
    --freq min \
    --seq_len 96 \
    --pred_len ${pred_len} \
    --enc_in 7 \
    --cycle 96 \
    --d_model 256 \
    --d_ff 512 \
    --e_layers 1 \
    --n_heads 4 \
    --dropout 0.5 \
    --use_revin 1 \
    --batch_size ${bs} \
    --learning_rate ${lr} \
    --train_epochs 30 \
    --patience 5 \
    --loss wl1 \
    --loss_alpha 0.5 \
    --random_seed 2024
}

run_horizon 96 64 0.0005
run_horizon 192 128 0.001
run_horizon 336 128 0.001
run_horizon 720 128 0.0005

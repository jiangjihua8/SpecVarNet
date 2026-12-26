#!/usr/bin/env bash
set -e

run_horizon() {
  local pred_len=$1
  local lr=$2
  python -u run.py \
    --is_training 1 \
    --model_id solar_96_${pred_len} \
    --model SpecVarNet \
    --data Solar \
    --root_path ./dataset/solar/ \
    --data_path solar_AL.txt \
    --features M \
    --freq h \
    --seq_len 96 \
    --pred_len ${pred_len} \
    --enc_in 137 \
    --cycle 144 \
    --d_model 128 \
    --d_ff 256 \
    --e_layers 1 \
    --n_heads 4 \
    --dropout 0.5 \
    --use_revin 0 \
    --batch_size 64 \
    --learning_rate ${lr} \
    --train_epochs 30 \
    --patience 5 \
    --loss wl1 \
    --loss_alpha 0.5 \
    --random_seed 2024
}

run_horizon 96 0.003
run_horizon 192 0.002
run_horizon 336 0.003
run_horizon 720 0.003

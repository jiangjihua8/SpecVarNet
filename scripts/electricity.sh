#!/usr/bin/env bash
set -e

for pred_len in 96 192 336 720; do
  python -u run.py \
    --is_training 1 \
    --model_id electricity_96_${pred_len} \
    --model SpecVarNet \
    --data custom \
    --root_path ./dataset/electricity/ \
    --data_path electricity.csv \
    --features M \
    --freq h \
    --seq_len 96 \
    --pred_len ${pred_len} \
    --enc_in 321 \
    --cycle 168 \
    --d_model 512 \
    --d_ff 1024 \
    --e_layers 1 \
    --n_heads 4 \
    --dropout 0.1 \
    --use_revin 1 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --train_epochs 30 \
    --patience 5 \
    --loss wl1 \
    --loss_alpha 0.5 \
    --random_seed 2024
done

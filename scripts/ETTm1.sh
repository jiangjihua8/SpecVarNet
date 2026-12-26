#!/usr/bin/env bash
set -e

for pred_len in 96 192 336 720; do
  python -u run.py \
    --is_training 1 \
    --model_id ETTm1_96_${pred_len} \
    --model SpecVarNet \
    --data ETTm1 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTm1.csv \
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
    --batch_size 128 \
    --learning_rate 0.001 \
    --train_epochs 30 \
    --patience 5 \
    --loss wl1 \
    --loss_alpha 0.5 \
    --random_seed 2024
done

#!/usr/bin/env bash
set -e

for pred_len in 96 192 336 720; do
  python -u run.py \
    --is_training 1 \
    --model_id ETTh2_96_${pred_len} \
    --model SpecVarNet \
    --data ETTh2 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTh2.csv \
    --features M \
    --freq h \
    --seq_len 96 \
    --pred_len ${pred_len} \
    --enc_in 7 \
    --cycle 24 \
    --d_model 256 \
    --d_ff 512 \
    --e_layers 1 \
    --n_heads 4 \
    --dropout 0.5 \
    --use_revin 1 \
    --batch_size 32 \
    --learning_rate 0.0005 \
    --train_epochs 30 \
    --patience 5 \
    --loss wl1 \
    --loss_alpha 0.5 \
    --random_seed 2024
done

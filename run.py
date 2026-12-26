import argparse
import random

import numpy as np
import torch

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SpecVarNet Multivariate Time Series Forecasting")

    # Basic configuration
    parser.add_argument("--is_training", type=int, default=1, choices=[0, 1])
    parser.add_argument("--model_id", type=str, default="ETTh1_96_96")
    parser.add_argument("--model", type=str, default="SpecVarNet", choices=["SpecVarNet"])
    parser.add_argument("--random_seed", type=int, default=2024)

    # Data loader
    parser.add_argument("--data", type=str, default="ETTh1", choices=["ETTh1", "ETTh2", "ETTm1", "ETTm2", "custom", "Solar"])
    parser.add_argument("--root_path", type=str, default="./dataset/ETT-small/")
    parser.add_argument("--data_path", type=str, default="ETTh1.csv")
    parser.add_argument("--features", type=str, default="M", choices=["M", "S", "MS"])
    parser.add_argument("--target", type=str, default="OT")
    parser.add_argument("--freq", type=str, default="h")
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")

    # Forecasting task & SpecVarNet architecture
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=0)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--enc_in", type=int, default=7)
    parser.add_argument("--cycle", type=int, default=24)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--d_ff", type=int, default=0, help="Feed-forward dimension (<=0 uses 2 * d_model)")
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--use_revin", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_pcsd", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_cava", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_scale_damping", type=int, default=1, choices=[0, 1])
    parser.add_argument("--branch_drop_scale", type=float, default=0.8)

    # Optimization
    parser.add_argument("--loss", type=str, default="wl1", choices=["wl1", "l1", "mse"])
    parser.add_argument("--loss_alpha", type=float, default=0.5)
    parser.add_argument("--train_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=0.0005)
    parser.add_argument("--lradj", type=str, default="type3", choices=["type3", "type1", "none"])
    parser.add_argument("--warmup", type=int, default=1, choices=[0, 1])
    parser.add_argument("--num_workers", type=int, default=2)

    # Hardware
    parser.add_argument("--use_gpu", type=int, default=1, choices=[0, 1])
    parser.add_argument("--gpu", type=int, default=0)
    return parser


def main():
    args = build_parser().parse_args()
    if args.d_ff <= 0:
        args.d_ff = 2 * args.d_model

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    setting = f"{args.model}_{args.model_id}_sl{args.seq_len}_pl{args.pred_len}_dm{args.d_model}_el{args.e_layers}_s{args.random_seed}"
    exp = Exp_Long_Term_Forecast(args)
    if args.is_training:
        print(f">>>>>>> Start training: {setting}")
        exp.train(setting)
        print(f">>>>>>> Testing: {setting}")
        exp.test(setting)
    else:
        print(f">>>>>>> Testing: {setting}")
        exp.test(setting, load_ckpt=True)


if __name__ == "__main__":
    main()

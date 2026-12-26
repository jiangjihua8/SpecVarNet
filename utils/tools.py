import os
import numpy as np
import torch


def adjust_learning_rate(optimizer, epoch: int, args) -> None:
    if args.lradj == "type3":
        lr = args.learning_rate if epoch < 3 else args.learning_rate * (0.8 ** (epoch - 3))
    elif args.lradj == "type1":
        lr = args.learning_rate * (0.5 ** ((epoch - 1) // 1))
    else:
        return
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


class EarlyStopping:
    def __init__(self, patience: int = 5, verbose: bool = False, delta: float = 0.0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss: float, model, path: str) -> None:
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss: float, model, path: str) -> None:
        if self.verbose:
            print(f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...")
        os.makedirs(path, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(path, "checkpoint.pth"))
        self.val_loss_min = val_loss

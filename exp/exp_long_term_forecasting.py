import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate


class HorizonWeightedL1Loss(nn.Module):
    """Horizon-decayed L1 forecasting objective: w_h = (h + 1)^(-alpha)."""

    def __init__(self, pred_len: int, alpha: float = 0.5):
        super().__init__()
        weights = torch.tensor([(h + 1) ** (-float(alpha)) for h in range(pred_len)], dtype=torch.float32)
        self.register_buffer("weights", weights.view(1, pred_len, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.abs(pred - target) * self.weights)


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)

    def _build_model(self):
        return self.model_dict[self.args.model].Model(self.args).float()

    def _get_data(self, flag: str):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        if self.args.loss == "mse":
            return nn.MSELoss()
        if self.args.loss == "l1":
            return nn.L1Loss()
        return HorizonWeightedL1Loss(self.args.pred_len, self.args.loss_alpha).to(self.device)

    def vali(self, vali_loader, criterion) -> float:
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, _, _, batch_cycle in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y[:, -self.args.pred_len :, :].float().to(self.device)
                batch_cycle = batch_cycle.long().to(self.device)
                outputs = self.model(batch_x, batch_cycle)
                total_loss.append(float(criterion(outputs, batch_y).item()))
        self.model.train()
        return float(np.mean(total_loss))

    def train(self, setting: str):
        _, train_loader = self._get_data("train")
        _, vali_loader = self._get_data("val")
        _, test_loader = self._get_data("test")

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        optimizer = self._select_optimizer()
        criterion = self._select_criterion()
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        if self.args.warmup:
            for group in optimizer.param_groups:
                group["lr"] = self.args.learning_rate / 25.0

        for epoch in range(1, self.args.train_epochs + 1):
            t0 = time.time()
            train_loss = []
            self.model.train()
            for batch_x, batch_y, _, _, batch_cycle in train_loader:
                optimizer.zero_grad(set_to_none=True)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y[:, -self.args.pred_len :, :].float().to(self.device)
                batch_cycle = batch_cycle.long().to(self.device)
                outputs = self.model(batch_x, batch_cycle)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss.append(float(loss.item()))

            vali_loss = self.vali(vali_loader, criterion)
            test_loss = self.vali(test_loader, criterion)
            print(
                f"Epoch {epoch:02d} | Train Loss: {np.mean(train_loss):.5f} | "
                f"Vali Loss: {vali_loss:.5f} | Test Loss: {test_loss:.5f} ({time.time() - t0:.1f}s)"
            )
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break
            adjust_learning_rate(optimizer, epoch, self.args)

        best_model_path = os.path.join(path, "checkpoint.pth")
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device, weights_only=True))
        return self.model

    def test(self, setting: str, load_ckpt: bool = False):
        _, test_loader = self._get_data("test")
        if load_ckpt:
            ckpt = os.path.join(self.args.checkpoints, setting, "checkpoint.pth")
            self.model.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))

        preds, trues = [], []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, _, _, batch_cycle in test_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y[:, -self.args.pred_len :, :].float().to(self.device)
                batch_cycle = batch_cycle.long().to(self.device)
                outputs = self.model(batch_x, batch_cycle)
                preds.append(outputs.detach().cpu().numpy())
                trues.append(batch_y.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        mae, mse, rmse = metric(preds, trues)
        print(f"Test | MSE: {mse:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")

        folder_path = os.path.join("./results", setting)
        os.makedirs(folder_path, exist_ok=True)
        np.save(os.path.join(folder_path, "metrics.npy"), np.array([mae, mse, rmse]))
        np.save(os.path.join(folder_path, "pred.npy"), preds.astype(np.float32))
        np.save(os.path.join(folder_path, "true.npy"), trues.astype(np.float32))
        return mae, mse

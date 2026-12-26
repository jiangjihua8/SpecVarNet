import torch

from models import SpecVarNet


class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            "SpecVarNet": SpecVarNet,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError

    def _acquire_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            return torch.device(f"cuda:{self.args.gpu}")
        return torch.device("cpu")

# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China

from collections import defaultdict
import torch


class EpochLossLogger:
    def __init__(self, device: torch.device | None = None):
        self._device = torch.device('cpu') if device is None else device
        self._losses: dict[str, torch.Tensor] = defaultdict(lambda: torch.tensor([0.], device=self._device))
        self._iter_counts = defaultdict(lambda: 0)

    def log(self, tag: str, value: torch.Tensor):
        self._losses[tag] += value.mean().detach()
        self._iter_counts[tag] += 1

    def summary(self) -> dict[str, torch.Tensor]:
        ret = {}
        for tag in self._losses:
            loss = self._losses[tag]
            epoch_loss: torch.Tensor = loss / self._iter_counts[tag]
            ret[tag] = epoch_loss
        return ret


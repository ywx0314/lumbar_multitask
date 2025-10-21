# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China

from .test_dataset import TestDataset
from . import DatasetProtocol
from torch.utils.data import Dataset
import random


class VisualizationDataset(Dataset, DatasetProtocol):

    def __init__(self, test_dataset: TestDataset):
        self._test_dataset = test_dataset

    def __len__(self):
        return 1

    def __getitem__(self, item):
        idx = random.randint(0, len(self._test_dataset) - 1)
        return self._test_dataset[idx]

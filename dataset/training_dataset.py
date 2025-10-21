# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China


from .base_dataset import BaseDataset
from utils.typing import TypePathLike, TypeNPDTypeFloat, TypeNPDTypeUnsigned
from utils import ConfigureHelper
import numpy.typing as npt
import numpy as np


class TrainingDataset(BaseDataset):

    def __init__(
            self, data_root: TypePathLike, preload: bool, image_size: int | tuple[int, int],
            n_worker=ConfigureHelper.max_n_worker, indices=None,debug=False):
        super().__init__(
            data_root=data_root, indices = indices, split="trainval", ret_size=image_size,
            n_preload_worker=n_worker, preload_dataset=preload, debug=debug)


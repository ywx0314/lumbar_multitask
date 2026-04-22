# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China

from .base_dataset import BaseDataset
from utils.typing import TypePathLike
from utils import ConfigureHelper


class TestDataset(BaseDataset):

    def __init__(
            self, data_root: TypePathLike, preload: bool,
            image_size: int | tuple[int, int], n_worker=ConfigureHelper.max_n_worker,
            indices=None, debug=False,
            perspective: str | None = None):
        super().__init__(
            data_root=data_root, indices = indices, split="test", ret_size=image_size,
            n_preload_worker=n_worker, preload_dataset=preload, debug=debug,
            perspective=perspective)
# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China


from .base_dataset import BaseDataset
from utils.typing import TypePathLike, TypeNPDTypeFloat, TypeNPDTypeUnsigned
from utils import ConfigureHelper, ContainerHelper
import numpy.typing as npt
import numpy as np


class TrainingDataset(BaseDataset):

    def __init__(
            self, data_root: TypePathLike, preload: bool, image_size: int | tuple[int, int],
            n_worker=ConfigureHelper.max_n_worker, indices=None, debug=False,
            perspective: str | None = None,
            edge_occlusion_prob: float = 0.5,
            intensity_aug_prob: float = 0.8,
            brightness_shift: float = 0.12,
            contrast_range: tuple[float, float] | list[float] = (0.8, 1.2),
            gamma_range: tuple[float, float] | list[float] = (0.85, 1.15),
            noise_std_range: tuple[float, float] | list[float] = (0.0, 0.03),
            poisson_scale_range: tuple[float, float] | list[float] = (1200.0, 4000.0)):
        super().__init__(
            data_root=data_root,
            indices=indices,
            split="trainval",
            ret_size=image_size,
            n_preload_worker=n_worker,
            preload_dataset=preload,
            debug=debug,
            perspective=perspective,
            edge_occlusion_prob=edge_occlusion_prob,
            intensity_aug_prob=intensity_aug_prob,
            brightness_shift=brightness_shift,
            contrast_range=contrast_range,
            gamma_range=gamma_range,
            noise_std_range=noise_std_range,
            poisson_scale_range=poisson_scale_range,
        )


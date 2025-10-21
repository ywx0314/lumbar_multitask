# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China
import torch

from .protocol import DatasetProtocol
import numpy as np
from torch.utils.data import Dataset
from abc import ABC
from torchvision.datasets.utils import verify_str_arg, download_and_extract_archive
import os
import os.path
import pathlib
from PIL import Image
import pydicom
from utils import ConfigureHelper
from utils import ImageHelper
import numpy.typing as npt
from enum import Enum
from utils.typing import TypePathLike, TypeNPDTypeFloat, TypeNPDTypeUnsigned
import skimage
import pandas as pd
import math


class BaseDataset(Dataset, ABC, DatasetProtocol):

    def __init__(
            self,
            data_root: TypePathLike, split: str, ret_size: int | tuple[int, int],preload_dataset: bool,
            n_preload_worker=ConfigureHelper.max_n_worker,indices=None, debug=False):
        super(BaseDataset, self).__init__()

        self._split = verify_str_arg(split, "split", ("trainval", "test"))
        self._images_folder = pathlib.Path(data_root) / "rawjpg"
        self._segs_folder = pathlib.Path(data_root) / "seg"
        self._landmarks_folder = pathlib.Path(data_root) / "newLands"
        self._preload_dataset = preload_dataset
        self._preloaded = False
        self._image_load_func = self._load_jpg
        self._seg_load_func = self._load_jpg
        self._landmarks_load_func = self._load_csv
        # Convert ret_size to tuple if it's not already
        if not isinstance(ret_size, (list, tuple)):
            self._ret_size = (ret_size, ret_size)
        else:
            self._ret_size = tuple(ret_size)
        self.indices = indices
        self.is_ap = 1 if data_root.name == 'AP' else 0

        if indices is not None:
            self._image_ids = self.read_image_ids(self._images_folder, indices)
        else:
            self._image_ids = self.read_image_ids_woindices(self._images_folder)


        self._image_id_idx_dict = {image_id: i for i, image_id in enumerate(self._image_ids)}

        self._images = [str(self._images_folder / f"{image_id}.jpg") for image_id in self._image_ids]
        self._segs = [str(self._segs_folder / f"{image_id}.jpg") for image_id in self._image_ids]
        self._landmarks = [str(self._landmarks_folder / f"{image_id}.csv") for image_id in self._image_ids]

        if debug:
            self._images = self._images[:10]
            self._segs = self._segs[: 10]
            self._landmarks = self._landmarks[: 10]
            del self._image_id_idx_dict
            print("Running in debug mode.")

        if self._preload_dataset:
            # Preload images sequentially
            print(f"Preloading {split} images...")
            self._images = [self._load_jpg(image) for image in self._images]
            print(f"Preloading {split} labels...")
            self._segs = [self._load_jpg(seg) for seg in self._segs]
            print(f"Preloading {split} landmarks...")
            self._landmarks = [self._load_csv(landmark) for landmark in self._landmarks]
            self._image_load_func = self._identity
            self._seg_load_func = self._identity
            self._landmarks_load_func = self._identity

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, idx: int) -> dict[str, npt.NDArray[TypeNPDTypeFloat]]:
        image_id = self._image_ids[idx]
        image = self._image_load_func(self._images[idx])
        seg = self._seg_load_func(self._segs[idx])
        landmarks = self._landmarks_load_func(self._landmarks[idx])
        landmarks = landmarks / image.shape[0] * self._ret_size[0]
        image = ImageHelper.resize(image, self._ret_size,order=1)/255
        masked_image = ImageHelper.resize(seg, self._ret_size,order=0)/255

        if self._split == "trainval":
            image, masked_image, landmarks = augment(image, masked_image, landmarks)

        image = image.clip(0., 1.)
        masked_image = masked_image.clip(0., 1.)
        image = np.expand_dims(image, axis=0).astype(np.float32)
        masked_image = np.expand_dims(masked_image, axis=0).astype(np.float32)
        if self.is_ap == 1 and landmarks[2,0]>landmarks[3,0]:
            for n in range(5):
                row1, row2 = 7 * n + 2, 7 * n + 3
                row3, row4 = 7 * n + 4, 7 * n + 5
                landmarks[[row1, row2]] = landmarks[[row2, row1]]
                landmarks[[row3, row4]] = landmarks[[row4, row3]]

        hm = np.zeros((1, self._ret_size[0], self._ret_size[1]), dtype=np.float32)
        wh = np.zeros((5, 2 * 7), dtype=np.float32)
        reg = np.zeros((5, 2), dtype=np.float32)
        ind = np.zeros((5), dtype=np.int64)
        for k in range(5):
            pts = landmarks[7 * k:7 * k + 7, :]
            bbox_h = np.sqrt(np.sum((pts[0, :] - pts[1, :]) ** 2))
            ct = np.mean(pts[0:2,:], axis=0, dtype=np.float32)
            ct_int = ct.astype(np.int32)
            radius = gaussian_radius((math.ceil(bbox_h), math.ceil(bbox_h)))
            radius = max(0, int(radius))
            draw_umich_gaussian(hm[0, :, :], ct_int, radius=radius)
            ind[k] = ct_int[1] * self._ret_size[0] + ct_int[0]
            reg[k] = ct - ct_int
            for i in range(7):
                wh[k, 2 * i:2 * i + 2] = ct - pts[i, :]  # corners(5,10)


        ret = {"image_id": image_id, "image": torch.from_numpy(image), "mask": torch.from_numpy(masked_image),
               "landmarks":landmarks,"hm": torch.from_numpy(hm),"ind":ind,"reg": reg,"wh": wh}

        return ret

    def get_item_by_image_id(self, image_id: str):
        idx = self._image_id_idx_dict[image_id]
        return self[idx]

    @classmethod
    def _load_dcm(cls, path) -> np.ndarray:
        dicom_data = pydicom.dcmread(path)
        return dicom_data.pixel_array

    @staticmethod
    def _load_jpg(path) -> np.ndarray:
        return np.array(Image.open(path).convert('L'))  # 1, 2, 3 (pet, background, boarder)

    @staticmethod
    def _load_csv(path) -> np.ndarray:
        return np.array(pd.read_csv(path, header=None))  # 1, 2, 3 (pet, background, boarder)

    @staticmethod
    def read_image_ids(path,indices) -> list[str]:
        filenames = os.listdir(path)
        image_ids = [os.path.splitext(f)[0] for f in filenames if any(name in f for name in indices)]
        return image_ids

    @staticmethod
    def read_image_ids_woindices(path) -> list[str]:
        filenames = os.listdir(path)
        image_ids = [os.path.splitext(f)[0] for f in filenames]
        return image_ids


    @staticmethod
    def _identity(x):
        return x

def augment(image: npt.NDArray[TypeNPDTypeFloat], seg: npt.NDArray[TypeNPDTypeUnsigned], landmarks: npt.NDArray[TypeNPDTypeUnsigned]) \
        -> tuple[npt.NDArray[TypeNPDTypeFloat], npt.NDArray[TypeNPDTypeUnsigned], npt.NDArray[TypeNPDTypeUnsigned]]:
    if np.random.random() < 0.5:
        image = np.flip(image, axis=1)
        seg = np.flip(seg, axis=1)
        landmarks[:, 0] = image.shape[1] - landmarks[:, 0]
    return image, seg, landmarks


def gaussian_radius(det_size: tuple[int, int], min_overlap: float = 0.7) -> float:
    """Calculate the radius for Gaussian heatmap generation.
    
    This function computes the optimal radius for generating Gaussian heatmaps
    for object detection, ensuring proper overlap between adjacent objects.
    
    Args:
        det_size: Detection size as (height, width)
        min_overlap: Minimum overlap ratio between adjacent objects
        
    Returns:
        Optimal radius for Gaussian heatmap generation
    """
    height, width = det_size

    a1  = 1
    b1  = (height + width)
    c1  = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1  = (b1 + sq1) / 2

    a2  = 4
    b2  = 2 * (height + width)
    c2  = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2  = (b2 + sq2) / 2

    a3  = 4 * min_overlap
    b3  = -2 * min_overlap * (height + width)
    c3  = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3  = (b3 + sq3) / 2
    return min(r1, r2, r3)

def gaussian2D(shape: tuple[int, int], sigma: float = 1) -> np.ndarray:
    """Generate a 2D Gaussian kernel.
    
    Args:
        shape: Shape of the Gaussian kernel as (height, width)
        sigma: Standard deviation of the Gaussian distribution
        
    Returns:
        2D Gaussian kernel array
    """
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m+1,-n:n+1]

    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h

def draw_umich_gaussian(heatmap: np.ndarray, center: tuple[int, int], radius: int, k: float = 1) -> np.ndarray:
    """Draw a Gaussian heatmap centered at the given position.
    
    This function draws a Gaussian distribution on the heatmap at the specified
    center position with the given radius, commonly used in object detection.
    
    Args:
        heatmap: Target heatmap array to draw on
        center: Center position as (x, y)
        radius: Radius of the Gaussian distribution
        k: Scaling factor for the Gaussian
        
    Returns:
        Updated heatmap with Gaussian drawn
    """
    diameter = 2 * radius + 1
    gaussian = gaussian2D((diameter, diameter), sigma=diameter / 6)

    x, y = int(center[0]), int(center[1])

    height, width = heatmap.shape[0:2]

    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap


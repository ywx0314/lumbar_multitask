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
from utils import ConfigureHelper, ContainerHelper
from utils import ImageHelper
import numpy.typing as npt
from enum import Enum
from utils.typing import TypePathLike, TypeNPDTypeFloat, TypeNPDTypeUnsigned
from utils import MultiProcessingHelper
import skimage
import math


class BaseDataset(Dataset, ABC, DatasetProtocol):

    def __init__(
            self,
            data_root: TypePathLike, split: str, ret_size: int | tuple[int, int],preload_dataset: bool,
            n_preload_worker=ConfigureHelper.max_n_worker, indices=None, debug=False,
            perspective: str | None = None,
            edge_occlusion_prob: float = 0.5,
            intensity_aug_prob: float = 0.8,
            brightness_shift: float = 0.12,
            contrast_range: tuple[float, float] | list[float] = (0.8, 1.2),
            gamma_range: tuple[float, float] | list[float] = (0.85, 1.15),
            noise_std_range: tuple[float, float] | list[float] = (0.0, 0.03),
            poisson_scale_range: tuple[float, float] | list[float] = (1200.0, 4000.0)):
        super(BaseDataset, self).__init__()

        self._split = verify_str_arg(split, "split", ("trainval", "test"))
        data_root = pathlib.Path(data_root)
        self._ret_size = ContainerHelper.to_tuple(ret_size)

        if perspective is None:
            if data_root.name in ("AP", "ML"):
                perspective = data_root.name

        self._perspective = perspective
        self.is_ap = 1 if self._perspective == "AP" else 0

        self._edge_occlusion_prob = float(edge_occlusion_prob)
        self._intensity_aug_prob = float(intensity_aug_prob)
        self._brightness_shift = float(brightness_shift)
        self._contrast_range = _as_float_pair(contrast_range)
        self._gamma_range = _as_float_pair(gamma_range)
        self._noise_std_range = _as_float_pair(noise_std_range)
        self._poisson_scale_range = _as_float_pair(poisson_scale_range)

        preproc_root = data_root
        if (preproc_root / "raw512").exists() and (preproc_root / "segGT512").exists() and (preproc_root / "lands512").exists():
            self._images_folder = preproc_root / "raw512"
            self._segs_folder = preproc_root / "segGT512"
            self._landmarks_folder = preproc_root / "lands512"
            self._is_preprocessed_512_files = True
        else:
            self._images_folder = preproc_root / "rawjpg"
            self._segs_folder = preproc_root / "seg"
            self._landmarks_folder = preproc_root / "newLands"
            self._is_preprocessed_512_files = False

        self._preload_dataset = preload_dataset
        self._preloaded = False
        self._image_load_func = self._load_jpg
        self._seg_load_func = self._load_jpg
        self._landmarks_load_func = self._load_csv
        self.indices = indices

        if indices is not None:
            self._image_ids = list(indices)
        else:
            if self._is_preprocessed_512_files:
                self._image_ids = []
                for f in os.listdir(self._landmarks_folder):
                    suffix = f"{self._perspective}.csv"
                    if f.endswith(suffix):
                        self._image_ids.append(f[: -len(suffix)])
            else:
                self._image_ids = self.read_image_ids_woindices(self._images_folder)


        self._image_id_idx_dict = {image_id: i for i, image_id in enumerate(self._image_ids)}

        if self._is_preprocessed_512_files:
            self._images = [str(self._images_folder / f"{image_id}{self._perspective}.jpg") for image_id in self._image_ids]
            self._segs = [str(self._segs_folder / f"{image_id}{self._perspective}.jpg") for image_id in self._image_ids]
            self._landmarks = [str(self._landmarks_folder / f"{image_id}{self._perspective}.csv") for image_id in self._image_ids]
        else:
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
            mph = MultiProcessingHelper()
            self._images = mph.run(
                args=[(image,) for image in self._images], func=self._load_jpg, n_worker=n_preload_worker,
                desc=f"Preloading {split} images", mininterval=10, maxinterval=60)
            self._segs = mph.run(
                args=[(seg,) for seg in self._segs], func=self._load_jpg, n_worker=n_preload_worker,
                desc=f"Preloading {split} labels", mininterval=10, maxinterval=60)
            self._landmarks = mph.run(
                args=[(landmark,) for landmark in self._landmarks], func=self._load_csv, n_worker=n_preload_worker,
                desc=f"Preloading {split} landmarks", mininterval=10, maxinterval=60)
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

        if (image.shape[0], image.shape[1]) != self._ret_size:
            landmarks = landmarks / image.shape[0] * self._ret_size[0]
            image = ImageHelper.resize(image, self._ret_size, order=1)
            masked_image = ImageHelper.resize(seg, self._ret_size, order=0)
        else:
            landmarks = landmarks.astype(np.float32)
            masked_image = seg

        image = image.astype(np.float32)
        masked_image = masked_image.astype(np.float32)

        if image.max() > 1.5:
            image = image / 255.0
        if masked_image.max() > 1.5:
            masked_image = masked_image / 255.0

        if self._split == "trainval":
            image, masked_image, landmarks = augment(image, masked_image, landmarks)
            if np.random.rand() < self._edge_occlusion_prob:
                image, masked_image = apply_edge_occlusion_hw(image, masked_image)
            image = apply_intensity_augmentation_hw(
                image,
                self._intensity_aug_prob,
                self._brightness_shift,
                self._contrast_range,
                self._gamma_range,
                self._noise_std_range,
                self._poisson_scale_range,
            )

        image = image.clip(0., 1.)
        masked_image = masked_image.clip(0., 1.)
        image = np.ascontiguousarray(image, dtype=np.float32)
        masked_image = np.ascontiguousarray(masked_image, dtype=np.float32)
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
        arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
        return np.asarray(arr)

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


def _as_float_pair(x: tuple[float, float] | list[float]) -> tuple[float, float]:
    return (float(x[0]), float(x[1]))


def apply_edge_occlusion_hw(
        image: np.ndarray,
        seg: np.ndarray,
        mask_thresh: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    _, w = image.shape
    mask = seg.astype(np.float32, copy=False)
    mask_nonzero = mask > mask_thresh
    if mask_nonzero.any():
        cols = np.where(mask_nonzero.any(axis=0))[0]
        left_b = int(cols[0])
        right_b = int(cols[-1]) + 1
    else:
        left_b = w // 4
        right_b = (3 * w) // 4
    max_occlude_left = left_b
    max_occlude_right = w - right_b
    max_occlude = min(max_occlude_left, max_occlude_right)
    occlude_width = int(np.random.randint(0, max_occlude + 1)) if max_occlude > 0 else 0
    out_img = np.array(image, dtype=np.float32, copy=True)
    out_seg = np.array(seg, dtype=np.float32, copy=True)
    if occlude_width > 0:
        out_img[:, :occlude_width] = 0.0
        out_seg[:, :occlude_width] = 0.0
        out_img[:, -occlude_width:] = 0.0
        out_seg[:, -occlude_width:] = 0.0
    return out_img, out_seg


def add_poisson_noise_hw(x: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0:
        return x
    x = np.clip(x.astype(np.float32, copy=False), 0.0, 1.0)
    lam = np.clip(x * scale, 0.0, None)
    noisy = np.random.poisson(lam).astype(np.float32) / scale
    return np.clip(noisy, 0.0, 1.0)


def apply_intensity_augmentation_hw(
        image: np.ndarray,
        intensity_aug_prob: float,
        brightness_shift: float,
        contrast_range: tuple[float, float],
        gamma_range: tuple[float, float],
        noise_std_range: tuple[float, float],
        poisson_scale_range: tuple[float, float],
) -> np.ndarray:
    if np.random.rand() >= intensity_aug_prob:
        return image
    x = image.astype(np.float32, copy=True)
    contrast = float(np.random.uniform(contrast_range[0], contrast_range[1]))
    gamma = float(np.random.uniform(gamma_range[0], gamma_range[1]))
    shift = float(np.random.uniform(-brightness_shift, brightness_shift))
    noise_std = float(np.random.uniform(noise_std_range[0], noise_std_range[1]))
    ps_lo, ps_hi = float(poisson_scale_range[0]), float(poisson_scale_range[1])
    mu = float(x.mean())
    x = (x - mu) * contrast + mu
    x = np.clip(x + shift, 0.0, 1.0)
    x = np.power(np.clip(x, 1e-6, 1.0), gamma).astype(np.float32)
    if ps_hi > 0:
        lo = max(0.0, min(ps_lo, ps_hi))
        hi = max(ps_lo, ps_hi)
        pscale = float(np.random.uniform(lo, hi)) if hi > lo else hi
        if pscale > 0:
            x = add_poisson_noise_hw(x, pscale)
    if noise_std > 0:
        x = x + np.random.normal(0.0, noise_std, size=x.shape).astype(np.float32)
    return np.clip(x, 0.0, 1.0)


def augment(image: npt.NDArray[TypeNPDTypeFloat], seg: npt.NDArray[TypeNPDTypeUnsigned], landmarks: npt.NDArray[TypeNPDTypeUnsigned]) \
        -> tuple[npt.NDArray[TypeNPDTypeFloat], npt.NDArray[TypeNPDTypeUnsigned], npt.NDArray[TypeNPDTypeUnsigned]]:
    if np.random.random() < 0.5:
        image = np.flip(image, axis=1)
        seg = np.flip(seg, axis=1)
        landmarks[:, 0] = image.shape[1] - landmarks[:, 0]
    return image, seg, landmarks


def gaussian_radius(det_size, min_overlap=0.7):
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

def gaussian2D(shape, sigma=1):
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m+1,-n:n+1]

    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h

def draw_umich_gaussian(heatmap, center, radius, k=1):
    diameter = 2 * radius + 1
    gaussian = gaussian2D((diameter, diameter), sigma=diameter / 6)

    x, y = int(center[0]), int(center[1])

    height, width = heatmap.shape[0:2]

    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:  # TODO debug
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap


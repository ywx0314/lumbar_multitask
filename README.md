## Overview

This project implements the method described in "Three-dimensional Reconstruction of the Lumbar Spine with Submillimeter Accuracy Using Biplanar X-ray Images" (arXiv:2503.14573). The project combines segmentation and landmark detection tasks for medical image analysis, specifically designed for accurate lumbar spine analysis from biplanar X-ray images. The model uses a modified HRNet architecture that can simultaneously perform:

- Lumbar spine segmentation for bone structure identification
- Landmark detection for anatomical point localization in lumbar vertebrae
- Multi-task learning with combined loss functions

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+
- torchvision
- torchmetrics
- tensorboardX
- tqdm
- pandas
- numpy
- PIL
- pydicom
- scikit-image

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd segment
```

2. Install dependencies:
```bash
pip install torch torchvision torchmetrics tensorboardX tqdm pandas numpy pillow pydicom scikit-image
```

## Usage

### Training

To train the model for lumbar spine segmentation and landmark detection, use the `train.py` script:

```bash
python train.py --config_path config/train.toml --perspective AP --output_data_root output/AP --device cuda
```

**Parameters:**
- `--config_path`: Path to configuration file
- `--perspective`: X-ray image perspective (AP for Anterior-Posterior, ML for Medio-Lateral)
- `--output_data_root`: Output directory for results
- `--device`: Device to use (cuda/cpu)
- `--n_worker`: Number of worker processes

### Testing

To test the trained model on lumbar spine X-ray images, use the `test.py` script:

```bash
python test.py --config_path config/test.toml --perspective AP --output_dir results/AP --device cuda
```

**Parameters:**
- `--config_path`: Path to configuration file
- `--perspective`: X-ray image perspective (AP/ML)
- `--output_dir`: Output directory for results
- `--device`: Device to use (cuda/cpu)


## Publication

This project implements the method described in the following research paper:

**Yu W, Zhu Z, Wang C, et al. Three-dimensional Reconstruction of the Lumbar Spine with Submillimeter Accuracy Using Biplanar X-ray Images[J]. arXiv e-prints, 2025: arXiv: 2503.14573.**

## Citation

If you use this code in your research, please cite:

```bibtex
@article{yu2025lumbar,
  title={Three-dimensional Reconstruction of the Lumbar Spine with Submillimeter Accuracy Using Biplanar X-ray Images},
  author={Yu, Wanxin and Zhu, Zhaoyang and Wang, Chen and et al.},
  journal={arXiv e-prints},
  year={2025},
  eprint={arXiv:2503.14573}
}
```

## License

Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
School of Biomedical Engineering & Med-X Research Institute
Shanghai Jiao Tong University, Shanghai, China


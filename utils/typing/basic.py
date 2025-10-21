# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China

import numpy as np
import os
from typing import AnyStr

TypeConfig = dict[str, any]
TypeNPDTypeUnsigned = np.ubyte | np.ushort | np.uintc | np.uint | np.ulonglong
TypeNPDTypeFloat = np.float32 | np.float64

TypePathLike = AnyStr | os.PathLike[AnyStr]

# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China


from typing import Protocol, Sized
from abc import abstractmethod


class DatasetProtocol(Sized, Protocol):

    @abstractmethod
    def __getitem__(self, item):
        raise NotImplementedError


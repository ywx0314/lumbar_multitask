# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China

import torch.nn.functional as F
import numpy as np
import torch

class CenterNetDecoder(object):
    """CenterNet decoder for lumbar spine landmark detection.
    
    This class implements the decoding process for CenterNet-based landmark detection,
    converting heatmap predictions to actual lumbar vertebrae landmark coordinates.
    """
    
    def __init__(self, max_objects: int = 5):
        """Initialize the decoder.
        
        Args:
            max_objects: Maximum number of objects to detect
        """
        self.max_objects = max_objects

    def _topk(self, scores):
        batch, cat, height, width = scores.size()

        topk_scores, topk_inds = torch.topk(scores.view(batch, cat, -1), self.max_objects)

        topk_inds = topk_inds % (height * width)
        topk_ys = (topk_inds / width).int().float()
        topk_xs = (topk_inds % width).int().float()

        topk_score, topk_ind = torch.topk(topk_scores.view(batch, -1), self.max_objects)
        topk_inds = self._gather_feat( topk_inds.view(batch, -1, 1), topk_ind).view(batch, self.max_objects)
        topk_ys = self._gather_feat(topk_ys.view(batch, -1, 1), topk_ind).view(batch, self.max_objects)
        topk_xs = self._gather_feat(topk_xs.view(batch, -1, 1), topk_ind).view(batch, self.max_objects)

        return topk_score, topk_inds, topk_ys, topk_xs


    def _nms(self, heat, kernel=21):
        hmax = F.max_pool2d(heat, (kernel, kernel), stride=1, padding=(kernel - 1) // 2)
        keep = (hmax == heat).float()
        return heat * keep

    def _gather_feat(self, feat, ind, mask=None):
        dim = feat.size(2)
        ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
        feat = feat.gather(1, ind)
        if mask is not None:
            mask = mask.unsqueeze(2).expand_as(feat)
            feat = feat[mask]
            feat = feat.view(-1, dim)
        return feat

    def _tranpose_and_gather_feat(self, feat, ind):
        feat = feat.permute(0, 2, 3, 1).contiguous()
        feat = feat.view(feat.size(0), -1, feat.size(3))
        feat = self._gather_feat(feat, ind)
        return feat

    def ctdet_decode(self, heat: torch.Tensor, wh: torch.Tensor, reg: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
        """Decode CenterNet predictions to lumbar spine landmark coordinates.
        
        Args:
            heat: Heatmap predictions (batch, channels, height, width)
            wh: Width and height predictions (batch, channels, height, width)
            reg: Regression predictions (batch, channels, height, width)
            
        Returns:
            Tuple of (center_coordinates, landmark_points) for lumbar vertebrae
        """

        batch, c, height, width = heat.size()
        heat = self._nms(heat)
        scores, inds, ys, xs = self._topk(heat)
        scores = scores.view(batch, self.max_objects, 1)
        reg = self._tranpose_and_gather_feat(reg, inds)
        reg = reg.view(batch, self.max_objects, 2)
        xs = xs.view(batch, self.max_objects, 1) + reg[:, :, 0:1]
        ys = ys.view(batch, self.max_objects, 1) + reg[:, :, 1:2]
        wh = self._tranpose_and_gather_feat(wh, inds)
        wh = wh.view(batch, self.max_objects, 2*7)

        up_x = xs - wh[:,:,0:1]
        up_y = ys - wh[:,:,1:2]
        down_x = xs - wh[:,:,2:3]
        down_y = ys - wh[:,:,3:4]
        lht_x = xs - wh[:,:,4:5]
        lht_y = ys - wh[:,:,5:6]
        rht_x = xs - wh[:,:,6:7]
        rht_y = ys - wh[:,:,7:8]
        lzgg_x = xs - wh[:,:,8:9]
        lzgg_y = ys - wh[:,:,9:10]
        rzgg_x = xs - wh[:,:,10:11]
        rzgg_y = ys - wh[:,:,11:12]
        jt_x = xs - wh[:,:,12:13]
        jt_y = ys - wh[:,:,13:14]

        center = torch.cat([xs, ys], dim=2).squeeze(0)

        pts = torch.cat([up_x,up_y,
                         down_x,down_y,
                         lht_x,lht_y,
                         rht_x,rht_y,
                         lzgg_x,lzgg_y,
                         rzgg_x,rzgg_y,
                         jt_x,jt_y], dim=2).squeeze(0)

        _, sorted_indices = torch.sort(center[:,1])
        sorted_center = center[sorted_indices]
        sorted_pts = pts[sorted_indices]


        return sorted_center.data.cpu().numpy(), sorted_pts.data.cpu()
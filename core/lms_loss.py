import torch
from torch import nn
from torch.nn import MSELoss
from einops import rearrange

from core.latent2lms2 import Latent2Lm


class LMSLoss(nn.Module):
    def __init__(
        self,
        ckpt="./core/latent2lmsv2.pth",  # this is better IMO
    ):
        super(LMSLoss, self).__init__()

        self.model = Latent2Lm()
        self.model.load_state_dict(torch.load(ckpt))
        self.model.eval()
        self.criterion = MSELoss()

        self.outer = [48, 54, 60, 64]
        self.inner = [51, 57, 62, 66]
        self.inner_up = [51, 62]
        self.inner_down = [62, 66]

        self.contour = [i for i in range(0, 16)]  # 0~15 contour
        self.brows = [i for i in range(17, 27)]  # 17~20 left brow, 21~26 right brow
        self.nose = [i for i in range(27, 36)]  # 27~30 nose, 31~35 nose bottom
        self.eyes = [i for i in range(36, 48)]  # 36~41 left eye, 42~47 right eye

        self.disp = []
        self.disp += self.contour + self.nose + self.inner  # 15
        self.disp_inv = [i for i in range(68) if i not in self.disp]  # 53

    def set_etc_lms(self, lms_type):
        out_index = []
        if "contour" in lms_type:
            out_index += self.contour
        if "nose" in lms_type:
            out_index += self.nose
        if "eyes" in lms_type:
            out_index += self.eyes
        return out_index

    def forward(self, w_pred, w_gt, is_inner=True, is_outer=False, etc_lms_type=None):
        bs = w_pred.size(0)
        t = w_pred.size(1)
        bs_ = int(bs * t)
        w_pred_ = rearrange(w_pred, "b t n c -> (b t) n c")
        w_gt_ = rearrange(w_gt, "b t n c -> (b t) n c")
        lms, _ = self.model(torch.cat([w_pred_, w_gt_], dim=0))  # [bs*t*2, 68, 2]
        # lms = self.model(torch.cat([w_pred_, w_gt_], dim=0)) # [bs*t*2, 68, 2]
        loss = 0
        if is_inner:
            lms_pred, lms_gt = lms[:bs_, self.inner], lms[bs_:, self.inner]  # inner lip
            loss += self.criterion(lms_pred, lms_gt)
        if is_outer:
            # import pdb; pdb.set_trace()
            lms_pred, lms_gt = lms[:bs_, self.outer], lms[bs_:, self.outer]
            loss += self.criterion(lms_pred, lms_gt)
        if etc_lms_type:
            idxs = self.set_etc_lms(etc_lms_type)
            lms_pred, lms_gt = lms[:bs_, idxs], lms[bs_:, idxs]
            loss += self.criterion(lms_pred, lms_gt)
        assert loss != 0, "loss is zero"
        # return
        return loss

# from re import X
# from tkinter import Y
import torch
import torch.nn as nn
from .landmark_detection import HRNet_lms


class LandmarkCriterion(nn.Module):
    def __init__(self, device, multi_gpu=True):
        super(LandmarkCriterion, self).__init__()
        self.net = HRNet_lms().to(device)
        self.net.eval()
        self.criterion = torch.nn.MSELoss(reduction="mean")

        # left  eye lms index : 36~41
        # right eye lms index : 42~47
        # mouth eye lms index : 48~67

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_type="feat",
        landmark_type="all",
        landmark_idx=None,
    ):
        """
        # x: target
        # y: pred
        loss_type: [feat, pos, len]
        landmark_type : [all, eyes, lips, lips_in, lips_out, eyes_and_lips]
        """
        ### forward hrnet landmark
        x_heat = self.get_heatmap(x, no_grad=True)
        y_heat = self.get_heatmap(y, no_grad=False)

        ### select coordinate
        # check if list
        if isinstance(landmark_idx, list):
            idx = landmark_idx
        else:
            idx = self.get_lms_index(landmark_type)

        ### compute heatmap loss
        if loss_type == "feat":
            final_x = x_heat[:, idx]
            final_y = y_heat[:, idx]
        elif loss_type == "pos":
            final_x = self.get_pos(x_heat)[:, idx, :]
            final_y = self.get_pos(y_heat)[:, idx, :]
        elif loss_type == "len":  # length loss for eyes and lips
            return self.forward_len_loss(x_heat, y_heat, landmark_type)
        else:
            assert False, f"loss type is not valid: {loss_type}"

        return self.criterion(final_x, final_y)

    def forward_len_loss(self, x, y, landmark_type="all"):
        """
        # x: target
        # y: pred
        landmark_type: [lips, eyes, all]
        """
        ### get heatmap
        if x.size(1) == 3:  # image as input
            x = self.get_heatmap(x, no_grad=True)
            y = self.get_heatmap(y, no_grad=False)
        ### get position
        if x.size(1) == 68 and x.size(2) == 64:  # input is heatmap
            ### get position: x, y in [batch, channel, 2]
            final_x = self.get_pos(x)
            final_y = self.get_pos(y)
        ### pass
        if x.size(1) == 68 and x.size(2) == 2:  # input is position
            final_x = x
            final_y = y

        ### compute loss
        loss = 0
        if landmark_type == "eyes":
            # idx: 37,41 # left eye height (left)
            # idx: 38,40 # left eye height (right)
            eye_ll = self.get_length(final_x, final_y, [37, 41], is_width=False)
            eye_lr = self.get_length(final_x, final_y, [38, 40], is_width=False)
            # idx: 43,47 # left eye height (left)
            # idx: 44,46 # left eye height (right)
            eye_rl = self.get_length(final_x, final_y, [43, 47], is_width=False)
            eye_rr = self.get_length(final_x, final_y, [44, 46], is_width=False)

            loss += (eye_ll + eye_lr) / 2
            loss += (eye_rl + eye_rr) / 2

        elif landmark_type == "lips":
            # idx: [62,66] # mouth height
            lips_h = self.get_length(final_x, final_y, [62, 66], is_width=False)
            # idx: [60,64] # mouth width
            lips_w = self.get_length(final_x, final_y, [60, 64], is_width=True)

            loss += lips_h + lips_w

        elif landmark_type == "all":
            # idx: [37,41] # left eye height (left)
            # idx: [38,40] # left eye height (right)
            eye_ll = self.get_length(final_x, final_y, [37, 41], is_width=False)
            eye_lr = self.get_length(final_x, final_y, [38, 40], is_width=False)
            # idx: [43,47] # left eye height (left)
            # idx: [44,46] # left eye height (right)
            eye_rl = self.get_length(final_x, final_y, [43, 47], is_width=False)
            eye_rr = self.get_length(final_x, final_y, [44, 46], is_width=False)

            # idx: [62,66] # mouth height
            lips_h = self.get_length(final_x, final_y, [62, 66], is_width=False)
            # idx: [60,64] # mouth width
            lips_w = self.get_length(final_x, final_y, [60, 64], is_width=True)

            loss += (eye_ll + eye_lr) / 2
            loss += (eye_rl + eye_rr) / 2
            loss += lips_h + lips_w

        else:
            assert False, f"lms type error for forward_len_loss method: {landmark_type}"

        return loss

    @staticmethod
    def get_lms_index(landmark_type):
        idx = []
        if landmark_type == "all":
            idx += [i for i in range(0, 68)]
        elif landmark_type == "eyes":
            idx += [i for i in range(36, 48)]
        elif landmark_type == "lips":
            idx += [i for i in range(48, 68)]
        elif landmark_type == "lips_in":
            idx += [51, 57, 62, 66]
        elif landmark_type == "lips_out":
            idx += [48, 54]
        elif landmark_type == "eyes_and_lips":
            idx += [i for i in range(36, 48)]
            idx += [i for i in range(48, 68)]
        else:
            assert False, f"landmark type error: {landmark_type}"
        return idx

    @staticmethod
    def get_pos(x, tau=0.01, is_gumbel=False):
        """
        x: heatmap
        tau: temperature for dividing the logits --> lower the sharper
        is_gumbel: use gumbel softmax (does not work well)

        returns
        position x, y in [batch, channel, 2]
        """
        ### get y coordinate
        x_ = torch.sum(x, dim=3)
        if not is_gumbel:
            y_heat = torch.nn.functional.softmax(x_ / tau, dim=2)
        else:
            y_heat = torch.nn.functional.gumbel_softmax(
                x_[:, :, ...], tau=tau, hard=0, dim=2
            )

        ### get x coordinate
        x_ = torch.sum(x, dim=2)
        if not is_gumbel:
            x_heat = torch.nn.functional.softmax(x_ / tau, dim=2)
        else:
            x_heat = torch.nn.functional.gumbel_softmax(
                x_[:, :, ...], tau=tau, hard=0, dim=2
            )

        ### get linespace grid
        b, c, h, w = x.shape
        x_coord = torch.arange(0, w, 1).cuda().view(1, 1, w).float()
        y_coord = torch.arange(0, h, 1).cuda().view(1, 1, h).float()
        x_coord = x_coord.to(x.device)
        y_coord = y_coord.to(x.device)

        ### compute the position
        y_pos = torch.einsum("ijk,ijk->ij", [y_heat, y_coord])
        x_pos = torch.einsum("ijk,ijk->ij", [x_heat, x_coord])

        ### stack x y coordinates
        pos = torch.stack([x_pos, y_pos], dim=2)
        return pos

    def get_heatmap(self, x, no_grad=False):
        if no_grad:
            with torch.no_grad():
                heat = self.net(x)
        else:
            heat = self.net(x)
        return heat

    def get_pos_mask(self, pos):
        bs = pos.size(0)
        pos_mask = torch.zeros(bs, 3, 64, 64)
        for i in range(68):
            pos_mask[:, :, int(pos[0, i, 1]), int(pos[0, i, 0])] = 1
        return pos_mask

    def get_length(self, x, y, idxs, is_width=True):
        # idx = [62,66] # mouth height
        if is_width:
            c = 0
        else:
            c = 1
        x_len = torch.abs(x[:, idxs[0], c] - x[:, idxs[1], c])
        y_len = torch.abs(y[:, idxs[0], c] - y[:, idxs[1], c])
        return self.criterion(x_len, y_len)

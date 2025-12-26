import torch
import torch.nn as nn
from torchvision import transforms

from tqdm import tqdm
import copy

from modules_3rd.lpips.lpips import LPIPS
from utils.util import toggle_grad

IMAGE_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)

FULL_IMAGE_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)


class PTI:
    def __init__(self, sg_type, device):
        self.device = device
        self.sg_type = sg_type
        self.steps = 350
        # if sg_type==3:
        #     self.steps = 100
        self.lpips_thresh = 0.06
        self.criterion_mse = nn.MSELoss().to(self.device).eval()
        self.criterion_lpips = LPIPS(net_type="alex").to(self.device).eval()
        self.face_pool = nn.AdaptiveAvgPool2d([256, 256])

    def set_steps(self, steps):
        self.steps = steps

    def set_thresh(self, lpips_thresh):
        self.lpips_thresh = lpips_thresh

    def get_optimizer(self, G, lr=0.0003):
        if self.sg_type == 2:
            params = list(G.synthesis.parameters())
        elif self.sg_type == 3:
            params = list(G.synthesis.parameters())[3:]
        params = list(G.synthesis.parameters())
        return torch.optim.Adam(params, lr=lr)

    def __call__(self, pil_img, ws, G):
        # clone G model
        G_tune = copy.deepcopy(G)
        toggle_grad(G_tune, True)
        # set optimzier
        optimizer = self.get_optimizer(G_tune)

        # set image
        torch_targets = FULL_IMAGE_TRANSFORMS(pil_img).unsqueeze(0).cpu()

        # set train loop
        pbar = tqdm(range(self.steps))
        for step in pbar:
            # set input
            ws_input = ws.clone().to(self.device)
            torch_targets_input = torch_targets.clone().to(self.device)

            # forward
            outputs = G_tune.synthesis(ws_input, noise_mode="const", force_fp32=True)

            # loss
            loss_mse = self.criterion_mse(outputs, torch_targets_input)
            loss_lpips = self.criterion_lpips(
                self.face_pool(outputs), self.face_pool(torch_targets_input)
            )
            loss = loss_mse + loss_lpips

            desc = self.get_description(step, loss, loss_lpips, loss_mse)
            pbar.set_description(desc)

            if loss_lpips is not None and loss_lpips < self.lpips_thresh:
                break

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step == self.steps:
                print(">>> finished training!")
                break
        # return G
        toggle_grad(G_tune, False)
        return G_tune

    @staticmethod
    def get_description(
        step: int,
        loss: torch.tensor,
        lpips_loss: torch.tensor,
        l2_loss_val: torch.tensor,
        stage="PTI",
    ):
        desc = f"[{stage}] Step: {step} - Loss: {loss.item():.4f}"
        if lpips_loss is not None:
            desc += f", LPIPS: {lpips_loss.item():.4f}"
        if l2_loss_val is not None:
            desc += f", L2: {l2_loss_val.item():.4f}"
        return desc


class VPTI(PTI):
    def __call__(self, pil_imgs, wss, G, masks=None):
        """
        pil_imgs: list of PIL images
        wss: [ts, 18, 512]
        G: generator
        masks: List[torch.Tensor] or None - [BS, 1, height, width]

        """
        # clone G model
        G_tune = copy.deepcopy(G)
        toggle_grad(G_tune, True)
        # set optimzier
        optimizer = self.get_optimizer(G_tune)

        # import pdb; pdb.set_trace()
        # set image
        torch_targets = []
        for pil_img in pil_imgs:
            torch_targets.append(
                FULL_IMAGE_TRANSFORMS(pil_img).unsqueeze(0).to(self.device)
            )

        assert len(torch_targets) == len(wss), (
            "the number of images and wss must be the same"
        )

        iter_num = len(wss)
        import random

        # import pdb; pdb.set_trace()
        # set train loop
        pbar = tqdm(range(self.steps))
        running_loss = []
        for step in pbar:
            # set random index
            index = random.randint(0, iter_num - 1)

            # set input
            ws_input = wss[index].clone().to(self.device)
            torch_targets_input = torch_targets[index].clone().to(self.device)
            # set mask
            if masks is not None:
                mask = masks[index].clone().to(self.device)
                mask = (mask + 1) / 2
            else:
                mask = torch.ones_like(torch_targets_input).to(self.device)
            # forward
            if ws_input.dim() == 2:
                ws_input = ws_input.unsqueeze(0)
            outputs = G_tune.synthesis(ws_input, noise_mode="const", force_fp32=True)

            # loss
            loss_mse = self.criterion_mse(outputs * mask, torch_targets_input * mask)
            loss_lpips = self.criterion_lpips(
                self.face_pool(outputs * mask),
                self.face_pool(torch_targets_input * mask),
            )
            loss = loss_mse + loss_lpips

            # logging
            desc = self.get_description(step, loss, loss_lpips, loss_mse)
            pbar.set_description(desc)

            # running loss
            if len(running_loss) < 50:
                running_loss.append(loss_lpips.clone().item())
            else:
                running_loss.pop(0)
                running_loss.append(loss_lpips.clone().item())
                running_lpips = sum(running_loss) / len(running_loss)

                if loss_lpips is not None and running_lpips < self.lpips_thresh:
                    break

            # update
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step == self.steps:
                print(">>> finished training!")
                break

        toggle_grad(G_tune, False)
        return G_tune

import torch
import numpy as np
from torch.backends import cudnn
from PIL import Image
import random


def set_seed(seed):
    cudnn.benchmark = False  # if benchmark=True, deterministic will be False
    cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_pil(tensor_list, nrow=4):
    import torchvision.utils as vutils

    grid = vutils.make_grid(
        torch.cat(tensor_list, dim=0), normalize=True, range=(-1, 1), nrow=nrow
    )
    ndarr = (
        grid.mul(255)
        .add_(0.5)
        .clamp_(0, 255)
        .permute(1, 2, 0)
        .to("cpu", torch.uint8)
        .numpy()
    )
    return Image.fromarray(ndarr)


def toggle_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


def tensor2pil(tensor: torch.Tensor) -> Image.Image:
    x = tensor.squeeze(0).permute(1, 2, 0).add(1).mul(255).div(2).squeeze()
    x = x.detach().cpu().numpy()
    x = np.rint(x).clip(0, 255).astype(np.uint8)
    return Image.fromarray(x)


# def emotion

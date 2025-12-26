import torch
import argparse
import torchvision.transforms as transforms

from .models.psp import pSp


def setup_model(checkpoint_path, device="cuda"):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    opts = ckpt["opts"]

    opts["checkpoint_path"] = checkpoint_path
    opts["device"] = device
    opts = argparse.Namespace(**opts)

    net = pSp(opts)
    net.eval()
    net = net.to(device)
    return net, opts


class e4e(torch.nn.Module):
    def __init__(
        self, ckpt_path="./pretrained_models/e4e_ffhq_encode.pt", device="cuda"
    ):
        super().__init__()
        self.net, _ = setup_model(ckpt_path, device=device)
        self.transform = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def forward(self, torch_image):
        y, code = self.net(torch_image, randomize_noise=False, return_latents=True)
        return y, code

    def inference(self, torch_image):
        with torch.no_grad():
            y, code = self.forward(torch_image)
        return y, code

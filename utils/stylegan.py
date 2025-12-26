import torch
from torch import nn

face_pool = nn.AdaptiveAvgPool2d((256, 256))


def render_stylegan(G_synthesis, ws, resize=False):
    x = G_synthesis(ws, noise_mode="const", force_fp32=True)
    if resize:
        x = face_pool(x)
    return x


def render_stylegan_pool(G_synthesis, ws, pool=face_pool):
    x = G_synthesis(ws, noise_mode="const", force_fp32=True)
    x = pool(x)
    return x


def load_old_G(opts, ckpt="./pretrained_models/stylegan2-ffhq-config-f.pkl"):
    import legacy
    import dnnlib
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with dnnlib.util.open_url(ckpt) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(device) # type: ignore
    return G.float()



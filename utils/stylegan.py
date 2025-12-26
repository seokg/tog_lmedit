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
    import pickle

    with open(ckpt, "rb") as f:
        old_G = pickle.load(f)["G_ema"].to("cuda:0").eval()
        old_G = old_G.float()
    return old_G


def load_SG3(opts):
    import pickle

    ckpt = "./pretrained_models/stylegan3-r-ffhq-1024x1024.pkl"
    with open(ckpt, "rb") as f:
        G = pickle.load(f)["G_ema"].to("cuda:0").eval()  # torch.nn.Module
    return G

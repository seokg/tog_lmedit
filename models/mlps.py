import torch
import torch.nn as nn
from models.layers import LinearLayer


class Latent2Param(nn.Module):
    def __init__(self, channels=512, out_channels=257, mlp_num=18):
        super(Latent2Param, self).__init__()
        self.channel = channels
        self.out_channels = out_channels
        self.mlp_num = mlp_num

        self.mlps = nn.ModuleList()
        for _ in range(self.mlp_num):
            mlp = [
                LinearLayer(self.channel, self.channel, bias=True),
                LinearLayer(self.channel, self.channel, bias=True),
            ]
            self.mlps.append(nn.Sequential(*mlp))

        self.last_linear = LinearLayer(
            self.channel, self.out_channels, bias=False, act="none"
        )

    def forward(self, x):
        """
        input:
            x: dim - [bs, mlp_num,, 512]
        output:
            out_latent: dim - [bs, 256]
        """
        # input layers
        y = []
        for idx, mlp in enumerate(self.mlps):
            tmp = mlp(x[:, idx, :])
            y += [tmp.view(-1, 512)]
        y = torch.stack(y, dim=1)

        # sum
        y = torch.sum(y, dim=1)

        # last
        y = self.last_linear(y)
        return y


class NormMLP(nn.Module):
    def __init__(self, channels=512, mlp_num=18, clip_index=6):
        super().__init__()
        self.channel = channels
        self.mlp_num = mlp_num
        self.clip_index = clip_index

        self.mlps = nn.ModuleList()
        for _ in range(self.clip_index):
            mlp = [
                LinearLayer(self.channel, self.channel, bias=True),
                LinearLayer(self.channel, self.channel, bias=False, act="none"),
            ]
            self.mlps.append(nn.Sequential(*mlp))

    def forward(self, x, iter=1):
        """
        input:
            x: dim - [bs, mlp_num,, 512]
        output:
            out_x: dim - [bs, mlp_num, 512]
        """
        for i in range(iter):
            out_latents = []
            for idx, mlp in enumerate(self.mlps):
                y = mlp(x[:, idx, :])
                out_latents += [y.view(-1, 512)]
            out_latents = torch.stack(out_latents, dim=1)

            # slice out_latents
            out_x = torch.zeros_like(x, device=x.device)
            for i in range(self.clip_index):
                out_x[:, i, :] = out_latents[:, i, :] + x[:, i, :]
            for i in range(self.clip_index, self.mlp_num):
                out_x[:, i, :] = x[:, i, :]

            x = out_x
        return out_x

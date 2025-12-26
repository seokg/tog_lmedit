import torch.nn as nn


class LinearLayer(nn.Module):
    def __init__(
        self,
        input_channel,
        output_channel,
        bias,
        act="leakyrelu",
    ):
        super().__init__()
        block = []

        block.append(nn.Linear(input_channel, output_channel, bias=bias))

        if act == "relu":
            act_func = nn.ReLU(inplace=True)
            block.append(act_func)
        elif act == "leakyrelu":
            act_func = nn.LeakyReLU(negative_slope=0.2, inplace=True)
            block.append(act_func)

        self.layer = nn.Sequential(*block)

    def forward(self, x):
        x = self.layer(x)
        return x


class ConvLayer(nn.Module):
    def __init__(
        self,
        input_channel,
        output_channel,
        kernel_size,
        stride,
        padding,
        bias,
        act="leakyrelu",
    ):
        super().__init__()
        block = []

        block.append(
            nn.Conv2d(
                input_channel,
                output_channel,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=bias,
                padding_mode="replicate",
            )
        )

        if act == "relu":
            act_func = nn.ReLU(inplace=True)
            block.append(act_func)
        elif act == "leakyrelu":
            act_func = nn.LeakyReLU(negative_slope=0.2, inplace=True)
            block.append(act_func)

        self.layer = nn.Sequential(*block)

    def forward(self, x):
        x = self.layer(x)
        return x


class UpConvLayer(nn.Module):
    def __init__(
        self,
        input_channel,
        output_channel,
        kernel_size,
        scale,
        padding,
        bias,
        act="leakyrelu",
    ):
        super().__init__()
        block = []
        block.append(nn.Upsample(scale_factor=scale, mode="nearest"))

        #         block.append(torch.nn.AdaptiveAvgPool2d(scale))

        block.append(
            nn.Conv2d(
                input_channel,
                output_channel,
                kernel_size=kernel_size,
                stride=(1, 1),
                padding=padding,
                bias=bias,
                padding_mode="replicate",
            )
        )

        if act == "relu":
            act_func = nn.ReLU(inplace=True)
            block.append(act_func)
        elif act == "leakyrelu":
            act_func = nn.LeakyReLU(negative_slope=0.2, inplace=True)
            block.append(act_func)

        self.layer = nn.Sequential(*block)

    def forward(self, x):
        x = self.layer(x)
        return x

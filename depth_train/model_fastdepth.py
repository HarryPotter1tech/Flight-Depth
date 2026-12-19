import torch
import torch.nn as nn


class DepthModel(nn.Module):
    encoder_work: nn.Sequential
    decoder_work: nn.Sequential

    def __init__(self) -> None:
        super().__init__()
        self.encoder_work = self.encoder()
        self.decoder_work = self.decoder()

    def conv_base(
        self, input_channel: int, output_channel: int, stride: int
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(input_channel, output_channel, 3, stride, 1, bias=False),
            nn.BatchNorm2d(output_channel),
            nn.ReLU6(inplace=True),
        )

    def conv_pointwise(
        self, input_channel: int, output_channel: int
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(input_channel, output_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(output_channel),
        )

    def conv_depthwise(
        self, channel: int, stride: int, kernel_size: int
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                channel,
                channel,
                kernel_size,
                stride,
                (kernel_size - 1) // 2,
                groups=channel,
                bias=False,
            ),
            nn.BatchNorm2d(channel),
        )

    def conv_depthwise_separable(
        self, input_channel: int, output_channel: int, stride: int, kernel_size: int
    ) -> nn.Sequential:
        return nn.Sequential(
            self.conv_depthwise(input_channel, stride, kernel_size),
            nn.ReLU6(inplace=True),
            self.conv_pointwise(input_channel, output_channel),
            nn.ReLU6(inplace=True),
        )

    def upsample(
        self, input_channel: int, output_channel: int, kernel_size: int = 5
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            self.conv_depthwise(input_channel, 1, kernel_size),
            nn.ReLU(inplace=True),
            self.conv_pointwise(input_channel, output_channel),
            nn.ReLU(inplace=True),
        )

    def encoder(self) -> nn.Sequential:
        return nn.Sequential(
            self.conv_base(3, 32, 2),
            self.conv_depthwise_separable(32, 64, 1, 3),
            self.conv_depthwise_separable(64, 128, 2, 3),
            self.conv_depthwise_separable(128, 128, 1, 3),  # skip1: 128 @ 56
            self.conv_depthwise_separable(128, 256, 2, 3),
            self.conv_depthwise_separable(256, 256, 1, 3),  # skip2: 256 @ 28
            self.conv_depthwise_separable(256, 512, 2, 3),
            self.conv_depthwise_separable(512, 512, 1, 3),
            self.conv_depthwise_separable(512, 512, 1, 3),
            self.conv_depthwise_separable(512, 512, 1, 3),
            self.conv_depthwise_separable(512, 512, 1, 3),
            self.conv_depthwise_separable(512, 512, 1, 3),  # skip3: 512 @ 14
            self.conv_depthwise_separable(512, 1024, 2, 3),
            self.conv_depthwise_separable(1024, 1024, 1, 3),
        )

    def decoder(self) -> nn.Sequential:
        return nn.Sequential(
            self.upsample(1024, 512),
            self.upsample(512, 256),
            self.upsample(256, 128),
            self.upsample(128, 64),
            self.upsample(64, 32),
            self.conv_pointwise(32, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        i: int
        layer: nn.Module
        for i, layer in enumerate(self.encoder_work):
            x = layer(x)
            if i in (3, 5, 11):
                skips.append(x)

        for i, layer in enumerate(self.decoder_work):
            x = layer(x)
            if i < len(skips):
                x = x + skips[-1 - i]

        return x

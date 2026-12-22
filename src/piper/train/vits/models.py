import math
import typing

import torch
from torch import nn
from torch.nn import Conv1d, Conv2d, ConvTranspose1d
from torch.nn import functional as F
from torch.nn.utils import remove_weight_norm, spectral_norm, weight_norm

from . import attentions, commons, modules
from .commons import get_padding, init_weights


class StochasticDurationPredictor(nn.Module):
    def __init__(
        self,
        in_channels: int,
        filter_channels: int,
        kernel_size: int,
        p_dropout: float,
        n_flows: int = 4,
        gin_channels: int = 0,
    ):
        super().__init__()
        filter_channels = in_channels  # it needs to be removed from future version.
        self.in_channels = in_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.n_flows = n_flows
        self.gin_channels = gin_channels

        self.log_flow = modules.Log()
        self.flows = nn.ModuleList()
        self.flows.append(modules.ElementwiseAffine(2))
        for i in range(n_flows):
            self.flows.append(
                modules.ConvFlow(2, filter_channels, kernel_size, n_layers=3)
            )
            self.flows.append(modules.Flip())

        self.post_pre = nn.Conv1d(1, filter_channels, 1)
        self.post_proj = nn.Conv1d(filter_channels, filter_channels, 1)
        self.post_convs = modules.DDSConv(
            filter_channels, kernel_size, n_layers=3, p_dropout=p_dropout
        )
        self.post_flows = nn.ModuleList()
        self.post_flows.append(modules.ElementwiseAffine(2))
        for i in range(4):
            self.post_flows.append(
                modules.ConvFlow(2, filter_channels, kernel_size, n_layers=3)
            )
            self.post_flows.append(modules.Flip())

        self.pre = nn.Conv1d(in_channels, filter_channels, 1)
        self.proj = nn.Conv1d(filter_channels, filter_channels, 1)
        self.convs = modules.DDSConv(
            filter_channels, kernel_size, n_layers=3, p_dropout=p_dropout
        )
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, filter_channels, 1)

    def forward(self, x, x_mask, w=None, g=None, reverse=False, noise_scale=1.0):
        x = torch.detach(x)
        x = self.pre(x)
        if g is not None:
            g = torch.detach(g)
            x = x + self.cond(g)
        x = self.convs(x, x_mask)
        x = self.proj(x) * x_mask

        if not reverse:
            flows = self.flows
            assert w is not None

            logdet_tot_q = 0
            h_w = self.post_pre(w)
            h_w = self.post_convs(h_w, x_mask)
            h_w = self.post_proj(h_w) * x_mask
            # Drawn on the GPU: drawing on the CPU and copying over made every
            # training step wait for the GPU to drain.
            e_q = (
                torch.randn(w.size(0), 2, w.size(2), device=x.device, dtype=x.dtype)
                * x_mask
            )
            z_q = e_q
            for flow in self.post_flows:
                z_q, logdet_q = flow(z_q, x_mask, g=(x + h_w))
                logdet_tot_q += logdet_q
            z_u, z1 = torch.split(z_q, [1, 1], 1)
            u = torch.sigmoid(z_u) * x_mask
            z0 = (w - u) * x_mask
            logdet_tot_q += torch.sum(
                (F.logsigmoid(z_u) + F.logsigmoid(-z_u)) * x_mask, [1, 2]
            )
            logq = (
                torch.sum(-0.5 * (math.log(2 * math.pi) + (e_q**2)) * x_mask, [1, 2])
                - logdet_tot_q
            )

            logdet_tot = 0
            z0, logdet = self.log_flow(z0, x_mask)
            logdet_tot += logdet
            z = torch.cat([z0, z1], 1)
            for flow in flows:
                z, logdet = flow(z, x_mask, g=x, reverse=reverse)
                logdet_tot = logdet_tot + logdet
            nll = (
                torch.sum(0.5 * (math.log(2 * math.pi) + (z**2)) * x_mask, [1, 2])
                - logdet_tot
            )
            return nll + logq  # [b]
        else:
            flows = list(reversed(self.flows))
            flows = flows[:-2] + [flows[-1]]  # remove a useless vflow
            z = torch.randn(x.size(0), 2, x.size(2)).type_as(x) * noise_scale

            for flow in flows:
                z = flow(z, x_mask, g=x, reverse=reverse)
            z0, z1 = torch.split(z, [1, 1], 1)
            logw = z0
            return logw


class DurationPredictor(nn.Module):
    def __init__(
        self,
        in_channels: int,
        filter_channels: int,
        kernel_size: int,
        p_dropout: float,
        gin_channels: int = 0,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.gin_channels = gin_channels

        self.drop = nn.Dropout(p_dropout)
        self.conv_1 = nn.Conv1d(
            in_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.norm_1 = modules.LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(
            filter_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.norm_2 = modules.LayerNorm(filter_channels)
        self.proj = nn.Conv1d(filter_channels, 1, 1)

        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)

    def forward(self, x, x_mask, g=None):
        x = torch.detach(x)
        if g is not None:
            g = torch.detach(g)
            x = x + self.cond(g)
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.norm_1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = self.norm_2(x)
        x = self.drop(x)
        x = self.proj(x * x_mask)
        return x * x_mask


class TextEncoder(nn.Module):
    def __init__(
        self,
        n_vocab: int,
        out_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout

        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels**-0.5)

        self.encoder = attentions.Encoder(
            hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, gin_channels=gin_channels
        )
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, g=None):
        x = self.emb(x) * math.sqrt(self.hidden_channels)  # [b, t, h]
        x = torch.transpose(x, 1, -1)  # [b, h, t]
        x_mask = torch.unsqueeze(
            commons.sequence_mask(x_lengths, x.size(2)), 1
        ).type_as(x)

        x = self.encoder(x * x_mask, x_mask, g=g)
        stats = self.proj(x) * x_mask

        m, logs = torch.split(stats, self.out_channels, dim=1)
        return x, m, logs, x_mask


class ResidualCouplingBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        n_flows: int = 4,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.n_flows = n_flows
        self.gin_channels = gin_channels

        self.flows = nn.ModuleList()
        for i in range(n_flows):
            self.flows.append(
                modules.ResidualCouplingLayer(
                    channels,
                    hidden_channels,
                    kernel_size,
                    dilation_rate,
                    n_layers,
                    gin_channels=gin_channels,
                    mean_only=True,
                )
            )
            self.flows.append(modules.Flip())

    def forward(self, x, x_mask, g=None, reverse=False):
        if not reverse:
            for flow in self.flows:
                x, _ = flow(x, x_mask, g=g, reverse=reverse)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=reverse)
        return x


class PosteriorEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.gin_channels = gin_channels

        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = modules.WN(
            hidden_channels,
            kernel_size,
            dilation_rate,
            n_layers,
            gin_channels=gin_channels,
        )
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, g=None):
        x_mask = torch.unsqueeze(
            commons.sequence_mask(x_lengths, x.size(2)), 1
        ).type_as(x)
        x = self.pre(x) * x_mask
        x = self.enc(x, x_mask, g=g)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask


class Generator(torch.nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: typing.Optional[str],
        resblock_kernel_sizes: typing.Tuple[int, ...],
        resblock_dilation_sizes: typing.Tuple[typing.Tuple[int, ...], ...],
        upsample_rates: typing.Tuple[int, ...],
        upsample_initial_channel: int,
        upsample_kernel_sizes: typing.Tuple[int, ...],
        gin_channels: int = 0,
    ):
        super(Generator, self).__init__()
        self.LRELU_SLOPE = 0.1

        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = Conv1d(
            initial_channel, upsample_initial_channel, 7, 1, padding=3
        )
        resblock_module = modules.ResBlock1 if resblock == "1" else modules.ResBlock2

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for j, (k, d) in enumerate(
                zip(resblock_kernel_sizes, resblock_dilation_sizes)
            ):
                self.resblocks.append(resblock_module(ch, k, d))

        self.conv_post = Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        self.ups.apply(init_weights)

        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(self, x, g=None):
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)

        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, self.LRELU_SLOPE)
            x = up(x)
            xs = torch.zeros(1)
            for j, resblock in enumerate(self.resblocks):
                index = j - (i * self.num_kernels)
                if index == 0:
                    xs = resblock(x)
                elif (index > 0) and (index < self.num_kernels):
                    xs += resblock(x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)

        return x

    def remove_weight_norm(self):
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class OnnxFriendlySTFT(nn.Module):
    def __init__(self, filter_length: int = 16, hop_length: int = 4, win_length: int = 16):
        super().__init__()
        self.filter_length = filter_length
        self.hop_length = hop_length
        self.win_length = win_length
        self.pad = filter_length // 2
        cutoff = filter_length // 2 + 1

        window = torch.hann_window(win_length, periodic=True, dtype=torch.float32)
        if win_length < filter_length:
            pad_l = (filter_length - win_length) // 2
            pad_r = filter_length - win_length - pad_l
            window = F.pad(window, (pad_l, pad_r))

        n = torch.arange(filter_length, dtype=torch.float32)
        k = torch.arange(cutoff, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * k * n.unsqueeze(0) / float(filter_length)

        scale = torch.full((cutoff, 1), 2.0 / filter_length, dtype=torch.float32)
        scale[0, 0] = 1.0 / filter_length
        if filter_length % 2 == 0:
            scale[-1, 0] = 1.0 / filter_length

        real_basis = scale * torch.cos(angles) * window.unsqueeze(0)
        imag_basis = -scale * torch.sin(angles) * window.unsqueeze(0)
        inverse_basis = torch.cat([real_basis, imag_basis], dim=0).unsqueeze(1)  # [2F, 1, N]

        self.register_buffer("inverse_basis", inverse_basis)
        self.register_buffer("win_sq", window.pow(2).view(1, 1, filter_length))

    def inverse(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=magnitude.device.type, enabled=False):
            mag = magnitude.float()
            ph = phase.float()
            ri = torch.cat([mag * torch.cos(ph), mag * torch.sin(ph)], dim=1)  # [B, 2F, T]
            basis = self.inverse_basis.float()
            win_sq = self.win_sq.float()

            out = F.conv_transpose1d(ri, basis, stride=self.hop_length)
            env = F.conv_transpose1d(
                torch.ones_like(ri[:1, :1, :]), win_sq, stride=self.hop_length
            )
            if self.pad > 0:
                out = out[:, :, self.pad : -self.pad]
                env = env[:, :, self.pad : -self.pad]
            return out / env.clamp_min(1e-11)


def _safe_remove_weight_norm(module: nn.Module) -> None:
    try:
        remove_weight_norm(module)
    except ValueError:
        pass


class Multistream_iSTFT_Generator(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: typing.Optional[str],
        resblock_kernel_sizes: typing.Tuple[int, ...],
        resblock_dilation_sizes: typing.Tuple[typing.Tuple[int, ...], ...],
        upsample_rates: typing.Tuple[int, ...],
        upsample_initial_channel: int,
        upsample_kernel_sizes: typing.Tuple[int, ...],
        gen_istft_n_fft: int = 16,
        gen_istft_hop_size: int = 4,
        subbands: int = 4,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.LRELU_SLOPE = 0.1
        self.subbands = subbands
        self.post_n_fft = gen_istft_n_fft
        self.gen_istft_n_fft = gen_istft_n_fft
        self.gen_istft_hop_size = gen_istft_hop_size
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        self.conv_pre = weight_norm(
            Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        )
        resblock_module = modules.ResBlock1 if resblock == "1" else modules.ResBlock2

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )

        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(resblock_module(ch, k, d))

        self.ups.apply(init_weights)
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.subband_conv_post = weight_norm(
            Conv1d(ch, self.subbands * (self.post_n_fft + 2), 7, 1, padding=3)
        )
        self.subband_conv_post.apply(init_weights)

        updown_filter = torch.zeros((self.subbands, self.subbands, self.subbands)).float()
        for k in range(self.subbands):
            updown_filter[k, k, 0] = 1.0
        self.register_buffer("updown_filter", updown_filter)

        self.multistream_conv_post = weight_norm(
            Conv1d(
                self.subbands,
                1,
                kernel_size=63,
                bias=False,
                padding=get_padding(63, 1),
            )
        )
        self.multistream_conv_post.apply(init_weights)

        self.stft = OnnxFriendlySTFT(
            filter_length=self.gen_istft_n_fft,
            hop_length=self.gen_istft_hop_size,
            win_length=self.gen_istft_n_fft,
        )

        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(self, x, g=None):
        bsz = x.size(0)
        x = self.conv_pre(x)
        if g is not None and hasattr(self, "cond"):
            x = x + self.cond(g)

        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, self.LRELU_SLOPE)
            x = up(x)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.reflection_pad(x)
        x = self.subband_conv_post(x)

        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            n_freq = self.post_n_fft // 2 + 1
            x = x.reshape(bsz, self.subbands, self.post_n_fft + 2, -1)
            spec = torch.exp(x[:, :, :n_freq, :].clamp(min=-10.0, max=6.0))
            phase = math.pi * torch.sin(x[:, :, n_freq:, :])

            spec_flat = spec.reshape(bsz * self.subbands, n_freq, -1)
            phase_flat = phase.reshape(bsz * self.subbands, n_freq, -1)
            y_mb_hat = self.stft.inverse(spec_flat, phase_flat)  # [B*S, 1, L_sub]
            y_mb_hat = y_mb_hat.reshape(bsz, self.subbands, -1)  # [B, S, L_sub]

            filt = self.updown_filter.to(device=x.device, dtype=torch.float32) * self.subbands
            y_mb_hat = F.conv_transpose1d(y_mb_hat, filt, stride=self.subbands)
            y_g_hat = self.multistream_conv_post(y_mb_hat)

        return y_g_hat

    def remove_weight_norm(self):
        _safe_remove_weight_norm(self.conv_pre)
        for l in self.ups:
            _safe_remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()
        _safe_remove_weight_norm(self.subband_conv_post)
        _safe_remove_weight_norm(self.multistream_conv_post)


class DiscriminatorP(torch.nn.Module):
    def __init__(
        self,
        period: int,
        kernel_size: int = 5,
        stride: int = 3,
        use_spectral_norm: bool = False,
    ):
        super(DiscriminatorP, self).__init__()
        self.LRELU_SLOPE = 0.1
        self.period = period
        self.use_spectral_norm = use_spectral_norm
        norm_f = weight_norm if not use_spectral_norm else spectral_norm
        self.convs = nn.ModuleList(
            [
                norm_f(
                    Conv2d(
                        1,
                        32,
                        (kernel_size, 1),
                        (stride, 1),
                        padding=(get_padding(kernel_size, 1), 0),
                    )
                ),
                norm_f(
                    Conv2d(
                        32,
                        128,
                        (kernel_size, 1),
                        (stride, 1),
                        padding=(get_padding(kernel_size, 1), 0),
                    )
                ),
                norm_f(
                    Conv2d(
                        128,
                        512,
                        (kernel_size, 1),
                        (stride, 1),
                        padding=(get_padding(kernel_size, 1), 0),
                    )
                ),
                norm_f(
                    Conv2d(
                        512,
                        1024,
                        (kernel_size, 1),
                        (stride, 1),
                        padding=(get_padding(kernel_size, 1), 0),
                    )
                ),
                norm_f(
                    Conv2d(
                        1024,
                        1024,
                        (kernel_size, 1),
                        1,
                        padding=(get_padding(kernel_size, 1), 0),
                    )
                ),
            ]
        )
        self.conv_post = norm_f(Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []

        # 1d to 2d
        b, c, t = x.shape
        if t % self.period != 0:  # pad first
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)

        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, self.LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class DiscriminatorS(torch.nn.Module):
    def __init__(self, use_spectral_norm=False):
        super(DiscriminatorS, self).__init__()
        self.LRELU_SLOPE = 0.1
        norm_f = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList(
            [
                norm_f(Conv1d(1, 16, 15, 1, padding=7)),
                norm_f(Conv1d(16, 64, 41, 4, groups=4, padding=20)),
                norm_f(Conv1d(64, 256, 41, 4, groups=16, padding=20)),
                norm_f(Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
                norm_f(Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
                norm_f(Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = norm_f(Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []

        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, self.LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiPeriodDiscriminator(torch.nn.Module):
    def __init__(self, use_spectral_norm=False):
        super(MultiPeriodDiscriminator, self).__init__()
        periods = [2, 3, 5, 7, 11]

        discs = [DiscriminatorS(use_spectral_norm=use_spectral_norm)]
        discs = discs + [
            DiscriminatorP(i, use_spectral_norm=use_spectral_norm) for i in periods
        ]
        self.discriminators = nn.ModuleList(discs)

    def forward(self, y, y_hat):
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []
        for i, d in enumerate(self.discriminators):
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorR(torch.nn.Module):
    """Single-resolution STFT sub-discriminator (operates on magnitude spectra).

    Part of the Multi-Resolution Discriminator (UnivNet/Vocos lineage). It is a
    training-only module: it shapes the generator's spectral output but is
    discarded after training, so it adds ZERO inference cost.
    """

    def __init__(self, resolution, use_spectral_norm: bool = False):
        super().__init__()
        self.resolution = resolution  # (n_fft, hop_length, win_length)
        self.LRELU_SLOPE = 0.1
        norm_f = weight_norm if not use_spectral_norm else spectral_norm
        self.convs = nn.ModuleList(
            [
                norm_f(Conv2d(1, 32, (3, 9), padding=(1, 4))),
                norm_f(Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                norm_f(Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                norm_f(Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                norm_f(Conv2d(32, 32, (3, 3), padding=(1, 1))),
            ]
        )
        self.conv_post = norm_f(Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def _spectrogram(self, x):
        n_fft, hop_length, win_length = self.resolution
        # stft requires float32 (not bf16/half) -- force it regardless of AMP.
        x = x.squeeze(1).float()  # [B, T]
        pad = int((n_fft - hop_length) / 2)
        x = F.pad(x, (pad, pad), mode="reflect")
        window = torch.hann_window(win_length, device=x.device)
        spec = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6).unsqueeze(1)

    def forward(self, x):
        fmap = []
        x = self._spectrogram(x)
        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, self.LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class MultiResolutionDiscriminator(torch.nn.Module):
    """Multi-Resolution STFT Discriminator (training-only, zero inference cost).

    Complements the MultiPeriodDiscriminator: the period discriminators capture
    periodic/temporal structure while these capture spectral detail across
    several STFT resolutions, reducing the metallic/buzzy artifacts VITS can
    leave behind. Same interface as MultiPeriodDiscriminator so it reuses the
    existing generator/feature/discriminator loss helpers.
    """

    def __init__(
        self,
        resolutions=((1024, 120, 600), (2048, 240, 1200), (512, 50, 240)),
        use_spectral_norm: bool = False,
    ):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                DiscriminatorR(r, use_spectral_norm=use_spectral_norm)
                for r in resolutions
            ]
        )

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DurationDiscriminator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        filter_channels: int,
        kernel_size: int,
        p_dropout: float,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        self.conv_1 = nn.Conv1d(
            in_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.norm_1 = modules.LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(
            filter_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.norm_2 = modules.LayerNorm(filter_channels)
        self.dur_proj = nn.Conv1d(1, filter_channels, 1)

        self.pre_out_conv_1 = nn.Conv1d(
            2 * filter_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.pre_out_norm_1 = modules.LayerNorm(filter_channels)
        self.pre_out_conv_2 = nn.Conv1d(
            filter_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.pre_out_norm_2 = modules.LayerNorm(filter_channels)

        self.cond = (
            nn.Conv1d(gin_channels, in_channels, 1) if gin_channels != 0 else None
        )
        self.output_layer = nn.Sequential(nn.Linear(filter_channels, 1), nn.Sigmoid())

    def _forward_probability(self, x, x_mask, dur):
        dur = self.dur_proj(dur)
        h = torch.cat([x, dur], dim=1)
        h = self.pre_out_conv_1(h * x_mask)
        h = torch.relu(h)
        h = self.pre_out_norm_1(h)
        h = self.drop(h)
        h = self.pre_out_conv_2(h * x_mask)
        h = torch.relu(h)
        h = self.pre_out_norm_2(h)
        h = self.drop(h)
        h = (h * x_mask).transpose(1, 2)
        return self.output_layer(h)

    def forward(self, x, x_mask, dur_r, dur_hat, g=None):
        x = torch.detach(x)
        if g is not None and self.cond is not None:
            x = x + self.cond(torch.detach(g))
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.norm_1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = self.norm_2(x)
        x = self.drop(x)

        return (
            self._forward_probability(x, x_mask, dur_r),
            self._forward_probability(x, x_mask, dur_hat),
        )


class ProsodyPredictor(nn.Module):
    """Training-only phoneme F0/voiced/energy head over TextEncoder outputs."""

    def __init__(
        self,
        in_channels: int,
        filter_channels: int,
        kernel_size: int,
        p_dropout: float,
        out_channels: int = 3,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        self.conv_1 = nn.Conv1d(
            in_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.norm_1 = modules.LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(
            filter_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.norm_2 = modules.LayerNorm(filter_channels)
        self.proj = nn.Conv1d(filter_channels, out_channels, 1)
        self.cond = (
            nn.Conv1d(gin_channels, in_channels, 1) if gin_channels != 0 else None
        )

    def forward(self, x, x_mask, g=None):
        if g is not None and self.cond is not None:
            x = x + self.cond(torch.detach(g))
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.norm_1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = self.norm_2(x)
        x = self.drop(x)
        return self.proj(x * x_mask) * x_mask


class SynthesizerTrn(nn.Module):
    """
    Synthesizer for Training
    """

    def __init__(
        self,
        n_vocab: int,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: typing.Tuple[int, ...],
        resblock_dilation_sizes: typing.Tuple[typing.Tuple[int, ...], ...],
        upsample_rates: typing.Tuple[int, ...],
        upsample_initial_channel: int,
        upsample_kernel_sizes: typing.Tuple[int, ...],
        n_speakers: int = 1,
        gin_channels: int = 0,
        use_sdp: bool = True,
        use_det_dp: bool = False,
        sdp_ratio: typing.Optional[float] = None,
        use_noise_scaled_mas: bool = False,
        mas_noise_scale_initial: float = 0.01,
        noise_scale_delta: float = 2e-6,
        use_spk_conditioned_encoder: bool = False,
        use_prosody_aux: bool = False,
        ms_istft_vits: bool = False,
    subbands: int = 4,
        gen_istft_n_fft: int = 16,
        gen_istft_hop_size: int = 4,
    ):

        super().__init__()
        self.n_vocab = n_vocab
        self.spec_channels = spec_channels
        self.inter_channels = inter_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.resblock = resblock
        self.resblock_kernel_sizes = resblock_kernel_sizes
        self.resblock_dilation_sizes = resblock_dilation_sizes
        self.upsample_rates = upsample_rates
        self.upsample_initial_channel = upsample_initial_channel
        self.upsample_kernel_sizes = upsample_kernel_sizes
        self.segment_size = segment_size
        self.n_speakers = n_speakers
        self.gin_channels = gin_channels

        self.use_sdp = use_sdp

        enc_gin_channels = (
            gin_channels
            if (use_spk_conditioned_encoder and n_speakers > 1 and gin_channels > 0)
            else 0
        )
        self.enc_p = TextEncoder(
            n_vocab,
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
            gin_channels=enc_gin_channels,
        )

        self.ms_istft_vits = ms_istft_vits
        if ms_istft_vits:
            self.dec = Multistream_iSTFT_Generator(
                inter_channels,
                resblock,
                resblock_kernel_sizes,
                resblock_dilation_sizes,
                upsample_rates,
                upsample_initial_channel,
                upsample_kernel_sizes,
                gen_istft_n_fft=gen_istft_n_fft,
                gen_istft_hop_size=gen_istft_hop_size,
                subbands=subbands,
                gin_channels=gin_channels,
            )
        else:
            self.dec = Generator(
                inter_channels,
                resblock,
                resblock_kernel_sizes,
                resblock_dilation_sizes,
                upsample_rates,
                upsample_initial_channel,
                upsample_kernel_sizes,
                gin_channels=gin_channels,
            )
        self.enc_q = PosteriorEncoder(
            spec_channels,
            inter_channels,
            hidden_channels,
            5,
            1,
            16,
            gin_channels=gin_channels,
        )
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels, 5, 1, 4, gin_channels=gin_channels
        )

        if use_sdp:
            self.dp = StochasticDurationPredictor(
                hidden_channels, 192, 3, 0.5, 4, gin_channels=gin_channels
            )
        else:
            self.dp = DurationPredictor(
                hidden_channels, 256, 3, 0.5, gin_channels=gin_channels
            )
        self.sdp_ratio = sdp_ratio
        self.use_noise_scaled_mas = use_noise_scaled_mas
        self.mas_noise_scale_initial = mas_noise_scale_initial
        self.noise_scale_delta = noise_scale_delta
        self.current_mas_noise_scale = mas_noise_scale_initial

        self.det_dp: typing.Optional[DurationPredictor] = None
        if use_det_dp:
            self.det_dp = DurationPredictor(
                hidden_channels, 256, 3, 0.5, gin_channels=gin_channels
            )

        self.prosody_head: typing.Optional[ProsodyPredictor] = None
        if use_prosody_aux:
            self.prosody_head = ProsodyPredictor(
                hidden_channels, 256, 3, 0.1, out_channels=3, gin_channels=gin_channels
            )

        if n_speakers > 1:
            self.emb_g = nn.Embedding(n_speakers, gin_channels)

    def forward(self, x, x_lengths, y, y_lengths, sid=None):
        # Import here so we can avoid building the module for inference only
        from . import monotonic_align

        if self.n_speakers > 1:
            g = self.emb_g(sid).unsqueeze(-1)  # [b, h, 1]
        else:
            g = None

        x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)

        with torch.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            m_p_f = m_p.float()
            logs_p_f = logs_p.float()
            x_mask_f = x_mask.float()
            y_f = y.float()
            g_f = g.float() if g is not None else None

            z, m_q, logs_q, y_mask = self.enc_q(y_f, y_lengths, g=g_f)
            z_p = self.flow(z, y_mask, g=g_f)

            with torch.no_grad():
                s_p_sq_r = torch.exp(-2.0 * logs_p_f.clamp(min=-15.0, max=15.0))
                neg_cent1 = torch.sum(
                    -0.5 * math.log(2 * math.pi) - logs_p_f, [1], keepdim=True
                )
                neg_cent2 = torch.matmul(-0.5 * (z_p**2).transpose(1, 2), s_p_sq_r)
                neg_cent3 = torch.matmul(z_p.transpose(1, 2), (m_p_f * s_p_sq_r))
                neg_cent4 = torch.sum(-0.5 * (m_p_f**2) * s_p_sq_r, [1], keepdim=True)
                neg_cent = neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4

                if self.use_noise_scaled_mas:
                    epsilon = (
                        torch.std(neg_cent)
                        * torch.randn_like(neg_cent)
                        * self.current_mas_noise_scale
                    )
                    neg_cent = neg_cent + epsilon

                attn_mask = torch.unsqueeze(x_mask_f, 2) * torch.unsqueeze(y_mask, -1)
                attn = (
                    monotonic_align.maximum_path(neg_cent, attn_mask.squeeze(1))
                    .unsqueeze(1)
                    .detach()
                )

            w = attn.sum(2)
            if self.use_sdp:
                l_length_sdp = self.dp(x_f, x_mask_f, w, g=g_f)
                l_length = l_length_sdp / torch.sum(x_mask_f)
            else:
                logw_ = torch.log(w + 1e-6) * x_mask_f
                logw = self.dp(x_f, x_mask_f, g=g_f)
                l_length = torch.sum((logw - logw_) ** 2, [1, 2]) / torch.sum(x_mask_f)

            aux: dict[str, typing.Any] = {}
            if self.det_dp is not None:
                logw_real = torch.log(w + 1e-6) * x_mask_f
                logw_det = self.det_dp(x_f, x_mask_f, g=g_f)
                l_length_det = torch.sum((logw_det - logw_real) ** 2, [1, 2]) / torch.sum(
                    x_mask_f
                )
                l_length = l_length + l_length_det
                aux["dur_info"] = (x_f, x_mask_f, g_f, logw_real, logw_det)

            if self.prosody_head is not None:
                aux["prosody"] = (
                    self.prosody_head(x_f, x_mask_f, g=g_f),
                    attn,
                    w,
                    x_mask_f,
                )

            m_p = torch.matmul(attn.squeeze(1), m_p_f.transpose(1, 2)).transpose(1, 2)
            logs_p = torch.matmul(attn.squeeze(1), logs_p_f.transpose(1, 2)).transpose(1, 2)

        z_slice, ids_slice = commons.rand_slice_segments(
            z, y_lengths, self.segment_size
        )
        o = self.dec(z_slice, g=g)
        return (
            o,
            l_length,
            attn,
            ids_slice,
            x_mask_f,
            y_mask,
            (z, z_p, m_p, logs_p, m_q, logs_q),
            aux,
        )

    def predict_logw(self, x, x_mask, g=None, noise_scale_w=0.8):
            with torch.autocast(device_type=x.device.type, enabled=False):
                x_f = x.float()
                x_mask_f = x_mask.float()
                g_f = g.float() if g is not None else None
                nw = (
                    noise_scale_w.float()
                    if isinstance(noise_scale_w, torch.Tensor)
                    else float(noise_scale_w)
                )

                if self.use_sdp:
                    logw_sdp = self.dp(x_f, x_mask_f, g=g_f, reverse=True, noise_scale=nw)
                else:
                    logw_sdp = self.dp(x_f, x_mask_f, g=g_f)

                if self.det_dp is None:
                    return logw_sdp

                logw_det = self.det_dp(x_f, x_mask_f, g=g_f)
                if not self.use_sdp:
                    return logw_det

                if self.sdp_ratio is None:
                    if isinstance(nw, torch.Tensor):
                        ratio = torch.clamp(nw, 0.0, 1.0)
                    else:
                        ratio = max(0.0, min(1.0, nw))
                else:
                    ratio = self.sdp_ratio
                return logw_sdp * ratio + logw_det * (1.0 - ratio)

        def infer(
            self,
            x,
            x_lengths,
            sid=None,
            noise_scale=0.667,
            length_scale=1,
            noise_scale_w=0.8,
            max_len=None,
        ):
            if self.n_speakers > 1:
                assert sid is not None, "Missing speaker id"
                g = self.emb_g(sid).unsqueeze(-1)  # [b, h, 1]
            else:
                g = None

            x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)

            with torch.autocast(device_type=x.device.type, enabled=False):
                x_f = x.float()
                m_p_f = m_p.float()
                logs_p_f = logs_p.float()
                x_mask_f = x_mask.float()
                g_f = g.float() if g is not None else None
                ns = (
                    noise_scale.float()
                    if isinstance(noise_scale, torch.Tensor)
                    else float(noise_scale)
                )
                ls = (
                    length_scale.float()
                    if isinstance(length_scale, torch.Tensor)
                    else float(length_scale)
                )

                logw = self.predict_logw(x_f, x_mask_f, g=g_f, noise_scale_w=noise_scale_w)
                w = torch.exp(logw.clamp(min=-20.0, max=6.0)) * x_mask_f * ls
                w_ceil = torch.ceil(w)
                y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
                y_mask = torch.unsqueeze(
                    commons.sequence_mask(y_lengths, y_lengths.max()), 1
                ).type_as(x_mask_f)
                attn_mask = torch.unsqueeze(x_mask_f, 2) * torch.unsqueeze(y_mask, -1)
                attn = commons.generate_path(w_ceil, attn_mask)

                m_p = torch.matmul(attn.squeeze(1), m_p_f.transpose(1, 2)).transpose(
                    1, 2
                )  # [b, t', t], [b, t, d] -> [b, d, t']
                logs_p = torch.matmul(attn.squeeze(1), logs_p_f.transpose(1, 2)).transpose(
                    1, 2
                )  # [b, t', t], [b, t, d] -> [b, d, t']

                z_p = (
                    m_p
                    + torch.randn_like(m_p)
                    * torch.exp(logs_p.clamp(min=-15.0, max=15.0))
                    * ns
                )
                z = self.flow(z_p, y_mask, g=g_f, reverse=True)
                z_masked = (z * y_mask)[:, :, :max_len]

            o = self.dec(z_masked, g=g_f)

            return o, attn, y_mask, (z, z_p, m_p, logs_p)

        def reconstruct(self, y, y_lengths, sid=None):
            """Decode the posterior latent for a whole utterance (teacher forced)."""
            g = self.emb_g(sid).unsqueeze(-1) if self.n_speakers > 1 else None
            with torch.autocast(device_type=y.device.type, enabled=False):
                y_f = y.float()
                g_f = g.float() if g is not None else None
                z, _m_q, _logs_q, y_mask = self.enc_q(y_f, y_lengths, g=g_f)
                z_masked = z * y_mask
            return self.dec(z_masked, g=g_f), y_mask

    def voice_conversion(self, y, y_lengths, sid_src, sid_tgt):
        assert self.n_speakers > 1, "n_speakers have to be larger than 1."
        g_src = self.emb_g(sid_src).unsqueeze(-1)
        g_tgt = self.emb_g(sid_tgt).unsqueeze(-1)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g_src)
        z_p = self.flow(z, y_mask, g=g_src)
        z_hat = self.flow(z_p, y_mask, g=g_tgt, reverse=True)
        o_hat = self.dec(z_hat * y_mask, g=g_tgt)
        return o_hat, y_mask, (z, z_p, z_hat)

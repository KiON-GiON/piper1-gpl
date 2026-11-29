import math

import torch
from librosa.filters import mel as librosa_mel_fn
from torch.nn import functional as F

_MEL_BASIS_CACHE: dict[tuple, torch.Tensor] = {}
_HANN_WINDOW_CACHE: dict[tuple, torch.Tensor] = {}

_MULTI_SCALE_MEL_CONFIGS = (
    (256, 64, 256, 40),
    (512, 128, 512, 80),
    (1024, 256, 1024, 80),
    (2048, 512, 2048, 80),
)
_COMPLEX_STFT_SCALES = (
    (256, 64, 256),
    (512, 128, 512),
    (1024, 256, 1024),
)


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl = rl.float().detach()
            gl = gl.float()
            loss += torch.mean(torch.abs(rl - gl))

    return loss * 2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        dr = dr.float()
        dg = dg.float()
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg**2)
        loss += r_loss + g_loss
        # Detached tensors, not .item(): each .item() waits for the GPU, and
        # this runs for every discriminator output on every training step.
        r_losses.append(r_loss.detach())
        g_losses.append(g_loss.detach())

    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        dg = dg.float()
        l_dg = torch.mean((1 - dg) ** 2)
        gen_losses.append(l_dg)
        loss += l_dg

    return loss, gen_losses


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    """
    z_p, logs_q: [b, h, t_t]
    m_p, logs_p: [b, h, t_t]
    """
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    l_kl = kl / torch.sum(z_mask)
    return l_kl


def _mel_spectrogram_fp32(
    y: torch.Tensor,
    n_fft: int,
    num_mels: int,
    sampling_rate: int,
    hop_size: int,
    win_size: int,
    fmin: float,
    fmax,
) -> torch.Tensor:
    mel_key = (n_fft, num_mels, sampling_rate, fmin, fmax, y.device)
    mel_mat = _MEL_BASIS_CACHE.get(mel_key)
    if mel_mat is None:
        mel_np = librosa_mel_fn(
            sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax
        )
        mel_mat = torch.from_numpy(mel_np).to(device=y.device, dtype=torch.float32)
        _MEL_BASIS_CACHE[mel_key] = mel_mat

    win_key = (win_size, y.device)
    window = _HANN_WINDOW_CACHE.get(win_key)
    if window is None:
        window = torch.hann_window(win_size, device=y.device, dtype=torch.float32)
        _HANN_WINDOW_CACHE[win_key] = window

    pad = (n_fft - hop_size) // 2
    y_padded = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    stft = torch.stft(
        y_padded,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-6)
    mel = torch.matmul(mel_mat, spec)
    return torch.log(torch.clamp(mel, min=1e-5))


def multi_scale_mel_loss(
    y_wav: torch.Tensor,
    y_hat_wav: torch.Tensor,
    sample_rate: int,
    mel_fmin: float,
    mel_fmax,
) -> torch.Tensor:
    y_wav = y_wav.float()
    y_hat_wav = y_hat_wav.float()
    total = y_wav.new_zeros(())
    count = 0
    for n_fft, hop, win, n_mels in _MULTI_SCALE_MEL_CONFIGS:
        if y_wav.size(-1) < n_fft:
            continue
        mel_r = _mel_spectrogram_fp32(
            y_wav, n_fft, n_mels, sample_rate, hop, win, mel_fmin, mel_fmax
        )
        mel_g = _mel_spectrogram_fp32(
            y_hat_wav, n_fft, n_mels, sample_rate, hop, win, mel_fmin, mel_fmax
        )
        total = total + F.l1_loss(mel_r, mel_g)
        count += 1
    return total / max(1, count)


def complex_stft_loss(y_wav: torch.Tensor, y_hat_wav: torch.Tensor) -> torch.Tensor:
    y_wav = y_wav.float()
    y_hat_wav = y_hat_wav.float()
    total = y_wav.new_zeros(())
    count = 0
    for n_fft, hop, win in _COMPLEX_STFT_SCALES:
        if y_wav.size(-1) < n_fft:
            continue
        window = torch.hann_window(win, device=y_wav.device, dtype=torch.float32)
        stft_r = torch.stft(
            y_wav,
            n_fft=n_fft,
            hop_length=hop,
            win_length=win,
            window=window,
            center=True,
            normalized=True,
            return_complex=True,
        )
        stft_g = torch.stft(
            y_hat_wav,
            n_fft=n_fft,
            hop_length=hop,
            win_length=win,
            window=window,
            center=True,
            normalized=True,
            return_complex=True,
        )
        total = total + F.l1_loss(stft_r.real, stft_g.real) + F.l1_loss(
            stft_r.imag, stft_g.imag
        )
        count += 1
    return total / max(1, count)


def autocorr_periodicity_loss(
    y_wav: torch.Tensor,
    y_hat_wav: torch.Tensor,
    sample_rate: int,
    win_size: int = 1024,
    hop_length: int = 256,
) -> torch.Tensor:
    y_wav = y_wav.float()
    y_hat_wav = y_hat_wav.float()
    if y_wav.size(-1) < win_size:
        return y_wav.new_zeros(())

    half_win = win_size // 2
    fft_size = win_size * 2
    tau_min = max(2, int(sample_rate // 500))
    tau_max = min(half_win, int(sample_rate // 60))
    if tau_max <= tau_min:
        return y_wav.new_zeros(())

    frames_r = y_wav.unfold(dimension=-1, size=win_size, step=hop_length)
    frames_g = y_hat_wav.unfold(dimension=-1, size=win_size, step=hop_length)

    w_r = frames_r[..., :half_win]
    w_g = frames_g[..., :half_win]
    e_r = w_r.pow(2).sum(dim=-1, keepdim=True)
    e_g = w_g.pow(2).sum(dim=-1, keepdim=True)

    corr_r = torch.fft.irfft(
        torch.fft.rfft(w_r, n=fft_size).conj() * torch.fft.rfft(frames_r, n=fft_size),
        n=fft_size,
    )[..., tau_min:tau_max]
    corr_g = torch.fft.irfft(
        torch.fft.rfft(w_g, n=fft_size).conj() * torch.fft.rfft(frames_g, n=fft_size),
        n=fft_size,
    )[..., tau_min:tau_max]

    norm_r = corr_r / e_r.clamp_min(1e-4)
    norm_g = corr_g / e_g.clamp_min(1e-4)

    active = (e_r > (1e-3 * half_win * 0.1)).float()
    denom = (active.sum() * (tau_max - tau_min)).clamp_min(1.0)
    return torch.sum(torch.abs(norm_r - norm_g) * active) / denom


@torch.no_grad()
def extract_yin_f0(
    audios: torch.Tensor,
    sample_rate: int,
    target_frames: int,
    win_size: int = 1024,
    hop_length: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract normalized log-F0 (centered around 148 Hz) and voiced mask."""
    audios = audios.squeeze(1).float()
    batch_size = audios.size(0)
    device = audios.device

    half_win = win_size // 2
    fft_size = win_size * 2
    pad = (win_size - hop_length) // 2
    tau_min = max(2, int(sample_rate // 500))
    tau_max = min(half_win - 2, int(sample_rate // 55))
    taus = torch.arange(1, half_win, device=device, dtype=torch.float32)

    log_f0_list = []
    voiced_list = []

    for b in range(batch_size):
        wav = audios[b]
        if wav.size(-1) <= pad:
            wav = F.pad(wav, (0, pad + 1 - wav.size(-1)))
        padded = F.pad(wav.unsqueeze(0), (pad, pad), mode="reflect").squeeze(0)
        if padded.size(-1) < win_size:
            padded = F.pad(padded, (0, win_size - padded.size(-1)))

        frames = padded.unfold(dimension=-1, size=win_size, step=hop_length)
        w_frames = frames[:, :half_win]

        term1 = w_frames.pow(2).sum(dim=-1, keepdim=True)
        sq_cumsum = F.pad(frames.pow(2).cumsum(dim=-1), (1, 0))
        term2 = sq_cumsum[:, half_win : 2 * half_win] - sq_cumsum[:, :half_win]
        corr = torch.fft.irfft(
            torch.fft.rfft(w_frames, n=fft_size).conj()
            * torch.fft.rfft(frames, n=fft_size),
            n=fft_size,
        )[:, :half_win]
        diff = (term1 + term2 - 2.0 * corr).clamp_min(0.0)

        diff_pos = diff[:, 1:]
        cmndf = diff_pos * taus / diff_pos.cumsum(dim=-1).clamp_min(1e-8)

        sub = cmndf[:, tau_min - 1 : tau_max]
        local_min = torch.zeros_like(sub, dtype=torch.bool)
        if sub.size(-1) >= 3:
            local_min[:, 1:-1] = (sub[:, 1:-1] < sub[:, :-2]) & (
                sub[:, 1:-1] <= sub[:, 2:]
            )
        dips = local_min & (sub < 0.2)
        has_dip = dips.any(dim=-1)
        first_dip_rel = dips.float().argmax(dim=-1)
        _, global_min_rel = sub.min(dim=-1)
        best_rel = torch.where(has_dip, first_dip_rel, global_min_rel)
        best_tau = best_rel + tau_min
        best_cmndf = sub.gather(1, best_rel.unsqueeze(1)).squeeze(1)

        idx = (best_tau - 1).clamp(1, half_win - 3)
        y0 = cmndf.gather(1, (idx - 1).unsqueeze(1)).squeeze(1)
        y1 = cmndf.gather(1, idx.unsqueeze(1)).squeeze(1)
        y2 = cmndf.gather(1, (idx + 1).unsqueeze(1)).squeeze(1)
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        delta = torch.where(
            denom.abs() > 1e-6, (y0 - y2) / denom, torch.zeros_like(denom)
        ).clamp(-0.5, 0.5)

        f0_hz = sample_rate / (best_tau.float() + delta).clamp_min(1.0)
        frame_rms = frames.pow(2).mean(dim=-1).sqrt()
        voiced = (best_cmndf < 0.25) & (frame_rms > 0.01)
        log_f0_norm = torch.where(
            voiced, torch.log(f0_hz) - math.log(148.0), torch.zeros_like(f0_hz)
        )

        cur_len = log_f0_norm.size(0)
        if cur_len > target_frames:
            log_f0_norm = log_f0_norm[:target_frames]
            voiced = voiced[:target_frames]
        elif cur_len < target_frames:
            pad_t = target_frames - cur_len
            log_f0_norm = F.pad(log_f0_norm, (0, pad_t))
            voiced = F.pad(voiced, (0, pad_t))

        log_f0_list.append(log_f0_norm)
        voiced_list.append(voiced.float())

    return torch.stack(log_f0_list, dim=0), torch.stack(voiced_list, dim=0)


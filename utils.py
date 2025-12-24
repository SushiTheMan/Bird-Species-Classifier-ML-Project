import numpy as np

from scipy.io import wavfile
from scipy.signal import resample_poly, get_window

from config import FeatureConfig

FB_CACHE = {}

def to_mono_float(x: np.ndarray):
    # Decode PCM
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        x = x.astype(np.float32)

        if info.min < 0:
            scale = float(max(abs(info.min), abs(info.max)))
            x = x / scale
        else:
            midpoint = (info.max + info.min) / 2.0
            x = (x - midpoint) / float(midpoint)
    else:
        x = x.astype(np.float32)
        mx = float(np.max(np.abs(x)) + 1e-10)
        if mx > 1.5: x = x / mx
    if x.ndim == 2: x = x.mean(axis = 1)

    return x

def load_wav(path: str, cfg: FeatureConfig):
    sr, x = wavfile.read(path)
    x = to_mono_float(x)

    if sr != cfg.target_sr:
        x = resample_poly(x, cfg.target_sr, sr).astype(np.float32)
        sr = cfg.target_sr

    target_len = int(round(cfg.clip_seconds * sr))
    if len(x) < target_len:
        x = np.pad(x, (0, target_len - len(x)), mode = "constant")
    elif len(x) > target_len:
        x = x[:target_len]

    if cfg.pre_emphasis and cfg.pre_emphasis > 0:
        x = np.append(x[0], x[1:] - cfg.pre_emphasis * x[:-1])

    return sr, x

def frame_signal(x: np.ndarray, frame_length: int, hop_length: int):
    if len(x) < frame_length:
        x = np.pad(x, (0, frame_length - len(x)), mode="constant")
    n_frames = 1 + (len(x) - frame_length) // hop_length
    if n_frames <= 0: n_frames = 1
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return x[idx]

def stft_power(x: np.ndarray, sr: int, cfg: FeatureConfig):
    if cfg.n_fft < cfg.win_length:
        raise ValueError(f"n_fft ({cfg.n_fft}) must be >= win_length ({cfg.win_length})")

    win = cfg.win
    if win is None:
        win = get_window(cfg.window, cfg.win_length, fftbins = True).astype(np.float32)
        cfg.win = win

    frames = frame_signal(x, cfg.win_length, cfg.hop_length).astype(np.float32)
    frames *= win[None, :]

    if cfg.win_length < cfg.n_fft:
        frames = np.pad(frames, ((0, 0), (0, cfg.n_fft - cfg.win_length)), mode = "constant")

    spec = np.fft.rfft(frames, n=cfg.n_fft, axis = 1)
    power = (np.abs(spec) ** 2).T
    freqs = np.fft.rfftfreq(cfg.n_fft, d = 1.0 / sr).astype(np.float32)

    return power, freqs

def hz_to_mel(f: np.ndarray):
    return 2595.0 * np.log10(1.0 + f / 700.0)

def mel_to_hez(f: np.ndarray):
    return 700 * (10.0 ** (f / 2595.0) - 1.0)

def mel_filterbank(sr: int, cfg: FeatureConfig):
    key = (int(sr), int(cfg.n_fft), int(cfg.n_mels), float(cfg.fmin))
    cached = FB_CACHE.get(key)
    if cached is not None: return cached

    n_mels = cfg.n_mels
    n_freqs = cfg.n_fft // 2 + 1
    fmin_hz = float(cfg.fmin)
    nyquist_hz = (sr / 2.0) - 1.0

    m_min = hz_to_mel(np.array([fmin_hz], dtype = np.float32))[0]
    m_max = hz_to_mel(np.array([nyquist_hz], dtype = np.float32))[0]
    m_points = np.linspace(m_min, m_max, n_mels + 2, dtype = np.float32)
    f_points = mel_to_hez(m_points)

    bins = np.clip(np.floor((cfg.n_fft + 1) * f_points / sr).astype(int), 0, n_freqs -1)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i+1], bins[i+2]
        if center == left:
            center = min(left + 1, n_freqs - 1)
        if right == center:
            right = min(center + 1, n_freqs - 1)

        if center > left:
            fb[i, left:center] = (np.arange(left, center) - left) / (center - left + 1e-10)
        if right > center:
            fb[i, center:right] = (right - np.arange(center, right)) / (right - center + 1e-10)

    enorm = 2.0 / (f_points[2:n_mels + 2] - f_points[:n_mels])
    fb *= enorm[:, None].astype(np.float32)

    FB_CACHE[key] = fb
    return fb

def mel_energies(x: np.ndarray, sr: int, cfg: FeatureConfig):
    power, freqs = stft_power(x, sr, cfg)
    fb = mel_filterbank(sr, cfg)
    mel = np.maximum(fb @ power, 1e-10)
    return mel.astype(np.float32), power, freqs

def pcen(mel: np.ndarray, cfg: FeatureConfig):
    s = float(cfg.per_channel_normalizaiton_s)
    alpha = float(cfg.per_channel_normalizaiton_alpha)
    delta = float(cfg.per_channel_normalizaiton_delta)
    r = float(cfg.per_channel_normalizaiton_r)
    eps = float(cfg.per_channel_normalizaiton_eps)

    e = np.maximum(mel.astype(np.float32, copy = False), 0.0)
    m = np.empty_like(e, dtype=np.float32)

    m[:, 0] = e[:, 0]
    for i in range(1, e.shape[1]):
        m[:, i] = (1.0 - s) * m[:, i - 1] + s * e[:, i]
    pcen_out = (e / np.power(eps + m, alpha) + delta) ** r - (delta ** r)
    return np.maximum(pcen_out, 0.0).astype(np.float32)

def mfcc_from_log_mel(log_mel: np.ndarray, cfg: FeatureConfig):
    if cfg.dct_mat is None:
        M = cfg.n_mels
        K = cfg.n_mfcc
        m = np.arange(M, dtype=np.float32)[None, :]
        k = np.arange(K, dtype=np.float32)[:, None]
        mat = np.cos((np.pi / M) * (m + 0.5) * k).astype(np.float32)
        mat[0, :] *= 1.0 / np.sqrt(M)
        mat[1:, :] *= np.sqrt(2.0 / M)
        cfg.dct_mat = mat
    return (cfg.dct_mat @ log_mel).astype(np.float32)

# Delta computation, which gets vectorized
def delta(feat: np.ndarray, width: int = 9):
    if width % 2 == 0: width += 1
    half = width // 2

    w = np.arange(1, half + 1, dtype=np.float32)
    denom = 2.0 * np.sum(w * w) + (1e-10)

    padded = np.pad(feat.astype(np.float32, copy = False), ((0,0), (half, half)), mode="edge")
    T = feat.shape[1]
    out = np.zeros((feat.shape[0], T), dtype=np.float32)

    for i, wi in enumerate(w, start=1):
        out += wi * (padded[:, half + i:half + i + T] - padded[:, half - i:half - i + T])

    out /= denom
    return out

"""Function to score frames by looking for bird-liked frames. It emphasises high bands,
uses per-clip per-band dispersion and returns indices of the frames to actually keep for learning."""
def select_bird_frames(log_mel: np.ndarray, cfg: FeatureConfig):
    sigma = np.std(log_mel, axis=1).astype(np.float32)
    sigma = np.maximum(sigma, 0.05)

    z = log_mel / (sigma[:, None] + 1e-10)
    score_all = np.mean(z, axis=0)

    if cfg.high_band_start is None:
        hb = int(np.clip(int(round(cfg.n_mels * (2.0 / 3.0))), 0, cfg.n_mels - 1))
    else:
        hb = int(np.clip(cfg.high_band_start, 0, cfg.n_mels - 1))

    score = 0.35 * score_all + 0.65 * np.mean(z[hb:, :], axis=0)
    thr = np.percentile(score, cfg.frame_select_percentile)
    idx = np.where(score >= thr)[0]

    if idx.size < cfg.min_keep_frames:
        k = min(cfg.min_keep_frames, score.size)
        idx = np.sort(np.argsort(score)[-k:])

    return idx.astype(int)

def summarize_matrix(mat: np.ndarray, idx: np.ndarray, cfg: FeatureConfig):
    m = mat[:, idx]
    mean = np.mean(m, axis=1)
    std = np.std(m, axis=1)
    parts = [mean, std]
    if cfg.include_percentiles:
        p1 = np.percentile(m, cfg.p_low, axis=1)
        p2 = np.percentile(m, cfg.p_high, axis=1)
        parts.extend([p1, p2])
    return np.concatenate(parts, axis=0).astype(np.float32)

def global_spectral_features(power: np.ndarray, freqs: np.ndarray, idx: np.ndarray):
    p = power[:, idx]
    mag = np.sqrt(np.maximum(p, 1e-10))
    mag_sum = np.sum(mag, axis=0) + 1e-10
    centroid = np.sum(freqs[:, None] * mag, axis=0) / mag_sum
    bandwidth = np.sqrt(np.sum(((freqs[:, None] - centroid[None, :]) ** 2) * mag, axis=0) / mag_sum)
    csum = np.cumsum(mag, axis = 0)
    thresh = 0.85 * csum[-1, :]
    rolloff_idx = np.argmax(csum >= thresh[None, :], axis=0)
    rolloff = freqs[rolloff_idx]
    geo = np.exp(np.mean(np.log(mag + 1e-10), axis=0))
    arith = np.mean(mag, axis=0) + 1e-10
    flatness = geo / arith

    def ms(v: np.ndarray):
        return np.array([np.mean(v), np.std(v)], dtype=np.float32)

    return np.concatenate([ms(centroid), ms(bandwidth), ms(rolloff), ms(flatness)], axis=0)

def time_domain_features(x: np.ndarray):
    zcr = np.mean((x[:-1] * x[1:]) < 0)
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    return np.array([zcr, rms, peak], dtype=np.float32)

def extract_features(path: str, cfg: FeatureConfig):
    sr, x = load_wav(path, cfg)
    mel, power, freqs = mel_energies(x, sr, cfg)
    pcen_mel = pcen(mel, cfg)
    log_pcen = np.log(np.maximum(pcen_mel, 1e-10)).astype(np.float32)
    idx = select_bird_frames(log_pcen, cfg)
    mfcc = mfcc_from_log_mel(log_pcen, cfg)
    feats = [
        summarize_matrix(log_pcen, idx, cfg),
        summarize_matrix(mfcc, idx, cfg)
    ]
    if cfg.include_deltas:
        d1_mel = delta(log_pcen)
        d2_mel = delta(d1_mel)
        feats.append(summarize_matrix(d1_mel, idx, cfg))
        feats.append(summarize_matrix(d2_mel, idx, cfg))

        d1 = delta(mfcc)
        d2 = delta(d1)
        feats.append(summarize_matrix(d1, idx, cfg))
        feats.append(summarize_matrix(d2, idx, cfg))

    feats.append(global_spectral_features(power, freqs, idx))
    feats.append(time_domain_features(x))

    return np.concatenate(feats, axis=0).astype(np.float32)
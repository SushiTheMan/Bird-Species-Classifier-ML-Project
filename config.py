# Configuration to extract features
class FeatureConfig:
    def __init__(self):
        self.target_sr = 32000
        self.clip_seconds = 3.0
        self.pre_emphasis = 0.97

        self.win_length = 800
        self.hop_length = 320
        self.n_fft = 2048
        self.window = "hann"
        self.win = None

        self.n_mels = 128
        self.fmin = 150.0
        self.n_mfcc = 30
        self.include_deltas = True
        self.dct_mat = None

        # keeps top % most bird like frames
        self.frame_select_percentile = 80
        self.min_keep_frames = 6

        self.high_band_start = 96

        self.per_channel_normalizaiton_s = 0.025
        self.per_channel_normalizaiton_alpha = 0.98
        self.per_channel_normalizaiton_delta = 2.0
        self.per_channel_normalizaiton_r = 0.5
        self.per_channel_normalizaiton_eps = 1e-6

        self.include_percentiles = True
        self.p_low = 10.0
        self.p_high = 90.0
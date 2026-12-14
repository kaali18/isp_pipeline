import numpy as np, rawpy
import cv2
from scipy.ndimage import convolve
import subprocess


class ISPParams:
    """Parent class holding raw image data and ISP pipeline parameters."""

    def __init__(
        self,
        raw_path="raw_image.dng",
        gain_array=None,
        current_gain=0,
        win=5,
        sigma_s=1.5,
        sigma_r=25,
        roi_rows=(1000, 1512),
        roi_cols=(1000, 1512),
        target_ratio=0.2,
        clip_budget=0.015,
        srgb_to_xyz=None,
    ):
        self.raw_path = raw_path
        self.gain_array = (
            [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0] if gain_array is None else gain_array
        )
        self.current_gain = current_gain
        self.win = win
        self.sigma_s = sigma_s
        self.sigma_r = sigma_r
        self.roi_rows = roi_rows
        self.roi_cols = roi_cols
        self.target_ratio = target_ratio
        self.clip_budget = clip_budget
        self.srgb_to_xyz = (
            np.array(
                [
                    [0.4124564, 0.3575761, 0.1804375],
                    [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041],
                ]
            )
            if srgb_to_xyz is None
            else srgb_to_xyz
        )

        self.load_raw(self.raw_path)

    def load_raw(self, raw_path):
        self.raw_path = raw_path
        with rawpy.imread(self.raw_path) as raw:
            self.bayer = raw.raw_image_visible.astype(np.uint16)  # H x W, single channel
            self.pattern = raw.raw_pattern                        # 2x2 indices into color_desc
            self.colors = raw.color_desc.decode()                 # e.g. b'RGBG'
            self.black = raw.black_level_per_channel              # 4 values
            self.white = raw.white_level
            self.wb = raw.camera_whitebalance                     # [R, G, B, G] gains (useful as a reference)

        self.max_value = self.white - max(self.black)
        self.sat = self.white - self.black[0]

        txt = subprocess.check_output(
            ["exiftool", "-n", "-s3", "-ColorMatrix1", self.raw_path], text=True
        )
        self.cm1 = np.array(txt.split(), dtype=np.float64).reshape(3, 3)


class ISPPipeline(ISPParams):
    CONV_MODE = 'mirror'
    """Child class implementing the ISP pipeline using parameters from ISPParams."""

    def __init__(self, raw_path="raw_image.dng", **kwargs):
        super().__init__(raw_path=raw_path, **kwargs)

    def blc(self, bayer=None, pattern=None, colors=None, black=None, white=None, is_linear=False):
        bayer = self.bayer if bayer is None else bayer
        pattern = self.pattern if pattern is None else pattern
        black = self.black if black is None else black
        white = self.white if white is None else white

        height, width = bayer.shape
        offset_map = np.zeros((height, width), dtype=np.int32)
        for r in range(2):
            for c in range(2):
                offset_map[r::2, c::2] = black[pattern[r][c]]

        out = np.clip(bayer.astype(np.int32) - offset_map, 0, None)
        if is_linear:
            out = np.clip(out / (white - offset_map) * 1023, 0, 1023)
        return out.astype(np.uint16)

    def digital_gain(self, img, gain, max_val):
        out = np.clip(np.round(img.astype(np.float32) * gain), 0, max_val)
        return out.astype(np.uint16)

    def jbf_fast(self, img, guide, win, sigma_s, sigma_r, sat):
        r = win // 2
        H, W = img.shape
        img = img.astype(np.float32)
        guide = guide.astype(np.float32)
        pi = np.pad(img, r, mode='reflect')
        pg = np.pad(guide, r, mode='reflect')

        d = np.arange(int(sat) + 1, dtype=np.float32)
        range_lut = np.exp(-0.5 * (d / sigma_r) ** 2).astype(np.float32)

        num = np.zeros((H, W), np.float32)
        den = np.zeros((H, W), np.float32)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                w_s = np.exp(-0.5 * (dy ** 2 + dx ** 2) / sigma_s ** 2)
                nb_i = pi[r + dy : r + dy + H, r + dx : r + dx + W]
                nb_g = pg[r + dy : r + dy + H, r + dx : r + dx + W]
                idx = np.minimum(np.abs(nb_g - guide).astype(np.int32), int(sat))
                w = w_s * range_lut[idx]
                num += w * nb_i
                den += w
        return num / den

    def bilateral_noise_filter(self, img, sat=None, win=None, sigma_s=None, sigma_r=None):
        """Apply Bayer-domain joint bilateral noise filtering."""
        sat = self.sat if sat is None else sat
        win = self.win if win is None else win
        sigma_s = self.sigma_s if sigma_s is None else sigma_s
        sigma_r = self.sigma_r if sigma_r is None else sigma_r

        k_g = np.array([[ 0,  0, -1,  0,  0],
                        [ 0,  0,  2,  0,  0],
                        [-1,  2,  4,  2, -1],
                        [ 0,  0,  2,  0,  0],
                        [ 0,  0, -1,  0,  0]], dtype=np.float32) / 8.0

        g_est = convolve(img.astype(np.float32), k_g, mode=self.CONV_MODE)

        G = g_est.copy()
        G[0::2, 0::2] = img[0::2, 0::2]
        G[1::2, 1::2] = img[1::2, 1::2]
        G = np.clip(G, 0, sat)
        R = img[1::2, 0::2].astype(np.float32)
        B = img[0::2, 1::2].astype(np.float32)
        G_at_R = G[1::2, 0::2]
        G_at_B = G[0::2, 1::2]

        R_f = self.jbf_fast(R, G_at_R, win, sigma_s, sigma_r, sat)
        B_f = self.jbf_fast(B, G_at_B, win, sigma_s, sigma_r, sat)
        G_f = self.jbf_fast(G, G,      win, sigma_s, sigma_r, sat)

        out = np.empty(img.shape, dtype=np.float32)
        out[0::2, 0::2] = G_f[0::2, 0::2]
        out[1::2, 1::2] = G_f[1::2, 1::2]
        out[1::2, 0::2] = R_f
        out[0::2, 1::2] = B_f
        return out

    def auto_gain_index(self, img_1, gain_array=None, target=None, clip_budget=None):
        gain_array = self.gain_array if gain_array is None else gain_array
        target = self.target_ratio * self.sat if target is None else target
        clip_budget = self.clip_budget if clip_budget is None else clip_budget

        g = np.concatenate([img_1[0::2, 0::2].ravel(),
                            img_1[1::2, 1::2].ravel()]).astype(np.float32)

        mean1 = g.mean()                                    # brightness at gain 1.0
        ideal = target / mean1                              # gain that would hit the target
        logs = np.log2(np.array(gain_array))
        idx = int(np.argmin(np.abs(logs - np.log2(ideal))))

        while idx > 0:
            clipped = np.mean(g * gain_array[idx] >= self.sat)   # fraction that would clip
            if clipped <= clip_budget:
                break
            idx -= 1
        return idx

    def binned_rgb(self, bayer):
        R = bayer[1::2, 0::2]
        G = (bayer[0::2, 0::2] + bayer[1::2, 1::2])/ 2
        B = bayer[0::2, 1::2]
        return R, G, B

    def white_balance(self, dg, bnr_out):
        R, G, B = self.binned_rgb(dg)

        underexposed = np.mean(dg == 0) * 100
        overexposed = np.mean(dg >= self.sat) * 100
        valid = (R < self.sat) & (G < self.sat) & (B < self.sat)
        lo, hi = np.percentile(G[valid], [underexposed, 100 - overexposed])
        valid &= (G >= lo) & (G <= hi)

        r_avg, g_avg, b_avg = np.mean(R[valid]), np.mean(G[valid]), np.mean(B[valid])
        r_gain = g_avg / r_avg
        b_gain = g_avg / b_avg
        print("R gain:", r_gain, "B gain:", b_gain)

        gain_map = np.ones(bnr_out.shape, dtype=np.float32)
        gain_map[1::2, 0::2] = r_gain
        gain_map[0::2, 1::2] = b_gain

        wb = np.clip(bnr_out * gain_map, 0, self.sat).astype(np.uint16)
        return wb, r_gain, b_gain

    def demosaic(self, img):
        kG = np.array([[ 0,  0, -1,  0,  0],
                       [ 0,  0,  2,  0,  0],
                       [-1,  2,  4,  2, -1],
                       [ 0,  0,  2,  0,  0],
                       [ 0,  0, -1,  0,  0]], np.float32) / 8

        kA = np.array([[ 0,  0,  0.5, 0,  0],
                       [ 0, -1,  0,  -1,  0],
                       [-1,  4,  5,   4, -1],
                       [ 0, -1,  0,  -1,  0],
                       [ 0,  0,  0.5, 0,  0]], np.float32) / 8

        kB = kA.T                                 # the same recipe turned 90 degrees (vertical)

        kC = np.array([[ 0,   0, -1.5, 0,   0],
                       [ 0,   2,  0,   2,   0],
                       [-1.5, 0,  6,   0, -1.5],
                       [ 0,   2,  0,   2,   0],
                       [ 0,   0, -1.5, 0,   0]], np.float32) / 8

        cG = convolve(img.astype(np.float32), kG, mode=self.CONV_MODE)
        cA = convolve(img.astype(np.float32), kA, mode=self.CONV_MODE)
        cB = convolve(img.astype(np.float32), kB, mode=self.CONV_MODE)
        cC = convolve(img.astype(np.float32), kC, mode=self.CONV_MODE)
        H, W = img.shape
        Rch = np.empty((H, W), np.float32)
        Gch = np.empty((H, W), np.float32)
        Bch = np.empty((H, W), np.float32)
        Gch[:] = cG
        Gch[0::2, 0::2] = img[0::2, 0::2]
        Gch[1::2, 1::2] = img[1::2, 1::2]
        Rch[1::2, 0::2] = img[1::2, 0::2]
        Rch[1::2, 1::2] = cA[1::2, 1::2]
        Rch[0::2, 0::2] = cB[0::2, 0::2]
        Rch[0::2, 1::2] = cC[0::2, 1::2]
        Bch[0::2, 1::2] = img[0::2, 1::2]
        Bch[0::2, 0::2] = cA[0::2, 0::2]
        Bch[1::2, 1::2] = cB[1::2, 1::2]
        Bch[1::2, 0::2] = cC[1::2, 0::2]
        rgb = np.stack([Rch, Gch, Bch], axis=-1)
        rgb = np.clip(rgb, 0, self.sat).astype(np.uint16)
        return rgb

    def color_correction(self, after_raw):
        srgb_to_cam = self.cm1 @ self.srgb_to_xyz
        srgb_to_cam /= srgb_to_cam.sum(axis=1, keepdims=True)
        ccm = np.linalg.inv(srgb_to_cam)
        print(ccm, ccm.sum(axis=1))

        rgb_f = after_raw.astype(np.float32)
        flat = rgb_f.reshape(-1, 3)
        corrected = flat @ ccm.T
        corrected = corrected.reshape(rgb_f.shape)
        corrected = np.clip(corrected, 0, self.sat).astype(np.uint16)
        return corrected

    def srgb_oetf(self, v):
        return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)

    def gamma_correction(self, corrected):
        x = np.arange(self.sat + 1, dtype=np.float64) / self.sat
        gamma_lut = np.round(self.srgb_oetf(x) * 255).astype(np.uint8)
        print(gamma_lut[0], gamma_lut[173], gamma_lut[-1])
        print(np.all(np.diff(gamma_lut) >= 0))
        gc = gamma_lut[corrected]
        print(gc.shape, gc.dtype)
        return gc

    def run(self, raw_path=None):
        if raw_path is not None:
            self.load_raw(raw_path)

        # BLC
        layout = [[self.colors[self.pattern[r][c]] for r in range(2)] for c in range(2)]
        print(layout)
        pos_black = [[self.black[self.pattern[r][c]] for r in range(2)] for c in range(2)]
        print(pos_black)
        for r in range(2):
            for c in range(2):
                plane = self.bayer[r::2, c::2]
                print(f"Plane {layout[r][c]}: min={plane.min()}, mean={plane.mean()}, max={plane.max()}, black={pos_black[r][c]}")
        below_black_count = np.sum(self.bayer < max(self.black))
        print(f"Pixels below black level: {below_black_count} ({below_black_count / self.bayer.size * 100:.2f}%)")

        blc_img = self.blc(self.bayer, self.pattern, self.colors, self.black, self.white)
        lin = self.blc(self.bayer, self.pattern, self.colors, self.black, self.white, is_linear=True)
        print("mean:", blc_img.mean())
        print("pixels at 0:", (blc_img == 0).sum())
        print("wrapped values:", (blc_img > self.white).sum())
        for r in range(2):
            for c in range(2):
                print(layout[r][c], self.bayer[r::2, c::2].mean(), blc_img[r::2, c::2].mean())
        view = np.clip(blc_img / (self.white - max(self.black)) * 255, 0, 255).astype(np.uint8)
        cv2.imwrite("blc_view.png", view)

        # Digital Gain
        g = self.gain_array[self.current_gain]
        dg = self.digital_gain(blc_img, g, self.max_value)
        print("mean:", dg.mean())

        for i, g in enumerate(self.gain_array):
            out = self.digital_gain(blc_img, g, self.max_value)
            print(i, g, out.mean(), np.mean(out == self.max_value))

        # Bayer Noise Reduction (ROI preview)
        r0, r1 = self.roi_rows
        c0, c1 = self.roi_cols
        roi = dg[r0:r1, c0:c1]
        out = self.bilateral_noise_filter(roi, self.sat)

        before = np.clip(roi / self.sat * 255, 0, 255).astype(np.uint8)
        after = np.clip(out / self.sat * 255, 0, 255).astype(np.uint8)
        cv2.imwrite("before.png", cv2.resize(before, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
        cv2.imwrite("after.png", cv2.resize(after, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))

        # Auto Exposure
        target = self.target_ratio * self.sat
        idx = self.auto_gain_index(blc_img, self.gain_array, target)
        print("chosen index:", idx, "gain:", self.gain_array[idx])
        dg = self.digital_gain(blc_img, self.gain_array[idx], self.sat)

        # Full-frame BNR + White Balance
        bnr_out = self.bilateral_noise_filter(dg, self.sat)
        wb, _, _ = self.white_balance(dg, bnr_out)
        for name, (r, c) in {"Gb": (0, 0), "B": (0, 1), "R": (1, 0), "Gr": (1, 1)}.items():
            print(name, bnr_out[r::2, c::2].mean(), wb[r::2, c::2].mean())

        # Demosaic
        after_raw = self.demosaic(wb)
        print(np.array_equal(after_raw[1::2, 0::2, 0], wb[1::2, 0::2]))
        view = (np.clip(after_raw / self.sat, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        cv2.imwrite("demosaic.png", cv2.cvtColor(view, cv2.COLOR_RGB2BGR))

        # Color Correction Matrix
        corrected = self.color_correction(after_raw)
        veiw = (np.clip(corrected / self.sat, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        cv2.imwrite("color_corrected.png", cv2.cvtColor(veiw, cv2.COLOR_RGB2BGR))

        # Gamma Correction
        gc = self.gamma_correction(corrected)
        cv2.imwrite("gamma_corrected.png", cv2.cvtColor(gc, cv2.COLOR_RGB2BGR))

        return gc


if __name__ == "__main__":
    isp = ISPPipeline("raw_image.dng")
    isp.run()

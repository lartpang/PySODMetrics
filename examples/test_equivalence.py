"""Equivalence tests between the fast implementations and their straightforward references.

The optimized metrics rely on implementation details of OpenCV, SciPy and NumPy.
These tests compare the optimized and reference implementations on random inputs.
Run the following command after changing any of these libraries.

    cd examples && python -m unittest test_equivalence
"""

import sys
import unittest

import cv2
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt

sys.path.append("..")
import py_sod_metrics
from py_sod_metrics.utils import EPS, get_fg_bg_histograms


def generate_masks(rng: np.random.Generator, num: int, max_size: int = 400):
    """Yield boolean masks of various shapes, all with at least one foreground pixel."""
    i = 0
    while i < num:
        h, w = (int(x) for x in rng.integers(5, max_size, 2))
        kind = i % 6
        if kind == 0:  # Vary the noise density to generate distance ties.
            mask = rng.random((h, w)) > rng.uniform(0.3, 0.999)
        elif kind == 1:  # Allow the image border to clip the discs.
            mask = np.zeros((h, w), np.uint8)
            for _ in range(rng.integers(1, 6)):
                center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                cv2.circle(mask, center, int(rng.integers(1, 80)), 1, -1)
            mask = mask > 0
        elif kind == 2:  # Generate blocks with straight edges.
            small = (rng.random((h // 8 + 1, w // 8 + 1)) > 0.6).astype(np.uint8)
            mask = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        elif kind == 3:  # Keep one foreground pixel.
            mask = np.zeros((h, w), bool)
            mask[rng.integers(0, h), rng.integers(0, w)] = True
        elif kind == 4:  # Leave only a few background pixels.
            mask = np.ones((h, w), bool)
            mask[rng.integers(0, h, 3), rng.integers(0, w, 3)] = False
        else:  # Extend the foreground to all four borders.
            mask = rng.random((h, w)) > 0.5
            mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = True
        if mask.any():
            i += 1
            yield mask


def generate_preds(rng: np.random.Generator, mask: np.ndarray):
    """Yield predictions in [0, 1] of different kinds and dtypes for the mask."""
    h, w = mask.shape
    yield rng.random((h, w))  # Test float64 noise.
    yield rng.random((h, w)).astype(np.float32)  # Test float32 noise.
    yield cv2.GaussianBlur(mask.astype(np.float64), (9, 9), 0) * rng.uniform(0.5, 1)  # Test a smoothed mask with variable amplitude.
    yield np.zeros((h, w))  # Test an all-zero prediction.
    yield np.ones((h, w))  # Test an all-one prediction.


class FgBgHistogramsTestCase(unittest.TestCase):
    def test_equal_to_np_histogram(self):
        rng = np.random.default_rng(0)
        bins = np.linspace(0, 256, 257)
        for mask in generate_masks(rng, num=120):
            pred = rng.integers(0, 256, mask.shape, dtype=np.uint8)
            fg_hist, bg_hist = get_fg_bg_histograms(pred, mask)
            np.testing.assert_array_equal(fg_hist, np.histogram(pred[mask], bins=bins)[0])
            np.testing.assert_array_equal(bg_hist, np.histogram(pred[~mask], bins=bins)[0])


class NearestForegroundTestCase(unittest.TestCase):
    def test_distance_recovered_from_cv2(self):
        """Check distance recovery where wFm needs the exact distance."""
        rng = np.random.default_rng(1)
        masks = list(generate_masks(rng, num=180))
        # Include distances on both sides of the weight cutoff.
        corner = np.zeros((1400, 1400), bool)
        corner[0, 0] = True
        masks.append(corner)
        for mask in masks:
            dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            expected = distance_transform_edt(~mask)
            near = expected < 270
            np.testing.assert_array_equal(dist < 270, near)
            recovered = np.sqrt(np.rint(np.square(dist[near], dtype=np.float64)))
            np.testing.assert_array_equal(recovered, expected[near])

    def test_copy_equal_to_scipy_indices(self):
        """Check that nearest foreground pixels match SciPy within the wFm band, including ties."""
        rng = np.random.default_rng(2)
        for mask in generate_masks(rng, num=180):
            values = rng.random(mask.shape)
            dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            copied = py_sod_metrics.WeightedFmeasure._copy_from_nearest_foreground(values, mask, dist)

            ref_dist, indices = distance_transform_edt(~mask, return_indices=True)
            band = (ref_dist > 0) & (ref_dist**2 <= 18)
            expected = values.copy()
            expected[band] = values[indices[0][band], indices[1][band]]
            np.testing.assert_array_equal(copied, expected)


class WeightedFmeasureTestCase(unittest.TestCase):
    def setUp(self):
        self.wfm = py_sod_metrics.WeightedFmeasure()

    def test_nearest_offsets(self):
        """Check every candidate and its position in the tie-breaking order."""
        expected = {}
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                sq = dx * dx + dy * dy
                if 0 < sq <= 18:
                    expected.setdefault(sq, []).append((dy, dx))
        self.assertEqual(self.wfm._NEAREST_OFFSETS.keys(), expected.keys())
        for sq, offsets in expected.items():
            np.testing.assert_array_equal(self.wfm._NEAREST_OFFSETS[sq], offsets)

    def test_gaussian_filter_against_scipy(self):
        """Compare the wFm filter with the original zero-padded convolution within floating-point precision."""
        kernel = self.wfm.matlab_style_gauss2D((7, 7), sigma=5)
        np.testing.assert_array_equal(kernel, kernel[::-1, ::-1])
        rng = np.random.default_rng(6)
        for dtype in (np.float32, np.float64):
            for shape in ((3, 5), (127, 128)):
                with self.subTest(dtype=dtype, shape=shape):
                    values = rng.random(shape).astype(dtype)
                    expected = convolve(values, kernel, mode="constant", cval=0)
                    actual = cv2.filter2D(values, -1, kernel, borderType=cv2.BORDER_CONSTANT)
                    # Allow rounding differences in the 49 weighted terms for errors in [0, 1].
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=8 * np.finfo(dtype).eps)

    def _cal_wfm_reference(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """The reference implementation following the original MATLAB code line by line."""
        # [Dst,IDXT] = bwdist(dGT);
        Dst, Idxt = distance_transform_edt(gt == 0, return_indices=True)

        # %Pixel dependency
        # E = abs(FG-dGT);
        E = np.abs(pred - gt)
        # Et = E;
        # Et(~GT)=Et(IDXT(~GT)); %To deal correctly with the edges of the foreground region
        Et = np.copy(E)
        Et[gt == 0] = Et[Idxt[0][gt == 0], Idxt[1][gt == 0]]

        # K = fspecial('gaussian',7,5);
        # EA = imfilter(Et,K);
        K = self.wfm.matlab_style_gauss2D((7, 7), sigma=5)
        EA = convolve(Et, weights=K, mode="constant", cval=0)
        # MIN_E_EA = E;
        # MIN_E_EA(GT & EA<E) = EA(GT & EA<E);
        MIN_E_EA = np.where(gt & (EA < E), EA, E)

        # %Pixel importance
        # B = ones(size(GT));
        # B(~GT) = 2-1*exp(log(1-0.5)/5.*Dst(~GT));
        # Ew = MIN_E_EA.*B;
        B = np.where(gt == 0, 2 - np.exp(np.log(0.5) / 5 * Dst), np.ones_like(gt))
        Ew = MIN_E_EA * B

        # TPw = sum(dGT(:)) - sum(sum(Ew(GT)));
        # FPw = sum(sum(Ew(~GT)));
        TPw = np.sum(gt) - np.sum(Ew[gt == 1])
        FPw = np.sum(Ew[gt == 0])

        # R = 1- mean2(Ew(GT)); %Weighed Recall
        # P = TPw./(eps+TPw+FPw); %Weighted Precision
        # 注意这里使用mask索引矩阵的时候不可使用Ew[gt]，这实际上仅在索引Ew的0维度
        R = 1 - np.mean(Ew[gt == 1])
        P = TPw / (TPw + FPw + EPS)

        # % Q = (1+Beta^2)*(R*P)./(eps+R+(Beta.*P));
        Q = (1 + self.wfm.beta) * R * P / (R + self.wfm.beta * P + EPS)

        return Q

    def assert_fused_equal(self, pred, mask):
        fused = self.wfm.cal_wfm(pred, mask)
        reference = self._cal_wfm_reference(pred, mask)
        # Compare scores exactly and treat paired NaNs as equal.
        self.assertTrue(fused == reference or (np.isnan(fused) and np.isnan(reference)), (mask.shape, fused, reference))

    def test_fused_equal_to_reference(self):
        rng = np.random.default_rng(3)
        for mask in generate_masks(rng, num=180):
            for pred in generate_preds(rng, mask):
                self.assert_fused_equal(pred, mask)

    def test_large_images(self):
        rng = np.random.default_rng(4)
        # Place a small object near one corner to leave a large region with saturated weights.
        mask = np.zeros((1400, 1400), bool)
        mask[:20, :20] = True
        self.assert_fused_equal(rng.random(mask.shape), mask)
        # Test a large object with a complex boundary.
        mask = cv2.resize((rng.random((60, 80)) > 0.5).astype(np.uint8), (1600, 1200), interpolation=cv2.INTER_LINEAR)
        mask = cv2.GaussianBlur(mask.astype(np.float32), (51, 51), 0) > 0.5
        pred = cv2.GaussianBlur(mask.astype(np.float64), (31, 31), 0)
        self.assert_fused_equal(pred, mask)

    def test_background_weights(self):
        """Compare weights around the cutoff and beyond the former 2000-pixel limit."""
        mask = np.zeros((8, 4097), bool)
        mask[0, 0] = True
        dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        expected = 2 - np.exp(np.log(0.5) / 5 * distance_transform_edt(~mask))
        self.assertLess(expected[0, 260], 2.0)
        self.assertTrue(np.all(expected[:, 270:] == 2.0))
        np.testing.assert_array_equal(self.wfm._background_weights(dist), expected)

    def test_fused_beyond_2000_pixels(self):
        """Check that the fused implementation handles distant background pixels directly."""
        mask = np.zeros((1500, 1500), bool)
        mask[0, 0] = True
        pred = np.random.default_rng(5).random(mask.shape)
        self.assert_fused_equal(pred, mask)


if __name__ == "__main__":
    unittest.main()

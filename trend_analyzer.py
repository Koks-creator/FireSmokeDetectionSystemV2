"""
Analysis of the trend in smoke/fire area over time.

Instead of comparing averages from two windows of 5 frames each:
  1. Median filter applied to raw measurements (removes mask flickering),
  2. Linear regression of ln(area) against TIME (not frames) over a window of N seconds
     -> relative rate of change in %/s + doubling/halving time,
  3. Slope significance test (t-statistic) to ensure noise does not produce false trends,
  4. Hysteresis + confirmation by several consecutive measurements -> status remains stable.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

ANALYZING = "ANALYZING..."
GROW = "GROWING"
SHRINK = "SHRINKING"
STABLE = "STABLE"
NONE = "NONE"


@dataclass
class TrendConfig:
    window_s: float = 2.0       # Regression window [s]
    min_span_s: float = 1.8     # Minimum time span in the window before calculating the trend [s]
    min_samples: int = 8        # Minimum number of data points in the window
    median_k: int = 5           # Median filter size (must be an odd number)
    grow_thr: float = 5.0       # Threshold for entering GROWING state, relative rate [%/s]
    shrink_thr: float = -5.0    # Threshold for entering SHRINKING state [%/s]
    exit_ratio: float = 0.5     # Hysteresis: state is exited only when |rate| < threshold * exit_ratio
    min_t_stat: float = 2.0     # Slope must be approximately 2 standard errors away from zero (~95%)
    confirm_n: int = 5          # Number of consecutive measurements required to confirm a state change
    min_area_pct: float = 0.05  # Below this value [% of frame], the area is treated as absent or noise


@dataclass
class TrendResult:
    status: str
    area_pct: float                    # Smoothed area [% of frame]
    rate_rel: float | None = None      # Relative rate [%/s], e.g. +12 means growth of 12% per second
    rate_abs: float | None = None      # Absolute rate [percentage points of frame area / s]
    doubling_s: float | None = None    # >0: doubling time, <0: halving time [s]
    t_stat: float | None = None        # Slope significance statistic

    def text(self) -> str:
        if self.rate_rel is None:
            return self.status
        s = f"{self.status} {self.rate_rel:+.1f}%/s"
        if self.status == GROW and self.doubling_s:
            s += f" x2 in {self.doubling_s:.1f}s"
        elif self.status == SHRINK and self.doubling_s:
            s += f" /2 in {abs(self.doubling_s):.1f}s"
        return s


class AreaTrend:
    """Tracks the trend of a single series (one object or an entire class)."""

    def __init__(self, cfg: TrendConfig | None = None):
        self.cfg = cfg or TrendConfig()
        self._raw: deque[float] = deque(maxlen=self.cfg.median_k)
        self._hist: deque[tuple[float, float]] = deque()  # (timestamp, smoothed area)
        self._state = ANALYZING
        self._pending: str | None = None
        self._pending_n = 0
        self.last_t: float | None = None

    def update(self, t: float, area_pct: float) -> TrendResult:
        c = self.cfg
        self.last_t = t

        self._raw.append(area_pct)
        a = float(np.median(self._raw))
        self._hist.append((t, a))
        while self._hist and self._hist[0][0] < t - c.window_s:
            self._hist.popleft()

        ts = np.array([p[0] for p in self._hist])
        ar = np.array([p[1] for p in self._hist])

        if ar.max() < c.min_area_pct:
            self._set_state(NONE, force=True)
            return TrendResult(NONE, a)

        if len(ts) < c.min_samples or ts[-1] - ts[0] < c.min_span_s:
            return TrendResult(self._state, a)

        # Linear regression ln(A) = k*t + b -> k represents the relative rate of change [1/s]
        y = np.log(np.maximum(ar, c.min_area_pct))
        tc = ts - ts.mean()
        sxx = float(np.sum(tc ** 2))
        k = float(np.sum(tc * (y - y.mean())) / sxx)
        resid = y - (y.mean() + k * tc)
        se = math.sqrt(float(np.sum(resid ** 2)) / max(len(ts) - 2, 1) / sxx)

        # Median filtering introduces correlation between neighboring samples,
        # effectively reducing the number of independent measurements to approximately n / median_k.
        # Therefore, the standard error of the slope must be increased accordingly.
        se *= math.sqrt(max(c.median_k, 1))
        t_stat = k / se if se > 0 else math.inf * np.sign(k)

        rate_rel = (math.exp(k) - 1.0) * 100.0
        rate_abs = float(np.polyfit(ts, ar, 1)[0])
        doubling = math.log(2) / k if abs(k) > 1e-9 else None

        cand = self._classify(rate_rel, abs(t_stat) >= c.min_t_stat)
        self._set_state(cand)

        return TrendResult(self._state, a, rate_rel, rate_abs, doubling, t_stat)

    def _classify(self, rate: float, significant: bool) -> str:
        c, s = self.cfg, self._state

        # Hysteresis: maintain the current state until the rate drops below the exit threshold
        if s == GROW and rate > c.grow_thr * c.exit_ratio:
            return GROW
        if s == SHRINK and rate < c.shrink_thr * c.exit_ratio:
            return SHRINK

        if significant and rate > c.grow_thr:
            return GROW
        if significant and rate < c.shrink_thr:
            return SHRINK

        return STABLE

    def _set_state(self, cand: str, force: bool = False) -> None:
        if cand == self._state:
            self._pending, self._pending_n = None, 0
            return

        if cand == self._pending:
            self._pending_n += 1
        else:
            self._pending, self._pending_n = cand, 1

        if force or self._pending_n >= self.cfg.confirm_n:
            self._state = cand
            self._pending, self._pending_n = None, 0


class TrendManager:
    """Maintains one AreaTrend instance per key (object ID or class name) and removes inactive series."""

    def __init__(self, cfg: TrendConfig | None = None, ttl_s: float = 3.0):
        self.cfg = cfg or TrendConfig()
        self.ttl_s = ttl_s
        self.series: dict[object, AreaTrend] = {}

    def update(self, key, t: float, area_pct: float) -> TrendResult:
        if key not in self.series:
            self.series[key] = AreaTrend(self.cfg)
        return self.series[key].update(t, area_pct)

    def cleanup(self, t: float) -> None:
        dead = [k for k, s in self.series.items() if s.last_t is not None and t - s.last_t > self.ttl_s]
        for k in dead:
            del self.series[k]


def class_union_masks(detections, frame_hw: tuple[int, int]) -> dict[str, np.ndarray]:
    """Combines masks using logical OR for each class. Overlapping masks (e.g. from SAHI) are counted only once."""
    h, w = frame_hw
    out: dict[str, np.ndarray] = {}

    for d in detections:
        m = d.mask_np
        if m is None or m.shape[:2] != (h, w):
            continue

        if d.class_name not in out:
            out[d.class_name] = np.zeros((h, w), dtype=bool)

        out[d.class_name] |= m

    return out


def mask_flux(prev: np.ndarray | None, cur: np.ndarray) -> tuple[float, float]:
    """
    Calculates how much area [% of frame] was gained or lost between two masks.

    Distinguishes actual growth (large area gain, little area loss) from smoke drift
    caused by wind (large area gain AND large area loss, while the total area remains roughly constant).
    """
    if prev is None:
        return 0.0, 0.0

    n = cur.size
    gained = np.count_nonzero(cur & ~prev) / n * 100
    lost = np.count_nonzero(prev & ~cur) / n * 100

    return gained, lost

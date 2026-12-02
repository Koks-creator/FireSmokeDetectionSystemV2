"""
Analiza trendu powierzchni dymu / ognia w czasie.

Zamiast porownywac srednie z dwoch okien po 5 klatek:
  1. filtr medianowy na surowych pomiarach (usuwa "migotanie" maski),
  2. regresja liniowa ln(powierzchni) wzgledem CZASU (nie klatek) w oknie N sekund
     -> wzgledne tempo zmian w %/s + czas podwojenia / polowienia,
  3. test istotnosci nachylenia (t-stat), zeby szum nie dawal falszywych trendow,
  4. histereza + potwierdzenie przez kilka kolejnych pomiarow -> status nie skacze.
"""
from __future__ import annotations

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
    window_s: float = 2.0       # okno regresji [s]
    min_span_s: float = 1.8     # min. zakres czasu w oknie, zanim policzymy trend [s]
    min_samples: int = 8        # min. liczba punktow w oknie
    median_k: int = 5           # filtr medianowy (nieparzysta liczba pomiarow)
    grow_thr: float = 5.0       # wejscie w ZWIEKSZA SIE, wzgledne tempo [%/s]
    shrink_thr: float = -5.0    # wejscie w ZMNIEJSZA SIE [%/s]
    exit_ratio: float = 0.5     # histereza: wyjscie ze stanu dopiero przy |tempo| < thr * exit_ratio
    min_t_stat: float = 2.0     # nachylenie musi byc ~2 bledy std. od zera (~95%)
    confirm_n: int = 5          # ile kolejnych pomiarow musi potwierdzic zmiane stanu
    min_area_pct: float = 0.05  # ponizej tego [% kadru] traktujemy jako brak / szum


@dataclass
class TrendResult:
    status: str
    area_pct: float                    # wygladzona powierzchnia [% kadru]
    rate_rel: float | None = None      # wzgledne tempo [%/s], np. +12 = rosnie o 12% na sekunde
    rate_abs: float | None = None      # bezwzgledne tempo [pp kadru / s]
    doubling_s: float | None = None    # >0: czas podwojenia, <0: czas spadku o polowe [s]
    t_stat: float | None = None        # pewnosc nachylenia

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
    """Trend jednej serii (jeden obiekt albo cala klasa)."""

    def __init__(self, cfg: TrendConfig | None = None):
        self.cfg = cfg or TrendConfig()
        self._raw: deque[float] = deque(maxlen=self.cfg.median_k)
        self._hist: deque[tuple[float, float]] = deque()  # (t, wygladzona powierzchnia)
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

        # regresja ln(A) = k*t + b  ->  k to wzgledne tempo [1/s]
        y = np.log(np.maximum(ar, c.min_area_pct))
        tc = ts - ts.mean()
        sxx = float(np.sum(tc ** 2))
        k = float(np.sum(tc * (y - y.mean())) / sxx)
        resid = y - (y.mean() + k * tc)
        se = math.sqrt(float(np.sum(resid ** 2)) / max(len(ts) - 2, 1) / sxx)
        # po filtrze medianowym sasiednie probki sa skorelowane -> efektywnie ~n/median_k
        # niezaleznych pomiarow, wiec blad nachylenia trzeba odpowiednio powiekszyc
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
        # histereza: trzymamy aktualny stan, dopoki tempo nie spadnie ponizej progu wyjscia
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
    """Trzyma AreaTrend per klucz (obj_id lub nazwa klasy) i sprzata martwe tory."""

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
    """Suma logiczna masek per klasa. Nakladajace sie maski (np. z SAHI) nie licza sie podwojnie."""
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
    Ile % kadru przybylo / ubylo miedzy dwiema maskami.
    Odroznia faktyczny wzrost (duzo przybywa, malo ubywa) od dryfu dymu z wiatrem
    (duzo przybywa I duzo ubywa, a powierzchnia stoi w miejscu).
    """
    if prev is None:
        return 0.0, 0.0
    n = cur.size
    gained = np.count_nonzero(cur & ~prev) / n * 100
    lost = np.count_nonzero(prev & ~cur) / n * 100
    return gained, lost
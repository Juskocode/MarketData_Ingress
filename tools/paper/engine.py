"""One-pass paper account for linear perpetuals. No broker or order transport."""

from collections import deque
from dataclasses import dataclass
import math

MINUTE = 60_000
ENTRY, EXIT = 120, 60
STOP = 0.005
FEE_BP, SLIP_BP, EXTRA_STOP_BP = 5, 1, 2


@dataclass(frozen=True)
class Bar:
    ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float

    def validate(self):
        if not isinstance(self.ms, int) or self.ms < 0 or self.ms % MINUTE:
            raise ValueError("Invalid minute timestamp")
        if not (
            all(math.isfinite(x) for x in (self.open, self.high, self.low, self.close, self.volume))
            and 0 < self.low <= min(self.open, self.close)
            and max(self.open, self.close) <= self.high
            and self.volume >= 0
        ):
            raise ValueError(f"Invalid OHLCV at {self.ms}")


class Paper:
    """All cash flows use a fixed stop risk of 1 USDT (= 1R). Prices exclude costs."""

    def __init__(self, *, delay_bars=0):
        if type(delay_bars) is not int or delay_bars < 0:
            raise ValueError("delay_bars must be a nonnegative integer")
        self.delay_bars = delay_bars
        self.due = None
        self.history = deque(maxlen=ENTRY)
        self.position = self.pending = 0
        self.qty = self.entry = self.stop = 0.0
        self.realized = self.fees = self.slip = self.funding = 0.0
        self.current = None
        self.trades = []
        self.started = False

    def _check(self, bar):
        bar.validate()
        if self.history and bar.ms != self.history[-1].ms + MINUTE:
            raise ValueError(f"Gap, duplicate or reversed bar at {bar.ms}")

    def warm(self, bar):
        if self.started:
            raise ValueError("Cannot warm up after trading starts")
        self._check(bar)
        self.history.append(bar)

    def _charge(self, price, is_stop=False):
        turnover = price * self.qty / 10_000
        self.fees += turnover * FEE_BP
        self.slip += turnover * (SLIP_BP + EXTRA_STOP_BP * is_stop)

    def _enter(self, bar, side):
        self.position = side
        self.entry = bar.open
        self.qty = 1 / (self.entry * STOP)
        self.stop = self.entry * (1 - side * STOP)
        self.current = dict(
            side=side,
            signal=bar.ms - (self.delay_bars + 1) * MINUTE,
            start=bar.ms,
            entry=self.entry,
            qty=self.qty,
            stop=self.stop,
        )
        self.before = (self.fees, self.slip, self.funding)
        self._charge(self.entry)
        return dict(event="entry", side=side, price=self.entry, stop=self.stop, qty=self.qty)

    def _exit(self, bar, price, reason):
        self._charge(price, reason == "Stop")
        gross = self.position * self.qty * (price - self.entry)
        self.realized += gross
        fees, slip, funding = (
            self.fees - self.before[0],
            self.slip - self.before[1],
            self.funding - self.before[2],
        )
        trade = dict(
            self.current,
            end=bar.ms,
            exit=price,
            reason=reason,
            gross=gross,
            fees=fees,
            slip=slip,
            funding=funding,
            net=gross - fees - slip - funding,
        )
        self.trades.append(trade)
        # A protective stop cancels a delayed channel exit.
        self.position = self.pending = 0
        self.due = None
        self.current = None
        self.qty = self.entry = self.stop = 0.0
        return dict(event="exit", **trade)

    def step(self, bar, settlement=None):
        """Process one completed bar. An optional settlement is (signed rate, mark)."""
        self._check(bar)
        if settlement is not None:
            rate, mark = settlement
            if not (math.isfinite(rate) and math.isfinite(mark) and mark > 0):
                raise ValueError("Invalid funding event")
            # Charge only the incoming position, before any fills at this boundary.
            self.funding += self.position * self.qty * mark * rate
        self.started = True
        fills = []
        if self.pending and bar.ms == self.due:
            if self.position:
                fills.append(self._exit(bar, bar.open, "Channel"))
            else:
                fills.append(self._enter(bar, self.pending))
            self.pending = 0
            self.due = None
        # A stop is active on the entry bar. A gap through it fills at the worse open.
        if self.position == 1 and bar.low <= self.stop:
            fills.append(self._exit(bar, min(self.stop, bar.open), "Stop"))
        elif self.position == -1 and bar.high >= self.stop:
            fills.append(self._exit(bar, max(self.stop, bar.open), "Stop"))

        # Do not replace an in-flight action or emit its signal twice.
        signal = 0
        if not self.pending and len(self.history) == ENTRY:
            window = list(self.history)[-EXIT:] if self.position else self.history
            if self.position <= 0 and bar.close > max(b.high for b in window):
                signal = 1
            elif self.position >= 0 and bar.close < min(b.low for b in window):
                signal = -1
            if signal:
                self.pending = signal
                self.due = bar.ms + (self.delay_bars + 1) * MINUTE
        self.history.append(bar)
        gross = self.realized + self.position * self.qty * (bar.close - self.entry)
        return dict(
            t=bar.ms,
            signal=signal,
            position=self.position,
            fills=fills,
            gross=gross,
            fees=self.fees,
            slip=self.slip,
            funding=self.funding,
            net=gross - self.fees - self.slip - self.funding,
        )

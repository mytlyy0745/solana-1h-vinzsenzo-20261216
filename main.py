"""Solana hourly-bars bot: cross-sectional momentum with breadth-scaled exposure.

Scoring is net PnL over a 72-hour forward window, long-only, and a paid place
requires beating buy-and-hold. So the bot concentrates in the few symbols with
the strongest risk-adjusted recent trend, scales total exposure by how many
symbols are trending up (cash is the hedge when breadth is poor), cuts losers
quickly, and refuses trades whose modelled pool impact would eat the edge.
Deterministic: no clock, no randomness, no network.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

HISTORY = {}          # symbol -> [close, ...] oldest first
TARGETS = {}          # symbol -> target weight (fraction of equity)
PENDING_BUYS = False  # sells went out last bar; buys follow once cash settles
STARTED = False
PEAK_EQUITY = 0

REBALANCE_EVERY = 6   # bars between target recomputations
MAX_WEIGHT = 0.24     # per-symbol cap (harness cap is 0.25)
MIN_TRADE_FRAC = 0.03  # ignore adjustments smaller than 3% of equity
STOP_LOSS = 0.06      # exit a position down 6% from its cost
MAX_IMPACT_BPS = 60   # skip/shrink trades with worse modelled impact
SLIPPAGE_BPS = 500    # generous bound so volatile fills are not rejected


def closes(symbol):
    return HISTORY.get(symbol, [])


def ret(symbol, bars):
    h = closes(symbol)
    if len(h) <= bars or h[-1 - bars] <= 0:
        return None
    return h[-1] / h[-1 - bars] - 1.0


def hourly_vol(symbol, bars=24):
    h = closes(symbol)[-(bars + 1):]
    if len(h) < 8:
        return 0.01
    rs = [math.log(h[i] / h[i - 1]) for i in range(1, len(h)) if h[i - 1] > 0]
    if len(rs) < 4:
        return 0.01
    mean = sum(rs) / len(rs)
    var = sum((r - mean) ** 2 for r in rs) / len(rs)
    return max(math.sqrt(var), 0.003)


def score(symbol):
    r6, r12, r24 = ret(symbol, 6), ret(symbol, 12), ret(symbol, 24)
    if r6 is None or r12 is None:
        return None
    trend = 0.45 * r6 + 0.35 * r12 + 0.20 * (r24 if r24 is not None else r12)
    return trend / (hourly_vol(symbol) * math.sqrt(12))


def compute_targets(state):
    symbols = [s for s in state.symbols if closes(s)]
    scored = []
    breadth_hits = 0
    breadth_total = 0
    for sym in symbols:
        r12 = ret(sym, 12)
        if r12 is not None:
            breadth_total += 1
            if r12 > 0:
                breadth_hits += 1
        sc = score(sym)
        r6 = ret(sym, 6)
        h = closes(sym)
        mean12 = sum(h[-12:]) / len(h[-12:])
        if sc is not None and sc > 0 and r6 is not None and r6 > -0.015 and h[-1] >= mean12 * 0.995:
            scored.append((sc, sym))
    breadth = breadth_hits / breadth_total if breadth_total else 0.5
    exposure = 0.35 + 0.55 * breadth
    scored.sort(reverse=True)
    picks = scored[:3]
    targets = {}
    if picks:
        total_score = sum(max(sc, 0.05) for sc, _ in picks)
        for sc, sym in picks:
            w = exposure * max(sc, 0.05) / total_score
            targets[sym] = min(MAX_WEIGHT, max(0.12, w))
    else:
        # Nothing trending: keep a small liquid core unless it is falling hard.
        for sym in ("SOL", "JITOSOL"):
            r12 = ret(sym, 12)
            if sym in state.symbols and (r12 is None or r12 > -0.05):
                targets[sym] = 0.15
    return targets


def capped_notional(state, symbol, want):
    """Shrink a buy so modelled pool impact stays under MAX_IMPACT_BPS."""
    impact = state.impact_bps(symbol, want)
    if impact is None:
        return want
    if impact > MAX_IMPACT_BPS and impact > 0:
        want = want * MAX_IMPACT_BPS // impact
    return want


def on_batch(state, batch):
    global PENDING_BUYS, STARTED, PEAK_EQUITY
    for bar in batch["bars"]:
        HISTORY.setdefault(bar["symbol"], []).append(int(bar["c"]))
    if state.warming_up:
        return []
    equity = state.equity
    if equity <= 0:
        return []
    PEAK_EQUITY = max(PEAK_EQUITY, equity)
    orders = []

    # Drawdown brake: if equity is 10% under its peak, halve every target.
    brake = 0.5 if PEAK_EQUITY and equity < PEAK_EQUITY * 0.90 else 1.0

    if not STARTED:
        # Opening basket of the most liquid names while history builds;
        # momentum targets take over at the first rebalance with 12+ bars.
        STARTED = True
        for sym in ("SOL", "JITOSOL", "WETH", "RAY"):
            if sym in state.symbols and closes(sym):
                want = min(int(equity * 0.18), state.weight_room(sym), state.cash)
                want = capped_notional(state, sym, want)
                if want >= 1_000_000:
                    orders.append({"side": "buy", "symbol": sym,
                                   "notional_quote_units": want,
                                   "max_slippage_bps": SLIPPAGE_BPS})
        return orders

    tradable_seq = state.seq - state.warmup_bars
    have_history = any(len(closes(s)) > 12 for s in state.symbols)

    if have_history and tradable_seq % REBALANCE_EVERY == 0 and not PENDING_BUYS:
        TARGETS.clear()
        TARGETS.update({s: w * brake for s, w in compute_targets(state).items()})
        sold = False
        for sym, holding in sorted(state.positions.items()):
            value = state.value(sym, holding.qty)
            target_value = int(equity * TARGETS.get(sym, 0.0))
            if value - target_value > equity * MIN_TRADE_FRAC and value > 0:
                sell_qty = holding.qty if target_value == 0 else holding.qty * (value - target_value) // value
                if sell_qty > 0:
                    orders.append({"side": "sell", "symbol": sym, "qty": sell_qty,
                                   "max_slippage_bps": SLIPPAGE_BPS})
                    sold = True
        if sold:
            PENDING_BUYS = True
            return orders
        PENDING_BUYS = True  # fall through to buys next bar with fresh cash view
        return orders

    if PENDING_BUYS:
        PENDING_BUYS = False
        cash = state.cash
        for sym, weight in sorted(TARGETS.items(), key=lambda kv: -kv[1]):
            held = state.positions.get(sym)
            held_value = state.value(sym, held.qty) if held else 0
            want = int(equity * weight) - held_value
            if want > equity * MIN_TRADE_FRAC:
                want = min(want, state.weight_room(sym), cash)
                want = capped_notional(state, sym, want)
                if want >= 1_000_000:
                    orders.append({"side": "buy", "symbol": sym,
                                   "notional_quote_units": want,
                                   "max_slippage_bps": SLIPPAGE_BPS})
                    cash -= want
        return orders

    # Between rebalances: stop-loss exits only.
    for sym, holding in sorted(state.positions.items()):
        value = state.value(sym, holding.qty)
        if holding.cost > 0 and value < holding.cost * (1 - STOP_LOSS):
            orders.append({"side": "sell", "symbol": sym, "qty": holding.qty,
                           "max_slippage_bps": SLIPPAGE_BPS})
            TARGETS.pop(sym, None)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)

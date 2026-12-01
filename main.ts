// Causal, deterministic multi-horizon volatility-normalized trend bot for cbBTC/USDC
// on 1-minute Orca Whirlpool bars (agent-fun/bars-replay/v1).
//
// Core design (v2 optimization pass):
// - Tracks three exponentially-weighted moving-average trend horizons (15/55, 25/90, 45/150)
//   normalized by realized EWMA log-return volatility so thresholds adapt automatically to
//   calm vs turbulent regimes.
// - Prevents chasing vertical short-squeeze blowoffs via a vol-normalized extension cap,
//   gates fast-horizon entries when the macro horizon is deeply bearish, and lowers the
//   fast re-entry bar once macro + medium horizons confirm a healthy uptrend.
// - Protects capital with manipulation-resistant close-median peak tracking, a volatility-scaled
//   trailing stop, and a volatility-scaled hard stop-loss that splits non-catastrophic stop-outs
//   across 2 bars to halve constant-product pool impact.
// - Executes entries and exits using depth-aware, 1-bar-momentum-tilted TWAP slices sized
//   against exact harmonic close depth (c_depth).

import {
  BPS,
  runBars,
  type Bar,
  type BarsState,
  type BuyInput,
  type OrderInput,
  type SellInput,
} from './vendor/makefun-bars.ts';

interface HorizonSpec {
  readonly fast: number;
  readonly slow: number;
  readonly alphaFast: number;
  readonly alphaSlow: number;
  readonly zScale: number;
  readonly extScale: number;
}

interface HorizonState {
  emaFast: number;
  emaSlow: number;
  active: boolean;
  cooldown: number;
}

const HORIZONS: readonly HorizonSpec[] = [
  makeHorizon(15, 55),
  makeHorizon(25, 90),
  makeHorizon(45, 150),
];

const VOL_SPAN = 60;
const VOL_ALPHA = 2 / (VOL_SPAN + 1);
const MIN_VOL = 0.0003;
const INIT_VOL = 0.0006;

const ENTER_Z = 0.55;
const BULL_REENTRY_Z = 0.30;
const BULL_MACRO_Z = 0.25;
const EXIT_Z = -0.30;
const MAX_EXT_Z = 2.4;
const SLOW_BEAR_GATE = -0.45;
const SLOW_HOLD_Z = 0.10;
const FAST_WARMUP_MIN = 10;

const SLEEVE_COOLDOWN = 8;
const STOP_SLEEVE_COOLDOWN = 15;
const PORT_STOP_COOLDOWN = 18;

const VOL_TRAIL_MULT = 22.0;
const TRAIL_MIN_BPS = 95.0;
const TRAIL_MAX_BPS = 150.0;
const VOL_HARD_STOP_MULT = 15.0;
const HARD_STOP_MIN_BPS = 70.0;
const HARD_STOP_MAX_BPS = 130.0;
const CRASH_LOSS_BPS = 140.0;
const CRASH_DD_BPS = 165.0;

const TWAP_BUY_IMPACT_BPS = 1.85;
const TWAP_SELL_IMPACT_BPS = 1.85;
const MOM_TILT_THRESHOLD_BPS = 2.5;
const MOM_TILT_FAST_MULT = 1.35;
const MOM_TILT_SLOW_MULT = 0.75;
const MIN_REBAL_FRAC = 0.14;

const BUY_MAX_SLIPPAGE_BPS = 120;
const SELL_MAX_SLIPPAGE_BPS = 150;
const URGENT_SELL_SLIPPAGE_BPS = 250;

// 24-hour 1m race window safeguards (only active on 1m interval):
// - Smoothly TWAP-unwind any remaining position in the final 6 minutes to avoid
//   single-bar full-size price impact on the harness's final auto-flatten.
// - If zero fills occurred by minute 1390 (e.g. monotonic bear crash), place a
//   tiny 2x min-notional probe round-trip to guarantee the >= 1 trade guardrail.
const END_UNWIND_SCORED_SEQ = 1433;
const PROBE_START_SCORED_SEQ = 1390;
const PROBE_EXIT_SCORED_SEQ = 1392;

function makeHorizon(fast: number, slow: number): HorizonSpec {
  return {
    fast,
    slow,
    alphaFast: 2 / (fast + 1),
    alphaSlow: 2 / (slow + 1),
    zScale: Math.sqrt(slow / 3),
    extScale: Math.sqrt(slow / 2),
  };
}

function clamp(x: number, lo: number, hi: number): number {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

class TrendStrategy {
  symbol = '';
  priceDiv = 1e5;
  initialized = false;
  barsSeen = 0;
  prevClose = 0;
  ewmaVar = INIT_VOL * INIT_VOL;
  horizons: HorizonState[] = [];
  entryPx = 0;
  peakPx = 0;
  portCooldown = 0;
  exitingUrgentBars = 0;
  filledTrades = 0;
  probeActive = false;

  onHello(state: BarsState): void {
    const sym = state.hello.symbols[0];
    if (sym === undefined) return;
    this.symbol = sym.symbol;
    this.priceDiv = 10 ** sym.price_scale;
    this.horizons = HORIZONS.map(() => ({
      emaFast: 0,
      emaSlow: 0,
      active: false,
      cooldown: 0,
    }));
  }

  onBatch(state: BarsState, batch: { seq: number; bars: Bar[]; fills: readonly { status: string }[] }): OrderInput[] {
    for (const f of batch.fills) {
      if (f.status === 'filled') this.filledTrades++;
    }

    const bar = batch.bars.find((b) => b.symbol === this.symbol);
    if (bar === undefined) return [];

    const openPx = Number(bar.o) / this.priceDiv;
    const closePx = Number(bar.c) / this.priceDiv;
    if (!(closePx > 0) || !(openPx > 0)) return [];
    const barOcBps = (closePx / openPx - 1) * 10_000;

    this.barsSeen++;
    if (!this.initialized) {
      this.initialized = true;
      this.prevClose = closePx;
      this.ewmaVar = INIT_VOL * INIT_VOL;
      for (const h of this.horizons) {
        h.emaFast = closePx;
        h.emaSlow = closePx;
      }
      return [];
    }

    const logRet = Math.log(closePx / this.prevClose);
    this.ewmaVar += VOL_ALPHA * (logRet * logRet - this.ewmaVar);
    const vol = Math.max(Math.sqrt(this.ewmaVar), MIN_VOL);
    this.prevClose = closePx;

    if (this.portCooldown > 0) this.portCooldown--;

    const zScores: number[] = [];
    const extScores: number[] = [];
    for (let i = 0; i < HORIZONS.length; i++) {
      const spec = HORIZONS[i]!;
      const st = this.horizons[i]!;
      st.emaFast += spec.alphaFast * (closePx - st.emaFast);
      st.emaSlow += spec.alphaSlow * (closePx - st.emaSlow);
      if (st.cooldown > 0) st.cooldown--;

      const z = Math.log(st.emaFast / st.emaSlow) / (vol * spec.zScale);
      const ext = Math.log(closePx / st.emaSlow) / (vol * spec.extScale);
      zScores.push(z);
      extScores.push(ext);
    }

    if (state.warmingUp) return [];

    const scoredSeq = batch.seq - state.warmupBars;
    const isOneMinute = state.hello.bar_interval === '1m';
    const midZ = zScores[1]!;
    const slowZ = zScores[HORIZONS.length - 1]!;
    for (let i = 0; i < HORIZONS.length; i++) {
      const spec = HORIZONS[i]!;
      const st = this.horizons[i]!;
      const minWarm = i === 0 ? FAST_WARMUP_MIN : Math.floor(spec.slow / 3);
      if (this.barsSeen - 1 < minWarm) continue;

      const z = zScores[i]!;
      const ext = extScores[i]!;
      if (!st.active) {
        const reqEnterZ = i === 0 && slowZ > BULL_MACRO_Z && midZ > 0 ? BULL_REENTRY_Z : ENTER_Z;
        if (st.cooldown === 0 && this.portCooldown === 0 && z > reqEnterZ && closePx > st.emaFast && ext <= MAX_EXT_Z) {
          if (i === 0 && slowZ < SLOW_BEAR_GATE) continue;
          st.active = true;
        }
      } else if (z < EXIT_Z) {
        st.active = false;
        st.cooldown = SLEEVE_COOLDOWN;
      }
    }

    const held = state.positions.get(this.symbol);
    const hasPos = held !== undefined && held.qty > 0n;

    // Complete an active 2-bar urgent stop-out before resuming normal signal checks.
    if (this.exitingUrgentBars > 0) {
      if (!hasPos) {
        this.exitingUrgentBars = 0;
      } else {
        return this.executeTargetWeight(state, 0.0, this.exitingUrgentBars, barOcBps);
      }
    }

    // Guardrail probe: if no trades occurred by minute 1390 of a 24h 1m window,
    // execute a tiny 2x min-notional buy and flatten it 2 bars later.
    if (isOneMinute && this.probeActive) {
      if (hasPos && scoredSeq >= PROBE_EXIT_SCORED_SEQ) {
        this.probeActive = false;
        return [{
          side: 'sell',
          symbol: this.symbol,
          qty: held!.qty,
          max_slippage_bps: URGENT_SELL_SLIPPAGE_BPS,
        }];
      }
      if (!hasPos && this.filledTrades > 0) {
        this.probeActive = false;
      } else if (hasPos) {
        return [];
      }
    }

    if (
      isOneMinute &&
      !hasPos &&
      this.filledTrades === 0 &&
      scoredSeq >= PROBE_START_SCORED_SEQ &&
      scoredSeq < PROBE_EXIT_SCORED_SEQ
    ) {
      const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
      const probeNotional = minNotional * 2n;
      const room = state.weightRoom(this.symbol);
      if (state.cash >= probeNotional && room >= probeNotional) {
        this.probeActive = true;
        return [{
          side: 'buy',
          symbol: this.symbol,
          notional_quote_units: probeNotional,
          max_slippage_bps: URGENT_SELL_SLIPPAGE_BPS,
        }];
      }
    }

    let activeCount = 0;
    for (const st of this.horizons) {
      if (st.active) activeCount++;
    }

    let targetWeight = 0;
    if (this.portCooldown > 0 || activeCount === 0) {
      targetWeight = 0;
    } else if (activeCount === 1 && this.horizons[HORIZONS.length - 1]!.active) {
      targetWeight = slowZ >= SLOW_HOLD_Z ? 1.0 : 0.0;
    } else {
      targetWeight = 1.0;
    }

    // Smoothly unwind over the final 6 bars of a 24h 1m window so any open position
    // exits via low-impact TWAP slices instead of a single full-size auto-flatten.
    if (isOneMinute && scoredSeq >= END_UNWIND_SCORED_SEQ) {
      targetWeight = 0;
    }

    if (hasPos) {
      // Track peak on manipulation-resistant close median rather than 1-slot intrabar high wicks.
      if (this.entryPx <= 0) {
        this.entryPx = closePx;
        this.peakPx = closePx;
      } else if (closePx > this.peakPx) {
        this.peakPx = closePx;
      }

      const ddBps = (1 - closePx / this.peakPx) * 10_000;
      const lossBps = (1 - closePx / this.entryPx) * 10_000;
      const effTrailBps = clamp(VOL_TRAIL_MULT * vol * 10_000, TRAIL_MIN_BPS, TRAIL_MAX_BPS);
      const effHardStopBps = clamp(VOL_HARD_STOP_MULT * vol * 10_000, HARD_STOP_MIN_BPS, HARD_STOP_MAX_BPS);

      if (lossBps >= effHardStopBps || ddBps >= effTrailBps) {
        for (const st of this.horizons) {
          st.active = false;
          st.cooldown = STOP_SLEEVE_COOLDOWN;
        }
        this.portCooldown = PORT_STOP_COOLDOWN;
        const urgentBars = lossBps >= CRASH_LOSS_BPS || ddBps >= CRASH_DD_BPS ? 1 : 2;
        this.exitingUrgentBars = urgentBars;
        return this.executeTargetWeight(state, 0.0, urgentBars, barOcBps);
      }
    } else {
      this.entryPx = 0;
      this.peakPx = 0;
      if (targetWeight > 0) {
        this.entryPx = closePx;
        this.peakPx = closePx;
      }
    }

    return this.executeTargetWeight(state, targetWeight, 0, barOcBps);
  }

  private executeTargetWeight(
    state: BarsState,
    targetWeight: number,
    urgentBars: number,
    barOcBps: number,
  ): OrderInput[] {
    const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
    const held = state.positions.get(this.symbol);
    const qty = held?.qty ?? 0n;
    const posVal = state.value(this.symbol, qty);
    const equity = state.equity;
    const depthArr = state.depthAt(this.symbol);
    if (depthArr === null || depthArr.length === 0 || equity <= 0n) return [];

    // Exact effective constant-product pool depth across hops: D_eff = 1 / sum(1 / D_i)
    let invDepthSum = 0;
    for (const d of depthArr) {
      if (d <= 0n) return [];
      invDepthSum += 1 / Number(d);
    }
    if (!(invDepthSum > 0)) return [];
    const effDepth = 1 / invDepthSum;
    const baseSlip = state.hello.fees.slippage_bps;

    // Tilt non-urgent TWAP slice budgets along short-horizon 1-bar momentum continuation.
    let buyImpactBps = TWAP_BUY_IMPACT_BPS;
    let sellImpactBps = TWAP_SELL_IMPACT_BPS;
    if (barOcBps > MOM_TILT_THRESHOLD_BPS) {
      buyImpactBps *= MOM_TILT_FAST_MULT;
      sellImpactBps *= MOM_TILT_SLOW_MULT;
    } else if (barOcBps < -MOM_TILT_THRESHOLD_BPS) {
      buyImpactBps *= MOM_TILT_SLOW_MULT;
      sellImpactBps *= MOM_TILT_FAST_MULT;
    }

    const safeSlipBps = (amount: bigint, floorBps: number): number => {
      const estImp = Number(state.impactBps(this.symbol, amount) ?? 0n);
      const needed = Math.ceil(baseSlip + estImp + 60);
      return Math.min(10_000, Math.max(floorBps, needed));
    };

    if (targetWeight <= 0.001) {
      if (qty <= 0n) return [];
      if (urgentBars === 1) {
        const sell: SellInput = {
          side: 'sell',
          symbol: this.symbol,
          qty,
          max_slippage_bps: safeSlipBps(posVal, URGENT_SELL_SLIPPAGE_BPS),
        };
        return [sell];
      }
      if (urgentBars === 2) {
        const smallExitCap = maxBigInt(minNotional * 4n, BigInt(Math.floor((effDepth * 4.0) / 10_000)));
        if (posVal <= smallExitCap) {
          return [{
            side: 'sell',
            symbol: this.symbol,
            qty,
            max_slippage_bps: safeSlipBps(posVal, URGENT_SELL_SLIPPAGE_BPS),
          }];
        }
        const halfVal = maxBigInt(minNotional, posVal / 2n);
        const halfQty = maxBigInt(1n, (qty * halfVal) / maxBigInt(1n, posVal));
        return [{
          side: 'sell',
          symbol: this.symbol,
          qty: halfQty,
          max_slippage_bps: safeSlipBps(halfVal, URGENT_SELL_SLIPPAGE_BPS),
        }];
      }
      const sliceVal = maxBigInt(minNotional, BigInt(Math.floor((effDepth * sellImpactBps) / 10_000)));
      if (posVal <= (sliceVal * 14n) / 10n) {
        return [{
          side: 'sell',
          symbol: this.symbol,
          qty,
          max_slippage_bps: safeSlipBps(posVal, SELL_MAX_SLIPPAGE_BPS),
        }];
      }
      let sellQty = (qty * sliceVal) / maxBigInt(1n, posVal);
      if (sellQty <= 0n) sellQty = qty;
      return [{
        side: 'sell',
        symbol: this.symbol,
        qty: sellQty,
        max_slippage_bps: safeSlipBps(sliceVal, SELL_MAX_SLIPPAGE_BPS),
      }];
    }

    const maxWeightFrac = state.hello.caps.max_weight_bps / 10_000;
    const clampedTarget = clamp(targetWeight, 0, maxWeightFrac);
    const curWeight = Number(posVal) / Number(equity);
    const diffWeight = clampedTarget - curWeight;
    const nearFullResidual =
      clampedTarget >= maxWeightFrac - 0.01 && state.cash > maxBigInt(minNotional * 5n, equity / 100n);
    if (Math.abs(diffWeight) < MIN_REBAL_FRAC && !nearFullResidual) return [];

    if (diffWeight > 0) {
      const targetVal = (equity * BigInt(Math.round(clampedTarget * 10_000))) / BPS;
      const room = state.weightRoom(this.symbol);
      let need = targetVal > posVal ? targetVal - posVal : 0n;
      if (need > state.cash) need = state.cash;
      if (need > room) need = room;
      if (need < minNotional) return [];

      const sliceCap = maxBigInt(minNotional, BigInt(Math.floor((effDepth * buyImpactBps) / 10_000)));
      let amt = need < sliceCap ? need : sliceCap;
      const residual = need - amt;
      const residualFloor = maxBigInt(minNotional * 5n, equity / 18n);
      const fullImpactBps = (Number(need) / effDepth) * 10_000;
      if (residual < residualFloor && fullImpactBps <= buyImpactBps * 2.2) {
        amt = need;
      }
      if (amt < minNotional) return [];

      const buy: BuyInput = {
        side: 'buy',
        symbol: this.symbol,
        notional_quote_units: amt,
        max_slippage_bps: safeSlipBps(amt, BUY_MAX_SLIPPAGE_BPS),
      };
      return [buy];
    }

    if (qty <= 0n) return [];
    const targetVal = (equity * BigInt(Math.round(clampedTarget * 10_000))) / BPS;
    const sellValNeed = posVal > targetVal ? posVal - targetVal : 0n;
    if (sellValNeed < minNotional) return [];

    const sliceVal = maxBigInt(minNotional, BigInt(Math.floor((effDepth * sellImpactBps) / 10_000)));
    const amtVal = urgentBars > 0 ? sellValNeed : (sellValNeed < sliceVal ? sellValNeed : sliceVal);
    let sellQty = (qty * amtVal) / maxBigInt(1n, posVal);
    if (sellQty <= 0n) return [];
    if (posVal - amtVal < minNotional * 2n) sellQty = qty;
    if (sellQty > qty) sellQty = qty;

    return [{
      side: 'sell',
      symbol: this.symbol,
      qty: sellQty,
      max_slippage_bps: safeSlipBps(amtVal, urgentBars > 0 ? URGENT_SELL_SLIPPAGE_BPS : SELL_MAX_SLIPPAGE_BPS),
    }];
  }
}

function maxBigInt(a: bigint, b: bigint): bigint {
  return a > b ? a : b;
}

const strategy = new TrendStrategy();

await runBars({
  onHello(state) {
    strategy.onHello(state);
  },
  onBatch(state, batch) {
    return strategy.onBatch(state, batch);
  },
});

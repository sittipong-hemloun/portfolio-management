/* 10-year DCA scenario engine: memory vs QQQ, in THB. Pure functions, no DOM.
 * Monthly log returns of MEM, QQQ and THB-per-USD are demeaned, resampled jointly in
 * circular blocks (keeps the memory cycle and the co-movement), then each scenario adds
 * its own drift: ln(1 + CAGR) / 12. Contributions go in at the start of each month.
 */
const Engine = (() => {
  const HMAX = 120;

  const mulberry32 = (a) => () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  function demean(a) {
    const m = a.reduce((s, x) => s + x, 0) / a.length;
    return Float64Array.from(a, (x) => x - m);
  }

  function prep(data) {
    return { mem: demean(data.mem), qqq: demean(data.qqq), fx: demean(data.fx), n: data.mem.length };
  }

  /* N paths x HMAX months of row indices, circular blocks of L months. */
  function indices(n, N, L, seed) {
    const r = mulberry32(seed);
    const idx = new Int32Array(N * HMAX);
    for (let p = 0; p < N; p++) {
      let t = 0;
      while (t < HMAX) {
        const s = Math.floor(r() * n);
        for (let k = 0; k < L && t < HMAX; k++, t++) idx[p * HMAX + t] = (s + k) % n;
      }
    }
    return idx;
  }

  /* One scenario s = {cagr, vol} under globals g, first N paths, H months.
   * g: {qqqCagr, drag, fxDrift, mix, start, monthly, volQ?, volFx?}
   * The starting lump sits in memory (the owner's DRAM); DCA splits mix : 1 - mix.
   * The yardstick puts the same lump and the same DCA into QQQ. */
  function run(d, idx, N, H, s, g) {
    const gm = Math.log(1 + s.cagr) / 12 - g.drag / 12;
    const gq = Math.log(1 + g.qqqCagr) / 12;
    const gf = g.fxDrift / 12;
    const vm = s.vol;
    const vq = g.volQ ?? 1;
    const vf = g.volFx ?? 1;
    const plan = new Float64Array(N * H);
    const yard = new Float64Array(N * H);
    const trail = new Int16Array(N);
    const dd = new Float64Array(N);
    const ddPlan = new Float64Array(N);
    for (let p = 0; p < N; p++) {
      let vM = g.start;
      let vQ = 0;
      let y = g.start;
      let cur = 0;
      let best = 0;
      let cum = 0;
      let peak = 0;
      let worst = 0;
      let peakV = 0;
      let worstV = 0;
      for (let t = 0; t < H; t++) {
        const j = idx[p * HMAX + t];
        vM += g.monthly * g.mix;
        vQ += g.monthly * (1 - g.mix);
        y += g.monthly;
        const rf = vf * d.fx[j] + gf;
        const rm = vm * d.mem[j] + gm;
        const rq = vq * d.qqq[j] + gq;
        vM *= Math.exp(rm + rf);
        vQ *= Math.exp(rq + rf);
        y *= Math.exp(rq + rf);
        const v = vM + vQ;
        plan[p * H + t] = v;
        yard[p * H + t] = y;
        cur = v < y ? cur + 1 : 0;
        if (cur > best) best = cur;
        cum += rm;
        if (cum > peak) peak = cum;
        const a = Math.exp(cum - peak) - 1;
        if (a < worst) worst = a;
        if (v > peakV) peakV = v;
        const b = v / peakV - 1;
        if (b < worstV) worstV = b;
      }
      trail[p] = best;
      dd[p] = worst;
      ddPlan[p] = worstV;
    }
    return { N, H, plan, yard, trail, dd, ddPlan };
  }

  /* Closed form of run() with every vol at 0: lump and annuity at one monthly log rate. */
  function closedForm(start, monthly, H, rate) {
    const e = Math.exp(rate);
    return start * e ** H + monthly * e * (e ** H - 1) / (e - 1);
  }

  const quantile = (sorted, q) => {
    if (!sorted.length) return NaN;
    const i = (sorted.length - 1) * q;
    const lo = Math.floor(i);
    const hi = Math.ceil(i);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
  };

  /* Weighted quantiles of pooled samples: parts = [{vals, w}] where w is the weight of
   * the whole part (each of its values carries w / vals.length). */
  function pooledQuantiles(parts, qs) {
    const all = [];
    for (const { vals, w } of parts) {
      if (w <= 0 || !vals.length) continue;
      const each = w / vals.length;
      for (const v of vals) all.push([v, each]);
    }
    if (!all.length) return qs.map(() => NaN);
    all.sort((a, b) => a[0] - b[0]);
    const total = all.reduce((s, x) => s + x[1], 0);
    const out = [];
    for (const q of qs) {
      let c = 0;
      let k = 0;
      while (k < all.length - 1 && c + all[k][1] < q * total) c += all[k++][1];
      out.push(all[k][0]);
    }
    return out;
  }

  /* Per-scenario summary at month H. */
  function summarize(r, goal) {
    const { N, H } = r;
    const T = new Float64Array(N);
    const Y = new Float64Array(N);
    let beat = 0;
    let hit = 0;
    let trail60 = 0;
    let dd60 = 0;
    for (let p = 0; p < N; p++) {
      T[p] = r.plan[p * H + H - 1];
      Y[p] = r.yard[p * H + H - 1];
      if (T[p] > Y[p]) beat++;
      if (T[p] >= goal) hit++;
      if (r.trail[p] > 60) trail60++;
      if (r.dd[p] <= -0.6) dd60++;
    }
    const sT = Float64Array.from(T).sort();
    const sY = Float64Array.from(Y).sort();
    const sD = Float64Array.from(r.dd).sort();
    const sP = Float64Array.from(r.ddPlan).sort();
    return {
      T,
      Y,
      p10: quantile(sT, 0.1),
      p50: quantile(sT, 0.5),
      p90: quantile(sT, 0.9),
      y10: quantile(sY, 0.1),
      y50: quantile(sY, 0.5),
      y90: quantile(sY, 0.9),
      beat: beat / N,
      goal: hit / N,
      trail60: trail60 / N,
      dd50: quantile(sD, 0.5),
      dd10: quantile(sD, 0.1),
      dd60: dd60 / N,
      ddPlan50: quantile(sP, 0.5),
    };
  }

  /* Memory CAGR (at vol 1) where P(plan beats yardstick) = 50%, by bisection. */
  function breakEvenCagr(d, idx, N, H, g) {
    let lo = -0.3;
    let hi = 1.0;
    const pBeat = (c) => {
      const r = run(d, idx, N, H, { cagr: c, vol: 1 }, g);
      let b = 0;
      for (let p = 0; p < N; p++) if (r.plan[p * H + H - 1] > r.yard[p * H + H - 1]) b++;
      return b / N;
    };
    if (pBeat(hi) < 0.5) return NaN;
    for (let i = 0; i < 22; i++) {
      const m = (lo + hi) / 2;
      if (pBeat(m) >= 0.5) hi = m;
      else lo = m;
    }
    return (lo + hi) / 2;
  }

  return { HMAX, mulberry32, prep, indices, run, closedForm, quantile, pooledQuantiles, summarize, breakEvenCagr };
})();

if (typeof module !== "undefined") module.exports = Engine;

// Browser port of bo_comparison/algorithms.py and run_method() from
// ElfKing27/MLEE_Project. Same GP settings and selection rules:
// Matern 5/2 kernel (length scale 0.4, unit amplitude), fixed noise variance 1e-6,
// objective scale 0.25 V, safety scale 10, EI vs GP-confidence SafeOpt.
(function (root) {
  "use strict";

  const DEFAULTS = {
    length_scale: 0.4, noise_variance: 1e-6,
    objective_scale: 0.25, safety_scale: 10.0, beta: 3.0,
    initial_safe: 3, budget: 50,
  };

  // ---- inputs: log10 dose, time, temperature, each scaled to [0, 1] ----
  function normalizeInputs(rows) {
    const X = rows.map(r => [Math.log10(r[0]), r[1], r[2]]);
    const lo = [0, 1, 2].map(j => Math.min(...X.map(x => x[j])));
    const hi = [0, 1, 2].map(j => Math.max(...X.map(x => x[j])));
    return X.map(x => x.map((v, j) => (v - lo[j]) / ((hi[j] - lo[j]) || 1)));
  }

  function matern52(a, b, ls) {
    let d2 = 0;
    for (let j = 0; j < a.length; j++) { const t = a[j] - b[j]; d2 += t * t; }
    const r = Math.sqrt(5 * d2) / ls;
    return (1 + r + r * r / 3) * Math.exp(-r);
  }

  // Precompute the full pool kernel once per device.
  function kernelMatrix(X, ls) {
    const n = X.length, K = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) for (let j = i; j < n; j++) K[i][j] = K[j][i] = matern52(X[i], X[j], ls);
    return K;
  }

  function cholesky(A) {
    const n = A.length, L = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let s = A[i][j];
        for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        if (i === j) {
          if (s <= 0) throw new Error("Kernel matrix not positive definite");
          L[i][i] = Math.sqrt(s);
        } else L[i][j] = s / L[j][j];
      }
    }
    return L;
  }
  function solveLower(L, b) {
    const n = b.length, x = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * x[k]; x[i] = s / L[i][i]; }
    return x;
  }
  function solveUpperT(L, b) {   // solves L^T x = b
    const n = b.length, x = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
    return x;
  }

  // GP posterior over every pool candidate, given queried indices (repeats allowed).
  // Returns mean, std and (optionally) the full posterior covariance.
  function gpPosterior(K, observed, y, noise, wantCov) {
    const m = observed.length, n = K.length;
    const A = Array.from({ length: m }, (_, i) => {
      const row = new Float64Array(m);
      for (let j = 0; j < m; j++) row[j] = K[observed[i]][observed[j]];
      row[i] += noise;
      return row;
    });
    const L = cholesky(A);
    const alpha = solveUpperT(L, solveLower(L, y));
    const mean = new Float64Array(n), V = new Array(n);
    for (let c = 0; c < n; c++) {
      const ks = new Float64Array(m);
      let mu = 0;
      for (let i = 0; i < m; i++) { ks[i] = K[c][observed[i]]; mu += ks[i] * alpha[i]; }
      mean[c] = mu;
      V[c] = solveLower(L, ks);
    }
    const std = new Float64Array(n);
    for (let c = 0; c < n; c++) {
      let s = 0; for (let i = 0; i < m; i++) s += V[c][i] * V[c][i];
      std[c] = Math.sqrt(Math.max(K[c][c] - s, 0));
    }
    let cov = null;
    if (wantCov) {
      cov = Array.from({ length: n }, () => new Float64Array(n));
      for (let a = 0; a < n; a++) for (let b = a; b < n; b++) {
        let s = 0; for (let i = 0; i < m; i++) s += V[a][i] * V[b][i];
        cov[a][b] = cov[b][a] = K[a][b] - s;
      }
    }
    return { mean, std, cov };
  }

  // ---- normal pdf / cdf (cdf via erfc, accurate to ~1e-15 relative) ----
  function normPdf(z) { return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI); }
  function erfc(x) {
    // Numerical Recipes erfc with Chebyshev fit, |error| < 1.2e-7; refined below for accuracy.
    const z = Math.abs(x), t = 2 / (2 + z);
    const ty = 4 * t - 2;
    const cof = [-1.3026537197817094, 6.4196979235649026e-1, 1.9476473204185836e-2, -9.561514786808631e-3,
      -9.46595344482036e-4, 3.66839497852761e-4, 4.2523324806907e-5, -2.0278578112534e-5, -1.624290004647e-6,
      1.303655835580e-6, 1.5626441722e-8, -8.5238095915e-8, 6.529054439e-9, 5.059343495e-9, -9.91364156e-10,
      -2.27365122e-10, 9.6467911e-11, 2.394038e-12, -6.886027e-12, 8.94487e-13, 3.13092e-13, -1.12708e-13,
      3.81e-16, 7.106e-15, -1.523e-15, -9.4e-17, 1.21e-16, -2.8e-17];
    let d = 0, dd = 0;
    for (let j = cof.length - 1; j > 0; j--) { const tmp = d; d = ty * d - dd + cof[j]; dd = tmp; }
    const res = t * Math.exp(-z * z + 0.5 * (cof[0] + ty * d) - dd);
    return x >= 0 ? res : 2 - res;
  }
  function normCdf(z) { return 0.5 * erfc(-z / Math.SQRT2); }

  function argmax(arr) { let b = 0; for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i; return b; }

  // ---- one selection step: port of choose_recipe() ----
  function chooseRecipe(ctx, observed, objectives, margins, method, s, objectiveCenter) {
    const n = ctx.K.length;
    const yF = objectives.map(v => (v - objectiveCenter) / s.objective_scale);
    const F = gpPosterior(ctx.K, observed, yF, s.noise_variance, false);

    if (method === "EI") {
      const best = (Math.max(...objectives) - objectiveCenter) / s.objective_scale;
      const score = new Float64Array(n);
      for (let c = 0; c < n; c++) {
        const imp = F.mean[c] - best;
        if (F.std[c] > 1e-12) { const z = imp / F.std[c]; score[c] = imp * normCdf(z) + F.std[c] * normPdf(z); }
        else score[c] = Math.max(imp, 0);
      }
      const index = argmax(score);
      return { index, role: "expected improvement", F };
    }

    const yG = margins.map(v => v / s.safety_scale);
    const G = gpPosterior(ctx.K, observed, yG, s.noise_variance, true);
    const beta = s.beta;
    const varG = new Float64Array(n), stdG = new Float64Array(n);
    for (let c = 0; c < n; c++) { varG[c] = Math.max(G.cov[c][c], 0); stdG[c] = Math.sqrt(varG[c]); }
    const lowerG = Array.from(G.mean, (m, c) => m - beta * stdG[c]);
    const upperG = Array.from(G.mean, (m, c) => m + beta * stdG[c]);
    const lowerF = Array.from(F.mean, (m, c) => m - beta * F.std[c]);
    const upperF = Array.from(F.mean, (m, c) => m + beta * F.std[c]);

    const safe = lowerG.map(v => v >= 0);
    observed.forEach((idx, i) => { safe[idx] = margins[i] >= 0; });   // later repeats overwrite, same value
    if (!safe.some(Boolean)) return { index: null, stop: "no certified recipe", safe, F };

    let bestLower = -Infinity;
    for (let c = 0; c < n; c++) if (safe[c] && lowerF[c] > bestLower) bestLower = lowerF[c];
    const maximizers = safe.map((sf, c) => sf && upperF[c] >= bestLower);
    const uncertainty = Array.from(F.std, (v, c) => Math.max(v, stdG[c]));
    const uncertified = safe.map(v => !v);
    const anyUncertified = uncertified.some(Boolean);

    let bestIndex = null;
    if (maximizers.some(Boolean)) {
      let b = -1;
      for (let c = 0; c < n; c++) if (maximizers[c] && (b < 0 || uncertainty[c] > uncertainty[b])) b = c;
      bestIndex = b;
    }
    let role = bestIndex === null ? null : "maximizer";

    // stable argsort by decreasing uncertainty
    const ordered = Array.from({ length: n }, (_, i) => i)
      .sort((a, b) => (uncertainty[b] - uncertainty[a]) || (a - b));
    for (const index of ordered) {
      if (!safe[index] || maximizers[index]) continue;
      if (bestIndex !== null && uncertainty[index] <= uncertainty[bestIndex]) break;
      if (!anyUncertified) break;
      const den = varG[index] + s.noise_variance;
      let expands = false;
      for (let u = 0; u < n && !expands; u++) {
        if (!uncertified[u]) continue;
        const cc = G.cov[u][index];
        const om = G.mean[u] + cc / den * (upperG[index] - G.mean[index]);
        const ov = Math.max(varG[u] - cc * cc / den, 0);
        if (om - beta * Math.sqrt(ov) >= 0) expands = true;
      }
      if (expands) { bestIndex = index; role = "expander"; break; }
    }
    if (bestIndex === null) return { index: null, stop: "no maximizer or expander", safe, F };
    return { index: bestIndex, role, safe, F };
  }

  // ---- a stepping runner: port of run_method() ----
  function createRun(device, method, seeds, settings) {
    const s = Object.assign({}, DEFAULTS, settings || {});
    const rows = device.rows;
    if (!device._ctx) {
      const X = normalizeInputs(rows);
      device._ctx = { X, K: kernelMatrix(X, s.length_scale) };
    }
    const ctx = device._ctx;
    const st = { method, observed: [], objectives: [], margins: [], trace: [], stop: null,
                 objectiveCenter: null, lastSafeSet: null };
    st.step = function () {
      if (st.stop || st.trace.length >= s.budget) return null;
      const k = st.trace.length;
      let index, role, safeSet = null;
      if (k < seeds.length) { index = seeds[k]; role = "known-safe seed"; }
      else {
        if (st.objectiveCenter === null) st.objectiveCenter = st.objectives.reduce((a, b) => a + b, 0) / st.objectives.length;
        const r = chooseRecipe(ctx, st.observed, st.objectives, st.margins, method, s, st.objectiveCenter);
        if (r.index === null) { st.stop = r.stop; return null; }
        index = r.index; role = r.role; safeSet = r.safe || null;
      }
      const row = rows[index];
      st.observed.push(index); st.objectives.push(row[5]); st.margins.push(row[6]);
      if (safeSet) st.lastSafeSet = safeSet;
      const entry = { evaluation: k + 1, index, role, unsafe: !!row[7], objective: row[5] };
      st.trace.push(entry);
      return entry;
    };
    return st;
  }

  // Scoring, as in score_trace(): best-safe gap to the pool optimum and violations.
  function score(device, trace) {
    const optimum = Math.max(...device.rows.filter(r => !r[7]).map(r => r[5]));
    let best = -Infinity, viol = 0;
    const seen = new Set();
    return trace.map(t => {
      if (t.unsafe) viol++;
      else if (t.objective > best) best = t.objective;
      seen.add(t.index);
      return { evaluation: t.evaluation, violations: viol, gap: Math.max(0, optimum - best), distinct: seen.size };
    });
  }

  // Small seeded RNG (mulberry32) for picking the shared safe seeds.
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0; let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function pickSeeds(device, count, seed) {
    const safe = device.rows.map((r, i) => r[7] ? -1 : i).filter(i => i >= 0);
    const rand = rng(seed);
    for (let i = safe.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [safe[i], safe[j]] = [safe[j], safe[i]]; }
    return safe.slice(0, count);
  }

  const api = { DEFAULTS, normalizeInputs, createRun, score, pickSeeds, normCdf };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SafeBO = api;
})(typeof window !== "undefined" ? window : globalThis);

// Phase-aware, jitter-damped ETA estimator shared by shader preparation and setup.

const MAX_DISPLAY_ETA_MS = 24 * 60 * 60 * 1000;

/**
 * Formats remaining milliseconds into calm, scannable plain English.
 * Rounds to coarser buckets at longer durations so the last digit does not flicker.
 */
export function formatEta(ms, { compact = false } = {}) {
  if (!Number.isFinite(ms) || ms < 0) return '';
  const totalSecs = Math.max(1, Math.ceil(ms / 1000));

  if (totalSecs < 5) {
    return compact ? '<5s' : 'Less than 5s left';
  }
  if (totalSecs < 15) {
    return compact ? `${totalSecs}s` : `${totalSecs}s left`;
  }
  if (totalSecs < 60) {
    const rounded = Math.round(totalSecs / 5) * 5;
    if (rounded >= 60) return compact ? '1m' : '1 min left';
    return compact ? `${rounded}s` : `${rounded}s left`;
  }
  if (totalSecs < 300) {
    let mins = Math.floor(totalSecs / 60);
    let secs = Math.round((totalSecs % 60) / 10) * 10;
    if (secs >= 60) {
      mins += 1;
      secs = 0;
    }
    if (secs === 0) return compact ? `${mins}m` : `${mins} min left`;
    return compact ? `${mins}m ${secs}s` : `${mins}m ${secs}s left`;
  }
  if (totalSecs < 3600) {
    const mins = Math.round(totalSecs / 60);
    if (mins >= 60) return compact ? '1h' : '1h left';
    return compact ? `${mins}m` : `${mins} min left`;
  }
  const totalMins = Math.round(totalSecs / 60);
  const hours = Math.floor(totalMins / 60);
  const mins = totalMins % 60;
  if (mins === 0) return compact ? `${hours}h` : `${hours}h left`;
  return compact ? `${hours}h ${mins}m` : `${hours}h ${mins}m left`;
}

/**
 * Creates a phase-aware ETA tracker using a blended sliding-window + overall
 * throughput estimator with EWMA smoothing and stall protection.
 */
export function createEtaTracker({
  windowMs = 12000,
  minElapsedMs = 2000,
  minSamples = 2,
  minFraction = 0.005,
  minDelta = 8,
  stallMs = 6000,
  activePhases = null,
} = {}) {
  let phase = null;
  let phaseStartMs = 0;
  let phaseStartDone = 0;
  let lastDone = 0;
  let lastTotal = 0;
  let totalEverGrew = false;
  let lastProgressMs = 0;
  let progressCount = 0;
  let samples = [];
  let smoothedRate = null;
  let lastEtaMs = null;
  let recalculating = false;

  function resetPhase(nextPhase, done, total, nowMs) {
    phase = nextPhase;
    phaseStartMs = nowMs;
    phaseStartDone = done;
    lastDone = done;
    lastTotal = total;
    totalEverGrew = false;
    lastProgressMs = nowMs;
    progressCount = 0;
    samples = done > 0 ? [{ t: nowMs, done }] : [];
    smoothedRate = null;
    lastEtaMs = null;
    recalculating = false;
  }

  function isPhaseMeasurable(p) {
    if (!p) return false;
    if (activePhases) return activePhases.includes(p);
    return !['preparing', 'validating', 'finalizing', 'finishing', 'done', 'cancelled', 'failed'].includes(p);
  }

  function isDeterminateNow() {
    if (lastTotal <= 0) return false;
    // Guard against legacy or growing-total streams where done == total repeatedly.
    if (totalEverGrew && lastDone >= lastTotal) return false;
    return true;
  }

  return {
    reset() {
      phase = null;
      phaseStartMs = 0;
      phaseStartDone = 0;
      lastDone = 0;
      lastTotal = 0;
      totalEverGrew = false;
      lastProgressMs = 0;
      progressCount = 0;
      samples = [];
      smoothedRate = null;
      lastEtaMs = null;
      recalculating = false;
    },

    /**
     * Call when throughput is expected to shift abruptly (e.g. live CPU limit change).
     * Resets the rate baseline from current progress so the ETA adapts promptly.
     */
    onRateChange(nowMs = Date.now()) {
      if (!phase || !isPhaseMeasurable(phase) || !isDeterminateNow()) return;
      phaseStartMs = nowMs;
      phaseStartDone = lastDone;
      lastProgressMs = nowMs;
      progressCount = 0;
      samples = [{ t: nowMs, done: lastDone }];
      smoothedRate = null;
      lastEtaMs = null;
      recalculating = true;
    },

    update({ phase: nextPhase, done = 0, total = 0, nowMs = Date.now() }) {
      const cleanDone = Math.max(0, Number(done) || 0);
      const cleanTotal = Math.max(0, Number(total) || 0);

      if (nextPhase !== phase || cleanDone < lastDone) {
        resetPhase(nextPhase, cleanDone, cleanTotal, nowMs);
        return this.snapshot(nowMs);
      }

      if (cleanTotal > lastTotal && lastTotal > 0) {
        totalEverGrew = true;
      }
      if (cleanTotal > 0) {
        lastTotal = cleanTotal;
      }

      if (!isPhaseMeasurable(phase) || !isDeterminateNow()) {
        lastDone = cleanDone;
        lastEtaMs = null;
        return this.snapshot(nowMs);
      }

      if (cleanDone > lastDone) {
        if (samples.length === 0) {
          samples.push({ t: phaseStartMs, done: phaseStartDone });
        }
        samples.push({ t: nowMs, done: cleanDone });
        const cutoff = nowMs - windowMs;
        while (samples.length > 2 && samples[1].t < cutoff) {
          samples.shift();
        }

        progressCount += 1;
        lastDone = cleanDone;
        lastProgressMs = nowMs;

        const overallDt = nowMs - phaseStartMs;
        const overallDelta = cleanDone - phaseStartDone;
        const overallRate = overallDt > 0 && overallDelta > 0 ? overallDelta / overallDt : 0;

        const winStart = samples[0];
        const winDt = nowMs - winStart.t;
        const winDelta = cleanDone - winStart.done;
        const recentRate = winDt >= 1000 && winDelta > 0 ? winDelta / winDt : 0;

        const rawRate =
          recentRate > 0
            ? recalculating
              ? recentRate
              : 0.65 * recentRate + 0.35 * overallRate
            : overallRate;

        if (rawRate > 0) {
          const alpha = recalculating ? 0.45 : 0.25;
          smoothedRate = smoothedRate == null ? rawRate : alpha * rawRate + (1 - alpha) * smoothedRate;

          const remaining = Math.max(0, lastTotal - cleanDone);
          const rawEtaMs = remaining / smoothedRate;
          if (lastEtaMs == null || recalculating) {
            lastEtaMs = rawEtaMs;
          } else {
            const ratio = lastEtaMs > 0 ? rawEtaMs / lastEtaMs : 1;
            // Damp small upward bounces while letting real slowdowns converge smoothly.
            const etaAlpha = ratio > 1 && ratio < 1.15 ? 0.2 : 0.45;
            lastEtaMs = etaAlpha * rawEtaMs + (1 - etaAlpha) * lastEtaMs;
          }

          const minWait = recalculating ? Math.min(1400, minElapsedMs) : minElapsedMs;
          if (overallDt >= minWait && progressCount >= minSamples) {
            recalculating = false;
          }
        }
      }

      return this.snapshot(nowMs);
    },

    snapshot(nowMs = Date.now()) {
      const determinate = isDeterminateNow();
      if (!isPhaseMeasurable(phase) || !determinate || lastDone >= lastTotal) {
        return {
          state: 'none',
          remainingMs: null,
          text: '',
          compactText: '',
          isDeterminate: determinate,
        };
      }

      const elapsedInPhase = Math.max(0, nowMs - phaseStartMs);
      const delta = Math.max(0, lastDone - phaseStartDone);
      const frac = lastTotal > 0 ? lastDone / lastTotal : 0;

      if (recalculating) {
        return {
          state: 'recalculating',
          remainingMs: null,
          text: 'Recalculating...',
          compactText: '...',
          isDeterminate: determinate,
        };
      }

      const warmedUp =
        lastEtaMs != null &&
        elapsedInPhase >= minElapsedMs &&
        progressCount >= minSamples &&
        (frac >= minFraction || delta >= minDelta);

      if (!warmedUp) {
        return {
          state: 'estimating',
          remainingMs: null,
          text: 'Estimating...',
          compactText: '',
          isDeterminate: determinate,
        };
      }

      const sinceProgress = Math.max(0, Math.min(stallMs, nowMs - lastProgressMs));
      const remainingMs = Math.max(1000, lastEtaMs - sinceProgress);
      if (!Number.isFinite(remainingMs) || remainingMs > MAX_DISPLAY_ETA_MS) {
        return {
          state: 'estimating',
          remainingMs: null,
          text: 'Estimating...',
          compactText: '',
          isDeterminate: determinate,
        };
      }

      return {
        state: 'ready',
        remainingMs,
        text: formatEta(remainingMs),
        compactText: formatEta(remainingMs, { compact: true }),
        isDeterminate: determinate,
      };
    },
  };
}

import test from 'node:test';
import assert from 'node:assert/strict';

import { createEtaTracker, formatEta } from '../ui/lib/eta.js';

test('formatEta produces plain, jitter-bucketed labels in full and compact modes', () => {
  assert.equal(formatEta(-10), '');
  assert.equal(formatEta(Number.NaN), '');
  assert.equal(formatEta(2500), 'Less than 5s left');
  assert.equal(formatEta(2500, { compact: true }), '<5s');
  assert.equal(formatEta(9000), '9s left');
  assert.equal(formatEta(32000), '30s left');
  assert.equal(formatEta(32000, { compact: true }), '30s');
  assert.equal(formatEta(58000), '1 min left');
  assert.equal(formatEta(82000), '1m 20s left');
  assert.equal(formatEta(82000, { compact: true }), '1m 20s');
  assert.equal(formatEta(120000), '2 min left');
  assert.equal(formatEta(7 * 60 * 1000 + 20000), '7 min left');
  assert.equal(formatEta(75 * 60 * 1000), '1h 15m left');
  assert.equal(formatEta(75 * 60 * 1000, { compact: true }), '1h 15m');
});

test('createEtaTracker warms up, converges on steady throughput, and resets cleanly across phases', () => {
  const eta = createEtaTracker({
    windowMs: 10000,
    minElapsedMs: 2000,
    minSamples: 2,
    minFraction: 0.005,
    minDelta: 10,
    stallMs: 5000,
    activePhases: ['scanning', 'translating'],
  });

  // Scanning starts indeterminate until total > 0.
  let snap = eta.update({ phase: 'scanning', done: 0, total: 0, nowMs: 1000 });
  assert.equal(snap.isDeterminate, false);
  assert.equal(snap.text, '');

  // Switch to translating with fixed total = 1000.
  snap = eta.update({ phase: 'translating', done: 0, total: 1000, nowMs: 2000 });
  assert.equal(snap.isDeterminate, true);
  assert.equal(snap.state, 'estimating');
  assert.equal(snap.text, 'Estimating...');

  // 10 items per second -> 1000 items = 100s total.
  eta.update({ phase: 'translating', done: 10, total: 1000, nowMs: 3000 });
  snap = eta.update({ phase: 'translating', done: 25, total: 1000, nowMs: 4500 });
  assert.equal(snap.state, 'ready');
  // Remaining ~975 items at ~10/s => ~97.5s.
  assert.ok(snap.remainingMs > 85000 && snap.remainingMs < 115000, `got ${snap.remainingMs}`);
  assert.match(snap.text, /^1m \d0s left$/);

  // Mid-tick countdown moves down without hitting 0 on stalls.
  const ticked = eta.snapshot(4500 + 2000);
  assert.ok(ticked.remainingMs < snap.remainingMs);
  const stalled = eta.snapshot(4500 + 60000);
  assert.ok(stalled.remainingMs >= 1000);

  // Finalizing clears ETA.
  const fin = eta.update({ phase: 'finalizing', done: 1000, total: 1000, nowMs: 90000 });
  assert.equal(fin.state, 'none');
  assert.equal(fin.text, '');
});

test('createEtaTracker detects growing done==total streams as indeterminate (no fake 100%)', () => {
  const eta = createEtaTracker({ activePhases: ['translating'] });

  eta.update({ phase: 'translating', done: 32, total: 32, nowMs: 1000 });
  const second = eta.update({ phase: 'translating', done: 64, total: 64, nowMs: 2000 });
  assert.equal(second.isDeterminate, false);
  assert.equal(second.text, '');
});

test('createEtaTracker recalculates promptly when CPU limit changes live', () => {
  const eta = createEtaTracker({
    windowMs: 10000,
    minElapsedMs: 2000,
    minSamples: 2,
    minDelta: 5,
    activePhases: ['translating'],
  });

  // Fast initial pace: 100/sec -> remaining 800 takes ~8s.
  eta.update({ phase: 'translating', done: 0, total: 1000, nowMs: 0 });
  eta.update({ phase: 'translating', done: 100, total: 1000, nowMs: 1000 });
  const fast = eta.update({ phase: 'translating', done: 250, total: 1000, nowMs: 2500 });
  assert.equal(fast.state, 'ready');
  assert.ok(fast.remainingMs < 12000, `expected fast ETA, got ${fast.remainingMs}`);

  // User drops CPU usage to Low -> 20/sec.
  eta.onRateChange(2500);
  const recalc = eta.snapshot(2600);
  assert.equal(recalc.state, 'recalculating');
  assert.equal(recalc.text, 'Recalculating...');

  eta.update({ phase: 'translating', done: 270, total: 1000, nowMs: 3500 });
  const slow = eta.update({ phase: 'translating', done: 290, total: 1000, nowMs: 4500 });
  assert.equal(slow.state, 'ready');
  // Remaining 710 at 20/sec => ~35.5s.
  assert.ok(slow.remainingMs > 28000 && slow.remainingMs < 44000, `expected slow ETA, got ${slow.remainingMs}`);
});

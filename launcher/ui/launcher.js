// Cesium launcher: Play, Mods, Settings, Tools, and 2-step first-run setup.

import { invoke, listen } from './lib/bridge.js';
import { createEtaTracker } from './lib/eta.js';
import { illustrationForDiagnostic, modsEmpty } from './lib/illustrations.js';
import {
  h,
  setChildren,
  svg,
  icons,
  titlebar,
  bytes,
  folderDisplayName,
  elapsed,
  buildName,
  shortCommit,
  toast,
  segmented,
  select,
  popoverMenu,
  reveal,
} from './lib/ui.js';

document.body.prepend(titlebar({ title: 'Cesium', maximize: true }));

const sidebar = document.querySelector('.sidebar');
const sidebarStatus = document.querySelector('.sidebar__status');
const sidebarBuild = document.querySelector('.sidebar__build');
const navButtons = [...document.querySelectorAll('.nav__item')];
const main = document.getElementById('main-content');

const app = {
  state: null,
  view: 'play',
  settingsGroup: 'display',
  settingsQuery: '',
  tools: null,
  mods: null,
  modsAdvanced: false,
  modsDragOver: false,
  expandedGuides: new Set(),
  showAllDiagnostics: false,
  advanced: localStorage.getItem('advanced') === '1',
  showPcDetails: false,
  onboardStep: 'game', // game | shaders
  found: null, // null | 'scanning' | string[]
  picked: null,
  dismissedExitKey: null,
  starting: false,
  stoppingGame: false,
  launchStatus: null,
  launchStartedAt: 0,
  applyingPreset: false,
  preparing: false,
  cancelling: false,
  autoPlayAfterPrep: false,
  prepProgress: null,
  prepStartedAt: 0,
  showFallbacks: false,
  dlssDownloading: false,
  dlssCancelling: false,
  dlssProgress: null,
  dlssError: null,
  dlssDismissed: false,
};

const PREP_PHASE_LABEL = {
  scanning: 'Scanning game files',
  translating: 'Preparing shaders',
  compilingPipelines: 'Compiling graphics pipelines',
  validating: 'Checking cache',
  finalizing: 'Saving cache',
  done: 'Complete',
  cancelled: 'Cancelled',
  failed: 'Stopped',
};

const LAUNCH_PHASE_LABEL = {
  starting: 'Starting game',
  gpu_init: 'Starting graphics engine',
  pipelines: 'Preparing graphics pipelines',
  ready: 'Game is running',
};

const prepEta = createEtaTracker({
  windowMs: 12000,
  minElapsedMs: 2000,
  minSamples: 2,
  minFraction: 0.005,
  minDelta: 12,
  stallMs: 6000,
  activePhases: ['scanning', 'translating', 'compilingPipelines'],
});

const launchEta = createEtaTracker({
  windowMs: 12000,
  minElapsedMs: 2000,
  minSamples: 2,
  minFraction: 0.005,
  minDelta: 12,
  stallMs: 8000,
  activePhases: ['pipelines'],
});

const GROUP_DISPLAY_LABEL = {
  display: 'Display',
  performance: 'Graphics & speed',
  visuals: 'Camera & visuals',
  controls: 'Controls',
  launcher: 'App',
};

const FOLDER_TOOL_IDS = new Set(['open_saves', 'open_logs', 'open_folder', 'open_mods', 'open_game']);
const SYSTEM_TOOL_IDS = new Set(['nv_heap', 'defender', 'tdr', 'vcredist']);

// ------------------------------------------------------------- helpers

const byId = (id) => app.state?.settings.find((s) => s.id === id);

function exitKey(exit) {
  if (!exit) return null;
  return `${exit.code}|${exit.durationSecs}|${exit.logPath}`;
}

function optionLabel(def, value) {
  if (value == null) return '';
  if (def.kind === 'toggle') return value === 'on' ? 'On' : value === 'off' ? 'Off' : value;
  if (def.kind === 'number') return value === '0' || value === '' ? 'Automatic' : `${value} ${def.unit || ''}`.trim();
  return def.options.find((o) => o.value === value)?.label ?? value;
}

function gpuShort(gpu) {
  if (!gpu) return null;
  return gpu.name
    .replace(/\((R|TM)\)/gi, '')
    .replace(/^(NVIDIA|AMD|Intel)\s+/i, '')
    .replace(/^GeForce\s+/i, '')
    .replace(/\s+Graphics$/i, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function cpuShort(name) {
  return (name || '')
    .replace(/\((R|TM)\)/gi, '')
    .replace(/\s+\d+-Core Processor/i, '')
    .replace(/\s+CPU\s+@.*$/i, '')
    .replace(/\s+Processor$/i, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function gb(mb) {
  return `${Math.round(mb / 1024)} GB`;
}

function primaryDisplay() {
  const d = app.state?.hardware.displays;
  return d?.find((x) => x.primary) || d?.[0] || null;
}

function duration(secs) {
  const m = Math.round(secs / 60);
  if (m < 1) return 'under a minute';
  if (m < 60) return `${m} min`;
  const hrs = Math.floor(m / 60);
  return `${hrs} h ${m % 60} min`;
}

function since(unixSecs) {
  const m = Math.floor((Date.now() / 1000 - unixSecs) / 60);
  if (m < 1) return 'Started just now';
  if (m < 60) return `Started ${m} min ago`;
  const hrs = Math.floor(m / 60);
  return `Started ${hrs} h ago`;
}

function isCustomized(def) {
  if (def.kind === 'toggle' && !def.autoReason) {
    return def.value !== def.autoValue && def.value !== 'auto';
  }
  return def.value !== 'auto';
}

function customCount(groupId = null) {
  if (!app.state) return 0;
  return app.state.settings.filter((s) => (!groupId || s.group === groupId) && isCustomized(s)).length;
}

function groupLabel(group) {
  if (typeof group === 'string') return GROUP_DISPLAY_LABEL[group] || group;
  return GROUP_DISPLAY_LABEL[group.id] || group.label;
}

async function call(cmd, args) {
  try {
    return await invoke(cmd, args);
  } catch (e) {
    toast(String(e?.message || e), { error: true });
    throw e;
  }
}

function wireTablistKeys(container, selector, orientation = 'horizontal') {
  container.addEventListener('keydown', (e) => {
    const prevKey = orientation === 'vertical' ? 'ArrowUp' : 'ArrowLeft';
    const nextKey = orientation === 'vertical' ? 'ArrowDown' : 'ArrowRight';
    if (![prevKey, nextKey, 'Home', 'End'].includes(e.key)) return;
    const tabs = [...container.querySelectorAll(selector)];
    if (!tabs.length) return;
    const i = tabs.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    let target = i;
    if (e.key === prevKey) target = (i - 1 + tabs.length) % tabs.length;
    else if (e.key === nextKey) target = (i + 1) % tabs.length;
    else if (e.key === 'Home') target = 0;
    else if (e.key === 'End') target = tabs.length - 1;
    tabs[target].focus();
    tabs[target].click();
  });
}

// ------------------------------------------------------------- sidebar

navButtons.forEach((b) =>
  b.addEventListener('click', () => {
    if (app.state?.firstRun) return;
    go(b.dataset.view);
  }),
);
wireTablistKeys(document.querySelector('.nav'), '.nav__item', 'vertical');

sidebarStatus.addEventListener('click', () => {
  if (app.state?.firstRun) return;
  go('play');
});

function go(view) {
  if (view === app.view) return;
  app.view = view;
  if (view === 'tools') loadTools();
  if (view === 'mods') loadMods();
  render();
  main.scrollTop = 0;
}

function currentLaunchStatus() {
  const running = app.state?.running;
  if (!running) return null;
  if (app.launchStatus && app.launchStatus.pid === running.pid) {
    return app.launchStatus;
  }
  return running.status || null;
}

function isLaunchingWarmup() {
  const ls = currentLaunchStatus();
  return Boolean(app.state?.running && ls && ls.phase && ls.phase !== 'ready');
}

function launchProgressNumbers() {
  const ls = currentLaunchStatus() || {
    phase: 'starting',
    done: 0,
    total: 0,
    loaded: 0,
    skipped: 0,
    new: 0,
    shaderHits: 0,
    shaderMisses: 0,
    elapsedMs: 0,
    detail: 'Starting Cesium runtime',
  };
  const elapsedMs = app.launchStartedAt ? Date.now() - app.launchStartedAt : ls.elapsedMs || 0;
  const etaSnap = launchEta.snapshot();
  const hasTotal = ls.phase === 'pipelines' && ls.total > 0;
  const rawFrac = hasTotal ? Math.min(1, Math.max(0, ls.done / ls.total)) : 0;
  const frac = hasTotal ? (ls.done >= ls.total ? 0.995 : rawFrac) : 0;
  const pct = hasTotal ? (ls.done >= ls.total ? 99 : Math.min(99, Math.floor(rawFrac * 100))) : 0;
  const phaseLabel = app.stoppingGame
    ? 'Stopping launch'
    : LAUNCH_PHASE_LABEL[ls.phase] || 'Starting game';

  let countText = '';
  if (ls.phase === 'pipelines' && ls.total > 0) {
    countText = `${formatCount(ls.done)} of ${formatCount(ls.total)} pipelines`;
  } else if (ls.phase === 'pipelines' && ls.done > 0) {
    countText = `${formatCount(ls.done)} pipelines`;
  }

  let detailText = ls.detail || '';
  if (ls.phase === 'pipelines' && (ls.loaded > 0 || ls.new > 0 || ls.skipped > 0)) {
    const parts = [];
    if (ls.loaded > 0) parts.push(`${formatCount(ls.loaded)} cached`);
    if (ls.skipped > 0) parts.push(`${formatCount(ls.skipped)} ready`);
    if (ls.new > 0) parts.push(`${formatCount(ls.new)} new`);
    detailText = parts.join(' · ');
  }

  const etaText = app.stoppingGame || !hasTotal ? '' : etaSnap.text;
  const etaCompact = app.stoppingGame || !hasTotal ? '' : etaSnap.compactText;
  return { ls, elapsedMs, hasTotal, frac, pct, phaseLabel, detailText, countText, etaText, etaCompact };
}

function paintSidebarStatus() {
  const st = app.state;
  if (st?.running) {
    if (isLaunchingWarmup()) {
      const { hasTotal, frac, pct, etaCompact } = launchProgressNumbers();
      sidebarStatus.hidden = false;
      sidebarStatus.className = 'sidebar__status sidebar__status--prep';
      sidebarStatus.title = 'View launch progress';
      setChildren(
        sidebarStatus,
        h(
          'span',
          { class: 'sidebar__status-row' },
          h('span', { class: 'sidebar__status-main' }, 'Launching'),
          hasTotal ? h('span', { class: 'num' }, `${pct}%`) : null,
        ),
        etaCompact ? h('span', { class: 'sidebar__status-sub num' }, `${etaCompact} left`) : null,
        h(
          'span',
          { class: `sidebar__mini-bar${hasTotal ? '' : ' sidebar__mini-bar--indeterminate'}` },
          h('span', {
            class: 'sidebar__mini-fill',
            style: hasTotal ? { transform: `scaleX(${frac})` } : null,
          }),
        ),
      );
      return;
    }
    sidebarStatus.hidden = false;
    sidebarStatus.className = 'sidebar__status';
    sidebarStatus.title = 'Return to Play';
    setChildren(
      sidebarStatus,
      h(
        'span',
        { class: 'sidebar__status-row' },
        h('span', { class: 'sidebar__status-main' }, st.running.safeMode ? 'Safe mode active' : 'Game running'),
      ),
    );
  } else if (isPreparing()) {
    const { hasTotal, frac, pct, etaCompact } = progressNumbers();
    sidebarStatus.hidden = false;
    sidebarStatus.className = 'sidebar__status sidebar__status--prep';
    sidebarStatus.title = 'View shader setup progress';
    setChildren(
      sidebarStatus,
      h(
        'span',
        { class: 'sidebar__status-row' },
        h('span', { class: 'sidebar__status-main' }, 'Preparing'),
        hasTotal ? h('span', { class: 'num' }, `${pct}%`) : null,
      ),
      etaCompact ? h('span', { class: 'sidebar__status-sub num' }, `${etaCompact} left`) : null,
      h(
        'span',
        { class: `sidebar__mini-bar${hasTotal ? '' : ' sidebar__mini-bar--indeterminate'}` },
        h('span', {
          class: 'sidebar__mini-fill',
          style: hasTotal ? { transform: `scaleX(${frac})` } : null,
        }),
      ),
    );
  } else {
    sidebarStatus.hidden = true;
    sidebarStatus.className = 'sidebar__status';
    setChildren(sidebarStatus);
  }
}

function paintSidebar() {
  const st = app.state;
  sidebar.hidden = Boolean(st?.firstRun);

  const suggestedCount = (app.tools || []).filter((t) => t.suggested).length;
  const activeMods = st?.modsSummary?.enabled ? Number(st.modsSummary.activeCount || 0) : 0;
  const navMeta = {
    play: { label: 'Play', icon: icons.home, badge: 0, neutral: false },
    mods: { label: 'Mods', icon: icons.mods, badge: activeMods, neutral: true },
    settings: { label: 'Settings', icon: icons.sliders, badge: 0, neutral: false },
    tools: { label: 'Tools', icon: icons.wrench, badge: suggestedCount, neutral: false },
  };

  navButtons.forEach((btn) => {
    const id = btn.dataset.view;
    const item = navMeta[id];
    if (!item) return;
    const active = id === app.view;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
    setChildren(
      btn,
      svg(item.icon),
      h('span', { class: 'nav__label' }, item.label),
      item.badge > 0
        ? h(
            'span',
            {
              class: `nav__badge${item.neutral ? ' nav__badge--neutral' : ''}`,
              title: item.neutral
                ? `${item.badge} active mod${item.badge === 1 ? '' : 's'}`
                : `${item.badge} recommended fix${item.badge === 1 ? '' : 'es'}`,
            },
            String(item.badge),
          )
        : null,
    );
  });

  paintSidebarStatus();

  if (st) {
    const commit = shortCommit(st.build);
    setChildren(
      sidebarBuild,
      h('span', {}, buildName(st.build)),
      commit ? h('span', { class: 'sidebar__commit' }, commit) : null,
    );
  }
}

// --------------------------------------------------------- shader cache

function shaderState() {
  return (
    app.state?.shaderCache || {
      status: 'ready',
      code: 'ready',
      reason: null,
      shaderCount: 0,
      liftedCount: 0,
      fallbackCount: 0,
      fallbacks: [],
      cacheBytes: 0,
      freeBytes: 0,
      neededBytes: 512 * 1024 * 1024,
      lifterVersion: 1,
      updatedAt: null,
      gpuDriver: null,
      dxrSupported: true,
      canPrepare: true,
      canPlay: true,
    }
  );
}

function isPreparing() {
  return app.preparing || app.state?.shaderCache?.status === 'preparing';
}

function formatCount(n) {
  return Number(n || 0).toLocaleString();
}

function friendlyCacheDetail(sc) {
  if (sc.cacheBytes > 0) return bytes(sc.cacheBytes);
  if (sc.shaderCount > 0) return `${formatCount(sc.shaderCount)} shaders`;
  return '';
}

function cacheDetailTooltip(sc) {
  const parts = [];
  if (sc.shaderCount > 0) parts.push(`${formatCount(sc.shaderCount)} shaders`);
  if (sc.liftedCount > 0) parts.push(`${formatCount(sc.liftedCount)} ray-traced`);
  if (sc.pipelinesWarm) parts.push('graphics pipelines cached');
  else if (sc.shaderCount > 0) parts.push('pipelines finish on first launch');
  if (sc.cacheBytes > 0) parts.push(bytes(sc.cacheBytes));
  return parts.join(', ');
}

async function startPrepare({ repair = false, autoPlay = false } = {}) {
  if (isPreparing() || app.starting || app.state?.running) return;
  app.preparing = true;
  app.cancelling = false;
  app.autoPlayAfterPrep = Boolean(autoPlay);
  app.prepStartedAt = Date.now();
  prepEta.reset();
  app.prepProgress = {
    phase: 'scanning',
    done: 0,
    total: 0,
    lifted: 0,
    fallbacks: 0,
    elapsedMs: 0,
    current: 'Scanning game archives',
  };
  prepEta.update({ phase: 'scanning', done: 0, total: 0 });
  render({ animate: false });
  try {
    await call('shaders_prepare', { repair });
  } catch {
    app.preparing = false;
    app.cancelling = false;
    app.autoPlayAfterPrep = false;
    app.prepProgress = null;
    prepEta.reset();
    app.state = await invoke('launcher_state').catch(() => app.state);
    render({ animate: false });
  }
}

async function cancelPrepare() {
  if (!isPreparing() || app.cancelling) return;
  app.cancelling = true;
  app.autoPlayAfterPrep = false;
  updateProgressElements();
  try {
    await call('shaders_cancel');
  } catch {
    app.cancelling = false;
    updateProgressElements();
  }
}

async function recheckEnvironment() {
  app.state = await call('launcher_state', { refresh: true });
  render({ animate: false });
  if (app.state.shaderCache?.status === 'ready') {
    toast('Everything looks ready.');
  } else if (app.state.shaderCache?.status === 'cold') {
    toast('Ready to prepare shaders.');
  }
}

function cpuLimitValue() {
  return byId('shader_cpu_limit')?.effective || 'full';
}

function cpuLimitThreads(mode) {
  const total = Math.max(1, Number(app.state?.hardware?.cpu?.threads || 0));
  if (mode === 'low') return Math.max(1, Math.floor(total / 4));
  if (mode === 'balanced') return Math.max(1, Math.ceil(total / 2));
  return total;
}

function cpuLimitHint(mode) {
  const total = Number(app.state?.hardware?.cpu?.threads || 0);
  if (!total) {
    if (mode === 'low') return 'Low priority';
    if (mode === 'balanced') return 'Half threads';
    return 'All threads';
  }
  const used = cpuLimitThreads(mode);
  if (mode === 'full') return `All ${total} threads`;
  if (mode === 'low') return `${used} of ${total} threads, low priority`;
  return `${used} of ${total} threads`;
}

async function setShaderCpuLimit(mode) {
  if (mode === cpuLimitValue()) return;
  const def = byId('shader_cpu_limit');
  const value = def && mode === def.autoValue ? 'auto' : mode;
  try {
    app.state = await call('settings_set', { id: 'shader_cpu_limit', value });
    if (isPreparing()) {
      prepEta.onRateChange();
      updateProgressElements();
    } else if (isLaunchingWarmup()) {
      launchEta.onRateChange();
      updateLaunchProgressElements();
    } else {
      const hintEl = document.querySelector('[data-cpu-hint]');
      if (hintEl) hintEl.textContent = cpuLimitHint(cpuLimitValue());
    }
  } catch {
    render({ animate: false });
  }
}

function cpuLimitControl() {
  const mode = cpuLimitValue();
  return h(
    'div',
    { class: 'cpu-limit' },
    h('span', { class: 'cpu-limit__label' }, 'CPU usage'),
    segmented(
      [
        { value: 'full', label: 'Full', title: 'Uses all CPU threads for the fastest finish' },
        { value: 'balanced', label: 'Balanced', title: 'Uses half your CPU threads at lower priority so browsing stays smooth' },
        { value: 'low', label: 'Low', title: 'Uses a quarter of your CPU threads at low priority to keep your PC responsive' },
      ],
      mode,
      (nextMode) => setShaderCpuLimit(nextMode),
      { label: 'Shader setup CPU usage' },
    ),
    h('span', { class: 'cpu-limit__hint num', 'data-cpu-hint': '1' }, cpuLimitHint(mode)),
  );
}

function progressNumbers() {
  const p = app.prepProgress || {
    phase: 'scanning',
    done: 0,
    total: 0,
    lifted: 0,
    fallbacks: 0,
    elapsedMs: 0,
    current: '',
  };
  const elapsedMs = app.prepStartedAt ? Date.now() - app.prepStartedAt : p.elapsedMs || 0;
  const etaSnap = prepEta.snapshot();
  const isFinal = p.phase === 'finalizing' || p.phase === 'done';
  const hasTotal = isFinal ? p.total > 0 : etaSnap.isDeterminate && p.total > 0;
  const rawFrac = hasTotal ? Math.min(1, Math.max(0, p.done / p.total)) : 0;

  let frac = 0;
  let pct = 0;
  if (isFinal) {
    frac = 1;
    pct = 100;
  } else if (hasTotal) {
    // Never show 100% while files are still scanning or shaders are still compiling.
    frac = p.done >= p.total ? 0.995 : rawFrac;
    pct = p.done >= p.total ? 99 : Math.min(99, Math.floor(rawFrac * 100));
  }

  const phaseLabel = app.cancelling ? 'Stopping and cleaning up' : PREP_PHASE_LABEL[p.phase] || 'Preparing shaders';
  let countText = '';
  if (p.phase === 'scanning') {
    countText = hasTotal ? `${formatCount(p.done)} of ${formatCount(p.total)} files` : '';
  } else if (p.phase === 'compilingPipelines') {
    countText = hasTotal
      ? `${formatCount(p.done)} of ${formatCount(p.total)} pipelines`
      : p.done > 0
        ? `${formatCount(p.done)} pipelines`
        : '';
  } else if (p.phase === 'translating') {
    countText = hasTotal
      ? `${formatCount(p.done)} of ${formatCount(p.total)} shaders`
      : p.done > 0
        ? `${formatCount(p.done)} shaders`
        : '';
  } else if (p.done > 0) {
    countText = `${formatCount(p.done)} shaders`;
  }

  const currentText = p.current && p.current !== phaseLabel ? p.current : '';
  const etaText = app.cancelling || isFinal ? '' : etaSnap.text;
  const etaCompact = app.cancelling || isFinal ? '' : etaSnap.compactText;
  return { p, elapsedMs, hasTotal, frac, pct, phaseLabel, currentText, countText, etaText, etaCompact };
}

function updateProgressElements() {
  paintSidebarStatus();
  const host = document.getElementById('shader-progress-live');
  if (!host) return;
  const { elapsedMs, hasTotal, frac, pct, phaseLabel, currentText, countText, etaText } = progressNumbers();
  const phaseEl = host.querySelector('[data-prep="phase"]');
  const pctEl = host.querySelector('[data-prep="pct"]');
  const etaEl = host.querySelector('[data-prep="eta"]');
  const elapsedEl = host.querySelector('[data-prep="elapsed"]');
  const barEl = host.querySelector('[data-prep="bar"]');
  const fillEl = host.querySelector('[data-prep="fill"]');
  const currentEl = host.querySelector('[data-prep="current"]');
  const countsEl = host.querySelector('[data-prep="counts"]');
  const cpuHintEl = host.querySelector('[data-cpu-hint]');
  const cancelBtn = document.getElementById('shader-cancel-btn');

  if (phaseEl) phaseEl.textContent = phaseLabel;
  if (pctEl) pctEl.textContent = hasTotal ? `${pct}%` : '';
  if (etaEl) etaEl.textContent = etaText;
  if (elapsedEl) elapsedEl.textContent = elapsed(elapsedMs);
  if (barEl && fillEl) {
    barEl.classList.toggle('shader-bar--indeterminate', !hasTotal);
    barEl.setAttribute('aria-valuenow', String(hasTotal ? pct : 0));
    fillEl.style.transform = hasTotal ? `scaleX(${frac})` : '';
  }
  if (currentEl) {
    currentEl.textContent = currentText;
    currentEl.title = currentText;
  }
  if (countsEl) countsEl.textContent = countText;
  if (cpuHintEl) cpuHintEl.textContent = cpuLimitHint(cpuLimitValue());
  if (cancelBtn) {
    cancelBtn.disabled = app.cancelling;
    cancelBtn.textContent = app.cancelling ? 'Stopping...' : 'Cancel';
  }
}

function shaderProgressBlock({ showAutoPlay = true } = {}) {
  const { elapsedMs, hasTotal, frac, pct, phaseLabel, currentText, countText, etaText } = progressNumbers();
  return h(
    'div',
    { class: 'shader-progress', id: 'shader-progress-live', 'aria-live': 'polite' },
    h(
      'div',
      { class: 'shader-progress__head' },
      h('span', { class: 'shader-progress__phase', 'data-prep': 'phase' }, phaseLabel),
      h(
        'span',
        { class: 'shader-progress__stats' },
        h('span', { class: 'shader-progress__pct', 'data-prep': 'pct' }, hasTotal ? `${pct}%` : ''),
        h('span', { class: 'shader-progress__eta', 'data-prep': 'eta' }, etaText),
        h('span', { class: 'shader-progress__elapsed', 'data-prep': 'elapsed', title: 'Elapsed time' }, elapsed(elapsedMs)),
      ),
    ),
    h(
      'div',
      {
        class: `shader-bar${hasTotal ? '' : ' shader-bar--indeterminate'}`,
        'data-prep': 'bar',
        role: 'progressbar',
        'aria-label': 'Shader preparation progress',
        'aria-valuemin': '0',
        'aria-valuemax': '100',
        'aria-valuenow': String(hasTotal ? pct : 0),
      },
      h('div', {
        class: 'shader-bar__fill',
        'data-prep': 'fill',
        style: hasTotal ? { transform: `scaleX(${frac})` } : null,
      }),
    ),
    h(
      'div',
      { class: 'shader-progress__foot' },
      h('span', { class: 'shader-progress__current mono', 'data-prep': 'current', title: currentText }, currentText),
      h('span', { class: 'num', 'data-prep': 'counts' }, countText),
    ),
    h(
      'div',
      { class: 'shader-progress__controls' },
      cpuLimitControl(),
      showAutoPlay
        ? h(
            'label',
            { class: 'check' },
            h('input', {
              type: 'checkbox',
              checked: app.autoPlayAfterPrep || null,
              onchange: (e) => {
                app.autoPlayAfterPrep = e.target.checked;
              },
            }),
            'Start game when ready',
          )
        : null,
    ),
  );
}

listen('shaders://progress', (progress) => {
  app.preparing = true;
  app.prepProgress = progress;
  if (!app.prepStartedAt) {
    app.prepStartedAt = Date.now() - Math.max(0, Number(progress?.elapsedMs || 0));
  }
  prepEta.update({
    phase: progress?.phase,
    done: progress?.done,
    total: progress?.total,
  });
  if (document.getElementById('shader-progress-live')) {
    updateProgressElements();
  } else {
    render({ animate: false });
  }
});

listen('shaders://finished', async (res) => {
  const shouldAutoPlay = app.autoPlayAfterPrep && Boolean(res?.ok) && !res?.cancelled;
  app.preparing = false;
  app.cancelling = false;
  app.autoPlayAfterPrep = false;
  app.prepProgress = null;
  app.prepStartedAt = 0;
  prepEta.reset();

  if (res?.state && app.state) {
    app.state = { ...app.state, shaderCache: res.state };
  }
  const fresh = await invoke('launcher_state').catch(() => null);
  if (fresh) app.state = fresh;

  if (res?.cancelled) {
    toast('Shader setup stopped. Partial files were cleaned up.');
  } else if (res?.ok) {
    if (res.fallbackCount > 0) {
      toast(
        `Shaders ready (${res.fallbackCount} using backup mode).`,
        { warn: true, timeout: 6000 },
      );
    } else if (!shouldAutoPlay) {
      toast('Shaders are ready.');
    }
  } else if (res?.error?.message) {
    toast(res.error.message, { error: true, timeout: 6500 });
  }

  loadTools();
  render({ animate: false });

  if (shouldAutoPlay && !app.state?.running) {
    if (app.state?.firstRun) {
      await finishFirstRun('play');
    }
    play(false);
  }
});

// --------------------------------------------------------- optional DLSS

function dlssState() {
  return app.state?.dlss || null;
}

function isDownloadingDlss() {
  return Boolean(app.dlssDownloading || app.state?.dlss?.downloading);
}

function dlssProgressNumbers() {
  const dlss = dlssState();
  const p = app.dlssProgress;
  const total = Number(p?.totalBytes || dlss?.downloadBytes || 0);
  const done = Math.min(Number(p?.doneBytes || 0), total || Number.MAX_SAFE_INTEGER);
  const hasTotal = total > 0;
  const frac = hasTotal ? Math.max(0, Math.min(1, done / total)) : 0;
  const pct = hasTotal ? Math.round(frac * 100) : 0;
  const fileLabel = app.dlssCancelling
    ? 'Stopping download...'
    : p?.file
      ? p.fileCount > 1
        ? `Downloading ${p.file} (${p.fileIndex} of ${p.fileCount})`
        : `Downloading ${p.file}`
      : 'Connecting to github.com/NVIDIA/DLSS...';
  const bytesLabel = hasTotal ? `${bytes(done)} / ${bytes(total)}` : '';
  return { hasTotal, frac, pct, fileLabel, bytesLabel };
}

function updateDlssProgressElements() {
  const host = document.getElementById('dlss-progress-live');
  if (!host) return;
  const { hasTotal, frac, pct, fileLabel, bytesLabel } = dlssProgressNumbers();
  const fileEl = host.querySelector('[data-dlss="file"]');
  const pctEl = host.querySelector('[data-dlss="pct"]');
  const bytesEl = host.querySelector('[data-dlss="bytes"]');
  const barEl = host.querySelector('[data-dlss="bar"]');
  const fillEl = host.querySelector('[data-dlss="fill"]');
  const cancelBtn = document.getElementById('dlss-cancel-btn');

  if (fileEl) fileEl.textContent = fileLabel;
  if (pctEl) pctEl.textContent = hasTotal ? `${pct}%` : '';
  if (bytesEl) bytesEl.textContent = bytesLabel;
  if (barEl && fillEl) {
    barEl.classList.toggle('shader-bar--indeterminate', !hasTotal);
    barEl.setAttribute('aria-valuenow', String(hasTotal ? pct : 0));
    fillEl.style.transform = hasTotal ? `scaleX(${frac})` : '';
  }
  if (cancelBtn) {
    cancelBtn.disabled = app.dlssCancelling;
    cancelBtn.textContent = app.dlssCancelling ? 'Stopping...' : 'Cancel';
  }
}

async function startDlssDownload() {
  if (isDownloadingDlss()) return;
  app.dlssError = null;
  app.dlssDownloading = true;
  app.dlssCancelling = false;
  app.dlssProgress = null;
  render({ animate: false });
  try {
    await invoke('dlss_download');
  } catch (e) {
    app.dlssDownloading = false;
    app.dlssCancelling = false;
    app.dlssProgress = null;
    app.dlssError = String(e);
    toast(app.dlssError, { error: true, timeout: 6500 });
    render({ animate: false });
  }
}

async function cancelDlssDownload() {
  if (!isDownloadingDlss() || app.dlssCancelling) return;
  app.dlssCancelling = true;
  updateDlssProgressElements();
  await invoke('dlss_cancel').catch(() => false);
}

async function importDlssFolder() {
  if (isDownloadingDlss()) return;
  const dir = await invoke('pick_folder', { start: '' });
  if (!dir) return;
  try {
    const next = await invoke('dlss_import_dir', { dir });
    app.state = next;
    app.dlssError = null;
    if (next?.dlss?.ready) {
      app.dlssDismissed = false;
      toast('NVIDIA DLSS files imported and ready.');
    } else {
      toast('Imported DLSS file into bin\\dlss.');
    }
  } catch (e) {
    app.dlssError = String(e);
    toast(app.dlssError, { error: true, timeout: 6500 });
  }
  render({ animate: false });
}

listen('dlss://progress', (progress) => {
  app.dlssDownloading = true;
  app.dlssProgress = progress;
  if (document.getElementById('dlss-progress-live')) {
    updateDlssProgressElements();
  } else {
    render({ animate: false });
  }
});

listen('dlss://finished', async (res) => {
  app.dlssDownloading = false;
  app.dlssCancelling = false;
  app.dlssProgress = null;

  if (res?.state && app.state) {
    app.state = { ...app.state, dlss: res.state };
  }
  const fresh = await invoke('launcher_state').catch(() => null);
  if (fresh) app.state = fresh;

  if (res?.cancelled) {
    app.dlssError = null;
    toast('DLSS download cancelled.');
  } else if (res?.ok) {
    app.dlssError = null;
    app.dlssDismissed = false;
    toast('NVIDIA DLSS installed. Ready for your next launch.');
  } else {
    app.dlssError = res?.error?.message || 'Could not download NVIDIA DLSS.';
    toast(app.dlssError, { error: true, timeout: 6500 });
  }
  render({ animate: false });
});

// ---------------------------------------------------------------- play

function updateLaunchProgressElements() {
  paintSidebarStatus();
  const host = document.getElementById('launch-progress-live');
  if (!host) return;
  const { elapsedMs, hasTotal, frac, pct, phaseLabel, detailText, countText, etaText } = launchProgressNumbers();
  const titleEl = document.getElementById('launch-hero-title');
  const phaseEl = host.querySelector('[data-launch="phase"]');
  const pctEl = host.querySelector('[data-launch="pct"]');
  const etaEl = host.querySelector('[data-launch="eta"]');
  const elapsedEl = host.querySelector('[data-launch="elapsed"]');
  const barEl = host.querySelector('[data-launch="bar"]');
  const fillEl = host.querySelector('[data-launch="fill"]');
  const detailEl = host.querySelector('[data-launch="detail"]');
  const countsEl = host.querySelector('[data-launch="counts"]');
  const cpuHintEl = host.querySelector('[data-cpu-hint]');
  const stopBtn = document.getElementById('launch-stop-btn');

  if (titleEl) titleEl.textContent = phaseLabel;
  if (phaseEl) phaseEl.textContent = phaseLabel;
  if (pctEl) pctEl.textContent = hasTotal ? `${pct}%` : '';
  if (etaEl) etaEl.textContent = etaText;
  if (elapsedEl) elapsedEl.textContent = elapsed(elapsedMs);
  if (barEl && fillEl) {
    barEl.classList.toggle('shader-bar--indeterminate', !hasTotal);
    barEl.setAttribute('aria-valuenow', String(hasTotal ? pct : 0));
    fillEl.style.transform = hasTotal ? `scaleX(${frac})` : '';
  }
  if (detailEl) {
    detailEl.textContent = detailText;
    detailEl.title = detailText;
  }
  if (countsEl) countsEl.textContent = countText;
  if (cpuHintEl) cpuHintEl.textContent = cpuLimitHint(cpuLimitValue());
  if (stopBtn) {
    stopBtn.disabled = app.stoppingGame;
    stopBtn.textContent = app.stoppingGame ? 'Stopping...' : 'Cancel';
  }
}

function launchProgressBlock() {
  const { elapsedMs, hasTotal, frac, pct, phaseLabel, detailText, countText, etaText } = launchProgressNumbers();
  return h(
    'div',
    { class: 'shader-progress', id: 'launch-progress-live', 'aria-live': 'polite' },
    h(
      'div',
      { class: 'shader-progress__head' },
      h('span', { class: 'shader-progress__phase', 'data-launch': 'phase' }, phaseLabel),
      h(
        'span',
        { class: 'shader-progress__stats' },
        h('span', { class: 'shader-progress__pct', 'data-launch': 'pct' }, hasTotal ? `${pct}%` : ''),
        h('span', { class: 'shader-progress__eta', 'data-launch': 'eta' }, etaText),
        h('span', { class: 'shader-progress__elapsed', 'data-launch': 'elapsed', title: 'Elapsed time' }, elapsed(elapsedMs)),
      ),
    ),
    h(
      'div',
      {
        class: `shader-bar${hasTotal ? '' : ' shader-bar--indeterminate'}`,
        'data-launch': 'bar',
        role: 'progressbar',
        'aria-label': 'Game launch progress',
        'aria-valuemin': '0',
        'aria-valuemax': '100',
        'aria-valuenow': String(hasTotal ? pct : 0),
      },
      h('div', {
        class: 'shader-bar__fill',
        'data-launch': 'fill',
        style: hasTotal ? { transform: `scaleX(${frac})` } : null,
      }),
    ),
    h(
      'div',
      { class: 'shader-progress__foot' },
      h('span', { class: 'shader-progress__current mono', 'data-launch': 'detail', title: detailText }, detailText),
      h('span', { class: 'num', 'data-launch': 'counts' }, countText),
    ),
    h(
      'div',
      { class: 'shader-progress__controls' },
      cpuLimitControl(),
    ),
  );
}

async function stopLaunchingGame() {
  if (app.stoppingGame || !app.state?.running) return;
  app.stoppingGame = true;
  updateLaunchProgressElements();
  try {
    await call('game_stop');
  } catch {
    app.stoppingGame = false;
    updateLaunchProgressElements();
  }
}

async function play(safeMode) {
  if (app.starting || isPreparing() || app.state?.running) return;
  app.starting = true;
  app.stoppingGame = false;
  app.launchStatus = null;
  app.launchStartedAt = Date.now();
  launchEta.reset();
  render({ animate: false });
  try {
    const run = await call('play', { opts: { safeMode } });
    app.dismissedExitKey = null;
    if (run?.status) {
      app.launchStatus = run.status;
    }
    app.state = await invoke('launcher_state');
    if (app.state?.running?.status && !app.launchStatus) {
      app.launchStatus = app.state.running.status;
    }
  } catch {
    app.launchStatus = null;
    app.launchStartedAt = 0;
  } finally {
    app.starting = false;
    render({ animate: false });
  }
}

listen('game://status', (status) => {
  const prevPhase = app.launchStatus?.phase || app.state?.running?.status?.phase || null;
  app.launchStatus = status;
  if (!app.launchStartedAt) {
    app.launchStartedAt = Date.now() - Math.max(0, Number(status?.elapsedMs || 0));
  }
  if (app.state?.running && app.state.running.pid === status.pid) {
    app.state = {
      ...app.state,
      running: { ...app.state.running, status },
    };
  }
  launchEta.update({
    phase: status?.phase,
    done: status?.done,
    total: status?.total,
  });
  if (status?.phase === 'ready' || prevPhase === 'ready' || !document.getElementById('launch-progress-live')) {
    render({ animate: false });
  } else {
    updateLaunchProgressElements();
  }
});

listen('game://exited', async (exit) => {
  app.stoppingGame = false;
  app.launchStatus = null;
  app.launchStartedAt = 0;
  launchEta.reset();
  app.state = await invoke('launcher_state');
  if (!exit.crashed) {
    toast(`Game closed after ${duration(exit.durationSecs)}.`);
  } else if (app.view !== 'play') {
    go('play');
  }
  render({ animate: false });
});

function crashBanner(exit) {
  const hex = (exit.codeText || '').split(' ')[0];
  let title = exit.safeMode ? 'Safe mode closed unexpectedly' : 'The game closed unexpectedly';
  let detail = `Ran for ${duration(exit.durationSecs)}. Safe mode starts windowed with default settings so you can test if a setting or mod caused it.`;
  const actions = [];
  const zip = h('button', { class: 'btn btn--sm', type: 'button', onclick: (e) => runTool('zip_logs', e.currentTarget) }, 'Save bug report');
  const log = h('button', { class: 'btn btn--quiet btn--sm', type: 'button', onclick: () => call('reveal', { path: exit.logPath }) }, 'Open log');

  if (exit.code === 78) {
    title = 'Graphics card not supported';
    detail = 'This graphics card does not support mesh shaders or ray tracing required by the game.';
    actions.push(log);
  } else if (hex === '0xC0000135') {
    title = 'Missing Microsoft C++ runtime';
    detail = 'Windows needs the Visual C++ x64 runtime before this game can open.';
    actions.push(h('button', { class: 'btn btn--primary btn--sm', type: 'button', onclick: (e) => runTool('vcredist', e.currentTarget) }, 'Download runtime'), log);
  } else if (hex === '0x887A0005' || hex === '0x887A0006') {
    title = 'Graphics driver stopped responding';
    detail = 'Increasing NVIDIA shader memory usually fixes this crash.';
    const hasNvFix = (app.tools || []).some((t) => t.id === 'nv_heap' && !t.disabledReason);
    actions.push(
      hasNvFix
        ? h('button', { class: 'btn btn--primary btn--sm', type: 'button', onclick: (e) => runTool('nv_heap', e.currentTarget) }, svg(icons.shield), 'Fix NVIDIA memory')
        : h('button', { class: 'btn btn--primary btn--sm', type: 'button', onclick: () => go('tools') }, 'Open fixes'),
      zip,
      log,
    );
  } else if (exit.safeMode) {
    detail = `Safe mode ran for ${duration(exit.durationSecs)}. Save a bug report to share logs and settings.`;
    actions.push(zip, log);
  } else {
    const activeMods = app.state?.modsSummary?.enabled ? Number(app.state.modsSummary.activeCount || 0) : 0;
    if (activeMods > 0) {
      detail = `Ran for ${duration(exit.durationSecs)} with ${activeMods} active mod${activeMods === 1 ? '' : 's'}. Try safe mode or pause your mods to isolate the crash.`;
      actions.push(
        h('button', { class: 'btn btn--primary btn--sm', type: 'button', onclick: () => play(true) }, 'Start in safe mode'),
        h('button', { class: 'btn btn--sm', type: 'button', onclick: () => go('mods') }, 'Manage mods'),
        zip,
        log,
      );
    } else {
      actions.push(h('button', { class: 'btn btn--primary btn--sm', type: 'button', onclick: () => play(true) }, 'Start in safe mode'), zip, log);
    }
  }

  return h(
    'div',
    { class: 'banner banner--danger', role: 'alert' },
    h(
      'div',
      { class: 'banner__top' },
      h(
        'div',
        { class: 'banner__left' },
        h('span', { class: 'banner__icon' }, svg(icons.alert)),
        h(
          'div',
          { class: 'banner__text' },
          h('span', { class: 'banner__title' }, title),
          h('span', { class: 'banner__detail' }, detail),
          exit.codeText ? h('span', { class: 'banner__code mono' }, `Exit code: ${exit.codeText}`) : null,
        ),
      ),
      h(
        'div',
        { class: 'banner__actions' },
        actions,
        h(
          'button',
          {
            class: 'btn btn--quiet btn--sm',
            type: 'button',
            onclick: () => {
              app.dismissedExitKey = exitKey(exit);
              render({ animate: false });
            },
          },
          'Dismiss',
        ),
      ),
    ),
  );
}

function degradedBanner(sc) {
  const hasHashes = Array.isArray(sc.fallbacks) && sc.fallbacks.length > 0;
  const title =
    sc.fallbackCount === 1
      ? '1 shader is using backup mode'
      : `${formatCount(sc.fallbackCount)} shaders are using backup mode`;

  return h(
    'div',
    { class: 'banner banner--warn', role: 'status' },
    h(
      'div',
      { class: 'banner__top' },
      h(
        'div',
        { class: 'banner__left' },
        h('span', { class: 'banner__icon' }, svg(icons.alert)),
        h(
          'div',
          { class: 'banner__text' },
          h('span', { class: 'banner__title' }, title),
          h(
            'span',
            { class: 'banner__detail' },
            'You can still play normally. If lighting looks strange, rebuild the cache or save a bug report.',
          ),
        ),
      ),
      h(
        'div',
        { class: 'banner__actions' },
        hasHashes
          ? h(
              'button',
              {
                class: 'btn btn--quiet btn--sm',
                type: 'button',
                onclick: () => {
                  app.showFallbacks = !app.showFallbacks;
                  render({ animate: false });
                },
              },
              app.showFallbacks ? 'Hide details' : 'Details',
            )
          : null,
        h(
          'button',
          { class: 'btn btn--sm', type: 'button', onclick: (e) => runTool('zip_logs', e.currentTarget) },
          'Save bug report',
        ),
        sc.canPrepare
          ? h(
              'button',
              { class: 'btn btn--sm', type: 'button', onclick: () => startPrepare({ repair: true }) },
              'Rebuild cache',
            )
          : null,
      ),
    ),
    hasHashes && app.showFallbacks
      ? h(
          'div',
          { class: 'fallback-hashes' },
          sc.fallbacks.map((hash) => h('span', { class: 'fallback-hash' }, hash)),
        )
      : null,
  );
}

async function runDiagnosticAction(actionId, button) {
  if (!actionId) return;
  if (actionId.startsWith('tool:')) {
    const toolId = actionId.slice(5);
    return runTool(toolId, button);
  }
  if (actionId.startsWith('setting:')) {
    const [, id, value] = actionId.split(':');
    if (!id || value == null) return;
    try {
      app.state = await call('settings_set', { id, value });
      render({ animate: false });
      toast('Setting updated.');
    } catch {
      /* error toast shown */
    }
    return;
  }
  if (actionId === 'view:settings') return go('settings');
  if (actionId === 'view:mods') return go('mods');
  if (actionId === 'view:tools') return go('tools');
}

function diagnosticCard(diag) {
  const tone = diag.severity === 'error' ? 'error' : diag.severity === 'info' ? 'info' : 'warn';
  const hasGuide = Array.isArray(diag.steps) && diag.steps.length > 0;
  const expanded = app.expandedGuides.has(diag.code);
  const nvTool = diag.actionId === 'tool:nv_heap' ? (app.tools || []).find((t) => t.id === 'nv_heap') : null;

  const actions = [];
  if (hasGuide) {
    actions.push(
      h(
        'button',
        {
          class: 'btn btn--sm',
          type: 'button',
          'aria-expanded': String(expanded),
          onclick: () => {
            if (expanded) app.expandedGuides.delete(diag.code);
            else app.expandedGuides.add(diag.code);
            render({ animate: false });
          },
        },
        expanded ? 'Hide steps' : 'How to fix',
      ),
    );
  }
  if (diag.actionId && diag.actionLabel) {
    const isAdminTool = diag.actionId === 'tool:nv_heap';
    const disabled = isAdminTool && nvTool?.disabledReason ? true : null;
    actions.push(
      h(
        'button',
        {
          class: `btn btn--sm${diag.severity !== 'info' ? ' btn--primary' : ''}`,
          type: 'button',
          disabled,
          title: disabled ? nvTool.disabledReason : null,
          onclick: (e) => runDiagnosticAction(diag.actionId, e.currentTarget),
        },
        isAdminTool ? svg(icons.shield) : null,
        diag.actionLabel,
      ),
    );
  }

  const artMarkup = illustrationForDiagnostic(diag.code);

  return h(
    'div',
    { class: `diag-card diag-card--${tone}`, role: diag.severity === 'error' ? 'alert' : 'status' },
    h(
      'div',
      { class: 'diag-card__top' },
      h(
        'div',
        { class: 'diag-card__left' },
        h('div', { class: 'diag-card__art', html: artMarkup }),
        h(
          'div',
          { class: 'diag-card__text' },
          h(
            'div',
            { class: 'diag-card__title-row' },
            h('span', { class: 'diag-card__title' }, diag.title),
            diag.severity === 'error' ? h('span', { class: 'pill pill--danger' }, 'Action needed') : null,
          ),
          h('span', { class: 'diag-card__detail' }, diag.message),
        ),
      ),
      actions.length ? h('div', { class: 'diag-card__actions' }, actions) : null,
    ),
    hasGuide && expanded
      ? h(
          'div',
          { class: 'diag-guide' },
          diag.guideTitle ? h('span', { class: 'diag-guide__head' }, diag.guideTitle) : null,
          h(
            'ol',
            { class: 'diag-steps' },
            diag.steps.map((step) => h('li', {}, step)),
          ),
        )
      : null,
  );
}

function diagnosticsSection(st) {
  const list =
    Array.isArray(st.diagnostics) && st.diagnostics.length
      ? st.diagnostics
      : (st.notes || []).map((n) => ({
          code: n.code,
          severity: n.code === 'gpu_unsupported' ? 'error' : 'warn',
          title:
            n.code === 'nv_heap'
              ? 'Recommended fix for NVIDIA graphics'
              : n.code === 'low_ram'
                ? 'System memory is tight'
                : n.code === 'gpu_unsupported'
                  ? 'Graphics card compatibility notice'
                  : 'System note',
          message: n.message,
          guideTitle: null,
          steps: [],
          actionId: n.code === 'nv_heap' ? 'tool:nv_heap' : null,
          actionLabel: n.code === 'nv_heap' ? 'Fix NVIDIA memory' : null,
        }));

  if (!list.length) return null;

  // Always show all errors plus up to 3 total cards initially so the Play hero stays prominent.
  const errorCount = list.filter((d) => d.severity === 'error').length;
  const initialLimit = Math.max(3, errorCount);
  const hiddenCount = Math.max(0, list.length - initialLimit);
  const visible = app.showAllDiagnostics || hiddenCount === 0 ? list : list.slice(0, initialLimit);

  return h(
    'section',
    { class: 'diag-section', 'aria-label': 'Hardware and configuration warnings' },
    visible.map(diagnosticCard),
    hiddenCount > 0
      ? h(
          'button',
          {
            class: 'btn btn--quiet btn--sm diag-more',
            type: 'button',
            onclick: () => {
              app.showAllDiagnostics = !app.showAllDiagnostics;
              render({ animate: false });
            },
          },
          app.showAllDiagnostics
            ? 'Show fewer warnings'
            : `Show ${hiddenCount} more note${hiddenCount === 1 ? '' : 's'}`,
        )
      : null,
  );
}

async function openFolderTool(id) {
  try {
    const res = await call('tools_run', { id });
    if (res && !res.ok && res.message) {
      toast(res.message, { error: true });
    }
  } catch {
    /* error toast already shown */
  }
}

function launchOverflowMenu(sc, st) {
  const trigger = h(
    'button',
    {
      class: 'btn btn--lg btn--icon',
      type: 'button',
      'aria-label': 'More launch options',
      title: 'More options',
      disabled: app.starting || null,
    },
    svg(icons.dots),
  );
  return popoverMenu({
    trigger,
    label: 'Launch options',
    items: () => [
      {
        label: 'Start in safe mode',
        desc: 'Windowed, no mods, default settings',
        icon: icons.shield,
        disabled: !sc.canPlay || app.starting,
        run: () => play(true),
      },
      sc.canPrepare
        ? {
            label: sc.status === 'cold' ? 'Prepare shaders only' : 'Rebuild shader cache',
            desc: 'Build fresh shaders without starting the game',
            icon: icons.refresh,
            disabled: app.starting,
            run: () => startPrepare({ repair: sc.status !== 'cold', autoPlay: false }),
          }
        : null,
      'sep',
      {
        label: 'Change game folder',
        desc: st.game.dir ? folderDisplayName(st.game.dir) : 'Pick where the game is installed',
        icon: icons.folder,
        run: chooseGameFolder,
      },
      st.game.ok
        ? {
            label: 'Open game folder',
            desc: 'Show game files on your PC',
            icon: icons.file,
            run: () => openFolderTool('open_game'),
          }
        : null,
      {
        label: 'Open save folder',
        desc: 'Show save files and profile data',
        icon: icons.save,
        run: () => openFolderTool('open_saves'),
      },
    ],
  });
}

function heroCard() {
  const st = app.state;
  const running = st.running;
  const gameOk = st.game.ok;
  const sc = shaderState();
  const preparing = isPreparing();
  const gameName = folderDisplayName(st.game.dir);

  if (running) {
    if (isLaunchingWarmup()) {
      const { ls, phaseLabel } = launchProgressNumbers();
      const copy =
        ls.phase === 'pipelines'
          ? 'Finishing graphics pipelines for your card. Cesium switches to the game automatically as soon as it is ready.'
          : 'Loading your game directly through Cesium with your tuned settings.';
      return h(
        'section',
        { class: 'hero-card hero-card--accent' },
        h(
          'div',
          { class: 'hero-card__body' },
          h(
            'div',
            { class: 'hero-card__info' },
            h(
              'div',
              { class: 'hero-card__title-row' },
              h('h1', { class: 'hero-card__title', id: 'launch-hero-title' }, phaseLabel),
              running.safeMode ? h('span', { class: 'pill pill--warn' }, 'Safe mode') : null,
            ),
            h('p', { class: 'hero-card__copy' }, copy),
          ),
          h(
            'div',
            { class: 'hero-card__actions' },
            h(
              'button',
              {
                id: 'launch-stop-btn',
                class: 'btn btn--lg',
                type: 'button',
                disabled: app.stoppingGame || null,
                onclick: stopLaunchingGame,
              },
              app.stoppingGame ? 'Stopping...' : 'Cancel',
            ),
            h('button', { class: 'btn btn--quiet btn--lg', type: 'button', onclick: () => call('tools_run', { id: 'open_logs' }) }, 'Open logs'),
          ),
        ),
        launchProgressBlock(),
      );
    }

    return h(
      'section',
      { class: 'hero-card hero-card--running' },
      h(
        'div',
        { class: 'hero-card__body' },
        h(
          'div',
          { class: 'hero-card__info' },
          h(
            'div',
            { class: 'hero-card__title-row' },
            h('h1', { class: 'hero-card__title' }, 'Game is running'),
            running.safeMode ? h('span', { class: 'pill pill--warn' }, 'Safe mode') : null,
          ),
          h('p', { class: 'hero-card__copy' }, `${since(running.startedAt)}. Close the game before changing driver settings or clearing the cache.`),
        ),
        h(
          'div',
          { class: 'hero-card__actions' },
          h('button', { class: 'btn btn--primary btn--lg', type: 'button', onclick: () => call('game_focus') }, 'Switch to game'),
          h('button', { class: 'btn btn--lg', type: 'button', onclick: () => call('tools_run', { id: 'open_logs' }) }, 'Open logs'),
        ),
      ),
    );
  }

  if (preparing) {
    return h(
      'section',
      { class: 'hero-card hero-card--accent' },
      h(
        'div',
        { class: 'hero-card__body' },
        h(
          'div',
          { class: 'hero-card__info' },
          h('h1', { class: 'hero-card__title' }, 'Preparing shaders'),
          h('p', { class: 'hero-card__copy' }, 'Building graphics shaders for your card. Lower CPU usage below if you want to use other apps while this runs.'),
        ),
        h(
          'div',
          { class: 'hero-card__actions' },
          h(
            'button',
            {
              id: 'shader-cancel-btn',
              class: 'btn btn--lg',
              type: 'button',
              disabled: app.cancelling || null,
              onclick: cancelPrepare,
            },
            app.cancelling ? 'Stopping...' : 'Cancel',
          ),
        ),
      ),
      shaderProgressBlock({ showAutoPlay: true }),
    );
  }

  if (!gameOk || sc.code === 'missing_game') {
    const scanning = app.found === 'scanning';
    return h(
      'section',
      { class: 'hero-card' },
      h(
        'div',
        { class: 'hero-card__body' },
        h(
          'div',
          { class: 'hero-card__info' },
          h('h1', { class: 'hero-card__title' }, 'Find your game folder'),
          h(
            'p',
            { class: 'hero-card__copy' },
            st.game.problem?.message || 'Choose where your game is installed. Cesium checks inside the folder automatically.',
          ),
        ),
        h(
          'div',
          { class: 'hero-card__actions' },
          h(
            'button',
            {
              class: 'btn btn--primary btn--lg',
              type: 'button',
              disabled: scanning || null,
              onclick: () => {
                app.found = null;
                scanForGame(true);
              },
            },
            scanning ? h('span', { class: 'spinner' }) : svg(icons.search),
            scanning ? 'Searching...' : 'Search my PC',
          ),
          h('button', { class: 'btn btn--lg', type: 'button', disabled: scanning || null, onclick: chooseGameFolder }, svg(icons.folder), 'Choose folder'),
        ),
      ),
    );
  }

  if (sc.status === 'error') {
    const titleByCode = {
      unsupported_gpu: 'Graphics card not supported',
      low_disk: 'Not enough free disk space',
      read_only: 'Cannot write to cache folder',
      missing_exe: 'Cesium runtime is missing',
    };
    const title = titleByCode[sc.code] || 'Cannot start right now';
    const actions = [];
    if (sc.code === 'unsupported_gpu') {
      actions.push(h('button', { class: 'btn btn--lg', type: 'button', onclick: () => call('tools_run', { id: 'open_logs' }) }, 'Open logs'));
    } else {
      actions.push(
        h('button', { class: 'btn btn--primary btn--lg', type: 'button', onclick: recheckEnvironment }, svg(icons.refresh), 'Check again'),
        h('button', { class: 'btn btn--lg', type: 'button', onclick: () => call('tools_run', { id: 'open_folder' }) }, 'Open install folder'),
      );
    }

    const diskFrac = sc.neededBytes > 0 ? Math.min(1, Math.max(0.04, sc.freeBytes / sc.neededBytes)) : 0;

    return h(
      'section',
      { class: 'hero-card hero-card--danger' },
      h(
        'div',
        { class: 'hero-card__body' },
        h(
          'div',
          { class: 'hero-card__info' },
          h('h1', { class: 'hero-card__title' }, title),
          h('p', { class: 'hero-card__copy' }, sc.reason || 'Resolve the issue above, then check again.'),
          sc.code === 'low_disk'
            ? h(
                'div',
                { class: 'disk-meter' },
                h('div', { class: 'disk-meter__bar' }, h('div', { class: 'disk-meter__fill', style: { width: `${Math.round(diskFrac * 100)}%` } })),
                h('span', { class: 'disk-meter__text num' }, `${bytes(sc.freeBytes)} available of ${bytes(sc.neededBytes)} needed`),
              )
            : null,
        ),
        h('div', { class: 'hero-card__actions' }, actions),
      ),
      st.game.dir && sc.code !== 'low_disk'
        ? h(
            'div',
            { class: 'hero-strip hero-strip--danger' },
            h(
              'div',
              { class: 'hero-strip__left' },
              h('span', { class: 'hero-strip__name' }, gameName),
              h('span', { class: 'hero-strip__path path', title: st.game.dir }, st.game.dir),
            ),
            h('div', { class: 'hero-strip__right' }, h('button', { class: 'link', type: 'button', onclick: chooseGameFolder }, 'Change folder')),
          )
        : null,
    );
  }

  if (sc.status === 'corrupted') {
    const interrupted = sc.code === 'interrupted';
    return h(
      'section',
      { class: 'hero-card hero-card--danger' },
      h(
        'div',
        { class: 'hero-card__body' },
        h(
          'div',
          { class: 'hero-card__info' },
          h('h1', { class: 'hero-card__title' }, interrupted ? 'Finish shader setup' : 'Repair shader cache'),
          h(
            'p',
            { class: 'hero-card__copy' },
            interrupted
              ? 'Shader setup stopped before finishing. Rebuild it now so the game opens cleanly.'
              : 'Some saved shader files are damaged. Rebuilding takes about a minute and clears the problem.',
          ),
        ),
        h(
          'div',
          { class: 'hero-card__actions' },
          h(
            'button',
            {
              class: 'btn btn--primary btn--lg',
              type: 'button',
              disabled: !sc.canPrepare || null,
              onclick: () => startPrepare({ repair: true, autoPlay: true }),
            },
            svg(icons.refresh),
            'Repair & play',
          ),
          h('button', { class: 'btn btn--lg', type: 'button', onclick: () => call('tools_run', { id: 'open_logs' }) }, 'Open logs'),
        ),
      ),
      h(
        'div',
        { class: 'hero-strip hero-strip--danger' },
        h(
          'div',
          { class: 'hero-strip__left' },
          h('span', { class: 'hero-strip__name' }, gameName),
          h('span', { class: 'hero-strip__path path', title: st.game.dir }, st.game.dir),
        ),
        h('div', { class: 'hero-strip__right' }, h('button', { class: 'link', type: 'button', onclick: chooseGameFolder }, 'Change folder')),
      ),
    );
  }

  if (sc.status === 'cold' || sc.status === 'invalidated') {
    const isCold = sc.status === 'cold';
    const heading = isCold
      ? 'Prepare shaders before playing'
      : sc.code === 'driver_changed'
        ? 'Graphics driver updated'
        : sc.code === 'gpu_changed'
          ? 'New graphics card detected'
          : sc.code === 'game_changed'
            ? 'Game files updated'
            : 'Cesium was updated';
    const copy = isCold
      ? 'A one-time setup builds shaders for your graphics card so gameplay stays smooth without stutters.'
      : sc.reason || 'Updating the shader cache takes about a minute and keeps gameplay smooth.';

    return h(
      'section',
      { class: `hero-card ${isCold ? 'hero-card--accent' : 'hero-card--warn'}` },
      h(
        'div',
        { class: 'hero-card__body' },
        h(
          'div',
          { class: 'hero-card__info' },
          h('h1', { class: 'hero-card__title' }, heading),
          h('p', { class: 'hero-card__copy' }, copy),
        ),
        h(
          'div',
          { class: 'hero-card__actions' },
          h(
            'button',
            {
              class: 'btn btn--primary btn--lg',
              type: 'button',
              disabled: !sc.canPrepare || app.starting || null,
              onclick: () => startPrepare({ repair: !isCold, autoPlay: true }),
            },
            svg(isCold ? icons.layers : icons.refresh),
            isCold ? 'Prepare & play' : 'Update & play',
          ),
          h(
            'button',
            {
              class: 'btn btn--lg',
              type: 'button',
              disabled: app.starting || null,
              title: 'Start right away without waiting (may stutter while shaders build in-game)',
              onclick: () => play(false),
            },
            isCold ? 'Play now' : 'Play anyway',
          ),
          launchOverflowMenu(sc, st),
        ),
      ),
      h(
        'div',
        { class: `hero-strip${isCold ? '' : ' hero-strip--warn'}` },
        h(
          'div',
          { class: 'hero-strip__left' },
          h('span', { class: 'hero-strip__name' }, gameName),
          h('span', { class: 'hero-strip__path path', title: st.game.dir }, st.game.dir),
        ),
        h('div', { class: 'hero-strip__right' }, h('button', { class: 'link', type: 'button', onclick: chooseGameFolder }, 'Change folder')),
      ),
    );
  }

  // Happy path: Ready (or Degraded with calm warning banner below).
  const playBtn = app.starting
    ? h('button', { class: 'btn btn--primary btn--lg play-btn', type: 'button', disabled: true }, h('span', { class: 'spinner' }), 'Starting...')
    : h('button', { class: 'btn btn--primary btn--lg play-btn', type: 'button', onclick: () => play(false) }, svg(icons.play), 'Play');

  const cacheDetail = friendlyCacheDetail(sc);
  const custom = customCount();

  return h(
    'section',
    { class: 'hero-card' },
    h(
      'div',
      { class: 'hero-card__body' },
      h(
        'div',
        { class: 'hero-card__info' },
        h(
          'div',
          { class: 'hero-card__title-row' },
          h('h1', { class: 'hero-card__title' }, 'Ready to play'),
          sc.status === 'degraded' ? h('span', { class: 'pill pill--warn' }, 'Backup mode') : null,
        ),
        h(
          'p',
          { class: 'hero-card__copy' },
          custom > 0
            ? `Using ${custom} custom setting${custom === 1 ? '' : 's'} with automatic defaults for everything else.`
            : 'Settings are matched automatically to your PC.',
        ),
      ),
      h('div', { class: 'hero-card__actions' }, playBtn, launchOverflowMenu(sc, st)),
    ),
    h(
      'div',
      { class: 'hero-strip' },
      h(
        'div',
        { class: 'hero-strip__left' },
        h('span', { class: 'hero-strip__name', title: st.game.dir }, gameName),
        cacheDetail
          ? [
              h('span', { class: 'hero-strip__sep', 'aria-hidden': 'true' }, '·'),
              h(
                'span',
                { class: 'num', title: cacheDetailTooltip(sc) || null },
                sc.pipelinesWarm ? `Shaders & pipelines ready · ${cacheDetail}` : `Shaders ready · ${cacheDetail}`,
              ),
            ]
          : null,
      ),
      h(
        'div',
        { class: 'hero-strip__right' },
        h('button', { class: 'link', type: 'button', onclick: chooseGameFolder }, 'Change folder'),
      ),
    ),
  );
}

function setupSummaryCard() {
  const resDef = byId('resolution');
  const consoleDef = byId('console');
  const upDef = byId('upscaler');
  const upModeDef = byId('upscaler_mode');
  const fgDef = byId('frame_generation');
  const ctrlDef = byId('controls');

  const fgText = fgDef && fgDef.effective !== 'off' ? ` · ${optionLabel(fgDef, fgDef.effective)} FG` : '';
  const upscalerText = upDef
    ? upDef.effective === 'off'
      ? fgDef && fgDef.effective !== 'off'
        ? `Off · ${optionLabel(fgDef, fgDef.effective)} FG`
        : 'Off'
      : `${optionLabel(upDef, upDef.effective)}${upModeDef ? ` ${optionLabel(upModeDef, upModeDef.effective)}` : ''}${fgText}`
    : 'Auto';

  const ms = app.state?.modsSummary;
  const modsText = ms
    ? !ms.enabled
      ? ms.totalCount > 0
        ? `Paused (${ms.totalCount} installed)`
        : 'Off'
      : ms.activeCount > 0
        ? `${ms.activeCount} active`
        : 'None'
    : 'None';

  const rows = [
    resDef ? ['Resolution', optionLabel(resDef, resDef.effective)] : null,
    consoleDef ? ['Graphics profile', optionLabel(consoleDef, consoleDef.effective)] : null,
    ['Upscaling', upscalerText],
    ['Mods', modsText],
    ctrlDef ? ['Controls', optionLabel(ctrlDef, ctrlDef.effective)] : null,
  ].filter(Boolean);

  const custom = customCount();

  return h(
    'section',
    { class: 'summary-card' },
    h(
      'div',
      { class: 'summary-card__head' },
      h(
        'h2',
        { class: 'summary-card__title' },
        'Your setup',
        h('span', { class: `pill${custom > 0 ? ' pill--accent' : ''}` }, custom > 0 ? `${custom} custom` : 'Auto'),
      ),
      h('button', { class: 'link', type: 'button', style: { fontSize: '12px' }, onclick: () => go('settings') }, 'Change settings'),
    ),
    h(
      'dl',
      { class: 'summary-list' },
      rows.map(([k, v]) => h('div', { class: 'summary-row' }, h('dt', {}, k), h('dd', { class: 'num', title: v }, v))),
    ),
  );
}

function memoryKindLabel(kind) {
  switch (kind) {
    case 'ddr3':
      return 'DDR3';
    case 'lpddr3':
      return 'LPDDR3';
    case 'ddr4':
      return 'DDR4';
    case 'lpddr4':
      return 'LPDDR4';
    case 'ddr5':
      return 'DDR5';
    case 'lpddr5':
      return 'LPDDR5';
    default:
      return '';
  }
}

function rebarLabel(status) {
  switch (status) {
    case 'active':
      return 'Active (GPU Upload)';
    case 'enabledNoUploadHeap':
      return 'Enabled in BIOS (use CVV)';
    case 'disabled':
      return 'Off in BIOS';
    case 'notApplicable':
      return 'Not used on this card';
    default:
      return null;
  }
}

function storageLabel(kind) {
  if (kind === 'ssd') return 'SSD';
  if (kind === 'hdd') return 'Hard drive (HDD)';
  return null;
}

function readinessBadge(readiness) {
  switch (readiness) {
    case 'strong':
      return { label: 'Strong fit', cls: 'pill pill--ok' };
    case 'capable':
      return { label: 'Capable', cls: 'pill' };
    case 'tight':
      return { label: 'Tight', cls: 'pill pill--warn' };
    case 'suboptimal':
      return { label: 'Suboptimal', cls: 'pill pill--danger' };
    case 'unsupported':
      return { label: 'Unsupported', cls: 'pill pill--danger' };
    default:
      return null;
  }
}

function pcSummaryCard() {
  const hw = app.state.hardware;
  const d = primaryDisplay();
  const pads = hw.controllers;
  const pad =
    pads.playstation && pads.xbox
      ? 'Xbox & PlayStation'
      : pads.playstation
        ? 'PlayStation controller'
        : pads.xbox
          ? 'Xbox controller'
          : 'Keyboard & mouse';

  const gpuLabel = hw.gpu ? `${gpuShort(hw.gpu)} (${gb(hw.gpu.vramMb)})` : 'Not detected';
  const monitorLabel = d ? `${d.width} × ${d.height} · ${d.refreshHz} Hz${d.hdr ? ' HDR' : ''}` : 'Not detected';
  const cpuLabel = cpuShort(hw.cpu.name) || `${hw.cpu.threads} threads`;

  const mem = hw.memory;
  const memParts = [gb(hw.ramMb)];
  const memKind = mem ? memoryKindLabel(mem.kind) : '';
  if (memKind) memParts[0] = `${gb(hw.ramMb)} ${memKind}`;
  if (mem?.configuredMts) memParts.push(`${mem.configuredMts} MT/s`);
  const memLabel = memParts.join(' · ');

  const rebarText = rebarLabel(hw.rebar);
  const gameDisk = storageLabel(hw.gameStorage);
  const slotText =
    mem && mem.populatedSlots > 0
      ? `${mem.populatedSlots} of ${mem.totalSlots} slot${mem.totalSlots === 1 ? '' : 's'}${!mem.isMobile && mem.populatedSlots === 1 && mem.totalSlots >= 2 ? ' (single-channel)' : ''}`
      : null;

  const extraRows = [
    hw.gpu?.driverVersion ? ['Graphics driver', hw.gpu.driverVersion] : null,
    rebarText ? ['Resizable BAR', rebarText] : null,
    slotText ? ['Memory layout', slotText] : null,
    gameDisk ? ['Game drive', gameDisk] : null,
    ['Detected input', pad],
    hw.os ? ['Windows', hw.os] : null,
  ].filter(Boolean);

  const badge = readinessBadge(hw.readiness);

  return h(
    'section',
    { class: 'summary-card' },
    h(
      'div',
      { class: 'summary-card__head' },
      h(
        'h2',
        { class: 'summary-card__title' },
        'This PC',
        badge ? h('span', { class: badge.cls }, badge.label) : null,
      ),
      extraRows.length
        ? h(
            'button',
            {
              class: 'link',
              type: 'button',
              style: { fontSize: '12px' },
              'aria-expanded': String(app.showPcDetails),
              onclick: () => {
                app.showPcDetails = !app.showPcDetails;
                render({ animate: false });
              },
            },
            app.showPcDetails ? 'Less' : 'Details',
          )
        : null,
    ),
    h(
      'dl',
      { class: 'summary-list' },
      [
        ['Graphics', gpuLabel],
        ['Display', monitorLabel],
        ['Processor', cpuLabel],
        ['Memory', memLabel],
      ].map(([k, v]) => h('div', { class: 'summary-row' }, h('dt', {}, k), h('dd', { class: 'num', title: v }, v))),
    ),
    app.showPcDetails && extraRows.length
      ? h(
          'dl',
          { class: 'summary-list summary-card__extra' },
          extraRows.map(([k, v]) => h('div', { class: 'summary-row' }, h('dt', {}, k), h('dd', { class: 'num', title: v }, v))),
        )
      : null,
  );
}

function dlssCard(st) {
  const dlss = st.dlss;
  if (!dlss || !dlss.supported || st.running) return null;
  const downloading = isDownloadingDlss();
  if (dlss.ready && !downloading) return null;
  if (app.dlssDismissed && !downloading) return null;

  const missingNames = [];
  if (!dlss.hasUpscaler) missingNames.push('nvngx_dlss.dll');
  if (!dlss.hasFrameGen) missingNames.push('nvngx_dlssg.dll');
  const filesSummary =
    missingNames.length === 2
      ? 'nvngx_dlss.dll and nvngx_dlssg.dll'
      : missingNames[0] || 'DLSS files';
  const sizeText = dlss.downloadBytes > 0 ? bytes(dlss.downloadBytes) : '';

  if (downloading) {
    const { hasTotal, frac, pct, fileLabel, bytesLabel } = dlssProgressNumbers();
    return h(
      'section',
      { class: 'dlss-card', id: 'dlss-progress-live', 'aria-live': 'polite' },
      h(
        'div',
        { class: 'dlss-card__head' },
        h(
          'div',
          { class: 'dlss-card__title-row' },
          h('h2', { class: 'dlss-card__title' }, 'Downloading NVIDIA DLSS'),
          h('span', { class: 'pill num' }, `SDK ${dlss.sdkVersion}`),
        ),
        h(
          'button',
          {
            class: 'btn btn--quiet btn--sm',
            id: 'dlss-cancel-btn',
            type: 'button',
            disabled: app.dlssCancelling || null,
            onclick: cancelDlssDownload,
          },
          app.dlssCancelling ? 'Stopping...' : 'Cancel',
        ),
      ),
      h(
        'div',
        { class: 'dlss-card__progress' },
        h(
          'div',
          { class: 'dlss-card__progress-meta' },
          h('span', { class: 'dlss-card__file', 'data-dlss': 'file' }, fileLabel),
          h(
            'span',
            { class: 'dlss-card__nums num' },
            h('span', { 'data-dlss': 'bytes' }, bytesLabel),
            h('span', { class: 'dlss-card__pct', 'data-dlss': 'pct' }, hasTotal ? `${pct}%` : ''),
          ),
        ),
        h(
          'div',
          {
            class: `shader-bar${hasTotal ? '' : ' shader-bar--indeterminate'}`,
            'data-dlss': 'bar',
            role: 'progressbar',
            'aria-label': 'NVIDIA DLSS download progress',
            'aria-valuemin': '0',
            'aria-valuemax': '100',
            'aria-valuenow': String(hasTotal ? pct : 0),
          },
          h('div', {
            class: 'shader-bar__fill',
            'data-dlss': 'fill',
            style: hasTotal ? { transform: `scaleX(${frac})` } : null,
          }),
        ),
      ),
      h(
        'p',
        { class: 'dlss-card__footnote' },
        'Downloading directly from github.com/NVIDIA/DLSS and verifying SHA-256 before saving to bin\\dlss.',
      ),
    );
  }

  return h(
    'section',
    { class: 'dlss-card', 'aria-label': 'Optional NVIDIA DLSS download' },
    h(
      'div',
      { class: 'dlss-card__head' },
      h(
        'div',
        { class: 'dlss-card__title-row' },
        h('h2', { class: 'dlss-card__title' }, 'NVIDIA DLSS is not installed'),
        sizeText ? h('span', { class: 'pill num' }, sizeText) : null,
      ),
    ),
    h(
      'p',
      { class: 'dlss-card__body' },
      `Cesium does not bundle NVIDIA's proprietary DLSS files. With your permission, Cesium can connect to GitHub (github.com/NVIDIA/DLSS) to download official NVIDIA DLSS ${dlss.sdkVersion} (${filesSummary}, SHA-256 verified) into your install folder.`,
    ),
    h(
      'p',
      { class: 'dlss-card__footnote' },
      'By downloading, you agree to the ',
      h(
        'button',
        {
          class: 'link',
          type: 'button',
          onclick: () => call('open_url', { url: dlss.licenseUrl }),
        },
        'NVIDIA DLSS SDK License',
      ),
      '. You can also import existing DLLs from a local folder offline.',
    ),
    app.dlssError ? h('p', { class: 'problem', role: 'alert' }, app.dlssError) : null,
    h(
      'div',
      { class: 'dlss-card__actions' },
      h(
        'button',
        {
          class: 'btn btn--primary btn--sm',
          type: 'button',
          onclick: startDlssDownload,
        },
        svg(icons.download),
        app.dlssError ? 'Try download again' : 'Allow & download from GitHub',
      ),
      h(
        'button',
        {
          class: 'btn btn--sm',
          type: 'button',
          onclick: importDlssFolder,
        },
        svg(icons.folder),
        'Import from folder',
      ),
      h(
        'button',
        {
          class: 'btn btn--quiet btn--sm',
          type: 'button',
          onclick: () => {
            app.dlssDismissed = true;
            render({ animate: false });
          },
        },
        'Not now',
      ),
    ),
  );
}

function homeView() {
  const st = app.state;
  if (st.firstRun) return onboardView();

  const exit = st.lastExit;
  const showCrash = exit && exit.crashed && !st.running && app.dismissedExitKey !== exitKey(exit);
  const sc = shaderState();
  const showDegraded = !st.running && !isPreparing() && sc.status === 'degraded';

  return h(
    'div',
    { class: 'page' },
    showCrash ? crashBanner(exit) : null,
    heroCard(),
    dlssCard(st),
    showDegraded ? degradedBanner(sc) : null,
    diagnosticsSection(st),
    h('div', { class: 'home-grid' }, setupSummaryCard(), pcSummaryCard()),
  );
}

// ------------------------------------------------------------ first run (2 steps)

async function chooseGameFolder() {
  const dir = await invoke('pick_folder', { start: app.state?.game.dir || '' });
  if (!dir) return;
  try {
    app.state = await call('game_set_dir', { dir });
  } catch {
    return;
  }
  if (!app.state.game.ok) {
    toast(app.state.game.problem?.message || 'That folder does not look like a game install. Pick the main game folder.', { error: true, timeout: 6000 });
  } else if (app.state.firstRun) {
    app.found = [app.state.game.dir];
    app.picked = app.state.game.dir;
  } else {
    toast('Game folder updated.');
  }
  render({ animate: false });
}

async function scanForGame(force = false) {
  if (app.found && !force) return;
  app.found = 'scanning';
  render({ animate: false });
  const list = await invoke('game_scan').catch(() => []);
  app.found = list;
  app.picked = list[0] || null;
  render({ animate: false });
  if (!app.state.firstRun && list.length) {
    app.state = await call('game_set_dir', { dir: list[0] });
    toast('Game folder found.');
    render({ animate: false });
  } else if (!app.state.firstRun) {
    toast('Could not find the game automatically. Choose the folder manually.', { warn: true });
  }
}

function onboardSteps(step) {
  const order = ['game', 'shaders'];
  const idx = order.indexOf(step);
  const item = (key, num, label) => {
    const i = order.indexOf(key);
    const done = i < idx;
    const active = i === idx;
    return h(
      'span',
      { class: `step${active ? ' is-active' : done ? ' is-done' : ''}` },
      h('span', { class: 'step__num' }, done ? svg(icons.check) : String(num)),
      label,
    );
  };
  return h('div', { class: 'steps' }, item('game', 1, 'Find your game'), item('shaders', 2, 'Prepare shaders'));
}

function onboardView() {
  if (app.onboardStep === 'game') {
    if (app.state.game.ok && app.found == null) {
      app.found = [app.state.game.dir];
      app.picked = app.state.game.dir;
    }
    if (app.found == null) queueMicrotask(() => scanForGame());
    const scanning = app.found === 'scanning' || app.found == null;
    const list = Array.isArray(app.found) ? app.found : [];
    const problem = app.state.game.dir && !app.state.game.ok ? app.state.game.problem : null;

    return h(
      'div',
      { class: 'onboard' },
      onboardSteps('game'),
      h(
        'div',
        {},
        h('h1', { class: 'page__title' }, 'Find your game folder'),
        h('p', { class: 'page__sub' }, 'Cesium needs to know where your game is installed. Settings will be picked automatically for your PC.'),
      ),
      scanning
        ? h('div', { class: 'scan' }, h('span', { class: 'spinner' }), 'Searching your drives...')
        : list.length
          ? h(
              'div',
              { class: 'found', role: 'radiogroup', 'aria-label': 'Game folders found' },
              list.map((dir, i) =>
                h(
                  'button',
                  {
                    class: 'found__item',
                    type: 'button',
                    role: 'radio',
                    'aria-checked': String(dir === app.picked),
                    onclick: () => {
                      app.picked = dir;
                      render({ animate: false });
                    },
                  },
                  h('span', { class: 'found__radio' }),
                  h(
                    'span',
                    { class: 'found__text' },
                    h('span', { class: 'found__name' }, folderDisplayName(dir)),
                    h('span', { class: 'found__path mono', title: dir }, dir),
                  ),
                  i === 0 ? h('span', { class: 'pill pill--ok' }, 'Recommended') : null,
                ),
              ),
            )
          : h(
              'div',
              { class: 'onboard-hint' },
              h('strong', {}, 'No game folder found automatically'),
              h('span', {}, 'Click Choose folder below and select your game install folder (usually inside XboxGames). Cesium looks for MicrosoftGame.config inside it.'),
            ),
      problem ? h('p', { class: 'problem', role: 'alert' }, problem.message) : null,
      h(
        'div',
        { class: 'row-actions' },
        h('button', { class: 'btn', type: 'button', disabled: scanning || null, onclick: chooseGameFolder }, svg(icons.folder), 'Choose folder'),
        !scanning && !list.length
          ? h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => scanForGame(true) }, svg(icons.refresh), 'Search again')
          : null,
        h('span', { class: 'row-actions__spacer' }),
        h(
          'button',
          {
            class: 'btn btn--primary btn--lg',
            type: 'button',
            disabled: scanning || !app.picked || null,
            onclick: async () => {
              app.state = await call('game_set_dir', { dir: app.picked });
              if (app.state.game.ok) {
                app.onboardStep = 'shaders';
              }
              render();
            },
          },
          'Continue',
        ),
      ),
    );
  }

  // Step 2: Reassuring auto-config summary + one-time shader prep.
  const sc = shaderState();
  const preparing = isPreparing();
  const ready = sc.status === 'ready' || sc.status === 'degraded';
  const hasError = sc.status === 'error';
  const hw = app.state.hardware;
  const resDef = byId('resolution');
  const consoleDef = byId('console');
  const upDef = byId('upscaler');
  const upModeDef = byId('upscaler_mode');
  const fgDef = byId('frame_generation');
  const upscalerShort = upDef && upDef.effective !== 'off'
    ? `${optionLabel(upDef, upDef.effective)}${upModeDef ? ` ${optionLabel(upModeDef, upModeDef.effective)}` : ''}`
    : null;
  const fgShort = fgDef && fgDef.effective !== 'off' ? `${optionLabel(fgDef, fgDef.effective)} FG` : null;
  const autoLine = [
    hw.gpu ? gpuShort(hw.gpu) : null,
    consoleDef ? optionLabel(consoleDef, consoleDef.effective) : null,
    resDef ? optionLabel(resDef, resDef.effective) : null,
    upscalerShort,
    fgShort,
  ]
    .filter(Boolean)
    .join(' · ');

  return h(
    'div',
    { class: 'onboard' },
    onboardSteps('shaders'),
    h(
      'div',
      {},
      h('h1', { class: 'page__title' }, ready ? 'You are ready to play' : 'One-time shader setup'),
      h(
        'p',
        { class: 'page__sub' },
        ready
          ? 'Your shaders are ready on this PC and settings have been matched to your hardware.'
          : 'Cesium prepares graphics shaders from your game files once so the game starts fast and avoids stutters.',
      ),
    ),
    autoLine
      ? h(
          'div',
          { class: 'reassure-bar' },
          h('span', { class: 'reassure-bar__left' }, svg(icons.cpu), h('span', {}, `Auto-tuned for ${autoLine}. You can change settings anytime.`)),
          h('span', { class: 'pill' }, 'Auto'),
        )
      : null,
    preparing
      ? h(
          'div',
          { class: 'hero-card hero-card--accent' },
          h(
            'div',
            { class: 'hero-card__body' },
            h(
              'div',
              { class: 'hero-card__info' },
              h('span', { class: 'prep-card__title' }, 'Preparing shaders'),
              h('span', { class: 'hero-card__copy' }, 'Keep this window open, or cancel and finish later from the Play screen.'),
            ),
            h(
              'div',
              { class: 'hero-card__actions' },
              h(
                'button',
                {
                  id: 'shader-cancel-btn',
                  class: 'btn',
                  type: 'button',
                  disabled: app.cancelling || null,
                  onclick: cancelPrepare,
                },
                app.cancelling ? 'Stopping...' : 'Cancel',
              ),
            ),
          ),
          shaderProgressBlock({ showAutoPlay: true }),
        )
      : ready
        ? h(
            'div',
            { class: 'prep-card prep-card--ok' },
            h(
              'div',
              { class: 'prep-card__head' },
              h('span', { class: 'prep-card__title' }, svg(icons.check), 'Shaders ready'),
              sc.cacheBytes ? h('span', { class: 'pill pill--ok num' }, bytes(sc.cacheBytes)) : null,
            ),
            h('p', { class: 'prep-card__body' }, 'Future launches load straight from your saved cache.'),
          )
        : hasError
          ? h(
              'div',
              { class: 'prep-card prep-card--danger' },
              h(
                'div',
                { class: 'prep-card__head' },
                h('span', { class: 'prep-card__title' }, svg(icons.alert), 'Cannot prepare shaders yet'),
              ),
              h('p', { class: 'prep-card__body' }, sc.reason || 'Check your disk space and graphics card requirements.'),
            )
          : h(
              'div',
              { class: 'prep-card' },
              h(
                'div',
                { class: 'prep-card__head' },
                h('span', { class: 'prep-card__title' }, svg(icons.layers), 'Builds locally on your PC'),
                h('span', { class: 'pill num' }, `${bytes(sc.neededBytes)} space needed`),
              ),
              h('p', { class: 'prep-card__body' }, 'Takes about a minute the first time. You can skip this and prepare later if you prefer.'),
              h('div', { class: 'prep-card__footer' }, cpuLimitControl()),
            ),
    h(
      'div',
      { class: 'row-actions' },
      h(
        'button',
        {
          class: 'btn btn--quiet',
          type: 'button',
          disabled: preparing || null,
          onclick: () => {
            app.onboardStep = 'game';
            render();
          },
        },
        'Back',
      ),
      h('span', { class: 'row-actions__spacer' }),
      !ready && !preparing
        ? h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => finishFirstRun('play') }, 'Skip for now')
        : null,
      ready
        ? [
            h('button', { class: 'btn', type: 'button', onclick: () => finishFirstRun('settings') }, 'Review settings'),
            h('button', { class: 'btn btn--primary btn--lg', type: 'button', onclick: () => finishFirstRun('play') }, 'Open launcher'),
          ]
        : hasError
          ? h('button', { class: 'btn btn--primary btn--lg', type: 'button', onclick: recheckEnvironment }, svg(icons.refresh), 'Check again')
          : preparing
            ? h('button', { class: 'btn btn--primary btn--lg', type: 'button', disabled: true }, h('span', { class: 'spinner' }), 'Preparing...')
            : h(
                'button',
                {
                  class: 'btn btn--primary btn--lg',
                  type: 'button',
                  disabled: !sc.canPrepare || null,
                  onclick: () => startPrepare({ repair: sc.status === 'corrupted' || sc.status === 'invalidated', autoPlay: false }),
                },
                svg(icons.layers),
                'Prepare shaders',
              ),
    ),
  );
}

async function finishFirstRun(then) {
  app.state = await call('first_run_done');
  if (then === 'settings') go('settings');
  else render();
}

// ------------------------------------------------------------- settings

function activePresetId() {
  if (!app.state) return null;
  if (customCount() === 0) return 'recommended';
  const mode = byId('upscaler_mode')?.value;
  const consoleP = byId('console')?.value;
  const tex = byId('texture_detail')?.value;
  if (mode === 'performance' && consoleP === 'series-s') return 'fps';
  if (mode === 'quality' && tex === 'full') return 'sharp';
  return null;
}

async function applyPreset(presetId) {
  if (app.applyingPreset || !app.state) return;
  if (presetId === 'recommended') return resetAll();

  const gpu = app.state.hardware?.gpu;
  const vramMb = gpu?.vramMb || 0;
  const canUseSeriesX = Boolean(gpu && !gpu.integrated && vramMb >= 9000);
  const fpsTex = vramMb > 0 && vramMb < 7000 ? '2 levels down' : vramMb > 0 && vramMb < 9000 ? '1 level down' : 'auto';
  const targets =
    presetId === 'fps'
      ? [
          ['console', 'series-s'],
          ['upscaler_mode', 'performance'],
          ['texture_detail', fpsTex],
        ]
      : [
          ['console', canUseSeriesX ? 'series-x' : 'auto'],
          ['upscaler_mode', 'quality'],
          ['texture_detail', 'full'],
        ];

  const before = app.state.settings.filter((s) => isCustomized(s)).map((s) => [s.id, s.value]);
  app.applyingPreset = true;
  try {
    for (const [id, value] of targets) {
      const def = byId(id);
      if (!def || def.disabledReason) continue;
      if (value !== 'auto' && def.kind === 'choice' && !def.options.some((o) => o.value === value)) continue;
      app.state = await call('settings_set', { id, value });
    }
    render({ animate: false });
    const label = presetId === 'fps' ? 'Smoother FPS preset applied.' : 'Sharper image preset applied.';
    toast(label, {
      action: {
        label: 'Undo',
        run: async () => {
          app.state = await call('settings_reset');
          for (const [id, value] of before) app.state = await call('settings_set', { id, value });
          render({ animate: false });
        },
      },
      timeout: 7000,
    });
  } catch {
    /* error toast already shown */
  } finally {
    app.applyingPreset = false;
  }
}

function controlFor(def, onChange) {
  const autoSub = optionLabel(def, def.autoValue);
  const disabled = Boolean(def.disabledReason);

  if (def.kind === 'number') {
    const custom = def.value !== 'auto';
    const input = h('input', {
      type: 'number',
      min: def.min ?? null,
      max: def.max ?? null,
      step: def.step ?? null,
      value: custom ? def.value : def.autoValue !== '0' ? def.autoValue : '',
      'aria-label': def.label,
      disabled: !custom || disabled || null,
      onchange: (e) => {
        const v = Math.round(Number(e.target.value));
        if (!Number.isFinite(v)) return;
        const clamped = Math.min(def.max ?? v, Math.max(def.min ?? v, v));
        e.target.value = clamped;
        onChange(String(clamped));
      },
    });
    const seg = segmented(
      [
        { value: 'auto', label: 'Auto' },
        { value: 'custom', label: 'Custom', disabled },
      ],
      custom ? 'custom' : 'auto',
      (v) => {
        if (v === 'auto') {
          input.disabled = true;
          onChange('auto');
        } else {
          input.disabled = false;
          input.value = input.value || String(def.min ?? 0);
          input.focus();
          onChange(input.value);
        }
      },
      { label: def.label },
    );
    return h('div', { class: 'number' }, seg, input, def.unit ? h('span', { class: 'number__unit' }, def.unit) : null);
  }

  if (def.kind === 'toggle') {
    if (!def.autoReason) {
      return h('input', {
        type: 'checkbox',
        class: 'toggle',
        'aria-label': def.label,
        checked: def.effective === 'on' || null,
        disabled: disabled || null,
        onchange: (e) => onChange(e.target.checked ? 'on' : 'off'),
      });
    }
    return segmented(
      [
        { value: 'auto', label: 'Auto' },
        { value: 'on', label: 'On', disabled },
        { value: 'off', label: 'Off', disabled },
      ],
      def.value,
      onChange,
      { label: def.label },
    );
  }

  const choices = [{ value: 'auto', label: 'Auto' }, ...def.options.filter((o) => o.value !== 'auto')];
  const opts = choices.map((o) => ({
    value: o.value,
    label: o.label,
    sub: o.value === 'auto' ? autoSub : null,
    disabled: disabled && o.value !== 'auto',
  }));
  const chars = opts.reduce((n, o) => n + o.label.length, 0);
  if (opts.length <= 4 && chars <= 30) {
    return segmented(
      opts.map((o) => ({ value: o.value, label: o.label, disabled: o.disabled, title: o.sub ? `Auto: ${o.sub}` : null })),
      def.value,
      onChange,
      { label: def.label },
    );
  }
  return select(opts, def.value, onChange, { label: def.label });
}

function settingWarningText(defId) {
  const diags = app.state?.diagnostics || [];
  const map = {
    console: 'config_series_x_low_vram',
    resolution: 'config_4k_low_vram',
    upscaler: 'config_fg_needs_upscaler',
    frame_generation: 'config_fg_needs_upscaler',
    texture_detail: 'config_full_tex_low_vram',
  };
  const code = map[defId];
  if (!code) return null;
  return diags.find((d) => d.code === code)?.message || null;
}

function settingRow(def, { showGroup = false } = {}) {
  const head = h('div', { class: 'setting__head' });
  const text = h('div', { class: 'setting__text' });
  const ctl = h('div', { class: 'setting__control' });
  const isUpscalerOff = def.id === 'upscaler_mode' && byId('upscaler')?.effective === 'off';
  const row = h('div', { class: `setting${isUpscalerOff ? ' setting--dimmed' : ''}`, id: `setting-${def.id}` }, text, ctl);

  function paintRow(d, showSaved = false) {
    const custom = isCustomized(d);
    const inactiveUpscaler =
      (d.id === 'upscaler_mode' || d.id === 'upscaler_sharpening') && byId('upscaler')?.effective === 'off';
    row.classList.toggle('setting--dimmed', inactiveUpscaler);

    const autoTag =
      !custom && d.autoReason && d.value === 'auto'
        ? h('span', { class: 'pill num' }, optionLabel(d, d.autoValue))
        : null;

    setChildren(
      head,
      h('span', { class: 'setting__label' }, d.label),
      showGroup ? h('span', { class: 'setting__group-tag' }, groupLabel(d.group)) : null,
      custom ? h('span', { class: 'pill pill--accent' }, 'Custom') : autoTag,
      custom && d.autoReason
        ? h('button', { class: 'link', type: 'button', style: { fontSize: '11px' }, onclick: () => change('auto', true) }, 'Reset')
        : null,
      showSaved ? h('span', { class: 'saved' }, 'Saved') : null,
    );

    const warnText = settingWarningText(d.id);
    let subLine = null;
    if (d.disabledReason) {
      subLine = h('span', { class: 'setting__disabled' }, d.disabledReason);
    } else if (warnText) {
      subLine = h('span', { class: 'setting__warn' }, warnText);
    } else if (inactiveUpscaler) {
      subLine = h('span', { class: 'setting__auto' }, 'Only used when an upscaler (DLSS or FSR) is turned on.');
    } else if (custom && d.autoReason) {
      const selectedOpt = d.options?.find((o) => o.value === d.value);
      const hintPrefix = selectedOpt?.hint ? `${selectedOpt.hint} ` : '';
      subLine = h('span', { class: 'setting__auto' }, `${hintPrefix}Recommended for this PC: ${optionLabel(d, d.autoValue)}.`);
    } else if (d.autoReason) {
      subLine = h('span', { class: 'setting__auto' }, `${d.autoReason}.`.replace(/\.\.$/, '.'));
    }

    setChildren(text, head, d.help ? h('span', { class: 'setting__help' }, d.help) : null, subLine);
  }

  function paintControl(d) {
    setChildren(ctl, controlFor(d, (v) => change(v)));
  }

  async function change(value, rebuildControl = false) {
    let next;
    try {
      next = await call('settings_set', { id: def.id, value });
    } catch {
      paintControl(byId(def.id));
      return;
    }
    app.state = next;
    if (def.id === 'shader_cpu_limit' && isPreparing()) {
      prepEta.onRateChange();
      paintSidebarStatus();
    }
    const fresh = byId(def.id);
    paintRow(fresh, true);
    if (rebuildControl) paintControl(fresh);
    syncSettingsChrome();

    // Refresh dependent rows (e.g. upscaler -> upscaler_mode, console -> stream_budget,
    // resolution -> upscaler_mode/texture_detail, frame_generator -> frame_generation,
    // frame_generation -> antilag2).
    const refreshControls = ['resolution', 'console', 'upscaler', 'frame_generator', 'frame_generation'].includes(def.id);
    for (const other of app.state.settings) {
      if (other.id === def.id) continue;
      const el = document.getElementById(`setting-${other.id}`);
      if (!el) continue;
      const freshEl = settingRow(other, { showGroup });
      if (
        refreshControls ||
        el.querySelector('.setting__text')?.textContent !== freshEl.querySelector('.setting__text')?.textContent ||
        el.className !== freshEl.className
      ) {
        el.replaceWith(freshEl);
      }
    }
  }

  paintRow(def, false);
  paintControl(def);
  return row;
}

function syncSettingsChrome() {
  const resetBtn = document.getElementById('reset-auto-btn');
  if (resetBtn) {
    const count = customCount();
    resetBtn.textContent = count > 0 ? `Reset ${count} to Auto` : 'All on Auto';
    resetBtn.disabled = count === 0;
  }
  const activePreset = activePresetId();
  document.querySelectorAll('.preset').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.dataset.preset === activePreset));
  });
  document.querySelectorAll('.subtab').forEach((tab) => {
    const gid = tab.dataset.group;
    const n = customCount(gid);
    const badge = tab.querySelector('.subtab__count');
    if (n > 0) {
      if (badge) badge.textContent = String(n);
      else tab.append(h('span', { class: 'subtab__count', title: `${n} custom setting${n === 1 ? '' : 's'}` }, String(n)));
    } else if (badge) {
      badge.remove();
    }
  });
}

function matchesQuery(def, q) {
  if (!q) return true;
  const hay = [
    def.label,
    def.help || '',
    def.autoReason || '',
    groupLabel(def.group),
    ...(def.options || []).map((o) => o.label),
  ]
    .join(' ')
    .toLowerCase();
  return hay.includes(q);
}

function settingsView() {
  const st = app.state;
  const q = app.settingsQuery.trim().toLowerCase();
  const count = customCount();
  const activePreset = activePresetId();

  const searchInput = h('input', {
    id: 'settings-search',
    type: 'search',
    class: 'search-box__input',
    placeholder: 'Search settings...',
    'aria-label': 'Search settings',
    value: app.settingsQuery,
    oninput: (e) => {
      app.settingsQuery = e.target.value;
      const pos = e.target.selectionStart;
      render({ animate: false });
      const fresh = document.getElementById('settings-search');
      if (fresh) {
        fresh.focus();
        if (pos != null) fresh.setSelectionRange(pos, pos);
      }
    },
  });

  const head = h(
    'div',
    { class: 'page__head' },
    h(
      'div',
      {},
      h('h1', { class: 'page__title' }, 'Settings'),
      h('p', { class: 'page__sub' }, 'Matched to your hardware. Changes save automatically.'),
    ),
    h(
      'div',
      { class: 'settings-controls' },
      h(
        'div',
        { class: 'search-box' },
        h('span', { class: 'search-box__icon', 'aria-hidden': 'true' }, svg(icons.search)),
        searchInput,
        app.settingsQuery
          ? h(
              'button',
              {
                class: 'search-box__clear',
                type: 'button',
                'aria-label': 'Clear search',
                onclick: () => {
                  app.settingsQuery = '';
                  render({ animate: false });
                  document.getElementById('settings-search')?.focus();
                },
              },
              svg(icons.x),
            )
          : null,
      ),
      h(
        'button',
        {
          id: 'reset-auto-btn',
          class: 'btn btn--sm',
          type: 'button',
          disabled: count === 0 || null,
          onclick: resetAll,
        },
        count > 0 ? `Reset ${count} to Auto` : 'All on Auto',
      ),
    ),
  );

  // Search results mode: searches across ALL categories including Advanced.
  if (q) {
    const matches = st.settings.filter((s) => matchesQuery(s, q));
    return h(
      'div',
      { class: 'page' },
      head,
      matches.length
        ? h(
            'section',
            { class: 'section' },
            h(
              'div',
              { class: 'section__head' },
              h('h2', { class: 'section__title' }, `${matches.length} matching setting${matches.length === 1 ? '' : 's'}`),
              h('span', { class: 'section__meta' }, 'Includes advanced settings'),
            ),
            h('div', { class: 'panel' }, matches.map((def) => settingRow(def, { showGroup: true }))),
          )
        : h(
            'div',
            { class: 'empty-search' },
            svg(icons.search),
            h('p', { class: 'empty-search__title' }, `No settings match "${app.settingsQuery.trim()}"`),
            h('p', { class: 'empty-search__sub' }, 'Try searching for resolution, FPS, upscaler, controller, or intro.'),
            h(
              'button',
              {
                class: 'btn btn--sm',
                type: 'button',
                onclick: () => {
                  app.settingsQuery = '';
                  render({ animate: false });
                },
              },
              'Clear search',
            ),
          ),
    );
  }

  // Normal browsable mode: Quick Presets + Category tabs + collapsible Advanced.
  const groups = st.groups.filter((g) => st.settings.some((s) => s.group === g.id));
  if (!groups.some((g) => g.id === app.settingsGroup)) {
    app.settingsGroup = groups[0]?.id || 'display';
  }
  const groupSettings = st.settings.filter((s) => s.group === app.settingsGroup);
  const basicSettings = groupSettings.filter((s) => !s.advanced);
  const advancedSettings = groupSettings.filter((s) => s.advanced);

  const subtabs = h(
    'div',
    { class: 'subtabs', role: 'tablist', 'aria-label': 'Setting categories' },
    groups.map((g) => {
      const selected = g.id === app.settingsGroup;
      return h(
        'button',
        {
          class: 'subtab',
          type: 'button',
          role: 'tab',
          tabindex: selected ? '0' : '-1',
          'data-group': g.id,
          'aria-selected': String(selected),
          onclick: () => {
            app.settingsGroup = g.id;
            render({ animate: false });
          },
        },
        groupLabel(g),
        customCount(g.id) > 0
          ? h('span', { class: 'subtab__count', title: `${customCount(g.id)} custom` }, String(customCount(g.id)))
          : null,
      );
    }),
  );
  wireTablistKeys(subtabs, '.subtab', 'horizontal');

  const presets = h(
    'div',
    { class: 'presets', role: 'group', 'aria-label': 'Quick presets' },
    [
      { id: 'recommended', title: 'Recommended', desc: 'Balanced automatically for your graphics card' },
      { id: 'fps', title: 'Smoother FPS', desc: 'Lighter settings for higher frame rates' },
      { id: 'sharp', title: 'Sharper image', desc: 'Higher upscaling and full textures' },
    ].map((p) =>
      h(
        'button',
        {
          class: 'preset',
          type: 'button',
          'data-preset': p.id,
          'aria-pressed': String(activePreset === p.id),
          onclick: () => applyPreset(p.id),
        },
        h('span', { class: 'preset__title' }, p.title, activePreset === p.id ? h('span', { class: 'pill pill--accent' }, 'Active') : null),
        h('span', { class: 'preset__desc' }, p.desc),
      ),
    ),
  );

  return h(
    'div',
    { class: 'page' },
    head,
    presets,
    subtabs,
    basicSettings.length ? h('div', { class: 'panel' }, basicSettings.map((def) => settingRow(def))) : null,
    advancedSettings.length
      ? h(
          'section',
          { class: 'section' },
          h(
            'button',
            {
              class: 'advanced-toggle',
              type: 'button',
              'aria-expanded': String(app.advanced),
              onclick: () => {
                app.advanced = !app.advanced;
                localStorage.setItem('advanced', app.advanced ? '1' : '0');
                render({ animate: false });
              },
            },
            h(
              'span',
              { class: 'advanced-toggle__left' },
              'Advanced settings',
              h('span', { class: 'pill num' }, String(advancedSettings.length)),
            ),
            svg('<svg class="advanced-toggle__chev" viewBox="0 0 10 10"><path d="M1.5 3.5L5 7l3.5-3.5"/></svg>'),
          ),
          app.advanced ? h('div', { class: 'panel' }, advancedSettings.map((def) => settingRow(def))) : null,
        )
      : null,
  );
}

async function resetAll() {
  const before = app.state.settings.filter((s) => isCustomized(s)).map((s) => [s.id, s.value]);
  if (!before.length) {
    toast('All settings are already on Auto.');
    return;
  }
  app.state = await call('settings_reset');
  render({ animate: false });
  toast('Settings reset to Recommended (Auto).', {
    action: {
      label: 'Undo',
      run: async () => {
        for (const [id, value] of before) app.state = await call('settings_set', { id, value });
        render({ animate: false });
      },
    },
    timeout: 7000,
  });
}

// ----------------------------------------------------------------- mods

function syncModsSummary(modsState) {
  if (!app.state || !modsState) return;
  app.state = {
    ...app.state,
    modsSummary: {
      enabled: Boolean(modsState.enabled),
      activeCount: Number(modsState.activeCount || 0),
      totalCount: Number(modsState.totalCount || 0),
    },
  };
}

async function loadMods() {
  try {
    app.mods = await invoke('mods_list');
    syncModsSummary(app.mods);
  } catch {
    app.mods = null;
  }
  paintSidebar();
  if (app.view === 'mods' || app.view === 'play') render({ animate: false });
}

async function setModsEnabled(enabled) {
  try {
    app.mods = await call('mods_set_enabled', { enabled });
    syncModsSummary(app.mods);
    toast(enabled ? 'Mod loading enabled.' : 'Mods paused for the next launch.');
    render({ animate: false });
  } catch {
    render({ animate: false });
  }
}

async function toggleModItem(mod, enabled) {
  try {
    app.mods = await call('mods_toggle', { id: mod.id, enabled });
    syncModsSummary(app.mods);
    toast(enabled ? `Enabled ${mod.name}.` : `Disabled ${mod.name}.`);
    render({ animate: false });
  } catch {
    render({ animate: false });
  }
}

async function addModsFromPaths(paths) {
  if (!Array.isArray(paths) || !paths.length) return;
  try {
    app.mods = await call('mods_add', { paths });
    syncModsSummary(app.mods);
    toast(paths.length === 1 ? 'Mod added to the mods folder.' : 'Mods added to the mods folder.');
    render({ animate: false });
  } catch {
    /* error toast shown */
  }
}

async function pickAndAddMods() {
  const paths = await invoke('pick_mod_files').catch(() => []);
  if (Array.isArray(paths) && paths.length) {
    await addModsFromPaths(paths);
  }
}

async function removeModItem(mod) {
  try {
    app.mods = await call('mods_remove', { id: mod.id });
    syncModsSummary(app.mods);
    toast(`Removed ${mod.name}.`);
    render({ animate: false });
  } catch {
    /* error toast shown */
  }
}

function modKindBadge(kind) {
  if (kind === 'asi') return '.asi';
  if (kind === 'proxy') return 'Proxy';
  return '.dll';
}

function modRow(mod, masterEnabled, gameRunning) {
  const effectiveActive = mod.managed ? masterEnabled && mod.enabled : mod.enabled;
  const row = h('div', { class: `mod-row${effectiveActive ? '' : ' mod-row--off'}` });

  const removeBtn = mod.managed
    ? h(
        'button',
        {
          class: 'btn btn--quiet btn--sm',
          type: 'button',
          disabled: gameRunning || null,
          title: gameRunning ? 'Close the game before removing mods' : `Remove ${mod.fileName}`,
          'aria-label': `Remove ${mod.name}`,
          onclick: () => {
            if (row.querySelector('.tool__confirm')) return;
            const closeBox = () => {
              box.remove();
              removeBtn.focus();
            };
            const box = h(
              'div',
              {
                class: 'tool__confirm',
                role: 'alertdialog',
                'aria-label': `Remove ${mod.name}`,
                onkeydown: (e) => {
                  if (e.key === 'Escape') closeBox();
                },
              },
              h('span', {}, `Delete ${mod.fileName} from disk? You can always add it again later.`),
              h(
                'span',
                { class: 'tool__actions' },
                h('button', { class: 'btn btn--quiet btn--sm', type: 'button', onclick: closeBox }, 'Cancel'),
                h(
                  'button',
                  {
                    class: 'btn btn--danger btn--sm',
                    type: 'button',
                    onclick: () => {
                      box.remove();
                      removeModItem(mod);
                    },
                  },
                  'Delete',
                ),
              ),
            );
            row.append(box);
            box.querySelector('.btn--danger')?.focus({ focusVisible: false });
          },
        },
        svg(icons.trash),
      )
    : h(
        'button',
        {
          class: 'btn btn--quiet btn--sm',
          type: 'button',
          onclick: () => call('reveal', { path: mod.path }),
        },
        'Show file',
      );

  const controls = h(
    'div',
    { class: 'mod-row__controls' },
    mod.managed
      ? h('input', {
          type: 'checkbox',
          class: 'toggle',
          'aria-label': `Enable ${mod.name}`,
          checked: mod.enabled || null,
          disabled: gameRunning || null,
          title: gameRunning ? 'Close the game before toggling mods' : null,
          onchange: (e) => toggleModItem(mod, e.target.checked),
        })
      : h('span', { class: 'pill' }, 'External'),
    removeBtn,
  );

  const statusPill = !mod.managed
    ? h('span', { class: 'pill pill--warn' }, 'Proxy DLL')
    : !mod.enabled
      ? h('span', { class: 'pill' }, 'Disabled')
      : !masterEnabled
        ? h('span', { class: 'pill pill--warn' }, 'Paused')
        : h('span', { class: 'pill pill--ok' }, 'Active');

  setChildren(
    row,
    h(
      'div',
      { class: 'mod-row__info' },
      h(
        'div',
        { class: 'mod-row__head' },
        h('span', { class: 'mod-row__name' }, mod.name),
        h('span', { class: 'pill mono' }, modKindBadge(mod.kind)),
        statusPill,
      ),
      h(
        'div',
        { class: 'mod-row__meta' },
        h('span', { class: 'mono' }, mod.fileName),
        mod.sizeBytes ? h('span', { class: 'num' }, bytes(mod.sizeBytes)) : null,
        mod.note ? h('span', {}, mod.note) : null,
      ),
    ),
    controls,
  );

  return row;
}

function modsView() {
  const running = Boolean(app.state?.running);
  const head = h(
    'div',
    { class: 'page__head' },
    h(
      'div',
      {},
      h('h1', { class: 'page__title' }, 'Mods'),
      h('p', { class: 'page__sub' }, 'Add, toggle, or pause .dll and .asi mods safely without touching game files.'),
    ),
    h(
      'div',
      { class: 'settings-controls' },
      h(
        'button',
        { class: 'btn btn--sm', type: 'button', onclick: () => call('tools_run', { id: 'open_mods' }) },
        svg(icons.folder),
        'Open folder',
      ),
      h(
        'button',
        {
          class: 'btn btn--primary btn--sm',
          type: 'button',
          disabled: running || null,
          title: running ? 'Close the game before adding mods' : null,
          onclick: pickAndAddMods,
        },
        svg(icons.plus),
        'Add mod',
      ),
    ),
  );

  if (!app.mods) {
    return h('div', { class: 'page' }, head, h('div', { class: 'scan' }, h('span', { class: 'spinner' }), 'Scanning mods folder...'));
  }

  const m = app.mods;
  const masterBar = h(
    'section',
    { class: `mods-bar${m.enabled ? '' : ' mods-bar--paused'}` },
    h(
      'div',
      { class: 'mods-bar__left' },
      h(
        'span',
        { class: 'mods-bar__title' },
        'Load mods on launch',
        m.enabled
          ? h('span', { class: 'pill pill--ok num' }, `${m.activeCount} active`)
          : h('span', { class: 'pill pill--warn' }, 'Paused'),
      ),
      h(
        'span',
        { class: 'mods-bar__sub' },
        m.enabled
          ? 'Active mods in your mods folder load automatically when you click Play.'
          : 'All managed mods are paused (files stay safe on disk). Safe mode also skips mods.',
      ),
    ),
    h(
      'div',
      { class: 'mods-bar__right' },
      h('input', {
        type: 'checkbox',
        class: 'toggle',
        'aria-label': 'Load mods on launch',
        checked: m.enabled || null,
        onchange: (e) => setModsEnabled(e.target.checked),
      }),
    ),
  );

  const listSection = m.mods.length
    ? h(
        'section',
        { class: 'section' },
        h(
          'div',
          { class: 'section__head' },
          h('h2', { class: 'section__title' }, `Installed mods (${m.mods.length})`),
          h('button', { class: 'link', type: 'button', style: { fontSize: '12px' }, onclick: loadMods }, 'Refresh'),
        ),
        h('div', { class: 'panel' }, m.mods.map((mod) => modRow(mod, m.enabled, running))),
        h(
          'div',
          { class: `mods-drop${app.modsDragOver ? ' is-over' : ''}` },
          h(
            'div',
            { class: 'mods-drop__text' },
            h('span', { class: 'mods-drop__title' }, 'Drop .dll or .asi files here to install'),
            h('span', {}, 'Only install mods from authors you trust. Toggle any mod off if the game crashes.'),
          ),
          h(
            'button',
            { class: 'btn btn--sm', type: 'button', disabled: running || null, onclick: pickAndAddMods },
            svg(icons.plus),
            'Choose files',
          ),
        ),
      )
    : h(
        'div',
        { class: `mods-empty${app.modsDragOver ? ' is-over' : ''}` },
        h('div', { html: modsEmpty }),
        h('h2', { class: 'mods-empty__title' }, 'No mods installed yet'),
        h(
          'p',
          { class: 'mods-empty__sub' },
          'Drop .dll or .asi mod files into this window, or click Add mod to copy them into your Cesium mods folder.',
        ),
        h(
          'div',
          { class: 'mods-empty__actions' },
          h(
            'button',
            { class: 'btn btn--primary btn--sm', type: 'button', disabled: running || null, onclick: pickAndAddMods },
            svg(icons.plus),
            'Add mod',
          ),
          h(
            'button',
            { class: 'btn btn--sm', type: 'button', onclick: () => call('tools_run', { id: 'open_mods' }) },
            svg(icons.folder),
            'Open mods folder',
          ),
        ),
      );

  const hostInput = h('input', {
    class: 'mod-field__input',
    type: 'text',
    value: m.hostName || '',
    placeholder: 'Leave blank for default',
    'aria-label': 'Compatibility host process name',
  });
  const asiInput = h('input', {
    class: 'mod-field__input',
    type: 'text',
    value: m.asiHosts || '',
    placeholder: 'e.g. ScriptHook.dll',
    'aria-label': 'ASI plugin host DLLs',
  });

  const advSection = h(
    'section',
    { class: 'section' },
    h(
      'button',
      {
        class: 'advanced-toggle',
        type: 'button',
        'aria-expanded': String(app.modsAdvanced),
        onclick: () => {
          app.modsAdvanced = !app.modsAdvanced;
          render({ animate: false });
        },
      },
      h('span', { class: 'advanced-toggle__left' }, 'Advanced mod compatibility'),
      svg('<svg class="advanced-toggle__chev" viewBox="0 0 10 10"><path d="M1.5 3.5L5 7l3.5-3.5"/></svg>'),
    ),
    app.modsAdvanced
      ? h(
          'div',
          { class: 'panel' },
          h(
            'form',
            {
              class: 'mod-adv-form',
              onsubmit: async (e) => {
                e.preventDefault();
                try {
                  app.mods = await call('mods_set_advanced', {
                    hostName: hostInput.value,
                    asiHosts: asiInput.value,
                  });
                  toast('Mod compatibility options saved.');
                  render({ animate: false });
                } catch {
                  /* error toast shown */
                }
              },
            },
            h(
              'div',
              { class: 'mod-field' },
              h('label', { class: 'mod-field__label' }, 'Host process name (optional)'),
              h('span', { class: 'mod-field__help' }, 'Some mods check the executable name at load time. Enter a plain filename only if a mod instructs you to.'),
              hostInput,
            ),
            h(
              'div',
              { class: 'mod-field' },
              h('label', { class: 'mod-field__label' }, 'ASI plugin host DLLs (optional)'),
              h('span', { class: 'mod-field__help' }, 'Comma-separated DLL names that load .asi files beside themselves so Cesium does not load them twice.'),
              asiInput,
            ),
            h(
              'div',
              { class: 'row-actions' },
              h('button', { class: 'btn btn--primary btn--sm', type: 'submit' }, 'Save options'),
              h('span', { class: 'muted', style: { fontSize: '12px' } }, 'Applied on the next game start.'),
            ),
          ),
        )
      : null,
  );

  return h('div', { class: 'page' }, head, masterBar, listSection, advSection);
}

// Tauri native file drag-and-drop support on the Mods screen.
listen('tauri://drag-enter', () => {
  if (app.view === 'mods') {
    app.modsDragOver = true;
    render({ animate: false });
  }
});
listen('tauri://drag-leave', () => {
  if (app.modsDragOver) {
    app.modsDragOver = false;
    render({ animate: false });
  }
});
listen('tauri://drag-drop', (payload) => {
  app.modsDragOver = false;
  const paths = Array.isArray(payload) ? payload : payload?.paths;
  if (app.view === 'mods' && Array.isArray(paths) && paths.length) {
    addModsFromPaths(paths);
  } else if (app.view === 'mods') {
    render({ animate: false });
  }
});

// ---------------------------------------------------------------- tools

async function loadTools() {
  try {
    app.tools = await invoke('tools_list');
  } catch {
    app.tools = [];
  }
  paintSidebar();
  if (app.view === 'tools' || app.view === 'play') render({ animate: false });
}

async function runTool(id, button) {
  const original = button ? [...button.childNodes] : null;
  if (button) {
    button.disabled = true;
    button.replaceChildren(h('span', { class: 'spinner' }), 'Working...');
  }
  try {
    const res = await call('tools_run', { id });
    const path = res.path;
    const isUrl = path && path.startsWith('https://');
    if (isUrl && res.ok) {
      await call('open_url', { url: path });
    }
    toast(res.message, {
      error: !res.ok,
      action: path && !isUrl ? { label: 'Show folder', run: () => call('reveal', { path }) } : null,
      timeout: path ? 8000 : 4600,
    });
  } catch {
    /* toast shown */
  } finally {
    if (button) {
      button.disabled = false;
      button.replaceChildren(...original);
    }
    if (id === 'clear_cache' || id === 'nv_heap') {
      const fresh = await invoke('launcher_state', { refresh: id === 'nv_heap' }).catch(() => null);
      if (fresh) {
        app.state = fresh;
        render({ animate: false });
      }
    }
    await loadTools();
  }
}

function toolRow(t) {
  const btn = h(
    'button',
    {
      class: `btn btn--sm${t.suggested ? ' btn--primary' : ''}`,
      type: 'button',
      disabled: t.disabledReason ? true : null,
      title: t.needsAdmin ? 'Windows will ask for administrator permission' : null,
    },
    t.needsAdmin ? svg(icons.shield) : null,
    t.action,
  );
  const row = h(
    'div',
    { class: 'tool' },
    h(
      'div',
      { class: 'tool__text' },
      h(
        'div',
        { class: 'tool__head' },
        h('span', { class: 'tool__label' }, t.label),
        t.status ? h('span', { class: 'pill num' }, t.status) : null,
        t.needsAdmin ? h('span', { class: 'pill', title: 'Windows will show an administrator prompt' }, 'Admin') : null,
      ),
      h('span', { class: 'tool__help' }, t.disabledReason || t.help),
    ),
    h('div', { class: 'tool__actions' }, btn),
  );
  btn.addEventListener('click', () => {
    if (!t.confirm) return runTool(t.id, btn);
    if (row.querySelector('.tool__confirm')) return;
    const closeBox = () => {
      box.remove();
      btn.focus();
    };
    const box = h(
      'div',
      {
        class: 'tool__confirm',
        role: 'alertdialog',
        'aria-label': t.label,
        onkeydown: (e) => {
          if (e.key === 'Escape') closeBox();
        },
      },
      h('span', {}, t.confirm),
      h(
        'span',
        { class: 'tool__actions' },
        h('button', { class: 'btn btn--quiet btn--sm', type: 'button', onclick: closeBox }, 'Cancel'),
        h(
          'button',
          {
            class: `btn ${t.id === 'clear_cache' ? 'btn--danger' : 'btn--primary'} btn--sm`,
            type: 'button',
            onclick: () => {
              box.remove();
              runTool(t.id, btn);
            },
          },
          t.action,
        ),
      ),
    );
    row.append(box);
    box.querySelector('.btn--sm:last-child').focus({ focusVisible: false });
  });
  return row;
}

function rebuildShadersRow() {
  const sc = shaderState();
  const preparing = isPreparing();
  const disabledReason = app.state?.running
    ? 'Close the game first.'
    : preparing
      ? 'Shader setup is already running.'
      : !sc.canPrepare
        ? sc.reason || 'Fix the issue on the Play tab first.'
        : null;
  const status = sc.cacheBytes > 0 ? bytes(sc.cacheBytes) : sc.status === 'cold' ? 'Not built yet' : null;
  const label = sc.status === 'cold' ? 'Prepare shader cache' : 'Rebuild shader cache';
  const action = sc.status === 'cold' ? 'Prepare' : 'Rebuild';

  return h(
    'div',
    { class: 'tool' },
    h(
      'div',
      { class: 'tool__text' },
      h('div', { class: 'tool__head' }, h('span', { class: 'tool__label' }, label), status ? h('span', { class: 'pill num' }, status) : null),
      h('span', { class: 'tool__help' }, disabledReason || 'Builds graphics shaders from your game files so the game starts smoothly.'),
    ),
    h(
      'div',
      { class: 'tool__actions' },
      h(
        'button',
        {
          class: 'btn btn--sm',
          type: 'button',
          disabled: Boolean(disabledReason) || null,
          onclick: () => {
            go('play');
            startPrepare({ repair: sc.status !== 'cold', autoPlay: false });
          },
        },
        svg(icons.refresh),
        action,
      ),
    ),
  );
}

function dlssToolRow() {
  const dlss = dlssState();
  if (!dlss || !dlss.supported) return null;
  const downloading = isDownloadingDlss();
  const statusText = downloading ? 'Downloading' : dlss.ready ? 'Installed' : 'Not installed';
  const sizeText = dlss.downloadBytes > 0 ? bytes(dlss.downloadBytes) : '';
  const helpText = dlss.ready
    ? `Official NVIDIA DLSS ${dlss.sdkVersion} files are installed in bin\\dlss.`
    : app.state?.running
      ? 'Close the game before installing NVIDIA DLSS files.'
      : `Optional. Download official NVIDIA DLSS ${dlss.sdkVersion} from GitHub${sizeText ? ` (${sizeText})` : ''} with your permission, or import local DLLs.`;

  return h(
    'div',
    { class: 'tool' },
    h(
      'div',
      { class: 'tool__text' },
      h(
        'div',
        { class: 'tool__head' },
        h('span', { class: 'tool__label' }, 'NVIDIA DLSS runtime'),
        h('span', { class: `pill${dlss.ready ? ' pill--ok' : ''}` }, statusText),
      ),
      h('span', { class: 'tool__help' }, helpText),
    ),
    h(
      'div',
      { class: 'tool__actions' },
      dlss.ready
        ? h(
            'button',
            {
              class: 'btn btn--sm',
              type: 'button',
              onclick: () => call('reveal', { path: dlss.dir }),
            },
            svg(icons.folder),
            'Open folder',
          )
        : [
            h(
              'button',
              {
                class: 'btn btn--sm',
                type: 'button',
                disabled: Boolean(app.state?.running) || null,
                onclick: () => {
                  app.dlssDismissed = false;
                  go('play');
                },
              },
              svg(icons.download),
              downloading ? 'View progress' : 'Set up',
            ),
            h(
              'button',
              {
                class: 'btn btn--quiet btn--sm',
                type: 'button',
                disabled: Boolean(app.state?.running || downloading) || null,
                onclick: importDlssFolder,
              },
              'Import',
            ),
          ],
    ),
  );
}

function folderShortcut(t) {
  const subtitle = t.disabledReason || t.help;
  return h(
    'button',
    {
      class: 'folder-btn',
      type: 'button',
      disabled: t.disabledReason ? true : null,
      title: subtitle,
      onclick: (e) => runTool(t.id, e.currentTarget),
    },
    svg(icons.folder),
    h('span', { class: 'folder-btn__text' }, h('span', {}, t.label), h('span', { class: 'folder-btn__sub' }, subtitle)),
  );
}

function toolsView() {
  const head = h(
    'div',
    { class: 'page__head' },
    h(
      'div',
      {},
      h('h1', { class: 'page__title' }, 'Tools'),
      h('p', { class: 'page__sub' }, 'One-click fixes for crashes, shader cache management, and quick links to your folders.'),
    ),
  );

  if (!app.tools) {
    return h('div', { class: 'page' }, head, h('div', { class: 'scan' }, h('span', { class: 'spinner' }), 'Checking your PC...'));
  }

  const folders = app.tools.filter((t) => FOLDER_TOOL_IDS.has(t.id));
  const nonFolders = app.tools.filter((t) => !FOLDER_TOOL_IDS.has(t.id));
  const recommended = nonFolders.filter((t) => t.suggested);
  const rest = nonFolders.filter((t) => !t.suggested);
  const systemTools = rest.filter((t) => SYSTEM_TOOL_IDS.has(t.id));
  const maintTools = rest.filter((t) => !SYSTEM_TOOL_IDS.has(t.id));

  return h(
    'div',
    { class: 'page' },
    head,
    recommended.length
      ? h(
          'section',
          { class: 'section' },
          h(
            'div',
            { class: 'section__head' },
            h('h2', { class: 'section__title' }, 'Recommended for this PC'),
            h('span', { class: 'section__meta' }, 'Helps prevent crashes'),
          ),
          h('div', { class: 'panel panel--warn' }, recommended.map(toolRow)),
        )
      : null,
    systemTools.length
      ? h(
          'section',
          { class: 'section' },
          h('div', { class: 'section__head' }, h('h2', { class: 'section__title' }, 'Crash and performance fixes')),
          h('div', { class: 'panel' }, systemTools.map(toolRow)),
        )
      : null,
    h(
      'section',
      { class: 'section' },
      h('div', { class: 'section__head' }, h('h2', { class: 'section__title' }, 'Shader cache and diagnostics')),
      h('div', { class: 'panel' }, rebuildShadersRow(), dlssToolRow(), maintTools.map(toolRow)),
    ),
    folders.length
      ? h(
          'section',
          { class: 'section' },
          h('div', { class: 'section__head' }, h('h2', { class: 'section__title' }, 'Open folders')),
          h('div', { class: 'folders-bar' }, folders.map(folderShortcut)),
        )
      : null,
  );
}

// --------------------------------------------------------------- render

let lastViewKey = '';
function render({ animate = true } = {}) {
  if (!app.state) return;
  paintSidebar();
  const key = `${app.view}|${app.state.firstRun}|${app.onboardStep}`;
  const view =
    app.view === 'mods'
      ? modsView()
      : app.view === 'settings'
        ? settingsView()
        : app.view === 'tools'
          ? toolsView()
          : homeView();
  if (!animate || key === lastViewKey) view.style.animation = 'none';
  lastViewKey = key;
  main.replaceChildren(view);
}

// Shortcut: press "/" on Settings to jump to search.
document.addEventListener('keydown', (e) => {
  if (e.key !== '/' || app.view !== 'settings' || app.state?.firstRun) return;
  const tag = document.activeElement?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA') return;
  e.preventDefault();
  document.getElementById('settings-search')?.focus();
});

// Keep elapsed timers updated while running or preparing shaders.
setInterval(() => {
  if (isPreparing()) {
    updateProgressElements();
  } else if (isLaunchingWarmup()) {
    updateLaunchProgressElements();
  } else if (app.state?.running && app.view === 'play') {
    render({ animate: false });
  }
}, 1000);

// Refresh controllers, running status, and shader cache when window regains focus.
window.addEventListener('focus', async () => {
  if (!app.state || app.state.firstRun || isPreparing()) return;
  const next = await invoke('launcher_state').catch(() => null);
  if (!next) return;
  const changed =
    JSON.stringify(next.hardware.controllers) !== JSON.stringify(app.state.hardware.controllers) ||
    Boolean(next.running) !== Boolean(app.state.running) ||
    next.shaderCache?.status !== app.state.shaderCache?.status ||
    next.shaderCache?.code !== app.state.shaderCache?.code ||
    next.dlss?.ready !== app.state.dlss?.ready ||
    next.dlss?.downloading !== app.state.dlss?.downloading;
  app.state = next;
  if (changed && app.view !== 'settings') render({ animate: false });
});

async function boot() {
  try {
    app.state = await invoke('launcher_state');
  } catch (e) {
    sidebar.hidden = true;
    main.replaceChildren(
      h(
        'div',
        { class: 'onboard' },
        h('h1', { class: 'page__title' }, 'Cesium could not start'),
        h('p', { class: 'problem', role: 'alert' }, String(e)),
        h(
          'div',
          { class: 'row-actions' },
          h('button', { class: 'btn btn--primary', type: 'button', onclick: () => location.reload() }, svg(icons.refresh), 'Try again'),
        ),
      ),
    );
    reveal(() => invoke('ui_ready'));
    return;
  }
  if (app.state.shaderCache?.status === 'preparing') {
    app.preparing = true;
    app.prepStartedAt = Date.now();
  }
  if (app.state.dlss?.downloading) {
    app.dlssDownloading = true;
  }
  render();
  loadTools();
  reveal(() => invoke('ui_ready'));
}

boot();

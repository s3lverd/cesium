// Setup, maintenance, and uninstall dialog screens. One screen at a time.

import { invoke, listen } from './lib/bridge.js';
import { createEtaTracker } from './lib/eta.js';
import { h, svg, icons, titlebar, bytes, buildName, shortCommit, reveal } from './lib/ui.js';

const stage = document.querySelector('.stage');
let barEl = titlebar({ title: 'Cesium Setup' });
document.body.prepend(barEl);

const s = {
  info: null,
  setup: null,
  dir: '',
  check: null,
  desktop: true,
  startMenu: true,
  useLegacy: false,
  action: 'install', // install | update | repair | downgrade
  fromSetupUninstall: false,
};

let screenToken = 0;
function show(build) {
  const token = ++screenToken;
  const old = stage.firstElementChild;
  const next = () => {
    if (token !== screenToken) return;
    const el = build();
    el.classList.add('screen');
    stage.replaceChildren(el);
    el.querySelector('[data-autofocus]')?.focus({ focusVisible: false });
  };
  if (old && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    old.classList.add('is-leaving');
    setTimeout(next, 110);
  } else next();
}

function setWindowBusy(busy) {
  const closeBtn = barEl.querySelector('.wbtn--close');
  if (closeBtn) closeBtn.disabled = Boolean(busy);
}

function dialog({ body, left = null, right = null }) {
  return h(
    'section',
    {},
    h('div', { class: 'setup-body' }, body),
    left || right
      ? h(
          'footer',
          { class: 'setup-foot' },
          h('div', { class: 'setup-foot__left' }, left),
          h('div', { class: 'setup-foot__right' }, right),
        )
      : null,
  );
}

function buildMeta(payload, extra = null) {
  const c = shortCommit(payload.build);
  const parts = [buildName(payload.build), extra || `${bytes(payload.sizeBytes)} needed`].filter(Boolean).join(' · ');
  return h(
    'div',
    { class: 'setup-meta' },
    h('span', { class: 'num' }, parts),
    c ? h('span', { class: 'setup-meta__commit mono' }, c) : null,
  );
}

function pathStrip(dir) {
  return h(
    'div',
    { class: 'path-strip' },
    h(
      'div',
      { class: 'path-strip__main' },
      h('span', { class: 'path-strip__label' }, 'Install folder'),
      h('span', { class: 'path-strip__value path', title: dir }, dir),
    ),
    h(
      'button',
      {
        class: 'btn btn--quiet btn--sm',
        type: 'button',
        onclick: () => invoke('reveal', { path: dir }).catch(() => {}),
      },
      'Open folder',
    ),
  );
}

function wireActionMenuKeys(menu) {
  menu.addEventListener('keydown', (e) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return;
    const rows = [...menu.querySelectorAll('.action-row:not(:disabled)')];
    if (!rows.length) return;
    const idx = rows.indexOf(document.activeElement);
    e.preventDefault();
    if (e.key === 'Home') return rows[0]?.focus();
    if (e.key === 'End') return rows[rows.length - 1]?.focus();
    const dir = e.key === 'ArrowDown' ? 1 : -1;
    const next = idx < 0 ? 0 : (idx + dir + rows.length) % rows.length;
    rows[next]?.focus();
  });
  return menu;
}

function actionRow({ icon, title, desc, tone = '', autofocus = false, disabled = false, onclick }) {
  const cls = ['action-row', tone ? `action-row--${tone}` : ''].filter(Boolean).join(' ');
  return h(
    'button',
    {
      class: cls,
      type: 'button',
      'data-autofocus': autofocus || null,
      disabled: disabled || null,
      onclick,
    },
    h('span', { class: 'action-row__icon', 'aria-hidden': 'true' }, svg(icon)),
    h(
      'span',
      { class: 'action-row__text' },
      h('span', { class: 'action-row__title' }, title),
      h('span', { class: 'action-row__desc' }, desc),
    ),
    h('span', { class: 'action-row__arrow', 'aria-hidden': 'true' }, svg(icons.chevronRight)),
  );
}

function checkFeedback(check) {
  if (!check) return [];
  const items = [];
  if (check.error) items.push(h('p', { class: 'warn', role: 'alert' }, check.error.message));
  for (const w of check.warnings || []) {
    items.push(h('p', { class: 'fine' }, w.message));
  }
  return items;
}

// ---------------------------------------------------------------- setup

async function startSetup() {
  s.fromSetupUninstall = false;
  s.setup = await invoke('setup_inspect');
  const { relation, existing, legacy, defaultDir } = s.setup;
  s.dir = existing?.dir || defaultDir;
  s.startMenu = true;
  if (existing) {
    // Preserve the user's Desktop shortcut choice on update and repair instead
    // of re-creating an icon they deleted.
    s.desktop = Boolean(existing.hasDesktopShortcut);
  } else {
    s.desktop = true;
  }
  if (relation === 'fresh' && legacy) {
    s.useLegacy = true;
    s.dir = legacy.dir;
  } else {
    s.useLegacy = false;
  }
  s.check = await invoke('setup_check_dir', { dir: s.dir });

  if (existing?.damaged) return show(damagedScreen);
  if (relation === 'upgrade') return show(updateScreen);
  if (relation === 'same') return show(sameScreen);
  if (relation === 'downgrade') return show(downgradeScreen);
  return show(welcomeScreen);
}

function folderCard() {
  const c = s.check;
  const shownDir = c?.resolvedDir || s.dir;
  return h(
    'div',
    { class: 'card' },
    h(
      'div',
      { class: 'folder-row' },
      h(
        'div',
        { class: 'folder-row__info' },
        h('span', { class: 'folder-row__label' }, 'Install folder'),
        h('span', { class: 'folder-row__path path', title: shownDir }, shownDir),
      ),
      h('button', { class: 'btn btn--sm', type: 'button', onclick: changeFolder }, 'Change'),
    ),
    ...checkFeedback(c),
  );
}

async function changeFolder() {
  const picked = await invoke('pick_folder', { start: s.check?.resolvedDir || s.dir });
  if (!picked) return;
  s.dir = picked;
  s.useLegacy = Boolean(s.setup.legacy && picked === s.setup.legacy.dir);
  s.check = await invoke('setup_check_dir', { dir: picked });
  if (s.setup.existing?.damaged) return show(damagedScreen);
  if (s.setup.relation === 'fresh') return show(welcomeScreen);
  if (s.setup.relation === 'same') return show(sameScreen);
  if (s.setup.relation === 'downgrade') return show(downgradeScreen);
  return show(updateScreen);
}

function welcomeScreen() {
  const { payload, legacy } = s.setup;
  const legacyChoice = legacy
    ? h(
        'div',
        { class: 'choices', role: 'radiogroup', 'aria-label': 'Install location' },
        h(
          'label',
          { class: 'choice' },
          h('input', {
            type: 'radio',
            name: 'where',
            checked: s.useLegacy || null,
            onchange: async () => {
              s.useLegacy = true;
              s.dir = legacy.dir;
              s.check = await invoke('setup_check_dir', { dir: s.dir });
              show(welcomeScreen);
            },
          }),
          h(
            'div',
            { class: 'choice__text' },
            h('span', { class: 'choice__title' }, 'Update existing Cesium folder'),
            h('span', { class: 'choice__note path' }, legacy.dir),
            h('span', { class: 'choice__note' }, `Keeps your saves and ${bytes(legacy.dataBytes)} of saved shaders.`),
          ),
        ),
        h(
          'label',
          { class: 'choice' },
          h('input', {
            type: 'radio',
            name: 'where',
            checked: !s.useLegacy || null,
            onchange: async () => {
              s.useLegacy = false;
              s.dir = s.setup.defaultDir;
              s.check = await invoke('setup_check_dir', { dir: s.dir });
              show(welcomeScreen);
            },
          }),
          h(
            'div',
            { class: 'choice__text' },
            h('span', { class: 'choice__title' }, 'Install in a new folder'),
            h('span', { class: 'choice__note' }, 'Leaves your existing folder untouched.'),
          ),
        ),
      )
    : null;

  return dialog({
    body: [
      h(
        'div',
        { class: 'setup-head' },
        buildMeta(payload),
        h('h1', { class: 'title' }, 'Install Cesium'),
        h('p', { class: 'lede' }, 'Installs Cesium for your Windows account without administrator prompts. First-time shader setup happens inside the launcher.'),
      ),
      legacyChoice,
      !legacy || !s.useLegacy ? folderCard() : checkFeedback(s.check),
    ],
    left: h(
      'label',
      { class: 'check' },
      h('input', { type: 'checkbox', checked: s.desktop || null, onchange: (e) => (s.desktop = e.target.checked) }),
      'Create desktop shortcut',
    ),
    right: [
      h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => invoke('quit') }, 'Cancel'),
      h(
        'button',
        {
          class: 'btn btn--primary btn--lg',
          type: 'button',
          'data-autofocus': true,
          disabled: s.check?.error ? true : null,
          onclick: () => begin('install'),
        },
        'Install Cesium',
      ),
    ],
  });
}

function updateScreen() {
  const { existing, payload } = s.setup;
  return dialog({
    body: [
      h(
        'div',
        { class: 'setup-head' },
        buildMeta(payload),
        h('h1', { class: 'title' }, 'Update Cesium'),
        h(
          'p',
          { class: 'lede' },
          'Update from ',
          h('strong', {}, buildName(existing.build)),
          ' to ',
          h('strong', {}, buildName(payload.build)),
          '.',
        ),
      ),
      h(
        'div',
        { class: 'card' },
        h(
          'div',
          { class: 'folder-row__info' },
          h('span', { class: 'folder-row__label' }, 'Install folder'),
          h('span', { class: 'folder-row__path path', title: existing.dir }, existing.dir),
        ),
        h('p', { class: 'fine' }, 'Your saves, settings, and mods stay untouched. If anything interrupts the update, Cesium restores your previous version.'),
        ...checkFeedback(s.check),
      ),
    ],
    right: [
      h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => invoke('quit') }, 'Not now'),
      h(
        'button',
        {
          class: 'btn btn--primary btn--lg',
          type: 'button',
          'data-autofocus': true,
          disabled: s.check?.error ? true : null,
          onclick: () => begin('update'),
        },
        'Update Cesium',
      ),
    ],
  });
}

function sameScreen() {
  const { existing, payload } = s.setup;
  const ver = payload.build.version && payload.build.version !== '0' ? `v${payload.build.version}` : null;
  const menu = wireActionMenuKeys(
    h(
      'div',
      { class: 'action-menu', role: 'group', 'aria-label': 'Installed version options' },
      actionRow({
        icon: icons.play,
        title: 'Open Cesium',
        desc: 'Start your installed copy and close setup.',
        tone: 'primary',
        autofocus: true,
        onclick: () => openInstalled(existing.dir),
      }),
      actionRow({
        icon: icons.wrench,
        title: 'Repair installation',
        desc: 'Reinstall Cesium files and shortcuts. Saves, settings, and mods stay untouched.',
        disabled: Boolean(s.check?.error),
        onclick: () => begin('repair'),
      }),
      actionRow({
        icon: icons.trash,
        title: 'Uninstall Cesium',
        desc: 'Remove Cesium from this PC. You can choose whether to keep your saves.',
        tone: 'danger',
        onclick: () => startUninstall({ dir: existing.dir, fromSetup: true }),
      }),
    ),
  );

  return dialog({
    body: [
      h(
        'div',
        { class: 'setup-head' },
        buildMeta(payload, ver),
        h('h1', { class: 'title' }, 'This version is already installed'),
        h('p', { class: 'lede' }, `Your PC already has the ${buildName(existing.build)}. Choose what you want to do.`),
      ),
      pathStrip(existing.dir),
      menu,
      ...checkFeedback(s.check),
    ],
    right: h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => invoke('quit') }, 'Close'),
  });
}

function damagedScreen() {
  const { existing, payload } = s.setup;
  const heading = existing.interrupted ? 'Finish interrupted setup' : 'Repair your Cesium installation';
  const lede = existing.interrupted
    ? 'A previous setup stopped before finishing. Repair will recover the folder and install clean files while keeping your saves and settings.'
    : 'Some Cesium files are missing or unreadable. Repair reinstalls them while keeping your saves, settings, and mods.';

  const menu = wireActionMenuKeys(
    h(
      'div',
      { class: 'action-menu', role: 'group', 'aria-label': 'Recovery options' },
      actionRow({
        icon: icons.wrench,
        title: 'Repair installation',
        desc: `Reinstall the ${buildName(payload.build)} in this folder. Saves, settings, and mods stay untouched.`,
        tone: 'primary',
        autofocus: true,
        disabled: Boolean(s.check?.error),
        onclick: () => begin('repair'),
      }),
      actionRow({
        icon: icons.trash,
        title: 'Uninstall Cesium',
        desc: 'Remove this installation from your PC.',
        tone: 'danger',
        onclick: () => startUninstall({ dir: existing.dir, fromSetup: true }),
      }),
    ),
  );

  return dialog({
    body: [
      h(
        'div',
        { class: 'setup-head' },
        buildMeta(payload),
        h('h1', { class: 'title' }, heading),
        h('p', { class: 'lede' }, lede),
      ),
      pathStrip(existing.dir),
      menu,
      ...checkFeedback(s.check),
    ],
    right: h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => invoke('quit') }, 'Close'),
  });
}

function downgradeScreen() {
  const { existing, payload } = s.setup;
  return dialog({
    body: [
      h(
        'div',
        { class: 'setup-head' },
        buildMeta(payload),
        h('h1', { class: 'title' }, 'A newer version is installed'),
        h(
          'p',
          { class: 'lede' },
          'This PC already has ',
          h('strong', {}, buildName(existing.build)),
          '. This installer has the older ',
          h('strong', {}, buildName(payload.build)),
          '.',
        ),
      ),
      h(
        'div',
        { class: 'card' },
        h(
          'div',
          { class: 'folder-row__info' },
          h('span', { class: 'folder-row__label' }, 'Install folder'),
          h('span', { class: 'folder-row__path path', title: existing.dir }, existing.dir),
        ),
        ...checkFeedback(s.check),
      ),
    ],
    left: h(
      'button',
      {
        class: 'btn',
        type: 'button',
        disabled: s.check?.error ? true : null,
        onclick: () => begin('downgrade'),
      },
      'Install older version',
    ),
    right: h(
      'button',
      { class: 'btn btn--primary btn--lg', type: 'button', 'data-autofocus': true, onclick: () => openInstalled(existing.dir) },
      'Keep newer version',
    ),
  });
}

async function openInstalled(dir) {
  try {
    await invoke('setup_launch_installed', { dir });
  } catch (e) {
    show(() => failedScreen({ message: String(e) }, false));
  }
}

// --------------------------------------------------------------- blockers

function waitForBlockers(dir, initialBlockers, { purpose = 'update', onReady, onCancel }) {
  let stopped = false;
  let closing = false;
  let triedGraceful = false;
  let currentList = initialBlockers;

  const closeLabel = (list) => {
    if (list.length === 1 && list[0].name === 'Cesium') {
      return triedGraceful ? 'Force close Cesium' : 'Close Cesium and continue';
    }
    return triedGraceful ? 'Force close apps' : 'Close apps and continue';
  };

  const render = (list) => () => {
    const hasGame = list.some((b) => b.isGame);
    const title = list.length === 1 ? `Close ${list[0].name} to continue` : 'Close these apps to continue';
    const lede =
      purpose === 'uninstall'
        ? 'They are using files that uninstall needs to remove.'
        : 'They are using files that setup needs to replace.';

    return dialog({
      body: [
        h('div', { class: 'setup-head' }, h('h1', { class: 'title' }, title), h('p', { class: 'lede' }, lede)),
        h(
          'div',
          { class: 'card' },
          h('ul', { class: 'blockers' }, list.map((b) => h('li', {}, b.name))),
          h(
            'div',
            { class: 'waiting' },
            h('span', { class: 'spinner' }),
            closing
              ? 'Closing running apps...'
              : 'Setup will continue automatically as soon as they close.',
          ),
          triedGraceful && !closing
            ? h(
                'p',
                { class: hasGame ? 'notice' : 'fine', role: 'status' },
                hasGame
                  ? 'Did not close automatically. Save your game first, or use Force close (unsaved game progress may be lost).'
                  : 'Did not close automatically. Use Force close to end the stuck process and continue.',
              )
            : null,
        ),
      ],
      right: [
        h(
          'button',
          {
            class: 'btn btn--quiet',
            type: 'button',
            disabled: closing || null,
            onclick: () => {
              stopped = true;
              onCancel();
            },
          },
          'Cancel',
        ),
        h(
          'button',
          {
            class: triedGraceful ? 'btn btn--danger btn--lg' : 'btn btn--primary btn--lg',
            type: 'button',
            'data-autofocus': true,
            disabled: closing || null,
            onclick: async () => {
              if (closing || stopped) return;
              const force = triedGraceful;
              closing = true;
              show(render(currentList));
              try {
                const res = await invoke('setup_close_blockers', { dir, force });
                if (stopped) return;
                closing = false;
                if (!res?.remaining?.length) {
                  stopped = true;
                  return onReady();
                }
                currentList = res.remaining;
                triedGraceful = true;
                show(render(currentList));
              } catch {
                if (stopped) return;
                closing = false;
                triedGraceful = true;
                show(render(currentList));
              }
            },
          },
          closeLabel(list),
        ),
      ],
    });
  };

  show(render(currentList));
  let shown = currentList.map((b) => b.pid).join();
  const poll = async () => {
    if (stopped) return;
    if (!closing) {
      const now = await invoke('setup_blockers', { dir }).catch(() => null);
      if (stopped) return;
      if (now && !now.length) {
        stopped = true;
        return onReady();
      }
      if (now) {
        currentList = now;
        const key = now.map((b) => b.pid).join();
        if (key !== shown) {
          shown = key;
          show(render(now));
        }
      }
    }
    setTimeout(poll, 900);
  };
  setTimeout(poll, 900);
}

// --------------------------------------------------------------- install

let starting = false;
async function begin(action) {
  if (starting) return;
  starting = true;
  s.action = action;
  const dir = s.check?.resolvedDir || s.dir;
  let blockers;
  try {
    blockers = await invoke('setup_blockers', { dir });
  } catch {
    blockers = [];
  }
  if (blockers.length) {
    return waitForBlockers(dir, blockers, {
      purpose: action,
      onReady: () => runInstall(dir),
      onCancel: () => {
        starting = false;
        startSetup();
      },
    });
  }
  runInstall(dir);
}

const VERB = {
  install: 'Installing Cesium',
  update: 'Updating Cesium',
  repair: 'Repairing Cesium',
  downgrade: 'Installing Cesium',
};
const PHASE = {
  preparing: 'Preparing files',
  copying: 'Copying files',
  finishing: 'Finishing up',
  done: 'Complete',
};
const UNINSTALL_PHASE = {
  preparing: 'Checking files',
  copying: 'Removing files',
  finishing: 'Cleaning shortcuts and registration',
  done: 'Complete',
};

function progressScreen(title, phaseLabels = PHASE, showBytes = true) {
  const fill = h('div', { class: 'progress__fill' });
  const bar = h(
    'div',
    {
      class: 'progress progress--indeterminate',
      role: 'progressbar',
      'aria-valuemin': '0',
      'aria-valuemax': '100',
      'aria-valuenow': '0',
    },
    fill,
  );
  const phase = h('span', { class: 'progress-top__phase' }, phaseLabels.preparing);
  const eta = h('span', { class: 'progress-top__eta num' }, '');
  const pct = h('span', { class: 'progress-top__pct num' }, '');
  const file = h('span', { class: 'progress-meta__file mono' }, '');
  const amount = h('span', { class: 'num' }, '');
  const tracker = createEtaTracker({
    windowMs: 6000,
    minElapsedMs: 1200,
    minSamples: 2,
    minFraction: 0.01,
    minDelta: 1,
    stallMs: 5000,
    activePhases: ['copying'],
  });
  let lastProgress = null;

  const el = dialog({
    body: [
      h(
        'div',
        { class: 'setup-head' },
        h('h1', { class: 'title' }, title),
        h('p', { class: 'lede' }, 'Keep this window open until this finishes.'),
      ),
      h(
        'div',
        { class: 'progress-card' },
        h('div', { class: 'progress-top' }, phase, h('span', { class: 'progress-top__stats' }, pct, eta)),
        bar,
        h('div', { class: 'progress-meta' }, file, amount),
      ),
    ],
  });

  function paint(p, snap) {
    const isFinal = p.phase === 'finishing' || p.phase === 'done';
    const hasTotal = isFinal || (p.phase === 'copying' && p.totalBytes > 0);
    const rawFrac = hasTotal && p.totalBytes ? Math.min(1, Math.max(0, p.doneBytes / p.totalBytes)) : 0;
    const frac = isFinal ? 1 : p.doneBytes >= p.totalBytes ? 0.995 : rawFrac;
    const rounded = isFinal ? 100 : p.doneBytes >= p.totalBytes ? 99 : Math.min(99, Math.floor(rawFrac * 100));

    bar.classList.toggle('progress--indeterminate', !hasTotal);
    fill.style.transform = hasTotal ? `scaleX(${frac})` : '';
    bar.setAttribute('aria-valuenow', String(hasTotal ? rounded : 0));
    phase.textContent = phaseLabels[p.phase] || '';
    pct.textContent = hasTotal ? `${rounded}%` : '';
    eta.textContent = isFinal ? '' : snap.text;
    file.textContent = p.phase === 'copying' && p.current ? p.current : '';
    amount.textContent =
      showBytes && p.totalBytes && p.phase !== 'preparing'
        ? `${bytes(p.doneBytes)} / ${bytes(p.totalBytes)}`
        : !showBytes && p.totalBytes && p.phase !== 'preparing'
          ? `${p.doneBytes} / ${p.totalBytes} files`
          : '';
  }

  const tickId = setInterval(() => {
    if (!el.isConnected) {
      clearInterval(tickId);
      return;
    }
    if (lastProgress) {
      paint(lastProgress, tracker.snapshot());
    }
  }, 1000);

  el.update = (p) => {
    lastProgress = p;
    const snap = tracker.update({
      phase: p.phase,
      done: p.doneBytes,
      total: p.totalBytes,
    });
    paint(p, snap);
  };
  el.stop = () => clearInterval(tickId);
  return el;
}

async function runInstall(dir) {
  let screen = null;
  setWindowBusy(true);
  show(() => (screen = progressScreen(VERB[s.action], PHASE, true)));

  const un1 = await listen('setup://progress', (p) => {
    screen?.update(p);
  });
  const un2 = await listen('setup://finished', async (f) => {
    un1();
    un2();
    screen?.stop?.();
    starting = false;
    setWindowBusy(false);
    if (f.ok) {
      show(() => doneScreen(f.installDir));
    } else if (f.error?.code === 'in_use') {
      const blockers = await invoke('setup_blockers', { dir }).catch(() => []);
      if (blockers.length) {
        starting = true;
        return waitForBlockers(dir, blockers, {
          purpose: s.action,
          onReady: () => runInstall(dir),
          onCancel: () => {
            starting = false;
            startSetup();
          },
        });
      }
      show(() => failedScreen(f.error, f.rolledBack));
    } else {
      show(() => failedScreen(f.error, f.rolledBack));
    }
  });

  try {
    await invoke('setup_install', {
      opts: { dir, desktopShortcut: s.desktop, startMenuShortcut: s.startMenu },
    });
  } catch (e) {
    un1();
    un2();
    screen?.stop?.();
    starting = false;
    setWindowBusy(false);
    show(() => failedScreen({ message: String(e) }, false));
  }
}

function doneScreen(dir) {
  const title = {
    install: 'Cesium is installed',
    update: 'Cesium is updated',
    repair: 'Repair complete',
    downgrade: 'Older version installed',
  }[s.action];
  const lede =
    s.action === 'update'
      ? `Updated to ${buildName(s.setup.payload.build)}.`
      : s.action === 'repair'
        ? 'Cesium files and shortcuts were restored. Your saves and settings stayed untouched.'
        : s.desktop && s.action === 'install'
          ? 'Shortcuts were added to your Start menu and desktop.'
          : 'Shortcut added to your Start menu.';

  return dialog({
    body: [
      h(
        'div',
        { class: 'setup-head' },
        h('div', { class: 'title-row' }, h('span', { class: 'done-mark' }, svg(icons.check)), h('h1', { class: 'title' }, title)),
        h('p', { class: 'lede' }, lede),
      ),
      h(
        'div',
        { class: 'card' },
        h(
          'div',
          { class: 'folder-row__info' },
          h('span', { class: 'folder-row__label' }, 'Install folder'),
          h('span', { class: 'folder-row__path path', title: dir }, dir),
        ),
      ),
    ],
    right: [
      h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => invoke('quit') }, 'Close'),
      h('button', { class: 'btn btn--primary btn--lg', type: 'button', 'data-autofocus': true, onclick: () => openInstalled(dir) }, 'Open Cesium'),
    ],
  });
}

function failedScreen(error, rolledBack) {
  const updating = s.setup?.existing && s.action !== 'install';
  const after = rolledBack
    ? updating
      ? 'No files were changed. Your previous version still works.'
      : 'Partial files were removed.'
    : null;
  const inUninstall = s.info?.mode === 'uninstall' || s.fromSetupUninstall;

  return dialog({
    body: [
      h(
        'div',
        { class: 'setup-head' },
        h('div', { class: 'title-row' }, h('span', { class: 'err-mark' }, svg(icons.alert)), h('h1', { class: 'title' }, inUninstall ? 'Uninstall could not finish' : 'Setup could not finish')),
        h('p', { class: 'lede' }, error?.message || 'An error stopped setup before it completed.'),
      ),
      after ? h('div', { class: 'card' }, h('p', { class: 'fine' }, after)) : null,
    ],
    left: !inUninstall && s.setup?.relation === 'fresh' ? h('button', { class: 'btn', type: 'button', onclick: changeFolder }, 'Choose another folder') : null,
    right: [
      h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => invoke('quit') }, 'Close'),
      h(
        'button',
        {
          class: 'btn btn--primary btn--lg',
          type: 'button',
          'data-autofocus': true,
          onclick: () => (s.info?.mode === 'uninstall' ? startUninstall() : startSetup()),
        },
        'Try again',
      ),
    ],
  });
}

// ------------------------------------------------------------- uninstall

async function startUninstall({ dir: overrideDir = null, fromSetup = false } = {}) {
  const dir = overrideDir || s.info?.installDir;
  s.fromSetupUninstall = fromSetup;
  if (!dir) {
    return show(() => failedScreen({ message: 'No Cesium install was found on this PC.' }, false));
  }
  let size = null;
  let removeData = false;
  let note;

  const render = () => {
    const total = size ? size.savesBytes + size.cacheBytes + size.otherBytes : 0;
    return dialog({
      body: [
        h(
          'div',
          { class: 'setup-head' },
          h('h1', { class: 'title' }, 'Uninstall Cesium'),
          h('p', { class: 'lede' }, 'Removes Cesium, its shortcuts, and Windows registration from this PC.'),
        ),
        h(
          'div',
          { class: 'card' },
          h(
            'div',
            { class: 'folder-row__info' },
            h('span', { class: 'folder-row__label' }, 'Install folder'),
            h('span', { class: 'folder-row__path path', title: dir }, dir),
          ),
          h(
            'label',
            { class: 'check', style: { marginTop: '4px' } },
            h('input', {
              type: 'checkbox',
              checked: removeData || null,
              onchange: (e) => {
                removeData = e.target.checked;
                note.hidden = !removeData;
              },
            }),
            total ? `Also delete saves, settings, and shader cache (${bytes(total)})` : 'Also delete saves, settings, and shader cache',
          ),
          (note = h('p', { class: 'warn', hidden: !removeData || null }, 'Deleted saves cannot be recovered.')),
        ),
      ],
      left: fromSetup
        ? h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => startSetup() }, 'Back')
        : null,
      right: [
        !fromSetup ? h('button', { class: 'btn btn--quiet', type: 'button', 'data-autofocus': true, onclick: () => invoke('quit') }, 'Cancel') : null,
        h(
          'button',
          {
            class: 'btn btn--danger btn--lg',
            type: 'button',
            'data-autofocus': fromSetup || null,
            onclick: () => beginUninstall(dir, removeData, fromSetup),
          },
          'Uninstall Cesium',
        ),
      ],
    });
  };

  show(render);
  try {
    size = await invoke('setup_user_data_size', { dir });
    if (!uninstalling) show(render);
  } catch {
    /* size is optional */
  }
}

let uninstalling = false;
async function beginUninstall(dir, removeData, fromSetup) {
  if (uninstalling) return;
  uninstalling = true;
  let blockers;
  try {
    blockers = await invoke('setup_blockers', { dir });
  } catch {
    blockers = [];
  }
  if (blockers.length) {
    return waitForBlockers(dir, blockers, {
      purpose: 'uninstall',
      onReady: () => runUninstall(dir, removeData, fromSetup),
      onCancel: () => {
        uninstalling = false;
        startUninstall({ dir, fromSetup });
      },
    });
  }
  runUninstall(dir, removeData, fromSetup);
}

async function runUninstall(dir, removeData, fromSetup) {
  let screen = null;
  setWindowBusy(true);
  show(() => (screen = progressScreen('Uninstalling Cesium', UNINSTALL_PHASE, false)));

  const un1 = await listen('uninstall://progress', (p) => {
    screen?.update(p);
  });
  const un2 = await listen('uninstall://finished', async (f) => {
    un1();
    un2();
    screen?.stop?.();
    setWindowBusy(false);
    if (f.ok) {
      uninstalling = false;
      show(() =>
        dialog({
          body: [
            h(
              'div',
              { class: 'setup-head' },
              h(
                'div',
                { class: 'title-row' },
                h('span', { class: 'done-mark' }, svg(icons.check)),
                h('h1', { class: 'title' }, 'Cesium was removed'),
              ),
              h(
                'p',
                { class: 'lede' },
                removeData ? 'Saves, settings, and shader cache were deleted too.' : 'Your saves and settings were kept in the install folder.',
              ),
            ),
          ],
          left: fromSetup
            ? h('button', { class: 'btn', type: 'button', onclick: () => startSetup() }, 'Install Cesium')
            : null,
          right: h('button', { class: 'btn btn--primary btn--lg', type: 'button', 'data-autofocus': true, onclick: () => invoke('quit') }, 'Close'),
        }),
      );
    } else if (f.error?.code === 'in_use') {
      const blockers = await invoke('setup_blockers', { dir }).catch(() => []);
      if (blockers.length) {
        return waitForBlockers(dir, blockers, {
          purpose: 'uninstall',
          onReady: () => runUninstall(dir, removeData, fromSetup),
          onCancel: () => {
            uninstalling = false;
            startUninstall({ dir, fromSetup });
          },
        });
      }
      uninstalling = false;
      show(() => failedScreen(f.error, f.rolledBack));
    } else {
      uninstalling = false;
      show(() => failedScreen(f.error, f.rolledBack));
    }
  });

  try {
    await invoke('setup_uninstall', {
      opts: { removeUserData: removeData },
      dir: fromSetup ? dir : null,
    });
  } catch (e) {
    un1();
    un2();
    screen?.stop?.();
    uninstalling = false;
    setWindowBusy(false);
    show(() => failedScreen({ message: String(e) }, false));
  }
}

// ------------------------------------------------------------------ boot

async function boot() {
  try {
    s.info = await invoke('app_info');
    const title = s.info.mode === 'uninstall' ? 'Uninstall Cesium' : 'Cesium Setup';
    document.title = title;
    const nextBar = titlebar({ title });
    barEl.replaceWith(nextBar);
    barEl = nextBar;
    if (s.info.mode === 'uninstall') await startUninstall();
    else await startSetup();
  } catch (e) {
    show(() => failedScreen({ message: String(e) }, false));
  }
  reveal(() => invoke('ui_ready'));
}

boot();

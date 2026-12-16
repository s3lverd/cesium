// Small DOM helpers and shared desktop controls (titlebar, segmented, select, popover, toasts).

import { appWindow } from './bridge.js';

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === 'html') el.innerHTML = v;
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, v);
  }
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function setChildren(el, ...children) {
  const nodes = [];
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    nodes.push(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  el.replaceChildren(...nodes);
}

export function svg(markup) {
  const t = document.createElement('template');
  t.innerHTML = markup.trim();
  return t.content.firstElementChild;
}

// Geometric Cesium mark: open spectral ring (C) + core dot on slate squircle.
export const appMarkSvg = `<svg class="titlebar__mark" viewBox="0 0 24 24" aria-hidden="true">
  <rect width="24" height="24" rx="6" fill="#1b212d"/>
  <rect x="0.75" y="0.75" width="22.5" height="22.5" rx="5.25" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>
  <path d="M16.1 8.3A5.8 5.8 0 1 0 16.1 15.7" fill="none" stroke="#4da3e8" stroke-width="2.4" stroke-linecap="round"/>
  <circle cx="12.2" cy="12" r="2.1" fill="#e8eef7"/>
</svg>`;

export const icons = {
  min: '<svg viewBox="0 0 10 10"><path d="M0 5.5h10"/></svg>',
  max: '<svg viewBox="0 0 10 10"><rect x="0.5" y="0.5" width="9" height="9"/></svg>',
  restore: '<svg viewBox="0 0 10 10"><rect x="0.5" y="2.5" width="7" height="7"/><path d="M2.5 2.5v-2h7v7h-2"/></svg>',
  close: '<svg viewBox="0 0 10 10"><path d="M0.5 0.5l9 9M9.5 0.5l-9 9"/></svg>',
  chevron: '<svg viewBox="0 0 10 10"><path d="M1.5 3.5L5 7l3.5-3.5"/></svg>',
  play: '<svg viewBox="0 0 16 16" width="14" height="14"><path d="M4.2 2.7v10.6a.6.6 0 0 0 .92.5l8.3-5.3a.6.6 0 0 0 0-1l-8.3-5.3a.6.6 0 0 0-.92.5z" fill="currentColor"/></svg>',
  folder: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"><path d="M1.75 4.25a1 1 0 0 1 1-1h3.4l1.35 1.5h5.75a1 1 0 0 1 1 1v6.25a1 1 0 0 1-1 1h-10.5a1 1 0 0 1-1-1z"/></svg>',
  sliders: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"><path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/><circle cx="5.5" cy="4.5" r="1.5" fill="var(--surface)"/><circle cx="10.5" cy="8" r="1.5" fill="var(--surface)"/><circle cx="6.5" cy="11.5" r="1.5" fill="var(--surface)"/></svg>',
  wrench: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M10.4 2.4a3.4 3.4 0 0 0-3.9 4.7L2.6 11a1.4 1.4 0 0 0 2 2l3.9-3.9a3.4 3.4 0 0 0 4.7-3.9l-2 2-1.8-1.8 2-2z"/></svg>',
  home: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"><path d="M4.5 3.2v9.6a.5.5 0 0 0 .78.42l7.4-4.8a.5.5 0 0 0 0-.84l-7.4-4.8a.5.5 0 0 0-.78.42z"/></svg>',
  shield: '<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"><path d="M8 1.8l5 1.8v4c0 3-2 5.4-5 6.6-3-1.2-5-3.6-5-6.6v-4z"/></svg>',
  check: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3.2 8.4l3.1 3.1L12.8 4.8"/></svg>',
  alert: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="8" r="6.2"/><path d="M8 4.8v3.6M8 11.2h.01"/></svg>',
  layers: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M8 2.2l5.6 3.1L8 8.4 2.4 5.3z"/><path d="M2.4 8.2L8 11.3l5.6-3.1"/><path d="M2.4 11.1L8 14.2l5.6-3.1"/></svg>',
  refresh: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"><path d="M13.2 8a5.2 5.2 0 1 1-1.4-3.5"/><path d="M13.2 2.8v2.7h-2.7"/></svg>',
  search: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round"><circle cx="7.2" cy="7.2" r="4.5"/><path d="M10.6 10.6l3 3"/></svg>',
  dots: '<svg viewBox="0 0 16 16" width="15" height="15" fill="currentColor"><circle cx="3.5" cy="8" r="1.25"/><circle cx="8" cy="8" r="1.25"/><circle cx="12.5" cy="8" r="1.25"/></svg>',
  x: '<svg viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 4l8 8M12 4l-8 8"/></svg>',
  cpu: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="8" height="8" rx="1.5"/><path d="M6.5 1.8V4M9.5 1.8V4M6.5 12v2.2M9.5 12v2.2M1.8 6.5H4M1.8 9.5H4M12 6.5h2.2M12 9.5h2.2"/></svg>',
  file: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"><path d="M4 2.2h5.2l3.3 3.3v8.3a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V3.2a1 1 0 0 1 1-1z"/><path d="M9 2.4v3.4h3.4"/></svg>',
  save: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 2.2h7.3l2.7 2.7v7.9a1 1 0 0 1-1 1h-9a1 1 0 0 1-1-1V3.2a1 1 0 0 1 1-1z"/><path d="M5.2 2.2v3.2h4.8V2.2"/><path d="M4.8 13.8V9.2h6.4v4.6"/></svg>',
  trash: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 4.2h11"/><path d="M6 4.2V2.8a.8.8 0 0 1 .8-.8h2.4a.8.8 0 0 1 .8.8v1.4"/><path d="M4.2 4.2l.6 8.8a1 1 0 0 0 1 .9h4.4a1 1 0 0 0 1-.9l.6-8.8"/><path d="M6.7 7v4.2M9.3 7v4.2"/></svg>',
  chevronRight: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3.5L10.5 8 6 12.5"/></svg>',
  mods: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><rect x="2.2" y="2.2" width="4.8" height="4.8" rx="1.1"/><rect x="9" y="2.2" width="4.8" height="4.8" rx="1.1"/><rect x="2.2" y="9" width="4.8" height="4.8" rx="1.1"/><path d="M11.4 9v4.8M9 11.4h4.8"/></svg>',
  plus: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><path d="M8 3.2v9.6M3.2 8h9.6"/></svg>',
  info: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round"><circle cx="8" cy="8" r="6.2"/><path d="M8 7.2v3.6M8 4.9h.01"/></svg>',
  download: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M8 2.4v7.4M4.8 7.1L8 10.3l3.2-3.2M2.8 13.2h10.4"/></svg>',
};

export function titlebar({ title = 'Cesium', maximize = false } = {}) {
  const maxBtn = maximize
    ? h('button', { class: 'wbtn', type: 'button', 'aria-label': 'Maximize', onclick: () => appWindow.toggleMaximize() }, svg(icons.max))
    : null;
  if (maxBtn) {
    const sync = async () => {
      const m = await appWindow.isMaximized();
      maxBtn.replaceChildren(svg(m ? icons.restore : icons.max));
      maxBtn.setAttribute('aria-label', m ? 'Restore' : 'Maximize');
    };
    appWindow.onResized?.(sync);
  }
  return h(
    'header',
    { class: 'titlebar' },
    h('div', { class: 'titlebar__brand', 'data-tauri-drag-region': true }, svg(appMarkSvg), h('span', {}, title)),
    h('div', { class: 'titlebar__drag', 'data-tauri-drag-region': true }),
    h(
      'div',
      { class: 'titlebar__buttons' },
      h('button', { class: 'wbtn', type: 'button', 'aria-label': 'Minimize', onclick: () => appWindow.minimize() }, svg(icons.min)),
      maxBtn,
      h('button', { class: 'wbtn wbtn--close', type: 'button', 'aria-label': 'Close', onclick: () => appWindow.close() }, svg(icons.close)),
    ),
  );
}

// ------------------------------------------------------------ formatting

export function bytes(n) {
  if (!Number.isFinite(n) || n <= 0) return '0 MB';
  const gb = n / 1024 ** 3;
  if (gb >= 1) return `${gb >= 10 ? gb.toFixed(0) : gb.toFixed(1)} GB`;
  const mb = n / 1024 ** 2;
  return `${mb >= 10 ? mb.toFixed(0) : Math.max(mb, 0.1).toFixed(1)} MB`;
}

/** Friendly folder label from a full Windows or Unix path (skips trailing "Content"). */
export function folderDisplayName(rawPath) {
  if (!rawPath) return '';
  const parts = String(rawPath)
    .replace(/[\\/]+$/, '')
    .split(/[\\/]/)
    .filter(Boolean);
  if (!parts.length) return String(rawPath);
  const last = parts[parts.length - 1];
  if (last.toLowerCase() === 'content' && parts.length >= 2) {
    return parts[parts.length - 2];
  }
  return last;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** "Dec 13 build" from a BuildInfo; falls back to the version. */
export function buildName(build) {
  const d = build?.builtAt ? new Date(build.builtAt) : null;
  if (d && !Number.isNaN(d.getTime())) {
    const now = new Date();
    const year = d.getFullYear() !== now.getFullYear() ? ` ${d.getFullYear()}` : '';
    return `${MONTHS[d.getMonth()]} ${d.getDate()}${year} build`;
  }
  return build?.version && build.version !== '0' ? `build ${build.version}` : 'this build';
}

export function shortCommit(build) {
  return build?.commit ? build.commit.slice(0, 7) : '';
}

export function elapsed(ms) {
  const totalSecs = Math.max(0, Math.floor((ms || 0) / 1000));
  const mins = Math.floor(totalSecs / 60);
  const secs = totalSecs % 60;
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

// ---------------------------------------------------------------- toasts

let toastHost = null;
export function toast(message, { error = false, warn = false, action = null, timeout = 4600 } = {}) {
  if (!toastHost) {
    toastHost = h('div', { class: 'toasts', role: 'status', 'aria-live': 'polite' });
    document.body.append(toastHost);
  }
  // Keep toast stack calm: cap at 3 visible notifications.
  while (toastHost.children.length >= 3) {
    toastHost.firstElementChild?.remove();
  }
  const tone = error ? ' toast--error' : warn ? ' toast--warn' : '';
  let timer = null;
  const leave = () => {
    if (timer) clearTimeout(timer);
    if (el.classList.contains('is-leaving')) return;
    el.classList.add('is-leaving');
    el.addEventListener('animationend', () => el.remove(), { once: true });
    setTimeout(() => el.remove(), 220);
  };
  const el = h(
    'div',
    { class: `toast${tone}` },
    error || warn ? h('span', { class: 'toast__icon', 'aria-hidden': 'true' }, svg(icons.alert)) : null,
    h('span', {}, message),
    action
      ? h(
          'button',
          {
            class: 'btn btn--quiet btn--sm',
            type: 'button',
            onclick: () => {
              action.run();
              leave();
            },
          },
          action.label,
        )
      : null,
    h('button', { class: 'toast__close', type: 'button', 'aria-label': 'Dismiss notification', onclick: leave }, svg(icons.x)),
  );
  toastHost.append(el);
  if (timeout) timer = setTimeout(leave, timeout);
  return leave;
}

// -------------------------------------------------------- global popups

let openPopup = null;
document.addEventListener('pointerdown', (e) => {
  if (openPopup && !openPopup.root.contains(e.target)) openPopup.close();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && openPopup) {
    const b = openPopup.button;
    openPopup.close();
    b?.focus();
  }
});
window.addEventListener('resize', () => {
  if (openPopup) openPopup.close();
});

// ------------------------------------------------------------- segmented

/**
 * Single-line segmented control. `options`: [{value, label, disabled?, title?}].
 * Calls onChange(value). Keyboard: arrows move like a radio group.
 */
export function segmented(options, value, onChange, { label } = {}) {
  const thumb = h('span', { class: 'seg__thumb', 'aria-hidden': 'true' });
  const root = h('div', { class: 'seg', role: 'radiogroup', 'aria-label': label });
  root.append(thumb);
  const buttons = options.map((o) =>
    h(
      'button',
      {
        class: 'seg__opt',
        type: 'button',
        role: 'radio',
        'aria-checked': String(o.value === value),
        tabindex: o.value === value ? '0' : '-1',
        disabled: o.disabled || null,
        title: o.title || null,
        onclick: () => selectOpt(o.value, true),
      },
      o.label,
    ),
  );
  root.append(...buttons);

  function place(animate) {
    const i = options.findIndex((o) => o.value === value);
    const b = buttons[i];
    if (!b) {
      thumb.style.opacity = '0';
      return;
    }
    if (!animate) thumb.style.transition = 'none';
    thumb.style.opacity = '1';
    thumb.style.width = `${b.offsetWidth}px`;
    thumb.style.transform = `translateX(${b.offsetLeft}px)`;
    if (!animate) requestAnimationFrame(() => (thumb.style.transition = ''));
  }

  function selectOpt(v, fire) {
    if (v === value) return;
    value = v;
    buttons.forEach((b, i) => {
      const on = options[i].value === v;
      b.setAttribute('aria-checked', String(on));
      b.tabIndex = on ? 0 : -1;
    });
    place(true);
    if (fire) onChange(v);
  }

  root.addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
    e.preventDefault();
    const dir = e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 1;
    let i = options.findIndex((o) => o.value === value);
    for (let n = 0; n < options.length; n++) {
      i = (i + dir + options.length) % options.length;
      if (!options[i].disabled) break;
    }
    selectOpt(options[i].value, true);
    buttons[i].focus();
  });

  new ResizeObserver(() => place(false)).observe(root);
  requestAnimationFrame(() => place(false));
  root.setValue = (v) => selectOpt(v, false);
  return root;
}

// ---------------------------------------------------------------- select

/** Dropdown. `options`: [{value, label, sub?, disabled?}]. */
export function select(options, value, onChange, { label } = {}) {
  const valueEl = h('span', { class: 'select__value' });
  const button = h(
    'button',
    { class: 'select__button', type: 'button', 'aria-haspopup': 'listbox', 'aria-expanded': 'false', 'aria-label': label },
    valueEl,
    svg(icons.chevron),
  );
  const menu = h('div', { class: 'select__menu', role: 'listbox', hidden: true });
  const root = h('div', { class: 'select' }, button, menu);

  function paint() {
    const o = options.find((x) => x.value === value) || options[0];
    setChildren(valueEl, o ? o.label : '', o?.sub ? h('small', {}, `(${o.sub})`) : null);
  }

  const self = {
    root,
    button,
    close() {
      menu.hidden = true;
      root.classList.remove('is-open', 'is-up', 'is-left');
      button.setAttribute('aria-expanded', 'false');
      if (openPopup === self) openPopup = null;
    },
  };

  function open() {
    if (openPopup && openPopup !== self) openPopup.close();
    menu.replaceChildren(
      ...options.map((o) =>
        h(
          'button',
          {
            class: 'select__item',
            type: 'button',
            role: 'option',
            'aria-selected': String(o.value === value),
            disabled: o.disabled || null,
            onclick: () => {
              self.close();
              button.focus();
              if (o.value !== value) {
                value = o.value;
                paint();
                onChange(o.value);
              }
            },
          },
          h(
            'span',
            { class: 'select__item-main' },
            o.label,
            o.sub ? h('span', { class: 'select__item-sub' }, `(${o.sub})`) : null,
          ),
        ),
      ),
    );
    const rect = button.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom;
    root.classList.toggle('is-up', spaceBelow < 240 && rect.top > spaceBelow);
    root.classList.toggle('is-left', rect.right < 260);
    menu.hidden = false;
    root.classList.add('is-open');
    button.setAttribute('aria-expanded', 'true');
    openPopup = self;
    (menu.querySelector('[aria-selected="true"]') || menu.firstElementChild)?.focus();
  }

  button.addEventListener('click', () => (menu.hidden ? open() : self.close()));
  menu.addEventListener('keydown', (e) => {
    const items = [...menu.querySelectorAll('.select__item:not(:disabled)')];
    if (!items.length) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const i = items.indexOf(document.activeElement);
      items[(i + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length]?.focus();
    } else if (e.key === 'Home') {
      e.preventDefault();
      items[0]?.focus();
    } else if (e.key === 'End') {
      e.preventDefault();
      items[items.length - 1]?.focus();
    } else if (e.key === 'Tab') {
      self.close();
    }
  });

  paint();
  return root;
}

// ---------------------------------------------------------- popoverMenu

/** Action menu triggered by a button. `items`: [{label, desc?, icon?, disabled?, run} | 'sep']. */
export function popoverMenu({ trigger, label, items }) {
  const menu = h('div', { class: 'popover', role: 'menu', 'aria-label': label, hidden: true });
  const root = h('div', { class: 'menu-wrap' }, trigger, menu);

  trigger.setAttribute('aria-haspopup', 'menu');
  trigger.setAttribute('aria-expanded', 'false');

  const self = {
    root,
    button: trigger,
    close() {
      menu.hidden = true;
      trigger.setAttribute('aria-expanded', 'false');
      if (openPopup === self) openPopup = null;
    },
  };

  function open() {
    if (openPopup && openPopup !== self) openPopup.close();
    const list = typeof items === 'function' ? items() : items;
    menu.replaceChildren(
      ...list.filter(Boolean).map((item) => {
        if (item === 'sep') return h('div', { class: 'popover__sep', role: 'separator' });
        return h(
          'button',
          {
            class: 'popover__item',
            type: 'button',
            role: 'menuitem',
            disabled: item.disabled || null,
            onclick: () => {
              self.close();
              item.run?.();
            },
          },
          item.icon ? h('span', { class: 'popover__icon' }, svg(item.icon)) : null,
          h('span', { class: 'popover__label' }, item.label),
          item.desc ? h('span', { class: 'popover__desc' }, item.desc) : null,
        );
      }),
    );
    menu.hidden = false;
    trigger.setAttribute('aria-expanded', 'true');
    openPopup = self;
    menu.querySelector('.popover__item:not(:disabled)')?.focus();
  }

  trigger.addEventListener('click', (e) => {
    e.stopPropagation();
    if (menu.hidden) open();
    else self.close();
  });

  menu.addEventListener('keydown', (e) => {
    const btns = [...menu.querySelectorAll('.popover__item:not(:disabled)')];
    if (!btns.length) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const i = btns.indexOf(document.activeElement);
      btns[(i + (e.key === 'ArrowDown' ? 1 : -1) + btns.length) % btns.length]?.focus();
    } else if (e.key === 'Home') {
      e.preventDefault();
      btns[0]?.focus();
    } else if (e.key === 'End') {
      e.preventDefault();
      btns[btns.length - 1]?.focus();
    } else if (e.key === 'Tab') {
      self.close();
    }
  });

  return root;
}

/** Fade the body in once fonts and the first layout are ready. */
export async function reveal(invokeReady) {
  try {
    await document.fonts.ready;
  } catch {
    /* fonts are optional */
  }
  requestAnimationFrame(() => {
    document.body.classList.add('is-ready');
    invokeReady?.();
  });
}

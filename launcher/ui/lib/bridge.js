// Talks to the Rust side through Tauri's global API. Opened in a plain
// browser (design work, screenshots), it falls back to ui/lib/mock.js so
// every screen can be reached without Windows or an install.

const T = window.__TAURI__;
export const isTauri = Boolean(T && T.core);

let mockModule = null;
async function mock() {
  if (!mockModule) mockModule = await import('./mock.js');
  return mockModule;
}

export async function invoke(cmd, args = {}) {
  if (isTauri) return T.core.invoke(cmd, args);
  return (await mock()).invoke(cmd, args);
}

export async function listen(event, handler) {
  if (isTauri) return T.event.listen(event, (e) => handler(e.payload));
  return (await mock()).listen(event, handler);
}

function current() {
  return isTauri ? T.window.getCurrentWindow() : null;
}

export const appWindow = {
  minimize: () => current()?.minimize(),
  toggleMaximize: () => current()?.toggleMaximize(),
  isMaximized: async () => (current() ? current().isMaximized() : false),
  onResized: (cb) => current()?.onResized(cb),
  // Refused while setup is working; the UI keeps showing progress.
  close: () => invoke('quit').catch(() => {}),
};

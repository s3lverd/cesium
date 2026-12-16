// Browser stand-in for the Rust side, for design work and screenshots.
// Pick a state with the query string, e.g.
//   setup.html?scenario=legacy        fresh | legacy | upgrade | same | damaged | interrupted | downgrade | blocked | blocked-stuck | fail
//   setup.html?mode=uninstall
//   index.html?scenario=cold          ready | cold | preparing | invalidated-driver | invalidated-lifter
//                                     | invalidated-gpu | invalidated-game | degraded | corrupted
//                                     | interrupted | low-disk | read-only | unsupported-gpu | missing-exe
//                                     | first | crash | running | nogame | unsupported
// Never loaded inside the app (window.__TAURI__ is present there).

const q = new URLSearchParams(location.search);
const scenario = q.get('scenario') || '';
const page = location.pathname.endsWith('setup.html') ? 'setup' : 'launcher';
const mode = q.get('mode') || page;

const listeners = new Map();
function emit(event, payload) {
  for (const cb of listeners.get(event) || []) cb(payload);
}
export async function listen(event, cb) {
  if (!listeners.has(event)) listeners.set(event, new Set());
  listeners.get(event).add(cb);
  return () => listeners.get(event).delete(cb);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const GB = 1024 ** 3;

const NEW = { version: '2026.12.13.1907', commit: '65163e60', branch: 'perf/work', builtAt: '2026-12-13T19:07:00Z' };
const OLD = { version: '2026.12.9.2214', commit: 'cf94c267', branch: 'perf/work', builtAt: '2026-12-09T22:14:00Z' };
const NEWER = { version: '2026.12.15.1030', commit: 'a1b2c3d4', branch: 'perf/work', builtAt: '2026-12-15T10:30:00Z' };

const DEFAULT_DIR = 'C:\\Users\\Player\\AppData\\Local\\Programs\\Cesium';

let mockInstalled = !['', 'fresh', 'legacy'].includes(scenario);

function setupState() {
  const base = {
    payload: { build: NEW, sizeBytes: 1.27 * GB, fileCount: 3184 },
    existing: null,
    relation: 'fresh',
    defaultDir: DEFAULT_DIR,
    legacy: null,
  };
  if (!mockInstalled) {
    if (scenario === 'legacy') base.legacy = { dir: 'D:\\Games\\Cesium', gameDir: 'D:\\XboxGames\\ExampleTitle\\Content', dataBytes: 3.1 * GB };
    return base;
  }
  const ex = (build, extra = {}) => ({
    dir: DEFAULT_DIR,
    build,
    damaged: false,
    interrupted: false,
    hasDesktopShortcut: true,
    hasStartMenuShortcut: true,
    ...extra,
  });
  if (scenario === 'upgrade' || scenario === 'blocked' || scenario === 'blocked-stuck') {
    Object.assign(base, { existing: ex(OLD), relation: 'upgrade' });
  }
  if (scenario === 'same') Object.assign(base, { existing: ex(NEW), relation: 'same' });
  if (scenario === 'damaged') Object.assign(base, { existing: ex(NEW, { damaged: true }), relation: 'same' });
  if (scenario === 'interrupted') Object.assign(base, { existing: ex(OLD, { damaged: true, interrupted: true }), relation: 'upgrade' });
  if (scenario === 'downgrade') Object.assign(base, { existing: ex(NEWER), relation: 'downgrade' });
  return base;
}

let blockedUntil = scenario === 'blocked' || scenario === 'blocked-stuck' ? Date.now() + 60000 : 0;
let mockBlockers =
  scenario === 'blocked-stuck'
    ? [{ pid: 9120, name: 'Cesium', isGame: false }, { pid: 9121, name: 'The game (cesium.exe)', isGame: true }]
    : [{ pid: 9120, name: 'Cesium', isGame: false }];

async function fakeInstall(kind) {
  const total = kind === 'uninstall' ? 1.1 * GB : 1.27 * GB;
  const files = ['bin\\cesium.exe', 'bin\\D3D12\\D3D12Core.dll', 'bin\\dlss\\nvngx_dlss.dll', 'bin\\fsr\\amd_fidelityfx_dx12.dll', 'BUILD.txt'];
  const ev = kind === 'uninstall' ? 'uninstall' : 'setup';
  emit(`${ev}://progress`, { phase: 'preparing', doneBytes: 0, totalBytes: total, current: '' });
  await sleep(500);
  const steps = 60;
  for (let i = 1; i <= steps; i++) {
    await sleep(55 + Math.random() * 60);
    emit(`${ev}://progress`, { phase: 'copying', doneBytes: (total * i) / steps, totalBytes: total, current: files[i % files.length] });
    if (scenario === 'fail' && i === 38) {
      await sleep(300);
      emit(`${ev}://finished`, {
        ok: false,
        rolledBack: true,
        installDir: DEFAULT_DIR,
        error: { code: 'no_space', message: 'Drive C: ran out of space while copying. Free up 2.1 GB or pick another drive.' },
      });
      return;
    }
  }
  emit(`${ev}://progress`, { phase: 'finishing', doneBytes: total, totalBytes: total, current: '' });
  await sleep(500);
  emit(`${ev}://finished`, { ok: true, rolledBack: false, installDir: DEFAULT_DIR, error: null });
}

// ------------------------------------------------------------- launcher

const MB = 1024 ** 2;

const hardware =
  scenario === 'shitbox'
    ? {
        gpu: {
          name: 'NVIDIA GeForce RTX 3050 Laptop GPU',
          vendor: 'nvidia',
          vramMb: 4096,
          integrated: false,
          driverVersion: '566.36',
          dxrTier11: true,
        },
        cpu: { name: 'Intel Core i3-10100F', cores: 4, threads: 4, avx2: true, avx512: false },
        ramMb: 8192,
        displays: [{ name: 'Generic 1080p', width: 1920, height: 1080, refreshHz: 60, primary: true, hdr: false }],
        controllers: { xbox: 0, playstation: 0 },
        onBattery: true,
        os: 'Windows 10 (19045)',
        memory: {
          kind: 'ddr4',
          configuredMts: 2133,
          ratedMts: 3200,
          populatedSlots: 1,
          totalSlots: 2,
          isMobile: false,
          asymmetricSizes: false,
          mismatchedSpeeds: false,
        },
        rebar: 'disabled',
        gpuUploadHeap: false,
        gameStorage: 'hdd',
        cacheStorage: 'hdd',
        hagsEnabled: false,
        readiness: 'suboptimal',
      }
    : scenario === 'ddr3'
      ? {
          gpu: {
            name: 'NVIDIA GeForce RTX 3060',
            vendor: 'nvidia',
            vramMb: 12288,
            integrated: false,
            driverVersion: '566.36',
            dxrTier11: true,
          },
          cpu: { name: 'Intel Core i7-4790K', cores: 4, threads: 8, avx2: true, avx512: false },
          ramMb: 16384,
          displays: [{ name: '1080p Monitor', width: 1920, height: 1080, refreshHz: 144, primary: true, hdr: false }],
          controllers: { xbox: 1, playstation: 0 },
          onBattery: false,
          os: 'Windows 10 (19045)',
          memory: {
            kind: 'ddr3',
            configuredMts: 1600,
            ratedMts: 1600,
            populatedSlots: 2,
            totalSlots: 4,
            isMobile: false,
            asymmetricSizes: false,
            mismatchedSpeeds: false,
          },
          rebar: 'disabled',
          gpuUploadHeap: false,
          gameStorage: 'ssd',
          cacheStorage: 'ssd',
          hagsEnabled: true,
          readiness: 'suboptimal',
        }
      : {
          gpu:
            scenario === 'unsupported-gpu'
              ? {
                  name: 'NVIDIA GeForce GTX 1080 Ti',
                  vendor: 'nvidia',
                  vramMb: 11264,
                  integrated: false,
                  driverVersion: '566.36',
                  dxrTier11: false,
                }
              : {
                  name: 'NVIDIA GeForce RTX 4070 SUPER',
                  vendor: 'nvidia',
                  vramMb: 12282,
                  integrated: false,
                  driverVersion: '566.36',
                  dxrTier11: true,
                },
          cpu: { name: 'AMD Ryzen 7 7800X3D 8-Core Processor', cores: 8, threads: 16, avx2: true, avx512: true },
          ramMb: 32768,
          displays: [{ name: 'DELL S2721DGF', width: 2560, height: 1440, refreshHz: 165, primary: true, hdr: false }],
          controllers: { xbox: scenario === 'first' ? 0 : 1, playstation: 0 },
          onBattery: false,
          os: 'Windows 11 (26100)',
          memory:
            scenario === 'ram-slow'
              ? {
                  kind: 'ddr4',
                  configuredMts: 2666,
                  ratedMts: 3600,
                  populatedSlots: 2,
                  totalSlots: 4,
                  isMobile: false,
                  asymmetricSizes: false,
                  mismatchedSpeeds: false,
                }
              : {
                  kind: 'ddr5',
                  configuredMts: 6000,
                  ratedMts: 6000,
                  populatedSlots: 2,
                  totalSlots: 4,
                  isMobile: false,
                  asymmetricSizes: false,
                  mismatchedSpeeds: false,
                },
          rebar: scenario === 'rebar-off' ? 'disabled' : 'active',
          gpuUploadHeap: scenario !== 'rebar-off',
          gameStorage: 'ssd',
          cacheStorage: 'ssd',
          hagsEnabled: true,
          readiness:
            scenario === 'unsupported-gpu'
              ? 'unsupported'
              : scenario === 'rebar-off' || scenario === 'ram-slow'
                ? 'tight'
                : 'strong',
        };

function choice(id, group, label, help, options, value, autoValue, autoReason, extra = {}) {
  return {
    id,
    group,
    label,
    help,
    kind: 'choice',
    options,
    min: null,
    max: null,
    step: null,
    unit: null,
    advanced: false,
    autoValue,
    autoReason,
    value,
    effective: value === 'auto' ? autoValue : value,
    disabledReason: null,
    summary: false,
    ...extra,
  };
}
const o = (value, label, hint = null) => ({ value, label, hint });

let settings = [
  choice('display_mode', 'display', 'Window', 'How the game window fills the screen.', [o('auto', 'Auto'), o('borderless', 'Borderless'), o('windowed', 'Windowed')], 'auto', 'borderless', 'Borderless lets you Alt+Tab without the screen going black'),
  choice('resolution', 'display', 'Resolution', 'The size of the picture before upscaling.', [o('auto', 'Auto'), o('3840x2160', '3840 x 2160'), o('3440x1440', '3440 x 1440'), o('2560x1440', '2560 x 1440'), o('1920x1080', '1920 x 1080'), o('1280x720', '1280 x 720')], 'auto', '2560x1440', 'Your monitor is 2560 x 1440', { summary: true }),
  choice('hdr', 'display', 'HDR', 'Brighter highlights on an HDR monitor.', [o('auto', 'Auto'), o('on', 'On'), o('off', 'Off')], 'auto', 'off', 'HDR is off in Windows for this monitor', { disabledReason: null }),
  choice('frame_rate', 'display', 'Frame rate limit', 'Caps frames per second to save power and heat.', [o('auto', 'Auto'), o('off', 'Off'), o('30', '30'), o('40', '40'), o('60', '60')], 'auto', 'off', 'Your PC is plugged in, so no limit'),
  choice('console', 'performance', 'Console profile', 'Series X adds higher detail; Series S uses less video memory.', [o('auto', 'Auto'), o('series-x', 'Series X'), o('series-s', 'Series S')], 'auto', 'series-x', 'Your RTX 4070 SUPER has 12 GB of video memory, enough for Series X with a 3000 MB stream budget', { summary: true }),
  choice('upscaler', 'performance', 'Upscaler', 'Renders smaller and sharpens it back up.', [o('auto', 'Auto'), o('dlss', 'DLSS'), o('fsr', 'FSR'), o('off', 'Off')], 'auto', 'dlss', 'Your RTX 4070 SUPER supports DLSS', { summary: true }),
  choice('upscaler_mode', 'performance', 'Upscaler quality', 'Higher quality looks sharper and runs slower.', [o('auto', 'Auto'), o('native', 'Native'), o('ultra quality', 'Ultra quality'), o('quality', 'Quality'), o('balanced', 'Balanced'), o('performance', 'Performance'), o('ultra performance', 'Ultra performance')], 'auto', 'quality', 'Your RTX 4070 SUPER has 12 GB of video memory, enough for Quality at 1440p'),
  choice('frame_generation', 'performance', 'Frame generation', 'Adds generated frames for smoother motion.', [o('auto', 'Auto'), o('off', 'Off'), o('2x', '2x')], 'auto', '2x', 'Your RTX 4070 SUPER has 12 GB of video memory and supports built-in 2x frame generation', { summary: true }),
  choice('texture_detail', 'performance', 'Texture detail', 'Lower detail fits in less video memory.', [o('auto', 'Auto'), o('full', 'Full'), o('1 level down', '1 level down'), o('2 levels down', '2 levels down')], 'auto', 'full', 'Your RTX 4070 SUPER has 12 GB of video memory, enough for full textures'),
  choice('frame_generator', 'performance', 'Frame generator', 'Chooses which frame generator runs when frame generation is on.', [o('auto', 'Auto'), o('dlss', 'DLSS'), o('fsr', 'FSR'), o('mvfg', 'MVFG')], 'auto', 'dlss', 'Your RTX 4070 SUPER supports built-in NVIDIA DLSS frame generation', { advanced: true }),
  choice('global_illumination_quality', 'performance', 'Global illumination', 'Controls indirect lighting quality across the scene.', [o('auto', 'Auto'), o('low', 'Low'), o('medium', 'Medium'), o('high', 'High'), o('ultra', 'Ultra')], 'auto', 'high', 'Uses the console profile default for global illumination', { advanced: true }),
  choice('reflex', 'performance', 'NVIDIA Reflex', 'Cuts input delay.', [o('auto', 'Auto'), o('on', 'On'), o('boost', 'Boost'), o('off', 'Off')], 'auto', 'on', 'Your RTX 4070 SUPER supports NVIDIA Reflex for lower input delay', { advanced: true }),
  { ...choice('stream_budget', 'performance', 'Stream budget', 'Limits texture streaming memory in megabytes.', [], 'auto', '3000', 'Caps Series X texture streaming to 3000 MB so your 12 GB RTX 4070 SUPER avoids memory spills', { advanced: true }), kind: 'number', min: 1024, max: 16384, step: 256, unit: 'MB' },
  { ...choice('card_budget', 'performance', 'Video memory budget', 'How much video memory the game may use.', [], 'auto', '12282', 'Your RTX 4070 SUPER reports 12282 MB of dedicated video memory', { advanced: true }), kind: 'number', min: 2048, max: 32768, step: 512, unit: 'MB' },
  { ...choice('nvapi_cvv', 'performance', 'NVAPI CPU-Visible VRAM', 'Uses NVIDIA BAR1 memory when Direct3D 12 GPU upload heaps are unavailable.', [], 'auto', 'off', 'Windows already provides direct GPU upload heaps on this PC', { advanced: true }), kind: 'toggle' },
  choice('upscaler_sharpening', 'visuals', 'Image sharpening', 'Sharpens the upscaled picture when DLSS or FSR is active.', [o('auto', 'Auto'), o('off', 'Off'), o('0.2', '20%'), o('0.4', '40%'), o('0.6', '60%'), o('0.8', '80%'), o('1', '100%')], 'auto', 'off', 'Leaves upscaled sharpness at the driver default'),
  choice('fov_third_on_foot', 'visuals', 'On-foot field of view', 'Widens the third-person camera while walking or running.', [o('auto', 'Auto'), o('default', 'Game default'), o('80', '80 deg'), o('85', '85 deg'), o('90', '90 deg'), o('95', '95 deg'), o('100', '100 deg'), o('110', '110 deg')], 'auto', 'default', 'Uses the game standard on-foot field of view'),
  choice('fov_third_vehicle', 'visuals', 'Vehicle field of view', 'Widens the third-person camera while driving.', [o('auto', 'Auto'), o('default', 'Game default'), o('80', '80 deg'), o('85', '85 deg'), o('90', '90 deg'), o('95', '95 deg'), o('100', '100 deg'), o('110', '110 deg')], 'auto', 'default', 'Uses the game standard driving field of view'),
  { ...choice('vignette', 'visuals', 'Vignette', 'Darkens the outer corners of the screen. Turn off for a cleaner view.', [], 'auto', 'on', 'Matches the game default screen-edge shading'), kind: 'toggle' },
  { ...choice('motion_blur', 'visuals', 'Motion blur', 'Blurs fast camera and vehicle motion. Turn off for sharper movement.', [], 'auto', 'on', 'Matches the game default motion blur'), kind: 'toggle' },
  choice('controls', 'controls', 'Input', 'What you play with.', [o('auto', 'Auto'), o('mnk', 'Keyboard and mouse'), o('pad', 'Controller')], 'auto', 'pad', 'Xbox controller connected'),
  choice('prompts', 'controls', 'Button icons', 'Which buttons the game shows in hints.', [o('auto', 'Auto'), o('xbox', 'Xbox'), o('playstation', 'PlayStation'), o('keys', 'Keyboard')], 'auto', 'xbox', 'Matches what you press'),
  choice('sensitivity', 'controls', 'Mouse sensitivity', 'Adjusts how fast the camera turns when moving the mouse.', [o('auto', 'Auto'), o('0.5', '0.5x'), o('0.75', '0.75x'), o('1', '1.0x'), o('1.25', '1.25x'), o('1.5', '1.5x'), o('2', '2.0x')], 'auto', '1', 'Standard mouse look speed'),
  { ...choice('keyboard_driving', 'controls', 'Keyboard driving', 'Steer cars with WASD.', [], 'auto', 'on', 'On for keyboard and mouse', { advanced: true }), kind: 'toggle' },
  choice('after_launch', 'launcher', 'When the game starts', null, [o('auto', 'Auto'), o('minimize', 'Minimize this window'), o('close', 'Close this window'), o('stay', 'Keep it open')], 'auto', 'minimize', 'Comes back when the game closes'),
  choice('shader_cpu_limit', 'launcher', 'Shader setup CPU usage', 'Limits processor use while preparing shaders so other apps stay responsive.', [o('auto', 'Auto'), o('full', 'Full', 'Uses all CPU threads for the fastest finish.'), o('balanced', 'Balanced', 'Uses half your CPU threads at lower priority so browsing stays smooth.'), o('low', 'Low', 'Uses a quarter of your CPU threads at low priority to keep your PC responsive.')], 'auto', 'full', 'Uses all 16 threads so shader setup finishes as fast as possible'),
  choice('perf_overlay', 'launcher', 'In-game FPS overlay', 'Shows live frame rate, frame time, and VRAM stats at startup.', [o('auto', 'Auto'), o('0', 'Off'), o('mini', 'Compact'), o('1', 'Detailed')], 'auto', '0', 'Keeps the screen clear until you press F9 in game'),
  { ...choice('skip_intro', 'launcher', 'Skip intro videos', 'Goes straight to the title screen.', [], 'off', 'off', ''), kind: 'toggle' },
];

const groups = [
  { id: 'display', label: 'Display' },
  { id: 'performance', label: 'Performance' },
  { id: 'visuals', label: 'Camera & visuals' },
  { id: 'controls', label: 'Controls' },
  { id: 'launcher', label: 'Launcher' },
];

let mockModsEnabled = true;
let mockModHostName = '';
let mockModAsiHosts = '';
let mockMods =
  scenario === 'mods'
    ? [
        { id: 'install:freecam.dll', name: 'freecam', fileName: 'freecam.dll', path: `${DEFAULT_DIR}\\mods\\freecam.dll`, kind: 'dll', location: 'installMods', enabled: true, managed: true, sizeBytes: 245760, note: null },
        { id: 'install:fov_tweaks.asi', name: 'fov_tweaks', fileName: 'fov_tweaks.asi', path: `${DEFAULT_DIR}\\mods\\fov_tweaks.asi`, kind: 'asi', location: 'installMods', enabled: false, managed: true, sizeBytes: 98304, note: null },
      ]
    : [];

function mockModsState() {
  const activeCount = mockModsEnabled
    ? mockMods.filter((m) => m.enabled).length
    : mockMods.filter((m) => !m.managed && m.enabled).length;
  return {
    enabled: mockModsEnabled,
    modsDir: `${DEFAULT_DIR}\\mods`,
    mods: mockMods,
    activeCount,
    totalCount: mockMods.length,
    hostName: mockModHostName,
    asiHosts: mockModAsiHosts,
  };
}

function mockDiagnostics() {
  const out = [];
  if (scenario === 'shitbox') {
    out.push(
      {
        code: 'low_vram',
        severity: 'error',
        title: 'Only 4 GB of video memory',
        message: 'Your RTX 3050 Laptop GPU has 4 GB of video memory, well below the 8 GB needed to stream textures cleanly. Expect blurry textures, heavy stutter, or out-of-memory crashes.',
        guideTitle: null,
        steps: [],
        actionId: null,
        actionLabel: null,
      },
      {
        code: 'very_low_ram',
        severity: 'error',
        title: 'Only 8 GB of system memory',
        message: '8 GB of RAM is below what this game needs. Expect severe paging freezes or crashes unless you close everything else or upgrade to at least 16 GB (32 GB recommended).',
        guideTitle: null,
        steps: [],
        actionId: null,
        actionLabel: null,
      },
      {
        code: 'storage_hdd',
        severity: 'error',
        title: 'Game files are on a mechanical hard drive (HDD)',
        message: 'This game streams world geometry and textures for a console SSD. Running from a spinning hard drive causes long loads, missing textures, and heavy streaming pauses. Move the game folder to an SSD.',
        guideTitle: null,
        steps: [],
        actionId: null,
        actionLabel: null,
      },
      {
        code: 'ram_xmp_off',
        severity: 'warn',
        title: 'Memory running below rated speed (2133 vs 3200 MT/s)',
        message: 'Your DDR4 memory is running at 2133 MT/s instead of its rated 3200 MT/s. Slow memory holds back CPU frame times in Cesium; turning on XMP, DOCP, or EXPO in BIOS is a free fix.',
        guideTitle: 'How to enable XMP, DOCP, or EXPO in BIOS',
        steps: [
          'Restart your PC and press Del, F2, or F10 during boot to open BIOS or UEFI setup.',
          'Look for XMP (Intel), DOCP (ASUS AMD), or EXPO (AMD DDR5) on the main screen or under Overclocking / Memory.',
          'Select Profile 1 so your memory runs at its rated speed instead of the slow fallback clock.',
          'Save and exit BIOS (usually F10).',
        ],
        actionId: null,
        actionLabel: null,
      },
      {
        code: 'ram_single_channel',
        severity: 'warn',
        title: 'Memory is running in single-channel mode',
        message: 'Only 1 of 2 memory slots is populated. Single-channel RAM cuts memory bandwidth in half and causes noticeable frame rate drops and stutter in Cesium.',
        guideTitle: null,
        steps: [],
        actionId: null,
        actionLabel: null,
      },
    );
  }
  if (scenario === 'ddr3') {
    out.push({
      code: 'ram_ddr3',
      severity: 'error',
      title: 'Legacy DDR3 memory platform',
      message: 'This PC uses DDR3 memory at 1600 MT/s. Older DDR3 platforms starve Cesium CPU execution and texture streaming, causing heavy stutters and low frame rates even with a newer graphics card.',
      guideTitle: null,
      steps: [],
      actionId: null,
      actionLabel: null,
    });
  }
  if (scenario === 'rebar-off' || scenario === 'shitbox' || scenario === 'ddr3') {
    out.push({
      code: 'rebar_off',
      severity: 'warn',
      title: 'Resizable BAR is disabled in BIOS',
      message: 'Your graphics card supports Resizable BAR, but it is turned off in BIOS. Cesium uses ReBAR GPU upload memory for faster CPU-to-GPU transfers and steadier frame pacing.',
      guideTitle: 'How to enable Resizable BAR in BIOS',
      steps: [
        'Restart your PC and press Del, F2, or F10 during boot to open BIOS or UEFI setup.',
        'Open Advanced or PCI Subsystem Settings and turn on Above 4G Decoding.',
        'Turn on Resizable BAR Support (often called Smart Access Memory or Re-Size BAR on AMD boards).',
        'Make sure CSM (Compatibility Support Module) is disabled so Windows boots in UEFI mode.',
        'Save and exit BIOS (usually F10), then reopen Cesium to confirm ReBAR is active.',
      ],
      actionId: null,
      actionLabel: null,
    });
  }
  if (scenario === 'ram-slow') {
    out.push({
      code: 'ram_xmp_off',
      severity: 'warn',
      title: 'Memory running below rated speed (2666 vs 3600 MT/s)',
      message: 'Your DDR4 memory is running at 2666 MT/s instead of its rated 3600 MT/s. Slow memory holds back CPU frame times in Cesium; turning on XMP, DOCP, or EXPO in BIOS is a free fix.',
      guideTitle: 'How to enable XMP, DOCP, or EXPO in BIOS',
      steps: [
        'Restart your PC and press Del, F2, or F10 during boot to open BIOS or UEFI setup.',
        'Look for XMP (Intel), DOCP (ASUS AMD), or EXPO (AMD DDR5) on the main screen or under Overclocking / Memory.',
        'Select Profile 1 so your memory runs at its rated speed instead of the slow fallback clock.',
        'Save and exit BIOS (usually F10).',
      ],
      actionId: null,
      actionLabel: null,
    });
  }
  if (!nvHeapApplied) {
    out.push({
      code: 'nv_heap',
      severity: 'warn',
      title: 'NVIDIA shader memory is too low',
      message: 'Your NVIDIA driver is still using a shader heap below 2048 MB. Raising it to 2048 MB prevents most graphics device-removed crashes.',
      guideTitle: null,
      steps: [],
      actionId: 'tool:nv_heap',
      actionLabel: 'Set to 2048 MB',
    });
  }
  return out;
}

let running = scenario === 'running' ? { pid: 4242, startedAt: Date.now() / 1000 - 1260, safeMode: false, logPath: 'C:\\...\\logs\\play.log' } : null;
let lastExit =
  scenario === 'crash'
    ? { code: -1073741819, codeText: '0xC0000005 (access violation)', crashed: true, safeMode: false, logPath: `${DEFAULT_DIR}\\logs\\play.log`, durationSecs: 412 }
    : scenario === 'unsupported'
      ? { code: 78, codeText: '78 (unsupported graphics card)', crashed: true, safeMode: false, logPath: `${DEFAULT_DIR}\\logs\\play.log`, durationSecs: 3 }
      : null;
let firstRun = scenario === 'first';
let gameDir = scenario === 'nogame' || scenario === 'first' ? null : 'D:\\XboxGames\\ExampleTitle\\Content';

function initialShaderCache() {
  const base = {
    status: 'ready',
    code: 'ready',
    reason: null,
    shaderCount: 1284,
    liftedCount: 64,
    fallbackCount: 0,
    fallbacks: [],
    cacheBytes: 418 * MB,
    freeBytes: 182 * GB,
    neededBytes: 512 * MB,
    lifterVersion: 1,
    updatedAt: Math.floor(Date.now() / 1000) - 3600,
    gpuDriver: hardware.gpu.driverVersion,
    dxrSupported: hardware.gpu.dxrTier11,
    canPrepare: true,
    canPlay: true,
    pipelinesWarm: true,
    hasPipelineCatalog: true,
  };
  if (scenario === 'nogame') {
    return {
      ...base,
      status: 'error',
      code: 'missing_game',
      reason: 'Pick the folder that contains MicrosoftGame.config before preparing shaders.',
      shaderCount: 0,
      liftedCount: 0,
      cacheBytes: 0,
      canPrepare: false,
      canPlay: false,
    };
  }
  if (scenario === 'cold' || scenario === 'first') {
    return {
      ...base,
      status: 'cold',
      code: 'cold',
      reason: 'Shaders are translated from your game files once and cached for instant future starts.',
      shaderCount: 0,
      liftedCount: 0,
      cacheBytes: 0,
      updatedAt: null,
      canPrepare: true,
      canPlay: true,
    };
  }
  if (scenario === 'preparing') {
    return {
      ...base,
      status: 'preparing',
      code: 'preparing',
      reason: 'Building runtime shaders from your game files.',
      shaderCount: 0,
      liftedCount: 0,
      cacheBytes: 0,
      canPrepare: false,
      canPlay: false,
    };
  }
  if (scenario === 'invalidated-driver') {
    return {
      ...base,
      status: 'invalidated',
      code: 'driver_changed',
      reason: 'Your graphics driver updated (561.09 to 566.36). Rebuild the cache so shaders match the new driver.',
    };
  }
  if (scenario === 'invalidated-lifter') {
    return {
      ...base,
      status: 'invalidated',
      code: 'lifter_updated',
      reason: "Cesium's shader translator was updated. Rebuild the cache to pick up the new translations.",
    };
  }
  if (scenario === 'invalidated-gpu') {
    return {
      ...base,
      status: 'invalidated',
      code: 'gpu_changed',
      reason: 'Your graphics card changed from NVIDIA GeForce RTX 3080 to NVIDIA GeForce RTX 4070 SUPER. Rebuild the cache for this card.',
    };
  }
  if (scenario === 'invalidated-game') {
    return {
      ...base,
      status: 'invalidated',
      code: 'game_changed',
      reason: 'Your game files changed since the cache was built. Rebuild the cache to match them.',
    };
  }
  if (scenario === 'degraded') {
    return {
      ...base,
      status: 'degraded',
      code: 'degraded',
      reason: '2 shaders fell back to the safe walk path. The game can still run; share a bug report zip if lighting looks off.',
      liftedCount: 62,
      fallbackCount: 2,
      fallbacks: ['6d7fe7745ab9c6d8', 'b58eb3ca6ee46427'],
    };
  }
  if (scenario === 'corrupted') {
    return {
      ...base,
      status: 'corrupted',
      code: 'corrupted',
      reason: 'The shader cache index is damaged or truncated. Repair and rebuild it to continue cleanly.',
      shaderCount: 0,
      liftedCount: 0,
      canPrepare: true,
      canPlay: false,
    };
  }
  if (scenario === 'interrupted') {
    return {
      ...base,
      status: 'corrupted',
      code: 'interrupted',
      reason: 'The last shader cache build stopped before finishing. Rebuild it so every shader is ready.',
      shaderCount: 540,
      liftedCount: 27,
      canPrepare: true,
      canPlay: false,
    };
  }
  if (scenario === 'low-disk') {
    return {
      ...base,
      status: 'error',
      code: 'low_disk',
      reason: 'Only 142 MB free on the cache drive. Free at least 512 MB so Cesium can store translated shaders.',
      shaderCount: 0,
      liftedCount: 0,
      cacheBytes: 0,
      freeBytes: 142 * MB,
      canPrepare: false,
      canPlay: false,
    };
  }
  if (scenario === 'read-only') {
    return {
      ...base,
      status: 'error',
      code: 'read_only',
      reason: `Cesium cannot write to ${DEFAULT_DIR}\\cache. Check folder permissions or move Cesium to a writable drive.`,
      shaderCount: 0,
      liftedCount: 0,
      cacheBytes: 0,
      canPrepare: false,
      canPlay: false,
    };
  }
  if (scenario === 'unsupported-gpu') {
    return {
      ...base,
      status: 'error',
      code: 'unsupported_gpu',
      reason:
        'NVIDIA GeForce GTX 1080 Ti does not support DirectX Raytracing Tier 1.1 (inline RayQuery). An RTX 20-series, Radeon RX 6000, or Arc B-series card or newer is needed.',
      shaderCount: 0,
      liftedCount: 0,
      cacheBytes: 0,
      dxrSupported: false,
      canPrepare: false,
      canPlay: false,
    };
  }
  if (scenario === 'missing-exe') {
    return {
      ...base,
      status: 'error',
      code: 'missing_exe',
      reason: 'bin\\cesium.exe is missing. Run .\\build.ps1 or reinstall Cesium.',
      shaderCount: 0,
      liftedCount: 0,
      cacheBytes: 0,
      canPrepare: false,
      canPlay: false,
    };
  }
  return base;
}

let shaderCache = initialShaderCache();
let prepRunId = 0;
let prepActive = false;
let prepCancelled = false;
let nvHeapApplied = scenario !== 'nv-note';

function mockCpuStepMs() {
  const s = settings.find((x) => x.id === 'shader_cpu_limit');
  const eff = !s || s.value === 'auto' ? 'full' : s.value;
  if (eff === 'low') return 360;
  if (eff === 'balanced') return 210;
  return 110;
}

async function fakePrepareShaders() {
  const runId = ++prepRunId;
  prepActive = true;
  prepCancelled = false;
  shaderCache = {
    ...shaderCache,
    status: 'preparing',
    code: 'preparing',
    reason: 'Building runtime shaders from your game files.',
    canPrepare: false,
    canPlay: false,
  };

  const started = Date.now();
  const containers = [
    'archives/pack0/shaders/raytrace_shadows.bin',
    'archives/pack0/shaders/raytrace_reflections.bin',
    'archives/pack0/shaders/vbuffer_positions.bin',
    'archives/pack0/shaders/water_compute.bin',
    'archives/pack0/shaders/lighting_deferred.bin',
    'archives/pack1/shaders/rt_global_illum.bin',
  ];
  const totalFiles = 240;
  const total = 1284;
  emit('shaders://progress', {
    phase: 'scanning',
    done: 0,
    total: 0,
    lifted: 0,
    fallbacks: 0,
    elapsedMs: 0,
    current: 'Scanning game archives',
  });
  await sleep(300);
  for (let f = 1; f <= 6; f++) {
    if (prepCancelled || runId !== prepRunId) break;
    await sleep(120);
    emit('shaders://progress', {
      phase: 'scanning',
      done: Math.round((totalFiles * f) / 6),
      total: totalFiles,
      lifted: 0,
      fallbacks: 0,
      elapsedMs: Date.now() - started,
      current: containers[f % containers.length],
    });
  }

  const steps = 40;
  for (let i = 1; i <= steps; i++) {
    if (prepCancelled || runId !== prepRunId) {
      prepActive = false;
      shaderCache = {
        ...shaderCache,
        status: 'corrupted',
        code: 'interrupted',
        reason: 'The last shader cache build stopped before finishing. Rebuild it so every shader is ready.',
        shaderCount: Math.round((total * (i - 1)) / steps),
        liftedCount: Math.round((64 * (i - 1)) / steps),
        canPrepare: true,
        canPlay: false,
      };
      emit('shaders://finished', {
        ok: false,
        cancelled: true,
        shaderCount: shaderCache.shaderCount,
        liftedCount: shaderCache.liftedCount,
        fallbackCount: 0,
        error: null,
        state: shaderCache,
      });
      return;
    }
    await sleep(mockCpuStepMs());
    const done = Math.round((total * i) / steps);
    const lifted = Math.round((64 * i) / steps);
    emit('shaders://progress', {
      phase: 'translating',
      done,
      total,
      lifted,
      fallbacks: 0,
      elapsedMs: Date.now() - started,
      current: containers[i % containers.length],
    });
  }

  emit('shaders://progress', {
    phase: 'finalizing',
    done: total,
    total,
    lifted: 64,
    fallbacks: 0,
    elapsedMs: Date.now() - started,
    current: 'Writing cache-meta.json',
  });
  await sleep(280);

  prepActive = false;
  shaderCache = {
    status: 'ready',
    code: 'ready',
    reason: null,
    shaderCount: total,
    liftedCount: 64,
    fallbackCount: 0,
    fallbacks: [],
    cacheBytes: 418 * MB,
    freeBytes: 182 * GB,
    neededBytes: 512 * MB,
    lifterVersion: 1,
    updatedAt: Math.floor(Date.now() / 1000),
    gpuDriver: hardware.gpu.driverVersion,
    dxrSupported: true,
    canPrepare: true,
    canPlay: true,
  };
  emit('shaders://finished', {
    ok: true,
    cancelled: false,
    shaderCount: total,
    liftedCount: 64,
    fallbackCount: 0,
    error: null,
    state: shaderCache,
  });
}

if (page === 'launcher' && scenario === 'preparing') {
  setTimeout(() => {
    if (!prepActive) fakePrepareShaders();
  }, 220);
}

let dlssHasUpscaler = scenario !== 'dlss-missing';
let dlssHasFrameGen = scenario !== 'dlss-missing';
let dlssDownloading = false;
let dlssCancelled = false;

function mockDlssState() {
  const downloadBytes = (dlssHasUpscaler ? 0 : 58_956_912) + (dlssHasFrameGen ? 0 : 7_506_544);
  return {
    supported: hardware.gpu?.vendor === 'nvidia',
    hasUpscaler: dlssHasUpscaler,
    hasFrameGen: dlssHasFrameGen,
    ready: dlssHasUpscaler && dlssHasFrameGen,
    downloading: dlssDownloading,
    dir: `${DEFAULT_DIR}\\bin\\dlss`,
    downloadBytes,
    sdkVersion: '310.9.16',
    licenseUrl: 'https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/LICENSE.txt',
  };
}

async function fakeDownloadDlss() {
  dlssDownloading = true;
  dlssCancelled = false;
  const assets = [
    { file: 'nvngx_dlss.dll', size: 58_956_912, missing: !dlssHasUpscaler },
    { file: 'nvngx_dlssg.dll', size: 7_506_544, missing: !dlssHasFrameGen },
  ].filter((a) => a.missing);
  const totalBytes = assets.reduce((s, a) => s + a.size, 0);
  let before = 0;
  for (let i = 0; i < assets.length; i++) {
    const a = assets[i];
    for (let step = 0; step <= 6; step++) {
      if (dlssCancelled) {
        dlssDownloading = false;
        emit('dlss://finished', { ok: false, cancelled: true, error: { code: 'cancelled', message: 'DLSS download was cancelled.' }, state: mockDlssState() });
        return;
      }
      emit('dlss://progress', {
        file: a.file,
        doneBytes: Math.round(before + (a.size * step) / 6),
        totalBytes,
        fileIndex: i + 1,
        fileCount: assets.length,
      });
      await sleep(180);
    }
    before += a.size;
    if (a.file === 'nvngx_dlss.dll') dlssHasUpscaler = true;
    if (a.file === 'nvngx_dlssg.dll') dlssHasFrameGen = true;
  }
  dlssDownloading = false;
  emit('dlss://finished', { ok: true, cancelled: false, error: null, state: mockDlssState() });
}

function state() {
  const ms = mockModsState();
  return {
    installDir: DEFAULT_DIR,
    build: NEW,
    game: gameDir
      ? { dir: gameDir, ok: true, problem: null }
      : { dir: null, ok: false, problem: { code: 'not_set', message: 'Pick the folder that has MicrosoftGame.config.' } },
    hardware,
    groups,
    settings: settings.map((x) => ({ ...x, options: x.options.filter((op) => op.value !== 'auto'), effective: x.value === 'auto' ? x.autoValue : x.value })),
    firstRun,
    running,
    lastExit,
    notes:
      !nvHeapApplied
        ? [{ code: 'nv_heap', message: 'NVIDIA shader memory is below 2048 MB. Apply this fix to avoid graphics driver resets.' }]
        : [],
    diagnostics: mockDiagnostics(),
    modsSummary: { enabled: ms.enabled, activeCount: ms.activeCount, totalCount: ms.totalCount },
    shaderCache,
    dlss: mockDlssState(),
  };
}

const tools = () => [
  { id: 'nv_heap', label: 'NVIDIA shader memory', help: 'Gives the driver more room for shaders. Stops most mid-game crashes on NVIDIA cards.', action: 'Set to 2048 MB', needsAdmin: true, status: nvHeapApplied ? 'Set to 2048 MB' : 'Driver default (512 MB)', suggested: !nvHeapApplied, disabledReason: null, confirm: null },
  { id: 'zip_logs', label: 'Bug report zip', help: 'Packs logs and settings into one file you can attach to a report.', action: 'Make zip', needsAdmin: false, status: null, suggested: Boolean(lastExit) || shaderCache.status === 'degraded', disabledReason: null, confirm: null },
  { id: 'defender', label: 'Windows Security exclusion', help: 'Skips virus scans on the shader cache. The first start writes translated shaders and pipelines there.', action: 'Add exclusion', needsAdmin: true, status: 'Not added', suggested: false, disabledReason: null, confirm: null },
  { id: 'clear_cache', label: 'Clear shader cache', help: 'Deletes translated shaders and graphics pipelines so Cesium builds them fresh from your game files.', action: 'Clear', needsAdmin: false, status: shaderCache.cacheBytes ? `${Math.round(shaderCache.cacheBytes / MB)} MB` : 'Empty', suggested: false, disabledReason: running ? 'Close the game first.' : prepActive ? 'Wait for shader preparation to finish or cancel it first.' : null, confirm: 'Delete translated shaders and pipelines? Cesium will rebuild them from your game files before the next run.' },
  { id: 'tdr', label: 'Longer GPU timeout', help: 'Gives the graphics card more time before Windows resets it. Needs a restart.', action: 'Apply', needsAdmin: true, status: 'Windows default, 2 seconds', suggested: false, disabledReason: null, confirm: null },
  { id: 'open_saves', label: 'Save folder', help: 'Opens the folder holding your game saves and profile data.', action: 'Open', needsAdmin: false, status: null, suggested: false, disabledReason: null, confirm: null },
  { id: 'open_logs', label: 'Logs folder', help: 'Where play.log and crash reports are kept.', action: 'Open', needsAdmin: false, status: null, suggested: false, disabledReason: null, confirm: null },
  { id: 'open_folder', label: 'Install folder', help: 'Saves, mods, and configuration files.', action: 'Open', needsAdmin: false, status: null, suggested: false, disabledReason: null, confirm: null },
  { id: 'open_mods', label: 'Mods folder', help: 'Opens the folder where .dll and .asi mods are stored.', action: 'Open', needsAdmin: false, status: null, suggested: false, disabledReason: null, confirm: null },
  { id: 'open_game', label: 'Game folder', help: 'The folder with MicrosoftGame.config and the game files.', action: 'Open', needsAdmin: false, status: null, suggested: false, disabledReason: null, confirm: null },
];

// ------------------------------------------------------------------ api

export async function invoke(cmd, args = {}) {
  await sleep(cmd.startsWith('setup_check') ? 60 : 120);
  switch (cmd) {
    case 'app_info':
      return { mode, build: NEW, installDir: mode === 'uninstall' ? DEFAULT_DIR : null };
    case 'ui_ready':
    case 'reveal':
    case 'open_url':
      return null;
    case 'quit':
      console.info('[mock] quit');
      return null;
    case 'pick_folder':
      return 'E:\\Games';
    case 'pick_mod_files':
      return ['C:\\Users\\Player\\Downloads\\sample_mod.dll'];
    case 'mods_list':
      return mockModsState();
    case 'mods_set_enabled':
      mockModsEnabled = Boolean(args.enabled);
      return mockModsState();
    case 'mods_toggle':
      mockMods = mockMods.map((m) => (m.id === args.id ? { ...m, enabled: Boolean(args.enabled) } : m));
      return mockModsState();
    case 'mods_add': {
      for (const p of args.paths || []) {
        const fname = String(p).split(/[\\/]/).pop();
        if (!fname || !/\.(dll|asi)$/i.test(fname)) continue;
        const lower = fname.toLowerCase();
        const id = `install:${lower}`;
        const kind = lower.endsWith('.asi') ? 'asi' : 'dll';
        const name = fname.replace(/\.(dll|asi)$/i, '');
        mockMods = mockMods.filter((m) => m.id !== id);
        mockMods.push({ id, name, fileName: fname, path: `${DEFAULT_DIR}\\mods\\${fname}`, kind, location: 'installMods', enabled: true, managed: true, sizeBytes: 184320, note: null });
      }
      return mockModsState();
    }
    case 'mods_remove':
      mockMods = mockMods.filter((m) => m.id !== args.id);
      return mockModsState();
    case 'mods_set_advanced':
      mockModHostName = String(args.hostName || '').trim();
      mockModAsiHosts = String(args.asiHosts || '').trim();
      return mockModsState();
    case 'setup_inspect':
      return setupState();
    case 'setup_check_dir': {
      const dir = args.dir;
      const resolved = dir === 'E:\\Games' ? 'E:\\Games\\Cesium' : dir;
      return {
        resolvedDir: resolved,
        freeBytes: 182 * GB,
        neededBytes: 1.27 * GB,
        error: null,
        warnings: dir.includes('OneDrive') ? [{ code: 'onedrive', message: 'This folder is in OneDrive.' }] : [],
      };
    }
    case 'setup_blockers':
      return Date.now() < blockedUntil ? mockBlockers : [];
    case 'setup_close_blockers': {
      await sleep(500);
      if (scenario === 'blocked-stuck' && !args.force) {
        return { remaining: mockBlockers, closedCount: 0 };
      }
      const closed = Date.now() < blockedUntil ? mockBlockers.length : 0;
      blockedUntil = 0;
      return { remaining: [], closedCount: closed };
    }
    case 'setup_install':
      mockInstalled = true;
      fakeInstall('install');
      return null;
    case 'setup_user_data_size':
      return { savesBytes: 0.02 * GB, cacheBytes: 2.9 * GB, otherBytes: 0.05 * GB };
    case 'setup_uninstall':
      mockInstalled = false;
      fakeInstall('uninstall');
      return null;
    case 'setup_launch_installed':
      console.info('[mock] launch', args.dir);
      return null;

    case 'launcher_state':
      return state();
    case 'settings_set': {
      settings = settings.map((x) => (x.id === args.id ? { ...x, value: args.value } : x));
      return state();
    }
    case 'settings_reset':
      settings = settings.map((x) => ({ ...x, value: x.kind === 'toggle' && x.id === 'skip_intro' ? 'off' : 'auto' }));
      return state();
    case 'first_run_done':
      firstRun = false;
      return state();
    case 'game_scan':
      await sleep(1400);
      return scenario === 'nogame' ? [] : ['D:\\XboxGames\\ExampleTitle\\Content', 'E:\\Games\\ExampleTitle'];
    case 'game_set_dir':
      gameDir = args.dir;
      if (shaderCache.code === 'missing_game') {
        shaderCache = {
          ...shaderCache,
          status: 'cold',
          code: 'cold',
          reason: 'Shaders are translated from your game files once and cached for instant future starts.',
          canPrepare: true,
          canPlay: true,
        };
      }
      return state();
    case 'shaders_prepare':
      if (prepActive) throw new Error('Shader preparation is already running.');
      if (running) throw new Error('Close the game before preparing shaders.');
      fakePrepareShaders();
      return null;
    case 'shaders_cancel':
      if (!prepActive) return false;
      prepCancelled = true;
      return true;
    case 'dlss_download':
      if (dlssDownloading) throw new Error('NVIDIA DLSS is already downloading.');
      if (running) throw new Error('Close the game before downloading NVIDIA DLSS.');
      fakeDownloadDlss();
      return null;
    case 'dlss_cancel':
      if (!dlssDownloading) return false;
      dlssCancelled = true;
      return true;
    case 'dlss_import_dir':
      dlssHasUpscaler = true;
      dlssHasFrameGen = true;
      return state();
    case 'play': {
      if (prepActive) throw new Error('Shader preparation is running. Wait for it to finish or cancel it before starting the game.');
      const pid = 4242;
      const startStatus = {
        pid,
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
      running = { pid, startedAt: Date.now() / 1000, safeMode: args.opts?.safeMode, logPath: `${DEFAULT_DIR}\\logs\\play.log`, status: startStatus };
      lastExit = null;
      (async () => {
        await sleep(500);
        if (!running || running.pid !== pid) return;
        emit('game://status', { ...startStatus, phase: 'gpu_init', elapsedMs: 500, detail: 'Initializing graphics engine' });
        await sleep(500);
        for (let i = 1; i <= 4; i++) {
          if (!running || running.pid !== pid) return;
          const st = {
            ...startStatus,
            phase: 'pipelines',
            done: i * 1500,
            total: 6000,
            loaded: i * 1200,
            skipped: 0,
            new: i * 300,
            shaderHits: 1284,
            shaderMisses: 0,
            elapsedMs: 1000 + i * 500,
            detail: 'Preparing graphics pipelines',
          };
          running.status = st;
          emit('game://status', st);
          await sleep(500);
        }
        if (!running || running.pid !== pid) return;
        const ready = { ...startStatus, phase: 'ready', done: 6000, total: 6000, loaded: 4800, new: 1200, shaderHits: 1284, elapsedMs: 3200, detail: 'Game ready' };
        running.status = ready;
        emit('game://status', ready);
        await sleep(3000);
        if (!running || running.pid !== pid) return;
        running = null;
        emit('game://exited', { code: 0, codeText: '0', crashed: false, safeMode: false, logPath: '', durationSecs: 6 });
      })();
      return running;
    }
    case 'game_stop': {
      if (!running) return false;
      running = null;
      emit('game://exited', { code: 0, codeText: '0 (cancelled)', crashed: false, safeMode: false, logPath: '', durationSecs: 1 });
      return true;
    }
    case 'game_focus':
      return null;
    case 'tools_list':
      return tools();
    case 'tools_run':
      await sleep(700);
      if (args.id === 'open_saves') return { ok: true, message: 'Opened the save folder.', path: `${DEFAULT_DIR}\\data\\1234ABCD` };
      if (args.id === 'zip_logs') return { ok: true, message: 'Saved cesium-logs-1765671234.zip in the logs folder.', path: `${DEFAULT_DIR}\\logs\\cesium-logs-1765671234.zip` };
      if (args.id === 'nv_heap') {
        nvHeapApplied = true;
        return { ok: true, message: 'Set NVIDIA shader memory to 2048 MB.', path: null };
      }
      if (args.id === 'clear_cache') {
        shaderCache = {
          ...shaderCache,
          status: 'cold',
          code: 'cold',
          reason: 'Shaders are translated from your game files once and cached for instant future starts.',
          shaderCount: 0,
          liftedCount: 0,
          fallbackCount: 0,
          fallbacks: [],
          cacheBytes: 0,
          updatedAt: null,
          canPrepare: true,
          canPlay: true,
        };
        return { ok: true, message: 'Deleted translated shaders and pipelines. Prepare shaders or start the game to rebuild them.', path: null };
      }
      return { ok: true, message: 'Done.', path: null };
    default:
      throw new Error(`mock: no command ${cmd}`);
  }
}

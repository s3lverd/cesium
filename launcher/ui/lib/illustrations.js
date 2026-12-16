// Custom mini-SVG illustrations for hardware warnings and empty states.
// Built in Cesium's cool slate palette with functional semantic accents,
// clean strokes, and subtle motion that respects prefers-reduced-motion.

const SVG_OPEN = '<svg class="diag-svg" viewBox="0 0 48 48" fill="none" aria-hidden="true">';

// Cute RAM stick leaning forward, legs scrambling, sweating to keep up (slow DDR4 / XMP off).
export const ramSlow = `${SVG_OPEN}
  <g class="anim-dust" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" opacity="0.45">
    <path d="M5 38h5"/>
    <path d="M3 34h4"/>
    <path d="M7 41h3"/>
  </g>
  <g class="anim-pant">
    <!-- Tilted RAM PCB body -->
    <g transform="rotate(14 25 23)">
      <rect x="13" y="13" width="24" height="14" rx="2.5" fill="#1d212b" stroke="currentColor" stroke-width="1.6"/>
      <!-- DRAM chips -->
      <rect x="16.5" y="16" width="4.2" height="5.5" rx="0.8" fill="#262b38" stroke="currentColor" stroke-width="1.1"/>
      <rect x="22.8" y="16" width="4.2" height="5.5" rx="0.8" fill="#262b38" stroke="currentColor" stroke-width="1.1"/>
      <rect x="29.1" y="16" width="4.2" height="5.5" rx="0.8" fill="#262b38" stroke="currentColor" stroke-width="1.1"/>
      <!-- Gold edge pins -->
      <path d="M16 27v2.2M19 27v2.2M22 27v2.2M28 27v2.2M31 27v2.2M34 27v2.2" stroke="#d9a441" stroke-width="1.5" stroke-linecap="round"/>
      <!-- Strained face on middle chip -->
      <path d="M23.5 18.2l1.2.8-1.2.8M26.3 18.2l-1.2.8 1.2.8" stroke="#f2f4f8" stroke-width="1" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M24 23.8c.7-.6 1.7-.6 2.4 0" stroke="#f2f4f8" stroke-width="1.1" stroke-linecap="round"/>
    </g>
    <!-- Little pumping arm -->
    <path class="anim-arm" d="M33 24l4.5-2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
    <!-- Little scrambling legs -->
    <path class="anim-leg-a" d="M20 31l-4 6.5h-2.5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
    <path class="anim-leg-b" d="M27 32.5l4.5 5.5 3-.8" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
  </g>
  <!-- Flying sweat drops -->
  <g class="anim-sweat" fill="#4da3e8">
    <path d="M13 11c0 1.4-1.1 2.2-1.9 2.2S9.3 12.4 9.3 11c0-1.1 1.8-3.1 1.8-3.1S13 9.9 13 11z"/>
    <path d="M40.5 14.5c0 1.1-.8 1.8-1.5 1.8s-1.5-.7-1.5-1.8c0-.9 1.5-2.5 1.5-2.5s1.5 1.6 1.5 2.5z" opacity="0.8"/>
  </g>
</svg>`;

// Vintage DDR3 RAM stick with a walking cane being outpaced by a tiny snail.
export const ramDdr3 = `${SVG_OPEN}
  <!-- Ground line -->
  <path d="M6 40h36" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" opacity="0.35"/>
  <!-- Hunched RAM body -->
  <g transform="rotate(8 19 23)">
    <rect x="9" y="13" width="20" height="13" rx="2.5" fill="#1d212b" stroke="currentColor" stroke-width="1.6"/>
    <rect x="12" y="16" width="5" height="5" rx="0.8" fill="#262b38" stroke="currentColor" stroke-width="1.1"/>
    <rect x="20" y="16" width="5" height="5" rx="0.8" fill="#262b38" stroke="currentColor" stroke-width="1.1"/>
    <!-- Tired eyes -->
    <path d="M13.3 18.5h2.4M21.3 18.5h2.4" stroke="#f2f4f8" stroke-width="1.2" stroke-linecap="round"/>
    <!-- Pins -->
    <path d="M12 26v2M16 26v2M22 26v2M26 26v2" stroke="#d9a441" stroke-width="1.4" stroke-linecap="round"/>
  </g>
  <!-- Little legs -->
  <path d="M15 29.5l-1 9M21 30.5l1.5 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
  <!-- Walking cane -->
  <path d="M27.5 26c1.5 0 2.5 1 2.5 2.4V39" stroke="#d9a441" stroke-width="1.6" stroke-linecap="round"/>
  <!-- Tiny snail gliding past in front -->
  <g class="anim-creep">
    <path d="M33 38.5h7.5c1 0 1.5-.7 1.5-1.5" stroke="#9aa3b2" stroke-width="1.4" stroke-linecap="round"/>
    <circle cx="36.8" cy="35.6" r="2.8" fill="#262b38" stroke="#9aa3b2" stroke-width="1.3"/>
    <path d="M36.8 35.6a1 1 0 1 1 .9-1" stroke="#9aa3b2" stroke-width="1" stroke-linecap="round"/>
    <path d="M40.8 36.6l.8-1.8M42 37l1.1-1.4" stroke="#9aa3b2" stroke-width="1" stroke-linecap="round"/>
  </g>
</svg>`;

// Single-channel RAM: one stick carrying a heavy bar while the second slot sits empty.
export const ramSingleChannel = `${SVG_OPEN}
  <!-- Left populated slot + straining stick -->
  <rect x="8" y="34" width="13" height="5" rx="1.2" fill="#1d212b" stroke="currentColor" stroke-width="1.3"/>
  <g class="anim-pant">
    <rect x="10" y="17" width="9" height="17" rx="2" fill="#1d212b" stroke="currentColor" stroke-width="1.6"/>
    <rect x="12.2" y="20" width="4.6" height="4" rx="0.7" fill="#262b38" stroke="currentColor" stroke-width="1"/>
    <path d="M13 27.5h3" stroke="#f2f4f8" stroke-width="1.2" stroke-linecap="round"/>
    <!-- Heavy load bar resting on the single stick -->
    <path d="M6 12.5h20" stroke="#d9a441" stroke-width="2" stroke-linecap="round"/>
    <rect x="5" y="9.5" width="3" height="6" rx="1" fill="#d9a441"/>
    <rect x="24" y="9.5" width="3" height="6" rx="1" fill="#d9a441"/>
    <!-- Arms holding bar -->
    <path d="M11 19l-1-6M18 19l1-6" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/>
  </g>
  <!-- Right empty slot (dashed) -->
  <rect x="29" y="17" width="9" height="17" rx="2" fill="none" stroke="currentColor" stroke-width="1.4" stroke-dasharray="3 2.5" opacity="0.45"/>
  <rect x="27" y="34" width="13" height="5" rx="1.2" fill="#1d212b" stroke="currentColor" stroke-width="1.3" opacity="0.5"/>
  <path d="M33.5 23v5M31 25.5h5" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" opacity="0.45"/>
</svg>`;

// Tight / very low RAM: stick crammed inside an overstuffed frame with squeeze arrows.
export const ramTight = `${SVG_OPEN}
  <!-- Constraining walls -->
  <path d="M8 10h32M8 38h32" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" opacity="0.55"/>
  <!-- Squeeze arrows -->
  <path d="M24 4v4.5m-2.2-2.2L24 8.5l2.2-2.2" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M24 44v-4.5m-2.2 2.2L24 39.5l2.2 2.2" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
  <!-- Squished RAM stick bulging slightly -->
  <rect x="10" y="14" width="28" height="20" rx="3" fill="#1d212b" stroke="currentColor" stroke-width="1.7"/>
  <rect x="14" y="18" width="5.5" height="6.5" rx="1" fill="#262b38" stroke="currentColor" stroke-width="1.1"/>
  <rect x="21.25" y="18" width="5.5" height="6.5" rx="1" fill="#262b38" stroke="currentColor" stroke-width="1.1"/>
  <rect x="28.5" y="18" width="5.5" height="6.5" rx="1" fill="#262b38" stroke="currentColor" stroke-width="1.1"/>
  <!-- Gold pins -->
  <path d="M14 34v2.5M18 34v2.5M22 34v2.5M26 34v2.5M30 34v2.5M34 34v2.5" stroke="#d9a441" stroke-width="1.5" stroke-linecap="round"/>
  <!-- Worried eyes + squiggly mouth -->
  <circle cx="16.8" cy="21" r="1" fill="#f2f4f8"/>
  <circle cx="31.2" cy="21" r="1" fill="#f2f4f8"/>
  <path d="M21 29.2c1-.9 2 .9 3 0s2 .9 3 0" stroke="#f2f4f8" stroke-width="1.2" stroke-linecap="round"/>
</svg>`;

// Resizable BAR off: big data blocks backed up trying to squeeze through a tiny 256 MB gate.
export const rebarBottleneck = `${SVG_OPEN}
  <!-- Left big data blocks queued up -->
  <g class="anim-shove">
    <rect x="4" y="15" width="8" height="8" rx="1.6" fill="#262b38" stroke="currentColor" stroke-width="1.4"/>
    <rect x="4" y="25" width="8" height="8" rx="1.6" fill="#262b38" stroke="currentColor" stroke-width="1.4"/>
    <rect x="14" y="20" width="7" height="8" rx="1.5" fill="#1d212b" stroke="currentColor" stroke-width="1.5"/>
  </g>
  <!-- Narrow bottleneck funnel / clamp -->
  <path d="M22 10l4 9v10l-4 9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M32 10l-4 9v10l4 9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  <!-- Tiny squeezed sliver inside the 256MB gap -->
  <rect class="anim-squeeze" x="26.2" y="21.5" width="1.6" height="5" rx="0.8" fill="#4da3e8"/>
  <!-- GPU block on right waiting -->
  <rect x="34" y="15" width="10" height="18" rx="2.5" fill="#1d212b" stroke="currentColor" stroke-width="1.5"/>
  <circle cx="39" cy="21.5" r="2.3" stroke="currentColor" stroke-width="1.2"/>
  <path d="M37 28h4" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
</svg>`;

// ReBAR enabled in BIOS, ready to unlock via NVAPI CVV toggle.
export const rebarUnlock = `${SVG_OPEN}
  <!-- Open wide PCIe lane -->
  <path d="M6 15h36M6 33h36" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" opacity="0.5"/>
  <!-- Smooth data blocks flowing -->
  <rect x="9" y="20" width="7" height="8" rx="1.6" fill="#1d212b" stroke="currentColor" stroke-width="1.5"/>
  <rect x="20" y="20" width="7" height="8" rx="1.6" fill="#1d212b" stroke="currentColor" stroke-width="1.5"/>
  <path d="M31 24h9m-3.2-3.2L40 24l-3.2 3.2" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
</svg>`;

// Mechanical HDD: spinning platter with frantic ticking read-arm and slow snail indicator.
export const hddSlow = `${SVG_OPEN}
  <!-- Drive casing -->
  <rect x="8" y="6" width="32" height="36" rx="4" fill="#1d212b" stroke="currentColor" stroke-width="1.6"/>
  <!-- Platter -->
  <circle cx="24" cy="21" r="10.5" fill="#262b38" stroke="currentColor" stroke-width="1.4"/>
  <circle cx="24" cy="21" r="6" stroke="currentColor" stroke-width="1" stroke-dasharray="3 3" opacity="0.55" class="anim-spin-slow"/>
  <circle cx="24" cy="21" r="2.3" fill="#1d212b" stroke="currentColor" stroke-width="1.3"/>
  <!-- Ticking actuator arm -->
  <g class="anim-tick">
    <path d="M15 36l9.5-10.5" stroke="#d9a441" stroke-width="2" stroke-linecap="round"/>
    <circle cx="15" cy="36" r="2.2" fill="#d9a441"/>
  </g>
  <!-- Corner screws -->
  <circle cx="12" cy="10" r="1" fill="currentColor" opacity="0.5"/>
  <circle cx="36" cy="10" r="1" fill="currentColor" opacity="0.5"/>
  <circle cx="36" cy="38" r="1" fill="currentColor" opacity="0.5"/>
</svg>`;

// Strained CPU chip lifting an oversized heavy barbell.
export const cpuStrain = `${SVG_OPEN}
  <g class="anim-pant">
    <!-- Oversized barbell -->
    <path d="M6 12h36" stroke="#d9a441" stroke-width="2" stroke-linecap="round"/>
    <rect x="6" y="7.5" width="4" height="9" rx="1.2" fill="#d9a441"/>
    <rect x="38" y="7.5" width="4" height="9" rx="1.2" fill="#d9a441"/>
    <!-- Little arms pushing up -->
    <path d="M16 24l-2-11M32 24l2-11" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
    <!-- CPU die -->
    <rect x="15" y="21" width="18" height="17" rx="3" fill="#1d212b" stroke="currentColor" stroke-width="1.6"/>
    <!-- Bottom pins -->
    <path d="M19 38v3M24 38v3M29 38v3" stroke="#d9a441" stroke-width="1.5" stroke-linecap="round"/>
    <!-- Strained face -->
    <path d="M19 26.8l2 1.2-2 1.2M29 26.8l-2 1.2 2 1.2" stroke="#f2f4f8" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M21.5 33c1.2-.9 3.8-.9 5 0" stroke="#f2f4f8" stroke-width="1.2" stroke-linecap="round"/>
  </g>
  <!-- Sweat drop -->
  <path class="anim-sweat" d="M36.5 23.5c0 1.2-.9 1.9-1.6 1.9s-1.6-.7-1.6-1.9c0-1 1.6-2.7 1.6-2.7s1.6 1.7 1.6 2.7z" fill="#4da3e8"/>
</svg>`;

// Strained GPU card with fans huffing steam and a pegged VRAM gauge.
export const gpuStrain = `${SVG_OPEN}
  <!-- Little steam puffs rising -->
  <g class="anim-sweat" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" opacity="0.7">
    <path d="M16 12c0-2 2-2 2-4"/>
    <path d="M24 11c0-2 2-2 2-4"/>
    <path d="M32 12c0-2 2-2 2-4"/>
  </g>
  <!-- GPU shroud -->
  <rect x="6" y="16" width="36" height="20" rx="3.5" fill="#1d212b" stroke="currentColor" stroke-width="1.6"/>
  <!-- Left fan -->
  <circle cx="16.5" cy="26" r="5.8" fill="#262b38" stroke="currentColor" stroke-width="1.3"/>
  <path d="M16.5 21.8v8.4M12.3 26h8.4" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" class="anim-spin-slow"/>
  <!-- Right fan -->
  <circle cx="31.5" cy="26" r="5.8" fill="#262b38" stroke="currentColor" stroke-width="1.3"/>
  <path d="M31.5 21.8v8.4M27.3 26h8.4" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" class="anim-spin-slow"/>
  <!-- PCIe connector teeth -->
  <path d="M11 36v3.5h15V36M30 36v3.5h6V36" stroke="#d9a441" stroke-width="1.5" stroke-linejoin="round"/>
</svg>`;

// Unplugged laptop battery cell.
export const batteryUnplugged = `${SVG_OPEN}
  <!-- Battery body -->
  <rect x="7" y="15" width="24" height="18" rx="3" fill="#1d212b" stroke="currentColor" stroke-width="1.6"/>
  <path d="M31 20.5h2.5a1 1 0 0 1 1 1v5a1 1 0 0 1-1 1H31" stroke="currentColor" stroke-width="1.5"/>
  <!-- Low charge bar -->
  <rect x="10.5" y="19" width="6.5" height="10" rx="1.2" fill="currentColor" opacity="0.85"/>
  <!-- Dangling unplugged cable -->
  <path d="M37 33c2 0 4-1.5 4-4v-4" stroke="#9aa3b2" stroke-width="1.6" stroke-linecap="round"/>
  <rect x="38.5" y="19" width="5" height="6" rx="1.2" fill="#262b38" stroke="#9aa3b2" stroke-width="1.3"/>
  <path d="M39.8 19v-2.5M42.2 19v-2.5" stroke="#9aa3b2" stroke-width="1.3" stroke-linecap="round"/>
</svg>`;

// Slider pushed into the red zone (suboptimal manual override / HAGS).
export const configMismatch = `${SVG_OPEN}
  <!-- Track -->
  <path d="M7 28h34" stroke="#262b38" stroke-width="4" stroke-linecap="round"/>
  <path d="M7 28h28" stroke="currentColor" stroke-width="4" stroke-linecap="round"/>
  <!-- Knob pushed too far -->
  <circle cx="35" cy="28" r="5" fill="#1d212b" stroke="currentColor" stroke-width="1.8"/>
  <!-- Small warning spark above knob -->
  <path d="M35 12v6M29.5 14.5l3 3.5M40.5 14.5l-3 3.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
  <!-- Safe tick mark -->
  <path d="M21 34v4" stroke="#9aa3b2" stroke-width="1.5" stroke-linecap="round"/>
</svg>`;

// Clean modular plugin slot illustration for the empty Mods state.
export const modsEmpty = `<svg class="mods-empty__svg" viewBox="0 0 64 56" fill="none" aria-hidden="true">
  <rect x="8" y="14" width="48" height="32" rx="7" fill="#161920" stroke="rgba(255,255,255,0.14)" stroke-width="1.5"/>
  <rect x="15" y="22" width="14" height="16" rx="3" fill="#1d212b" stroke="#4da3e8" stroke-width="1.4"/>
  <path d="M22 27v6M19 30h6" stroke="#4da3e8" stroke-width="1.5" stroke-linecap="round"/>
  <rect x="34" y="22" width="15" height="6" rx="2" fill="#262b38"/>
  <rect x="34" y="31" width="10" height="5" rx="2" fill="#1d212b"/>
  <path d="M24 14v-4a3 3 0 0 1 3-3h10a3 3 0 0 1 3 3v4" stroke="rgba(255,255,255,0.18)" stroke-width="1.5"/>
</svg>`;

/** Picks the right bespoke mini-SVG illustration for a diagnostic code. */
export function illustrationForDiagnostic(code) {
  switch (code) {
    case 'ram_xmp_off':
    case 'ram_slow_ddr4':
    case 'ram_slow_ddr5':
      return ramSlow;
    case 'ram_ddr3':
      return ramDdr3;
    case 'ram_single_channel':
      return ramSingleChannel;
    case 'low_ram':
    case 'very_low_ram':
    case 'ram_asymmetric':
      return ramTight;
    case 'rebar_off':
      return rebarBottleneck;
    case 'rebar_cvv_tip':
      return rebarUnlock;
    case 'storage_hdd':
    case 'cache_hdd':
      return hddSlow;
    case 'cpu_no_avx2':
    case 'cpu_very_weak':
    case 'few_threads':
      return cpuStrain;
    case 'low_vram':
    case 'gpu_igpu_weak':
    case 'gpu_unsupported':
    case 'gpu_arc_b':
    case 'nv_heap':
      return gpuStrain;
    case 'on_battery':
      return batteryUnplugged;
    default:
      return configMismatch;
  }
}

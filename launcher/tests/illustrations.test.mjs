import test from 'node:test';
import assert from 'node:assert/strict';
import {
  illustrationForDiagnostic,
  modsEmpty,
  ramSlow,
  ramDdr3,
  ramSingleChannel,
  ramTight,
  rebarBottleneck,
  rebarUnlock,
  hddSlow,
  cpuStrain,
  gpuStrain,
  batteryUnplugged,
  configMismatch,
} from '../ui/lib/illustrations.js';

const EXPECTED_CODES = [
  ['ram_xmp_off', ramSlow],
  ['ram_slow_ddr4', ramSlow],
  ['ram_slow_ddr5', ramSlow],
  ['ram_ddr3', ramDdr3],
  ['ram_single_channel', ramSingleChannel],
  ['low_ram', ramTight],
  ['very_low_ram', ramTight],
  ['ram_asymmetric', ramTight],
  ['rebar_off', rebarBottleneck],
  ['rebar_cvv_tip', rebarUnlock],
  ['storage_hdd', hddSlow],
  ['cache_hdd', hddSlow],
  ['cpu_no_avx2', cpuStrain],
  ['cpu_very_weak', cpuStrain],
  ['few_threads', cpuStrain],
  ['low_vram', gpuStrain],
  ['gpu_igpu_weak', gpuStrain],
  ['gpu_unsupported', gpuStrain],
  ['gpu_arc_b', gpuStrain],
  ['nv_heap', gpuStrain],
  ['on_battery', batteryUnplugged],
  ['hags_off', configMismatch],
  ['config_series_x_low_vram', configMismatch],
  ['config_4k_low_vram', configMismatch],
  ['config_fg_needs_upscaler', configMismatch],
  ['config_full_tex_low_vram', configMismatch],
];

test('every diagnostic code maps to a valid custom SVG illustration', () => {
  for (const [code, expected] of EXPECTED_CODES) {
    const svg = illustrationForDiagnostic(code);
    assert.equal(svg, expected, `unexpected illustration for ${code}`);
    assert.match(svg, /^<svg\b[^>]*viewBox="0 0 48 48"[^>]*aria-hidden="true"/, `invalid svg header for ${code}`);
    assert.match(svg, /<\/svg>\s*$/, `unclosed svg for ${code}`);
  }
});

test('modsEmpty illustration is a valid accessible SVG', () => {
  assert.match(modsEmpty, /^<svg\b[^>]*aria-hidden="true"/);
  assert.match(modsEmpty, /<\/svg>\s*$/);
});

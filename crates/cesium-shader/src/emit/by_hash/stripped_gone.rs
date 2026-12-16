// The entries of `by_hash::STRIPPED_GONE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // What in the console code asks for it is the same in each: an `s_cbranch_execz` that the
    // console takes when no lane of the wave is left, in front of scalar code. The console then
    // runs none of it; the stripped form, which needs every lane at the group barriers of its
    // exchanges, walked it with the wave's scalars as they were: scalar loads at offsets taken from
    // registers or from loaded records the console never reads (compute pass (tree batch cull): 0x58 loads the
    // group's record offset into s88 before the test at 0x78-0x7c, and behind it 0x84.. loads at
    // s88 + 52 and + 40 and 0x124-0x128 picks a descriptor by a loaded index), and loops on those
    // values to the translation's limit of 4,096 iterations a loop
    // (compute pass (proj decal reduce classification vectorized): the loop 0x14d8-0x1680, left only by the tests
    // at 0x1624 / 0x1644 behind its body). The offsets are the first branch each program has left
    // out. compute pass (tv tiled) (not its first): the skip at 0x2da8, taken when no lane of the march is
    // the tile's max lane, in front of the `v_readfirstlane_b32` at 0x2e1c / 0x2e20 and the loop
    // 0x2e60-0x2eb4, whose exit test at 0x2e8c lies behind the `s_cbranch_execz` at 0x2e6c; a
    // wave with no lane that walked it could go round to the limit and leave the program before
    // its stores at 0x3814-0x382c.
    0xe75ab410050ae3e0, // CSVegetationPtFxOBBGpuSpawn (without skips; 4 branches left out)
    0x5c6224a6bc3a4066, // compute pass (alpha transmission depth tile generation mip1) (without early-outs; 3 branches left out)
    0x9bdd33d77fb8ca0f, // compute pass (alpha transmission depth tile generation mip25) (without early-outs; 3 branches left out)
    0xe24dff38794241ab, // compute pass (ambient map sky classified16) (without skips; 5 branches left out)
    0x78c04f8d197a2904, // compute pass (ambient map sky classified32) (without skips; 6 branches left out)
    0xeae3498e6553afa8, // compute pass (calc raster classification list counts) (without skips; 8 branches left out)
    0x058b0f6379a8e312, // compute pass (compute feedback list) (without early-outs; 2 branches left out)
    0x5b2ce592c3a5dd09, // compute pass (density shadow map mips) (without skips; 3 branches left out)
    0xa1f6cdf8874960a9, // compute pass (distance window emissives culling) (without early-outs; 3 branches left out)
    0xf8f50ab85e7b10bb, // compute pass (draw batch) (without skips; 18 branches left out)
    0xdf3cf10a274e26ca, // compute pass (emit static cylinder) (without skips; 10 branches left out)
    0x92c12c7a7d607a9a, // compute pass (gen blur args) (without skips; 4 branches left out)
    0x7c4002c5baa28f33, // compute pass (generate non power of two along y mips) (without skips; 4 branches left out)
    0x647443e8b7b68415, // compute pass (generate power of two mips) (without skips; 4 branches left out)
    0x9d1d228b02e56a96, // compute pass (generate ray bin offsets) (without skips; 13 branches left out)
    0x2809db6c31de483d, // compute pass (generate ray bin offsets) (without skips; 13 branches left out)
    0xdd411d22d78b3625, // compute pass (generate ray bins) (without skips; 4 branches left out)
    0xbfad8c6743ac5977, // compute pass (hair tile classify) (without early-outs; 3 branches left out)
    0xe07a678d3f79d4cd, // compute pass (irradiance cache register allocation requests) (without skips; 6 branches left out)
    0xe798cc38df9dabc0, // compute pass (light map propagate) (without skips; 3 branches left out)
    0x119ee96f602f1668, // compute pass (merge quads) (without early-outs; 2 branches left out)
    0x14264103296aa43a, // compute pass (primary register allocation requests) (without skips; 6 branches left out)
    0x0e90505eff274aa4, // compute pass (proj decal classify) (without skips; 3 branches left out)
    0x1f1fbd86759b3da2, // compute pass (proj decal reduce classification scalarized) (without skips, scalars followed; 24 branches left out)
    0xb96880482a17f632, // compute pass (proj decal reduce classification vectorized) (without early-outs; 2 branches left out)
    0x03e3e26783a5799b, // compute pass (ray budgeting cull ray binning) (without early-outs; 3 branches left out)
    0xd2b169b82f67ec5b, // compute pass (ray pre pass alpha) (without skips, scalars followed; 20 branches left out)
    0x7168dd781ca7efb9, // compute pass (ray pre pass opaque ssr) (without skips; 54 branches left out)
    // The next six tiled shadow programs have no `WHOLE` entry. Earlier lane-pair
    // translations produced dark blocks on foliage, fences and clothes (#432).
    // On NVIDIA wave32, `rule_for_host` makes one exception and tries lane pairs
    // for CascadesAlphaCB (922e1d0ee1e19a85) so both halves choose the filter together.
    // If that attempt fails, the usual fallback still applies.
    //
    // With the whole stall guard in `ir::without_skips`, the wave32 fallback lets
    // each half decide independently from its own weights, lane values and depths.
    // These entries preserve marks whenever a stripped form is taken.
    0xf133e35efed2a48a, // compute pass (shadow render tiled cascades alpha cbpppc) (without skips, scalars followed)
    0x20b78ee12ecdb57d, // compute pass (shadow render tiled cascades cbpppc) (without skips, scalars followed)
    0xce79e9eba7ae0348, // compute pass (shadow render tiled cascades pppc) (without skips, scalars followed)
    0xfa0bd10a35bfef3c, // compute pass (shadow render tiled misc alpha pppc) (without skips, scalars followed)
    0x922e1d0ee1e19a85, // compute pass (shadow render tiled cascades alpha cb) (without skips, scalars followed)
    0xbe6ce5d849d51127, // compute pass (shadow render tiled cascades cb) (without skips, scalars followed)
    0xd7db57731ada919b, // compute pass (shadow render tiled cascades alpha pppc) (without skips, scalars followed; 316 branches left out)
    0xab5455fc6abb804f, // compute pass (shadow render tiled cascades alpha) (without skips, scalars followed; 163 branches left out)
    0x191ecaed66eea3b1, // compute pass (shadow render tiled cascades) (without skips, scalars followed; 161 branches left out)
    0x31d703207b51549a, // compute pass (shadow render tiled misc alpha) (without skips, scalars followed; 155 branches left out)
    0x56f3bf2d9388e5a7, // compute pass (shadow render tiled misc cbpppc) (without skips, scalars followed; 280 branches left out)
    0x804b342cb4b9d1e9, // compute pass (shadow render tiled misc cb) (without skips, scalars followed; 145 branches left out)
    0xabd7a22106898c66, // compute pass (shadow render tiled misc hair alpha pppc) (without skips, scalars followed; 300 branches left out)
    0x1d44a723bdebbf27, // compute pass (shadow render tiled misc hair alpha) (without skips, scalars followed; 155 branches left out)
    0xb4b0427232707598, // compute pass (shadow render tiled misc hair pppc) (without skips, scalars followed; 296 branches left out)
    0x240cb516c1af0bc3, // compute pass (shadow render tiled misc hair) (without skips, scalars followed; 153 branches left out)
    0x466ec41d3f9d24c0, // compute pass (shadow render tiled misc pppc) (without skips, scalars followed; 280 branches left out)
    0x65de113e23fa4fdd, // compute pass (shadow render tiled misc) (without skips, scalars followed; 145 branches left out)
    0x0c028454b58543f0, // compute pass (shadow unified clear raster) (without skips; 5 branches left out)
    0xa1bf269d5b19f025, // compute pass (sort ray tiles) (without skips; 6 branches left out)
    0x5dc3b25986622949, // compute pass (tv tiled) (wave-wide branches (last resort), without skips, scalars followed; 36 branches left out)
    0x2b17036bf3a1d615, // compute pass (tile classification neighborhood3x3) (without skips; 5 branches left out)
    0xf8a6133bfedc5759, // compute pass (tile classification neighborhood boundary) (without early-outs; 2 branches left out)
    0xb22a16a178976e1b, // compute pass (transpose vec mat mul aligned operation) (without early-outs; 6 branches left out)
    0x89d08e561897d4e5, // compute pass (tree batch cull imposter only) (local waves (idiom), without early-outs; 2 branches left out)
    0x55679a0547649d0b, // compute pass (tree batch cull) (local waves (idiom), without early-outs; 2 branches left out)
    0x369cbe906ea72764, // compute pass (visibility) (wave-wide branches (last resort); 5 branches left out)
    0xb8f3f7979d6bbc50, // compute pass (write raster classification results) (without skips; 8 branches left out)
    0xc9da71da40af2e28, // particle pre-render sprite pass (without skips; 16 branches left out)
]

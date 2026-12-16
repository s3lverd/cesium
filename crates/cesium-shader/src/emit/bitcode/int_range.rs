//! Exact unsigned integer range + known-bits fixed-point analysis and backward
//! demand elimination (`Op::Select` & demanded-bits).
//!
//! Every rewrite here is 100% bit-exact for wrapping two's-complement integer
//! semantics and preserves IEEE-754 / NaN / signed-zero semantics on floats:
//! - Forward monotone lattice [`IntFact`] tracks `[lo, hi]` unsigned bounds
//!   together with known-zero and known-one bitmasks `(zeros, ones)` over all
//!   `<= 32`-bit integer SSA values (with widening on loop phis for fast
//!   convergence).
//! - Eliminates redundant `UMin`/`UMax`, provably-constant unsigned compares,
//!   wrap-detection compares (`cmp ult (a + b), a` when `a + b` cannot wrap),
//!   redundant `and`/`or` bitmasks, and redundant `zext(trunc)` / shift chains.
//! - Backward demanded-bits propagation eliminates `and`/`or`/`xor` operations
//!   that only modify bits never observed by any downstream user.
//! - Backward guarded-select propagation (extending `guarded_facts` across
//!   in-range shifts and complementary compare predicates) eliminates redundant
//!   `Op::Select` instructions whose inactive lanes are never observed.

use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, for_each_operand, pred};
use super::opt::{Effect, map_operands};

/// Abstract domain for an unsigned `<= 32`-bit integer SSA value.
///
/// Invariants (for non-bottom values of width `bits <= 32`, `mask = type_mask(bits)`):
/// - `(zeros & ones) == 0`
/// - `ones <= lo <= hi <= (!zeros & mask)`
/// - `zeros >= !mask` (all bits above `bits` are known 0)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IntFact {
    pub(crate) lo: u32,
    pub(crate) hi: u32,
    pub(crate) zeros: u32,
    pub(crate) ones: u32,
    /// `true` represents unvisited / unreachable bottom (`⊥`).
    pub(crate) bot: bool,
}

#[inline]
fn type_mask(bits: u32) -> u32 {
    if bits >= 32 {
        u32::MAX
    } else if bits == 0 {
        0
    } else {
        (1u32 << bits) - 1
    }
}

impl IntFact {
    pub(crate) const BOT: Self = Self {
        lo: u32::MAX,
        hi: 0,
        zeros: u32::MAX,
        ones: 0,
        bot: true,
    };

    #[inline]
    pub(crate) fn top(bits: u32) -> Self {
        let mask = type_mask(bits);
        Self {
            lo: 0,
            hi: mask,
            zeros: !mask,
            ones: 0,
            bot: false,
        }
    }

    #[inline]
    pub(crate) fn constant(bits: u32, k: u32) -> Self {
        let mask = type_mask(bits);
        let v = k & mask;
        Self {
            lo: v,
            hi: v,
            zeros: !v,
            ones: v,
            bot: false,
        }
    }

    #[inline]
    pub(crate) fn range(bits: u32, lo: u32, hi: u32) -> Self {
        let mask = type_mask(bits);
        let lo = lo & mask;
        let hi = (hi & mask).max(lo);
        Self {
            lo,
            hi,
            zeros: !mask,
            ones: 0,
            bot: false,
        }
        .tighten(bits)
    }

    /// Tightens `[lo, hi]` and `(zeros, ones)` against each other.
    #[inline]
    pub(crate) fn tighten(mut self, bits: u32) -> Self {
        if self.bot {
            return self;
        }
        let mask = type_mask(bits);
        self.zeros |= !mask;
        self.ones &= mask;
        // Safety fallback if any caller ever had conflicting bits.
        if (self.zeros & self.ones) != 0 {
            return Self::top(bits);
        }
        self.lo = (self.lo & mask).max(self.ones);
        self.hi = (self.hi & mask).min(!self.zeros & mask);
        if self.lo > self.hi {
            return Self::top(bits);
        }
        // Common high-bit prefix of `lo` and `hi` fixes high known bits.
        let diff = self.lo ^ self.hi;
        let common_prefix = if diff == 0 {
            u32::MAX
        } else {
            let lz = diff.leading_zeros();
            if lz == 0 {
                0
            } else {
                u32::MAX << (32 - lz)
            }
        };
        self.ones |= self.lo & common_prefix;
        self.zeros |= (!self.lo) & common_prefix;
        self.ones &= mask;
        self.zeros |= !mask;
        self
    }

    #[inline]
    pub(crate) fn join(self, other: Self, bits: u32) -> Self {
        if self.bot {
            return other;
        }
        if other.bot {
            return self;
        }
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            zeros: self.zeros & other.zeros,
            ones: self.ones & other.ones,
            bot: false,
        }
        .tighten(bits)
    }

    /// Widening join for loop phis: preserves provably-invariant low trailing
    /// zero bits (alignment) while widening growing upper bounds all the way to
    /// `mask` (and shrinking lower bounds all the way to `0`) so loop analysis
    /// reaches a sound post-fixpoint immediately.
    #[inline]
    pub(crate) fn widen(old: Self, new: Self, bits: u32) -> Self {
        if old.bot {
            return new;
        }
        if new.bot {
            return old;
        }
        let mask = type_mask(bits);
        let common_zeros = old.zeros & new.zeros;
        let common_ones = old.ones & new.ones;
        let tz = (!common_zeros).trailing_zeros().min(bits);
        let low_zero_mask = if tz == 0 {
            0
        } else if tz >= 32 {
            u32::MAX
        } else {
            (1u32 << tz) - 1
        };
        let (hi, zeros) = if new.hi > old.hi {
            // Upper bound is growing: drop all upper known-zero assumptions, keeping
            // only the invariant trailing-zero alignment mask!
            let z = (!mask) | low_zero_mask;
            (!z & mask, z)
        } else {
            (old.hi, common_zeros | !mask)
        };
        let (lo, ones) = if new.lo < old.lo {
            (0, 0)
        } else {
            (old.lo, common_ones & !zeros)
        };
        Self {
            lo,
            hi,
            zeros,
            ones,
            bot: false,
        }
        .tighten(bits)
    }

    /// Number of guaranteed trailing zero bits (`0..=32`).
    #[inline]
    pub(crate) fn low_bits_zero(self) -> u32 {
        if self.bot {
            32
        } else {
            (!self.zeros).trailing_zeros()
        }
    }

    /// True if `self + other` cannot overflow unsigned `bits`-bit arithmetic.
    #[inline]
    pub(crate) fn add_cannot_wrap(self, other: Self, bits: u32) -> bool {
        !self.bot
            && !other.bot
            && u64::from(self.hi) + u64::from(other.hi) <= u64::from(type_mask(bits))
    }

    #[inline]
    pub(crate) fn as_const(self) -> Option<u32> {
        if !self.bot && self.lo == self.hi {
            Some(self.lo)
        } else {
            None
        }
    }
}

/// Computed integer range & known-bits table for every SSA instruction in a [`Module`].
pub(crate) struct IntFacts {
    facts: Vec<IntFact>,
}

impl IntFacts {
    /// Returns the abstract [`IntFact`] for any value `v` of integer width `<= 32`.
    pub(crate) fn fact(&self, m: &Module, v: V) -> Option<(u32, IntFact)> {
        let ty = m.type_of(v);
        let TypeDef::Int(bits) = m.types[ty.0 as usize] else {
            return None;
        };
        if bits == 0 || bits > 32 {
            return None;
        }
        let f = match v {
            V::Const(c) => match m.consts[c as usize].1 {
                Const::Int(k) => IntFact::constant(bits, k as u32),
                _ => IntFact::top(bits),
            },
            V::Inst(id) => self.facts.get(id as usize).copied().unwrap_or(IntFact::top(bits)),
            _ => IntFact::top(bits),
        };
        Some((bits, f))
    }

    /// Sound unsigned maximum of `v` (or `u32::MAX` if unknown / non-int).
    #[inline]
    pub(crate) fn unsigned_max(&self, m: &Module, v: V) -> u32 {
        self.fact(m, v).map_or(u32::MAX, |(_, f)| if f.bot { u32::MAX } else { f.hi })
    }

    /// Sound known-zero bitmask of `v` (`0` if unknown / non-int).
    #[inline]
    pub(crate) fn known_zeros(&self, m: &Module, v: V) -> u32 {
        self.fact(m, v).map_or(0, |(_, f)| if f.bot { 0 } else { f.zeros })
    }
}

fn eval_bin(op: Bin, bits: u32, a: IntFact, b: IntFact) -> IntFact {
    if a.bot || b.bot {
        return IntFact::BOT;
    }
    let mask = type_mask(bits);
    match op {
        Bin::And => {
            let zeros = a.zeros | b.zeros;
            let ones = a.ones & b.ones;
            let hi = a.hi.min(b.hi).min(!zeros & mask);
            let lo = ones;
            IntFact {
                lo,
                hi,
                zeros,
                ones,
                bot: false,
            }
            .tighten(bits)
        }
        Bin::Or => {
            let zeros = a.zeros & b.zeros;
            let ones = a.ones | b.ones;
            let lo = a.lo.max(b.lo).max(ones);
            let hi = (!zeros & mask).min(a.hi.saturating_add(b.hi));
            IntFact {
                lo,
                hi,
                zeros,
                ones,
                bot: false,
            }
            .tighten(bits)
        }
        Bin::Xor => {
            let zeros = (a.zeros & b.zeros) | (a.ones & b.ones);
            let ones = (a.zeros & b.ones) | (a.ones & b.zeros);
            let hi = !zeros & mask;
            IntFact {
                lo: ones,
                hi,
                zeros,
                ones,
                bot: false,
            }
            .tighten(bits)
        }
        Bin::Add => {
            // Known trailing zeros preserved by addition.
            let tz = a.low_bits_zero().min(b.low_bits_zero()).min(bits);
            let low_zero_mask = if tz == 0 {
                0
            } else if tz >= 32 {
                u32::MAX
            } else {
                (1u32 << tz) - 1
            };
            // Exact carry-free addition when `(!a.zeros & !b.zeros) == 0` (disjoint bit positions):
            // `a + b == a | b`!
            if (!a.zeros & !b.zeros & mask) == 0 {
                return eval_bin(Bin::Or, bits, a, b);
            }
            let sum_hi = u64::from(a.hi) + u64::from(b.hi);
            let sum_lo = u64::from(a.lo) + u64::from(b.lo);
            if sum_hi <= u64::from(mask) {
                IntFact {
                    lo: sum_lo as u32,
                    hi: sum_hi as u32,
                    zeros: !mask | low_zero_mask,
                    ones: 0,
                    bot: false,
                }
                .tighten(bits)
            } else {
                IntFact {
                    lo: 0,
                    hi: mask,
                    zeros: !mask | low_zero_mask,
                    ones: 0,
                    bot: false,
                }
                .tighten(bits)
            }
        }
        Bin::Sub => {
            let tz = a.low_bits_zero().min(b.low_bits_zero()).min(bits);
            let low_zero_mask = if tz == 0 {
                0
            } else if tz >= 32 {
                u32::MAX
            } else {
                (1u32 << tz) - 1
            };
            if a.lo >= b.hi {
                IntFact {
                    lo: a.lo - b.hi,
                    hi: a.hi - b.lo,
                    zeros: !mask | low_zero_mask,
                    ones: 0,
                    bot: false,
                }
                .tighten(bits)
            } else {
                IntFact {
                    lo: 0,
                    hi: mask,
                    zeros: !mask | low_zero_mask,
                    ones: 0,
                    bot: false,
                }
                .tighten(bits)
            }
        }
        Bin::Mul => {
            let tz = (a.low_bits_zero() + b.low_bits_zero()).min(bits);
            let low_zero_mask = if tz == 0 {
                0
            } else if tz >= 32 {
                u32::MAX
            } else {
                (1u32 << tz) - 1
            };
            let prod_hi = u64::from(a.hi) * u64::from(b.hi);
            let prod_lo = u64::from(a.lo) * u64::from(b.lo);
            if prod_hi <= u64::from(mask) {
                IntFact {
                    lo: prod_lo as u32,
                    hi: prod_hi as u32,
                    zeros: !mask | low_zero_mask,
                    ones: 0,
                    bot: false,
                }
                .tighten(bits)
            } else {
                IntFact {
                    lo: 0,
                    hi: mask,
                    zeros: !mask | low_zero_mask,
                    ones: 0,
                    bot: false,
                }
                .tighten(bits)
            }
        }
        Bin::Shl => {
            if let Some(s) = b.as_const()
                && s < bits
            {
                let low_zeros = if s == 0 { 0 } else { (1u32 << s) - 1 };
                let zeros = ((a.zeros << s) | low_zeros) | !mask;
                let ones = (a.ones << s) & mask;
                let shifted_hi = u64::from(a.hi) << s;
                let (lo, hi) = if shifted_hi <= u64::from(mask) {
                    (a.lo << s, shifted_hi as u32)
                } else {
                    (ones, !zeros & mask)
                };
                IntFact {
                    lo,
                    hi,
                    zeros,
                    ones,
                    bot: false,
                }
                .tighten(bits)
            } else {
                IntFact::top(bits)
            }
        }
        Bin::LShr => {
            if let Some(s) = b.as_const()
                && s < bits
            {
                let high_zeros = if s == 0 {
                    0
                } else {
                    !((1u32 << (bits - s)) - 1)
                };
                let zeros = (a.zeros >> s) | high_zeros | !mask;
                let ones = (a.ones >> s) & mask;
                IntFact {
                    lo: a.lo >> s,
                    hi: a.hi >> s,
                    zeros,
                    ones,
                    bot: false,
                }
                .tighten(bits)
            } else if b.hi < bits {
                IntFact::range(bits, a.lo >> b.hi, a.hi >> b.lo)
            } else {
                IntFact::top(bits)
            }
        }
        Bin::AShr => {
            if let Some(s) = b.as_const()
                && s < bits
            {
                let sign_bit = 1u32 << (bits - 1);
                if (a.zeros & sign_bit) != 0 {
                    // Non-negative: identical to LShr.
                    eval_bin(Bin::LShr, bits, a, b)
                } else {
                    IntFact::top(bits)
                }
            } else {
                IntFact::top(bits)
            }
        }
        Bin::UDiv => {
            if b.lo > 0 {
                IntFact::range(bits, a.lo / b.hi, a.hi / b.lo)
            } else {
                IntFact::top(bits)
            }
        }
        Bin::URem => {
            if b.lo > 0 {
                let hi = a.hi.min(b.hi - 1);
                IntFact::range(bits, 0, hi)
            } else {
                IntFact::top(bits)
            }
        }
        Bin::SDiv => IntFact::top(bits),
    }
}

impl Module {
    /// Computes the fixed-point unsigned range + known-bits table [`IntFacts`].
    pub(crate) fn analyze_int_facts(&self) -> IntFacts {
        let n_insts = self.insts.len();
        let mut facts = vec![IntFact::BOT; n_insts];
        if self.blocks.is_empty() || n_insts == 0 {
            return IntFacts { facts };
        }
        let rpo = self.compute_rpo();
        let mut reached = vec![false; self.blocks.len()];
        for &b in &rpo {
            reached[b] = true;
        }

        // Determine thread-group upper bounds from `Module::threads` or `dx.entryPoints`
        // if present, otherwise use D3D12 spec maxima (`threadIdInGroup < 1024`, `flattened < 1024`).
        let group_max = self.compute_group_bounds();

        let val_fact = |facts: &[IntFact], v: V| -> Option<(u32, IntFact)> {
            let ty = self.type_of(v);
            let TypeDef::Int(bits) = self.types[ty.0 as usize] else {
                return None;
            };
            if bits == 0 || bits > 32 {
                return None;
            }
            let f = match v {
                V::Const(c) => match self.consts[c as usize].1 {
                    Const::Int(k) => IntFact::constant(bits, k as u32),
                    _ => IntFact::top(bits),
                },
                V::Inst(id) => facts[id as usize],
                _ => IntFact::top(bits),
            };
            Some((bits, f))
        };

        let mut converged = false;
        for iter in 0..16 {
            let mut changed = false;
            let widen_now = iter >= 2;

            for &b in &rpo {
                let blk = &self.blocks[b];
                for &id in &blk.phis {
                    let TypeDef::Int(bits) = self.types[self.insts[id as usize].ty.0 as usize] else {
                        continue;
                    };
                    if bits == 0 || bits > 32 {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[id as usize].op else {
                        continue;
                    };
                    let mut acc = IntFact::BOT;
                    for &(v, pred_b) in inc {
                        if !reached[pred_b] {
                            continue;
                        }
                        if let Some((_, vf)) = val_fact(&facts, v) {
                            acc = acc.join(vf, bits);
                        } else {
                            acc = IntFact::top(bits);
                        }
                    }
                    if acc.bot {
                        acc = IntFact::top(bits);
                    }
                    let old = facts[id as usize];
                    let next = if widen_now {
                        IntFact::widen(old, acc, bits)
                    } else {
                        old.join(acc, bits)
                    };
                    if next != old {
                        facts[id as usize] = next;
                        changed = true;
                    }
                }

                for &id in &blk.body {
                    let TypeDef::Int(bits) = self.types[self.insts[id as usize].ty.0 as usize] else {
                        continue;
                    };
                    if bits == 0 || bits > 32 {
                        continue;
                    }
                    let next = match &self.insts[id as usize].op {
                        Op::Bin(op, a, b_op) => {
                            if let (Some((_, fa)), Some((_, fb))) =
                                (val_fact(&facts, *a), val_fact(&facts, *b_op))
                            {
                                eval_bin(*op, bits, fa, fb)
                            } else {
                                IntFact::top(bits)
                            }
                        }
                        Op::Cast(Cast::ZExt, x) => {
                            if let Some((src_bits, fx)) = val_fact(&facts, *x) {
                                if fx.bot {
                                    IntFact::BOT
                                } else {
                                    let src_mask = type_mask(src_bits);
                                    let dst_mask = type_mask(bits);
                                    IntFact {
                                        lo: fx.lo & src_mask,
                                        hi: fx.hi & src_mask,
                                        zeros: (fx.zeros | !src_mask) | !dst_mask,
                                        ones: fx.ones & src_mask,
                                        bot: false,
                                    }
                                    .tighten(bits)
                                }
                            } else {
                                IntFact::top(bits)
                            }
                        }
                        Op::Cast(Cast::Trunc, x) => {
                            if let Some((_, fx)) = val_fact(&facts, *x) {
                                if fx.bot {
                                    IntFact::BOT
                                } else {
                                    let dst_mask = type_mask(bits);
                                    let zeros = fx.zeros | !dst_mask;
                                    let ones = fx.ones & dst_mask;
                                    let (lo, hi) = if fx.hi <= dst_mask {
                                        (fx.lo, fx.hi)
                                    } else {
                                        (ones, !zeros & dst_mask)
                                    };
                                    IntFact {
                                        lo,
                                        hi,
                                        zeros,
                                        ones,
                                        bot: false,
                                    }
                                    .tighten(bits)
                                }
                            } else {
                                IntFact::top(bits)
                            }
                        }
                        Op::Cast(Cast::SExt, x) => {
                            if let Some((src_bits, fx)) = val_fact(&facts, *x)
                                && !fx.bot
                                && src_bits > 0
                                && src_bits < bits
                            {
                                let sign_bit = 1u32 << (src_bits - 1);
                                if (fx.zeros & sign_bit) != 0 {
                                    // Non-negative: SExt == ZExt.
                                    let src_mask = type_mask(src_bits);
                                    IntFact {
                                        lo: fx.lo,
                                        hi: fx.hi,
                                        zeros: (fx.zeros | !src_mask) | !type_mask(bits),
                                        ones: fx.ones,
                                        bot: false,
                                    }
                                    .tighten(bits)
                                } else {
                                    IntFact::top(bits)
                                }
                            } else {
                                IntFact::top(bits)
                            }
                        }
                        Op::Select(c, t, f) => {
                            let ft = val_fact(&facts, *t).map(|(_, x)| x).unwrap_or(IntFact::top(bits));
                            let ff = val_fact(&facts, *f).map(|(_, x)| x).unwrap_or(IntFact::top(bits));
                            if let Some((_, fc)) = val_fact(&facts, *c)
                                && let Some(kc) = fc.as_const()
                            {
                                if kc != 0 { ft } else { ff }
                            } else {
                                ft.join(ff, bits)
                            }
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let short = name.strip_prefix("dx.op.").unwrap_or(name);
                            if short == "binary.i32" && args.len() == 3 {
                                match self.int_value(args[0]) {
                                    // UMin (40)
                                    Some(40) => {
                                        if let (Some((_, fa)), Some((_, fb))) =
                                            (val_fact(&facts, args[1]), val_fact(&facts, args[2]))
                                        {
                                            if fa.bot || fb.bot {
                                                IntFact::BOT
                                            } else {
                                                let tz = fa.low_bits_zero().min(fb.low_bits_zero());
                                                let lz_mask = if tz == 0 {
                                                    0
                                                } else if tz >= 32 {
                                                    u32::MAX
                                                } else {
                                                    (1u32 << tz) - 1
                                                };
                                                IntFact {
                                                    lo: fa.lo.min(fb.lo),
                                                    hi: fa.hi.min(fb.hi),
                                                    zeros: (fa.zeros & fb.zeros) | lz_mask,
                                                    ones: fa.ones & fb.ones,
                                                    bot: false,
                                                }
                                                .tighten(32)
                                            }
                                        } else {
                                            IntFact::top(32)
                                        }
                                    }
                                    // UMax (39)
                                    Some(39) => {
                                        if let (Some((_, fa)), Some((_, fb))) =
                                            (val_fact(&facts, args[1]), val_fact(&facts, args[2]))
                                        {
                                            if fa.bot || fb.bot {
                                                IntFact::BOT
                                            } else {
                                                let tz = fa.low_bits_zero().min(fb.low_bits_zero());
                                                let lz_mask = if tz == 0 {
                                                    0
                                                } else if tz >= 32 {
                                                    u32::MAX
                                                } else {
                                                    (1u32 << tz) - 1
                                                };
                                                IntFact {
                                                    lo: fa.lo.max(fb.lo),
                                                    hi: fa.hi.max(fb.hi),
                                                    zeros: (fa.zeros & fb.zeros) | lz_mask,
                                                    ones: fa.ones & fb.ones,
                                                    bot: false,
                                                }
                                                .tighten(32)
                                            }
                                        } else {
                                            IntFact::top(32)
                                        }
                                    }
                                    _ => IntFact::top(bits),
                                }
                            } else if short == "tertiary.i32"
                                && args.len() == 4
                                && self.int_value(args[0]) == Some(52)
                            {
                                // Ubfe (52): unsigned bitfield extract of `w & 31` bits.
                                match self.int_k(args[1]) {
                                    Some((_, kw)) => {
                                        let w = (kw as u32) & 31;
                                        if w == 0 {
                                            IntFact::constant(32, 0)
                                        } else {
                                            IntFact::range(32, 0, (1u32 << w) - 1)
                                        }
                                    }
                                    None => IntFact::top(32),
                                }
                            } else if short == "unaryBits.i32"
                                && args.len() == 2
                                && self.int_value(args[0]) == Some(31)
                            {
                                // Countbits (31): 0..=32.
                                IntFact::range(32, 0, 32)
                            } else if (short == "flattenedThreadIdInGroup.i32"
                                || short == "flattenedThreadIdInGroup")
                                && args.first().and_then(|&a| self.int_value(a)) == Some(96)
                            {
                                let max_flat = group_max
                                    .map(|[x, y, z]| x.saturating_mul(y).saturating_mul(z).saturating_sub(1))
                                    .unwrap_or(1023)
                                    .min(1023);
                                IntFact::range(32, 0, max_flat)
                            } else if (short == "threadIdInGroup.i32" || short == "threadIdInGroup")
                                && args.len() == 2
                                && self.int_value(args[0]) == Some(95)
                            {
                                let max_dim = match (group_max, self.int_k(args[1])) {
                                    (Some(dims), Some((_, d))) if d < 3 => {
                                        dims[d as usize].saturating_sub(1).min(1023)
                                    }
                                    _ => 1023,
                                };
                                IntFact::range(32, 0, max_dim)
                            } else if short == "waveGetLaneIndex"
                                && args.first().and_then(|&a| self.int_value(a)) == Some(111)
                            {
                                IntFact::range(32, 0, 127)
                            } else if short == "waveGetLaneCount"
                                && args.first().and_then(|&a| self.int_value(a)) == Some(112)
                            {
                                IntFact::range(32, 4, 128)
                            } else {
                                IntFact::top(bits)
                            }
                        }
                        _ => IntFact::top(bits),
                    };

                    let old = facts[id as usize];
                    let merged = if next.bot {
                        old
                    } else if old.bot {
                        next
                    } else {
                        old.join(next, bits)
                    };
                    if merged != old {
                        facts[id as usize] = merged;
                        changed = true;
                    }
                }
            }

            if !changed {
                converged = true;
                break;
            }
        }

        // If any complex nested loop didn't fully converge within 16 rounds,
        // fall back conservatively to TOP on all integer instructions so
        // soundness (`F(x) <= x`) is guaranteed unconditionally.
        if !converged {
            for (id, inst) in self.insts.iter().enumerate() {
                if let TypeDef::Int(bits) = self.types[inst.ty.0 as usize]
                    && (1..=32).contains(&bits)
                {
                    facts[id] = IntFact::top(bits);
                }
            }
        }

        // Replace any remaining BOT on integer instructions with TOP for sound queries.
        for (id, inst) in self.insts.iter().enumerate() {
            if facts[id].bot
                && let TypeDef::Int(bits) = self.types[inst.ty.0 as usize]
                && (1..=32).contains(&bits)
            {
                facts[id] = IntFact::top(bits);
            }
        }

        IntFacts { facts }
    }

    /// Reads `[numthreads(x, y, z)]` from `Module::threads` (populated before
    /// optimization in `Shader::finish_with_exits`) or from `dx.entryPoints`
    /// metadata (tag 4 for compute, tag 9 for mesh shaders) when present.
    pub(super) fn compute_group_bounds(&self) -> Option<[u32; 3]> {
        if let Some(dims) = self.threads {
            if dims.iter().all(|&d| (1..=1024).contains(&d)) {
                return Some(dims);
            }
        }
        let (_, roots) = self.named.iter().find(|(n, _)| n == "dx.entryPoints")?;
        let root = *roots.first()?;
        let super::MdDef::Node(ep) = &self.mds[root.0 as usize] else {
            return None;
        };
        let props_md = (*ep.get(4)?)?;
        let super::MdDef::Node(props) = &self.mds[props_md.0 as usize] else {
            return None;
        };
        let parse_dims = |dims: &[Option<super::Md>]| -> Option<[u32; 3]> {
            if dims.len() != 3 {
                return None;
            }
            let get_dim = |idx: usize| -> Option<u32> {
                let md = dims[idx]?;
                let super::MdDef::Value(_, v) = self.mds[md.0 as usize] else {
                    return None;
                };
                let n = self.int_value(v)?;
                (1..=1024).contains(&n).then_some(n as u32)
            };
            Some([get_dim(0)?, get_dim(1)?, get_dim(2)?])
        };
        // Tag 4 in DXIL entry point properties is compute `NumThreads` (`!{i32 x, i32 y, i32 z}`).
        // Tag 9 is mesh state (`!{!{i32 x, i32 y, i32 z}, max_v, max_p, topo, payload}`).
        for pair in props.chunks_exact(2) {
            let Some(tag_md) = pair[0] else { continue };
            let super::MdDef::Value(_, tag_v) = self.mds[tag_md.0 as usize] else {
                continue;
            };
            let Some(tag) = self.int_value(tag_v) else {
                continue;
            };
            let Some(val_md) = pair[1] else { continue };
            let super::MdDef::Node(node) = &self.mds[val_md.0 as usize] else {
                continue;
            };
            if tag == 4 {
                if let Some(res) = parse_dims(node) {
                    return Some(res);
                }
            } else if tag == 9 {
                if let Some(Some(dims_md)) = node.first()
                    && let super::MdDef::Node(dims) = &self.mds[dims_md.0 as usize]
                    && let Some(res) = parse_dims(dims)
                {
                    return Some(res);
                }
            }
        }
        None
    }

    /// Forward integer range & known-bits simplification pass:
    /// eliminates redundant `UMin`/`UMax`, provably-constant compares, wrap checks
    /// on provably non-wrapping additions, redundant `and`/`or` bitmasks, and
    /// redundant shift/cast chains.
    pub(crate) fn simplify_int_ranges(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let facts = self.analyze_int_facts();
        let reached = self.reached();
        let n_insts = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut const_bools: Vec<(u32, bool)> = Vec::new();
        let mut const_zeros: Vec<(u32, super::Ty)> = Vec::new();
        let mut changed = false;

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let ty = self.insts[id as usize].ty;
                let op_clone = self.insts[id as usize].op.clone();
                match op_clone {
                    // Redundant UMin(x, y) / UMax(x, y)
                    Op::Call(f, args)
                        if self.funcs[f as usize].name == "dx.op.binary.i32" && args.len() == 3 =>
                    {
                        let opcode = self.int_value(args[0]);
                        if matches!(opcode, Some(39 | 40))
                            && let (Some((_, fa)), Some((_, fb))) =
                                (facts.fact(self, args[1]), facts.fact(self, args[2]))
                            && !fa.bot
                            && !fb.bot
                        {
                            let folded = match opcode {
                                Some(40) => {
                                    // UMin(a, b)
                                    if fa.hi <= fb.lo {
                                        Some(args[1])
                                    } else if fb.hi <= fa.lo {
                                        Some(args[2])
                                    } else {
                                        None
                                    }
                                }
                                Some(39) => {
                                    // UMax(a, b)
                                    if fa.lo >= fb.hi {
                                        Some(args[1])
                                    } else if fb.lo >= fa.hi {
                                        Some(args[2])
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(target) = folded {
                                repl[id as usize] = Some(target);
                                changed = true;
                            }
                        }
                    }

                    // Integer compare folding + non-wrapping add check elimination
                    Op::Cmp(p, a, b_op)
                        if matches!(
                            p,
                            pred::EQ
                                | pred::NE
                                | pred::IULT
                                | pred::IULE
                                | pred::IUGT
                                | pred::IUGE
                        ) =>
                    {
                        if let (Some((bits, fa)), Some((_, fb))) =
                            (facts.fact(self, a), facts.fact(self, b_op))
                            && !fa.bot
                            && !fb.bot
                        {
                            let mut settled: Option<bool> = match p {
                                pred::IULT => {
                                    if fa.hi < fb.lo {
                                        Some(true)
                                    } else if fa.lo >= fb.hi {
                                        Some(false)
                                    } else {
                                        None
                                    }
                                }
                                pred::IULE => {
                                    if fa.hi <= fb.lo {
                                        Some(true)
                                    } else if fa.lo > fb.hi {
                                        Some(false)
                                    } else {
                                        None
                                    }
                                }
                                pred::IUGT => {
                                    if fa.lo > fb.hi {
                                        Some(true)
                                    } else if fa.hi <= fb.lo {
                                        Some(false)
                                    } else {
                                        None
                                    }
                                }
                                pred::IUGE => {
                                    if fa.lo >= fb.hi {
                                        Some(true)
                                    } else if fa.hi < fb.lo {
                                        Some(false)
                                    } else {
                                        None
                                    }
                                }
                                pred::EQ => {
                                    if fa.hi < fb.lo
                                        || fb.hi < fa.lo
                                        || ((fa.ones & fb.zeros) | (fa.zeros & fb.ones)) != 0
                                    {
                                        Some(false)
                                    } else if fa.lo == fa.hi && fb.lo == fb.hi && fa.lo == fb.lo {
                                        Some(true)
                                    } else {
                                        None
                                    }
                                }
                                pred::NE => {
                                    if fa.hi < fb.lo
                                        || fb.hi < fa.lo
                                        || ((fa.ones & fb.zeros) | (fa.zeros & fb.ones)) != 0
                                    {
                                        Some(true)
                                    } else if fa.lo == fa.hi && fb.lo == fb.hi && fa.lo == fb.lo {
                                        Some(false)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };

                            // Wrap-detection compare: `(x + y) <_u x` / `>=_u x` when `x + y` cannot wrap.
                            if settled.is_none() {
                                let is_nowrap_add_of = |sum: V, other: V| -> bool {
                                    if let V::Inst(sid) = sum
                                        && let Op::Bin(Bin::Add, x, y) = self.insts[sid as usize].op
                                        && (x == other || y == other)
                                        && let (Some((_, fx)), Some((_, fy))) =
                                            (facts.fact(self, x), facts.fact(self, y))
                                    {
                                        fx.add_cannot_wrap(fy, bits)
                                    } else {
                                        false
                                    }
                                };
                                settled = match p {
                                    pred::IULT if is_nowrap_add_of(a, b_op) => Some(false),
                                    pred::IUGE if is_nowrap_add_of(a, b_op) => Some(true),
                                    pred::IUGT if is_nowrap_add_of(b_op, a) => Some(false),
                                    pred::IULE if is_nowrap_add_of(b_op, a) => Some(true),
                                    _ => None,
                                };
                            }

                            if let Some(val) = settled {
                                const_bools.push((id, val));
                            }
                        }
                    }

                    // Redundant bitmask `and(x, y)` and `or(x, y)`
                    Op::Bin(Bin::And, a, b_op) => {
                        if let (Some((bits, fa)), Some((_, fb))) =
                            (facts.fact(self, a), facts.fact(self, b_op))
                            && !fa.bot
                            && !fb.bot
                        {
                            let mask = type_mask(bits);
                            if (!fa.zeros & !fb.zeros & mask) == 0 {
                                const_zeros.push((id, ty));
                            } else if ((fa.zeros | fb.ones) & mask) == mask {
                                repl[id as usize] = Some(a);
                                changed = true;
                            } else if ((fb.zeros | fa.ones) & mask) == mask {
                                repl[id as usize] = Some(b_op);
                                changed = true;
                            }
                        }
                    }
                    Op::Bin(Bin::Or, a, b_op) => {
                        if let (Some((bits, fa)), Some((_, fb))) =
                            (facts.fact(self, a), facts.fact(self, b_op))
                            && !fa.bot
                            && !fb.bot
                        {
                            let mask = type_mask(bits);
                            if ((fa.ones | fb.zeros) & mask) == mask {
                                repl[id as usize] = Some(a);
                                changed = true;
                            } else if ((fb.ones | fa.zeros) & mask) == mask {
                                repl[id as usize] = Some(b_op);
                                changed = true;
                            }
                        }
                    }

                    // Redundant shift round-trips: `(x << s) >> s` and `(x >> s) << s`
                    Op::Bin(Bin::LShr, V::Inst(inner), sh) => {
                        if let Some((bits, f_sh)) = facts.fact(self, sh)
                            && let Some(s) = f_sh.as_const()
                            && s > 0
                            && s < bits
                            && let Op::Bin(Bin::Shl, x, sh2) = self.insts[inner as usize].op
                            && let Some((_, f_sh2)) = facts.fact(self, sh2)
                            && f_sh2.as_const() == Some(s)
                            && let Some((_, fx)) = facts.fact(self, x)
                            && !fx.bot
                            && fx.hi < (1u32 << (bits - s))
                        {
                            repl[id as usize] = Some(x);
                            changed = true;
                        }
                    }
                    Op::Bin(Bin::Shl, V::Inst(inner), sh) => {
                        if let Some((bits, f_sh)) = facts.fact(self, sh)
                            && let Some(s) = f_sh.as_const()
                            && s > 0
                            && s < bits
                            && let Op::Bin(Bin::LShr, x, sh2) = self.insts[inner as usize].op
                            && let Some((_, f_sh2)) = facts.fact(self, sh2)
                            && f_sh2.as_const() == Some(s)
                            && let Some((_, fx)) = facts.fact(self, x)
                            && !fx.bot
                            && fx.low_bits_zero() >= s
                        {
                            repl[id as usize] = Some(x);
                            changed = true;
                        }
                    }

                    // Redundant `zext(trunc(x))` when high bits of `x` are already known zero.
                    Op::Cast(Cast::ZExt, V::Inst(inner)) => {
                        if let TypeDef::Int(dst_bits) = self.types[ty.0 as usize]
                            && (1..=32).contains(&dst_bits)
                            && let Op::Cast(Cast::Trunc, x) = self.insts[inner as usize].op
                            && self.type_of(x) == ty
                            && let TypeDef::Int(mid_bits) =
                                self.types[self.insts[inner as usize].ty.0 as usize]
                            && mid_bits > 0
                            && mid_bits < dst_bits
                            && let Some((_, fx)) = facts.fact(self, x)
                            && !fx.bot
                            && fx.hi <= type_mask(mid_bits)
                        {
                            repl[id as usize] = Some(x);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        for (id, val) in const_bools {
            let kv = self.bool(val);
            repl[id as usize] = Some(kv);
            changed = true;
        }
        for (id, ty) in const_zeros {
            let zero = self.int_const(ty, 0);
            repl[id as usize] = Some(zero);
            changed = true;
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    /// Backward demanded-bits + complementary-predicate guarded-select elimination.
    pub(crate) fn simplify_demanded_selects_and_bits(&mut self, effects: &[Effect]) -> bool {
        let mut changed = false;
        changed |= self.eliminate_undemanded_bit_ops();
        changed |= self.eliminate_complementary_guarded_selects(effects);
        changed
    }

    /// Backward demanded-bits propagation over `i32` pure ALU:
    /// eliminates `and(x, K)`, `or(x, K)`, `xor(x, K)` when none of the bits
    /// modified by `K` are ever observed by any downstream user.
    fn eliminate_undemanded_bit_ops(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let rpo = self.compute_rpo();
        let mut reached = vec![false; self.blocks.len()];
        for &b in &rpo {
            reached[b] = true;
        }
        let facts = self.analyze_int_facts();

        // `demanded[id]` = bitmask of bits of instruction `id` observed by any user.
        // Non-i32 values are ignored (treated as fully demanded when operands are walked).
        let mut demanded = vec![0u32; n_insts];
        let is_i32_inst = |id: u32| -> bool {
            matches!(self.types[self.insts[id as usize].ty.0 as usize], TypeDef::Int(32))
        };

        let mark = |demanded: &mut [u32], v: V, bits: u32| -> bool {
            let V::Inst(src) = v else { return false };
            if !is_i32_inst(src) {
                return false;
            }
            let old = demanded[src as usize];
            let next = old | bits;
            if next != old {
                demanded[src as usize] = next;
                true
            } else {
                false
            }
        };

        // Seed roots: any non-i32 instruction, store, atomic, call, cmp, branch, gep, cast
        // demands the relevant bits of its i32 operands.
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut demanded, c, u32::MAX);
            }
            for &id in &blk.body {
                let inst = &self.insts[id as usize];
                let dst_i32 = is_i32_inst(id);
                match &inst.op {
                    Op::Cast(Cast::Trunc, x) => {
                        if let TypeDef::Int(tb) = self.types[inst.ty.0 as usize]
                            && (1..32).contains(&tb)
                        {
                            mark(&mut demanded, *x, type_mask(tb));
                        } else {
                            mark(&mut demanded, *x, u32::MAX);
                        }
                    }
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.tertiary.i32"
                            && args.len() == 4
                            && self.int_value(args[0]) == Some(52) =>
                    {
                        // Ubfe(w, o, val): only bits `[o .. min(32, o + w))` of `val` are read!
                        mark(&mut demanded, args[0], u32::MAX);
                        mark(&mut demanded, args[1], u32::MAX);
                        mark(&mut demanded, args[2], u32::MAX);
                        if let (Some((_, kw)), Some((_, ko))) =
                            (self.int_k(args[1]), self.int_k(args[2]))
                        {
                            let w = (kw as u32) & 31;
                            let o = (ko as u32) & 31;
                            let need = if w == 0 {
                                0
                            } else {
                                let eff_w = w.min(32 - o);
                                type_mask(eff_w) << o
                            };
                            mark(&mut demanded, args[3], need);
                        } else {
                            mark(&mut demanded, args[3], u32::MAX);
                        }
                    }
                    Op::Bin(Bin::And | Bin::Or | Bin::Xor | Bin::Add | Bin::Sub | Bin::Shl | Bin::LShr, ..)
                    | Op::Select(..)
                    | Op::Phi(..)
                        if dst_i32 =>
                    {
                        // Propagated in the backward fixed-point loop below.
                    }
                    op => {
                        for_each_operand(op, |v| {
                            mark(&mut demanded, v, u32::MAX);
                        });
                    }
                }
            }
        }

        // Backward monotone fixed-point propagation in reverse-RPO order over i32
        // bitwise/shift/add/select/phi ops. Abort with zero mutations if unconverged.
        let mut converged = false;
        for _ in 0..64 {
            let mut progress = false;
            for &b in rpo.iter().rev() {
                let blk = &self.blocks[b];
                for &id in blk.body.iter().rev().chain(blk.phis.iter()) {
                    let d = demanded[id as usize];
                    if d == 0 || !is_i32_inst(id) {
                        continue;
                    }
                    match &self.insts[id as usize].op {
                        Op::Bin(Bin::And, a, b_op) => {
                            // Only rely on the other operand's known-zero bits when it is an
                            // immutable constant (`V::Const`), never a sibling instruction that
                            // could simultaneously be rewritten in the same pass!
                            let za = if matches!(a, V::Const(_)) {
                                facts.known_zeros(self, *a)
                            } else {
                                0
                            };
                            let zb = if matches!(b_op, V::Const(_)) {
                                facts.known_zeros(self, *b_op)
                            } else {
                                0
                            };
                            progress |= mark(&mut demanded, *a, d & !zb);
                            progress |= mark(&mut demanded, *b_op, d & !za);
                        }
                        Op::Bin(Bin::Or, a, b_op) => {
                            // Only rely on the other operand's known-one bits when it is an
                            // immutable constant (`V::Const`).
                            let oa = if matches!(a, V::Const(_)) {
                                facts
                                    .fact(self, *a)
                                    .map_or(0, |(_, f)| if f.bot { 0 } else { f.ones })
                            } else {
                                0
                            };
                            let ob = if matches!(b_op, V::Const(_)) {
                                facts
                                    .fact(self, *b_op)
                                    .map_or(0, |(_, f)| if f.bot { 0 } else { f.ones })
                            } else {
                                0
                            };
                            progress |= mark(&mut demanded, *a, d & !ob);
                            progress |= mark(&mut demanded, *b_op, d & !oa);
                        }
                        Op::Bin(Bin::Xor, a, b_op) => {
                            progress |= mark(&mut demanded, *a, d);
                            progress |= mark(&mut demanded, *b_op, d);
                        }
                        Op::Bin(Bin::Add | Bin::Sub, a, b_op) => {
                            // Low k bits of `a +/- b` depend only on low k bits of `a` and `b`.
                            let highest_bit = 32 - d.leading_zeros();
                            let low_mask = type_mask(highest_bit);
                            progress |= mark(&mut demanded, *a, low_mask);
                            progress |= mark(&mut demanded, *b_op, low_mask);
                        }
                        Op::Bin(Bin::Shl, a, sh) => {
                            progress |= mark(&mut demanded, *sh, u32::MAX);
                            if let Some((_, ks)) = self.int_k(*sh)
                                && ks < 32
                            {
                                progress |= mark(&mut demanded, *a, d >> (ks as u32));
                            } else {
                                progress |= mark(&mut demanded, *a, u32::MAX);
                            }
                        }
                        Op::Bin(Bin::LShr, a, sh) => {
                            progress |= mark(&mut demanded, *sh, u32::MAX);
                            if let Some((_, ks)) = self.int_k(*sh)
                                && ks < 32
                            {
                                progress |= mark(&mut demanded, *a, d << (ks as u32));
                            } else {
                                progress |= mark(&mut demanded, *a, u32::MAX);
                            }
                        }
                        Op::Select(c, t, f) => {
                            progress |= mark(&mut demanded, *c, u32::MAX);
                            progress |= mark(&mut demanded, *t, d);
                            progress |= mark(&mut demanded, *f, d);
                        }
                        Op::Phi(inc) => {
                            for &(v, pred_b) in inc {
                                if reached[pred_b] {
                                    progress |= mark(&mut demanded, v, d);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !progress {
                converged = true;
                break;
            }
        }
        if !converged {
            return false;
        }

        // Rewrite ops whose modified bits are completely undemanded.
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let d = demanded[id as usize];
                if d == 0 || d == u32::MAX || !is_i32_inst(id) {
                    continue;
                }
                match self.insts[id as usize].op {
                    Op::Bin(Bin::And, a, b_op) => {
                        if let Some((_, k)) = self.int_k(b_op)
                            && (d & !(k as u32)) == 0
                        {
                            repl[id as usize] = Some(a);
                            changed = true;
                        } else if let Some((_, k)) = self.int_k(a)
                            && (d & !(k as u32)) == 0
                        {
                            repl[id as usize] = Some(b_op);
                            changed = true;
                        }
                    }
                    Op::Bin(Bin::Or, a, b_op) => {
                        let za = facts.known_zeros(self, a);
                        let zb = facts.known_zeros(self, b_op);
                        if (d & !zb) == 0 {
                            repl[id as usize] = Some(a);
                            changed = true;
                        } else if (d & !za) == 0 {
                            repl[id as usize] = Some(b_op);
                            changed = true;
                        }
                    }
                    Op::Bin(Bin::Xor, a, b_op) => {
                        let za = facts.known_zeros(self, a);
                        let zb = facts.known_zeros(self, b_op);
                        if (d & !zb) == 0 {
                            repl[id as usize] = Some(a);
                            changed = true;
                        } else if (d & !za) == 0 {
                            repl[id as usize] = Some(b_op);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    /// Complementary-predicate and shift-propagating backward guarded-select elimination.
    ///
    /// Handles patterns that `guarded_facts` does not catch:
    /// 1. `select(c, t, f)` where `c` is an integer compare `cmp(p, x, y)` and a
    ///    sub-select inside `t` or `f` (reachable through pure lane-local ALU
    ///    including constant shifts `shl`/`lshr`/`ashr`) tests the exact same or
    ///    complementary compare `cmp(opposite_int(p), x, y)` (or swapped operands).
    /// 2. Redundant `select(c, x, select(c, y, z))` -> `select(c, x, z)` and
    ///    `select(c, select(c, x, y), z)` -> `select(c, x, z)` even across multi-op
    ///    pure shift/arithmetic cones.
    fn eliminate_complementary_guarded_selects(&mut self, effects: &[Effect]) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let rpo = self.compute_rpo();
        let mut reached = vec![false; self.blocks.len()];
        for &b in &rpo {
            reached[b] = true;
        }

        // Canonicalize integer comparisons `(pred, a, b)` so swapped forms match.
        // Reject `undef` operands because two compares against `undef` are not equal/complementary.
        let canon_int_cmp = |id: u32| -> Option<(u8, V, V)> {
            let Op::Cmp(p, a, b) = self.insts[id as usize].op else {
                return None;
            };
            if self.is_undef_val(a) || self.is_undef_val(b) {
                return None;
            }
            if !matches!(
                p,
                pred::EQ
                    | pred::NE
                    | pred::IULT
                    | pred::IULE
                    | pred::IUGT
                    | pred::IUGE
                    | pred::SLT
                    | pred::SLE
                    | pred::SGT
                    | pred::SGE
            ) {
                return None;
            }
            if b < a {
                let flipped = match p {
                    pred::IULT => pred::IUGT,
                    pred::IULE => pred::IUGE,
                    pred::IUGT => pred::IULT,
                    pred::IUGE => pred::IULE,
                    pred::SLT => pred::SGT,
                    pred::SLE => pred::SGE,
                    pred::SGT => pred::SLT,
                    pred::SGE => pred::SLE,
                    other => other,
                };
                Some((flipped, b, a))
            } else {
                Some((p, a, b))
            }
        };

        let opposite_int_pred = |p: u8| -> Option<u8> {
            match p {
                pred::EQ => Some(pred::NE),
                pred::NE => Some(pred::EQ),
                pred::IULT => Some(pred::IUGE),
                pred::IUGE => Some(pred::IULT),
                pred::IULE => Some(pred::IUGT),
                pred::IUGT => Some(pred::IULE),
                pred::SLT => Some(pred::SGE),
                pred::SGE => Some(pred::SLT),
                pred::SLE => Some(pred::SGT),
                pred::SGT => Some(pred::SLE),
                _ => None,
            }
        };

        // Count uses and track single-demand propagation through pure lane-local ops
        // (including constant in-range shifts).
        let mut use_count = vec![0u32; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }

        // Small single-fact backward demand lattice: `Option<Option<(u32, bool)>>`
        // - `None` = unvisited (no users seen yet)
        // - `Some(Some((cond_id, holds)))` = every lane observing this value has `cond_id == holds`
        // - `Some(None)` = TOP (contradicting or unguarded uses)
        let mut demand: Vec<Option<Option<(u32, bool)>>> = vec![None; n_insts];

        let join_demand = |slot: &mut Option<Option<(u32, bool)>>, fact: Option<(u32, bool)>| -> bool {
            let next = match (*slot, fact) {
                (None, f) => Some(f),
                (Some(a), b) if a == b => return false,
                (Some(_), _) => Some(None),
            };
            if *slot != next {
                *slot = next;
                true
            } else {
                false
            }
        };

        let is_pure_prop = |id: u32| -> bool {
            let inst = &self.insts[id as usize];
            match &inst.op {
                Op::Bin(op, _, rhs) => match self.types[inst.ty.0 as usize] {
                    TypeDef::Int(bits) => match op {
                        Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                        Bin::Shl | Bin::LShr | Bin::AShr => self
                            .int_k(*rhs)
                            .is_some_and(|(_, k)| k < u64::from(bits)),
                        _ => false,
                    },
                    TypeDef::Float | TypeDef::Double => {
                        matches!(op, Bin::Add | Bin::Sub | Bin::Mul)
                    }
                    _ => false,
                },
                Op::Cast(c, _) => matches!(
                    c,
                    Cast::Trunc | Cast::ZExt | Cast::SExt | Cast::UiToFp | Cast::SiToFp | Cast::Bitcast
                ),
                Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => true,
                Op::Call(f, args) => {
                    effects[*f as usize] == Effect::Pure
                        && self.is_speculatable_pure_call(
                            self.funcs[*f as usize]
                                .name
                                .strip_prefix("dx.op.")
                                .unwrap_or(&self.funcs[*f as usize].name),
                            args,
                        )
                }
                _ => false,
            }
        };

        // Seed roots (non-propagating instructions & terminators) with TOP (`None` fact).
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                join_demand(&mut demand[c as usize], None);
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        join_demand(&mut demand[src as usize], None);
                    }
                });
            }
            for &id in &blk.body {
                if !is_pure_prop(id) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            join_demand(&mut demand[src as usize], None);
                        }
                    });
                }
            }
        }

        // Backward fixed-point in reverse-RPO order. Abort with zero mutations if unconverged.
        let mut converged = false;
        for _ in 0..32 {
            let mut progress = false;
            for &b in rpo.iter().rev() {
                let blk = &self.blocks[b];
                for &id in blk.body.iter().rev() {
                    let Some(cur_fact) = demand[id as usize] else {
                        continue;
                    };
                    if !is_pure_prop(id) {
                        continue;
                    }
                    match self.insts[id as usize].op {
                        Op::Select(c, t, f) => {
                            if let V::Inst(cid) = c {
                                progress |= join_demand(&mut demand[cid as usize], cur_fact);
                                // Check if `cur_fact` already resolves `cid` (same or complementary).
                                let resolved = cur_fact.and_then(|(fid, holds)| {
                                    if fid == cid {
                                        return Some(holds);
                                    }
                                    if let (Some((p1, a1, b1)), Some((p2, a2, b2))) =
                                        (canon_int_cmp(fid), canon_int_cmp(cid))
                                        && a1 == a2
                                        && b1 == b2
                                    {
                                        if p1 == p2 {
                                            return Some(holds);
                                        }
                                        if opposite_int_pred(p1) == Some(p2) {
                                            return Some(!holds);
                                        }
                                    }
                                    None
                                });
                                match resolved {
                                    Some(true) => {
                                        if let V::Inst(tid) = t {
                                            progress |= join_demand(&mut demand[tid as usize], cur_fact);
                                        }
                                    }
                                    Some(false) => {
                                        if let V::Inst(fid) = f {
                                            progress |= join_demand(&mut demand[fid as usize], cur_fact);
                                        }
                                    }
                                    None => {
                                        // Guard each arm with `(cid, true)` / `(cid, false)` if no stronger
                                        // outer fact is already carried.
                                        let t_fact = cur_fact.or(Some((cid, true)));
                                        let f_fact = cur_fact.or(Some((cid, false)));
                                        if let V::Inst(tid) = t {
                                            progress |= join_demand(&mut demand[tid as usize], t_fact);
                                        }
                                        if let V::Inst(fid) = f {
                                            progress |= join_demand(&mut demand[fid as usize], f_fact);
                                        }
                                    }
                                }
                            } else {
                                if let V::Inst(tid) = t {
                                    progress |= join_demand(&mut demand[tid as usize], cur_fact);
                                }
                                if let V::Inst(fid) = f {
                                    progress |= join_demand(&mut demand[fid as usize], cur_fact);
                                }
                            }
                        }
                        ref op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(src) = v {
                                    progress |= join_demand(&mut demand[src as usize], cur_fact);
                                }
                            });
                        }
                    }
                }
            }
            if !progress {
                converged = true;
                break;
            }
        }
        if !converged {
            return false;
        }

        // Rewrite any `Op::Select` whose condition is resolved by its backward demand.
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let Some(Some((fid, holds))) = demand[id as usize] else {
                    continue;
                };
                let Op::Select(V::Inst(cid), t, f) = self.insts[id as usize].op else {
                    continue;
                };
                let resolved = if fid == cid {
                    Some(holds)
                } else if let (Some((p1, a1, b1)), Some((p2, a2, b2))) =
                    (canon_int_cmp(fid), canon_int_cmp(cid))
                    && a1 == a2
                    && b1 == b2
                {
                    if p1 == p2 {
                        Some(holds)
                    } else if opposite_int_pred(p1) == Some(p2) {
                        Some(!holds)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(take_true) = resolved {
                    repl[id as usize] = Some(if take_true { t } else { f });
                    changed = true;
                }
            }
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    /// Applies an instruction replacement table across all blocks and terminators.
    pub(super) fn apply_replacements(&mut self, repl: &[Option<V>]) {
        let resolve = |mut v: V| -> V {
            let mut hops = 0;
            while let V::Inst(id) = v {
                if let Some(next) = repl.get(id as usize).copied().flatten() {
                    if next == v || hops > 32 {
                        break;
                    }
                    v = next;
                    hops += 1;
                } else {
                    break;
                }
            }
            v
        };

        for b in 0..self.blocks.len() {
            let phis = std::mem::take(&mut self.blocks[b].phis);
            for &id in &phis {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
            self.blocks[b].phis = phis;

            let body = std::mem::take(&mut self.blocks[b].body);
            for &id in &body {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
            self.blocks[b].body = body;

            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(c), t, f));
            }
        }
    }
}

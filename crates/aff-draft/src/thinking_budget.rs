//! Thinking-budget controller implemented as an explicit Rust enum state machine.

const LOOP_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
pub fn reply_reserve_within(reserve: i32, output_cap: i32) -> i32 {
    let half = output_cap / 2;
    if reserve < half {
        reserve
    } else {
        half
    }
}

/// Caps `thinking_budget` proportionally to `max_tokens * min(max_frac, 0.95)` so visible replies
/// are not starved. Leaves `thinking_budget <= 0`, `max_tokens < 128`, or `max_frac <= 0.0`
/// untouched.
#[inline]
pub fn effective_thinking_budget(thinking_budget: i32, max_tokens: i32, max_frac: f32) -> i32 {
    if thinking_budget <= 0 || max_tokens < 128 || !(max_frac > 0.0) {
        return thinking_budget;
    }
    let frac = max_frac.min(0.95);
    let cap = (((max_tokens as f32) * frac).floor() as i32).max(1);
    thinking_budget.min(cap)
}

#[derive(Clone, Debug)]
pub struct BudgetHook {
    pub close_token_ids: Vec<i32>,
    pub marker_token_ids: Vec<i32>,
    pub hard_limit_remaining: i32,
    pub loop_span: i32,
    pub loop_repeats: i32,
    pub freeze_enabled: bool,
    pub freeze_min_tokens: i32,
    pub freeze_window: i32,
    pub freeze_nl_thresh: i32,
    pub freeze_distinct_max: i32,
    pub freeze_nl_token_ids: Vec<i32>,
    pub freeze_nl_is_sorted: bool,
    pub short_loop_span: i32,
    pub short_loop_repeats: i32,
    pub short_loop_window: i32,
    pub novelty_window: i32,
    pub novelty_min_tokens: i32,
    pub novelty_min_ratio: f32,
    pub short_novelty_window: i32,
    pub short_novelty_min_tokens: i32,
    pub short_novelty_min_ratio: f32,
    pub max_thinking_tokens: i32,
    pub soft_close_tokens: i32,
    pub hesitation_max_4gram_repeat: i32,
    pub hesitation_min_tokens: i32,
    pub hesitation_window: i32,
}

impl Default for BudgetHook {
    fn default() -> Self {
        Self {
            close_token_ids: Vec::new(),
            marker_token_ids: Vec::new(),
            hard_limit_remaining: 0,
            loop_span: 64,
            loop_repeats: 0,
            freeze_enabled: true,
            freeze_min_tokens: 512,
            freeze_window: 256,
            freeze_nl_thresh: 64,
            freeze_distinct_max: 36,
            freeze_nl_token_ids: Vec::new(),
            freeze_nl_is_sorted: false,
            short_loop_span: 0,
            short_loop_repeats: 0,
            short_loop_window: 1024,
            novelty_window: 0,
            novelty_min_tokens: 1024,
            novelty_min_ratio: 0.28,
            short_novelty_window: 0,
            short_novelty_min_tokens: 160,
            short_novelty_min_ratio: 0.20,
            max_thinking_tokens: 0,
            soft_close_tokens: 0,
            hesitation_max_4gram_repeat: 0,
            hesitation_min_tokens: 384,
            hesitation_window: 256,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseReason {
    None,
    HardLimit,
    ThinkingBudgetCap,
    SoftClose,
    FreezeChurn,
    ShortLoop,
    ShortLowNovelty,
    LowNovelty,
    HesitationRepeat,
    LoopRepeat,
}

impl CloseReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::HardLimit => "hard_limit",
            Self::ThinkingBudgetCap => "thinking_budget",
            Self::SoftClose => "soft_close",
            Self::FreezeChurn => "freeze_churn",
            Self::ShortLoop => "short_loop",
            Self::ShortLowNovelty => "short_low_novelty",
            Self::LowNovelty => "low_novelty",
            Self::HesitationRepeat => "hesitation_repeat",
            Self::LoopRepeat => "loop_repeat",
        }
    }

    pub const fn as_c_bytes(self) -> &'static [u8] {
        match self {
            Self::None => b"\0",
            Self::HardLimit => b"hard_limit\0",
            Self::ThinkingBudgetCap => b"thinking_budget\0",
            Self::SoftClose => b"soft_close\0",
            Self::FreezeChurn => b"freeze_churn\0",
            Self::ShortLoop => b"short_loop\0",
            Self::ShortLowNovelty => b"short_low_novelty\0",
            Self::LowNovelty => b"low_novelty\0",
            Self::HesitationRepeat => b"hesitation_repeat\0",
            Self::LoopRepeat => b"loop_repeat\0",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetPhase {
    Disabled,
    Thinking,
    Injecting {
        inject_pos: usize,
        reason: CloseReason,
    },
    NaturallyClosed,
    ForcedSettled {
        reason: CloseReason,
    },
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkingDecision {
    pub token: i32,
    pub cut: bool,
}

trait MapKey: Copy + Eq + Default {
    fn hash64(self) -> usize;
}

impl MapKey for u64 {
    #[inline]
    fn hash64(self) -> usize {
        let mut x = self.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as usize
    }
}

impl MapKey for i32 {
    #[inline]
    fn hash64(self) -> usize {
        (self as u32 as u64).hash64()
    }
}

#[derive(Clone, Copy, Default)]
struct FlatSlot<K: MapKey> {
    key: K,
    count: i32,
}

struct FlatCountMap<K: MapKey> {
    slots: Vec<FlatSlot<K>>,
    size: usize,
}

impl<K: MapKey> Default for FlatCountMap<K> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            size: 0,
        }
    }
}

impl<K: MapKey> FlatCountMap<K> {
    fn reserve(&mut self, expected_items: usize) {
        let mut want = 16usize;
        let min_slots = (expected_items * 2).max(16);
        while want < min_slots {
            want <<= 1;
        }
        if want > self.slots.len() {
            self.rehash(want);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut next = vec![FlatSlot::default(); new_cap];
        let mask = new_cap - 1;
        for s in &self.slots {
            if s.count == 0 {
                continue;
            }
            let mut idx = s.key.hash64() & mask;
            while next[idx].count > 0 {
                idx = (idx + 1) & mask;
            }
            next[idx] = *s;
        }
        self.slots = next;
    }

    fn inc(&mut self, key: K) -> i32 {
        if self.slots.is_empty() {
            self.rehash(64);
        }
        if (self.size + 1) * 10 > self.slots.len() * 6 {
            self.rehash(self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut idx = key.hash64() & mask;
        loop {
            let s = &mut self.slots[idx];
            if s.count == 0 {
                s.key = key;
                s.count = 1;
                self.size += 1;
                return 1;
            }
            if s.key == key {
                s.count += 1;
                return s.count;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn dec_erase(&mut self, key: K) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = key.hash64() & mask;
        loop {
            let s = &mut self.slots[idx];
            if s.count == 0 {
                return;
            }
            if s.key == key {
                s.count -= 1;
                if s.count > 0 {
                    return;
                }
                let mut empty = idx;
                let mut j = (idx + 1) & mask;
                while self.slots[j].count > 0 {
                    let natural = self.slots[j].key.hash64() & mask;
                    if (j.wrapping_sub(natural) & mask) >= (j.wrapping_sub(empty) & mask) {
                        self.slots[empty] = self.slots[j];
                        empty = j;
                    }
                    j = (j + 1) & mask;
                }
                self.slots[empty].count = 0;
                self.size -= 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.size
    }
}

struct BigramNoveltyTracker {
    ring: Vec<u64>,
    counts: FlatCountMap<u64>,
    seen: usize,
    prev_tok: i32,
    has_prev: bool,
}

impl BigramNoveltyTracker {
    fn new(window: usize) -> Self {
        let mut counts = FlatCountMap::default();
        if window > 0 {
            counts.reserve(window);
        }
        Self {
            ring: vec![0u64; window],
            counts,
            seen: 0,
            prev_tok: 0,
            has_prev: false,
        }
    }

    fn update(&mut self, token: i32, min_tokens: i32, min_ratio: f32, thought_tokens: i32) -> bool {
        if self.ring.is_empty() {
            return false;
        }
        if !self.has_prev {
            self.prev_tok = token;
            self.has_prev = true;
            return false;
        }
        let bg = ((self.prev_tok as u32 as u64) << 32) | (token as u32 as u64);
        self.prev_tok = token;
        let w = self.ring.len();
        let at = self.seen % w;
        if self.seen >= w {
            self.counts.dec_erase(self.ring[at]);
        }
        self.ring[at] = bg;
        self.seen += 1;
        self.counts.inc(bg);
        thought_tokens >= min_tokens
            && self.seen >= w
            && (self.counts.len() as f32) < min_ratio * (w as f32)
    }
}

#[inline]
fn distinct_count_4(a: i32, b: i32, c: i32, d: i32) -> usize {
    let mut n = 1usize;
    if b != a {
        n += 1;
    }
    if c != a && c != b {
        n += 1;
    }
    if d != a && d != b && d != c {
        n += 1;
    }
    n
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_4gram(a: i32, b: i32, c: i32, d: i32) -> u64 {
    let mut h = mix64(a as u32 as u64);
    h = mix64(h.rotate_left(17) ^ (b as u32 as u64));
    h = mix64(h.rotate_left(17) ^ (c as u32 as u64));
    mix64(h.rotate_left(17) ^ (d as u32 as u64))
}

struct HesitationTracker {
    ring: Vec<Option<u64>>,
    counts: FlatCountMap<u64>,
    prev: [i32; 3],
    prev_len: usize,
    seen: usize,
}

impl HesitationTracker {
    fn new(window: usize) -> Self {
        let mut counts = FlatCountMap::default();
        if window > 0 {
            counts.reserve(window);
        }
        Self {
            ring: vec![None; window],
            counts,
            prev: [0; 3],
            prev_len: 0,
            seen: 0,
        }
    }

    fn update(&mut self, token: i32, min_tokens: i32, max_repeat: i32, thought_tokens: i32) -> bool {
        if self.ring.is_empty() {
            return false;
        }
        if self.prev_len < 3 {
            self.prev[self.prev_len] = token;
            self.prev_len += 1;
            return false;
        }
        let [t0, t1, t2] = self.prev;
        let t3 = token;
        self.prev = [t1, t2, t3];

        let w = self.ring.len();
        let at = self.seen % w;
        if self.seen >= w {
            if let Some(old_key) = self.ring[at] {
                self.counts.dec_erase(old_key);
            }
        }
        self.seen += 1;

        if distinct_count_4(t0, t1, t2, t3) < 3 {
            self.ring[at] = None;
            return false;
        }

        let key = hash_4gram(t0, t1, t2, t3);
        self.ring[at] = Some(key);
        let cnt = self.counts.inc(key);
        thought_tokens >= min_tokens.max(4) && cnt >= max_repeat
    }
}

pub struct ThinkingBudget {
    hook: Option<BudgetHook>,
    phase: BudgetPhase,
    remaining: i32,
    thought_tokens: i32,
    freeze_triggered: bool,
    short_loop_triggered: bool,
    novelty_triggered: bool,
    short_novelty_triggered: bool,
    hesitation_triggered: bool,
    marker_tail: Vec<i32>,
    loop_ring: Vec<i32>,
    loop_windows: FlatCountMap<u64>,
    loop_hash: u64,
    loop_drop: u64,
    loop_seen: i64,
    looping: bool,
    loop_armed: bool,
    freeze_ring: Vec<i32>,
    freeze_counts: FlatCountMap<i32>,
    freeze_seen: usize,
    freeze_nl_count: i32,
    short_token_ring: Vec<i32>,
    short_loop_ring: Vec<u64>,
    short_loop_counts: FlatCountMap<u64>,
    short_token_hash: u64,
    short_loop_drop: u64,
    short_token_seen: usize,
    short_loop_seen: usize,
    novelty: BigramNoveltyTracker,
    short_novelty: BigramNoveltyTracker,
    hesitation: HesitationTracker,
}

impl ThinkingBudget {
    pub fn new(hook: Option<BudgetHook>, n_gen: i32) -> Self {
        let mut phase = BudgetPhase::Disabled;
        let mut marker_tail = Vec::new();
        let mut loop_ring = Vec::new();
        let mut loop_windows = FlatCountMap::default();
        let mut loop_drop = 0u64;
        let mut freeze_ring = Vec::new();
        let mut freeze_counts = FlatCountMap::default();
        let mut short_token_ring = Vec::new();
        let mut short_loop_ring = Vec::new();
        let mut short_loop_counts = FlatCountMap::default();
        let mut short_loop_drop = 0u64;
        let mut novelty_w = 0usize;
        let mut short_novelty_w = 0usize;
        let mut hesitation_w = 0usize;

        if let Some(ref h) = hook {
            if !h.close_token_ids.is_empty() {
                phase = BudgetPhase::Thinking;
                if h.marker_token_ids.len() > 1 {
                    marker_tail.reserve(h.marker_token_ids.len() - 1);
                }
                if h.loop_repeats > 1 && h.loop_span > 0 {
                    let span = h.loop_span as usize;
                    loop_ring.resize(span, 0);
                    loop_drop = 1;
                    for _ in 1..span {
                        loop_drop = loop_drop.wrapping_mul(LOOP_BASE);
                    }
                    loop_windows.reserve(128);
                }
                if h.freeze_enabled && h.freeze_window > 0 {
                    let w = h.freeze_window as usize;
                    freeze_ring.resize(w, 0);
                    freeze_counts.reserve(w);
                }
                if h.short_loop_span > 0 && h.short_loop_repeats > 1 && h.short_loop_window > 0 {
                    let span = h.short_loop_span as usize;
                    let win = h.short_loop_window as usize;
                    short_token_ring.resize(span, 0);
                    short_loop_ring.resize(win, 0);
                    short_loop_drop = 1;
                    for _ in 1..span {
                        short_loop_drop = short_loop_drop.wrapping_mul(LOOP_BASE);
                    }
                    short_loop_counts.reserve(win);
                }
                if h.novelty_window > 0 {
                    novelty_w = h.novelty_window as usize;
                }
                if h.short_novelty_window > 0 {
                    short_novelty_w = h.short_novelty_window as usize;
                }
                if h.hesitation_max_4gram_repeat >= 2 && h.hesitation_window > 0 {
                    hesitation_w = h.hesitation_window as usize;
                }
            }
        }

        Self {
            hook,
            phase,
            remaining: n_gen,
            thought_tokens: 0,
            freeze_triggered: false,
            short_loop_triggered: false,
            novelty_triggered: false,
            short_novelty_triggered: false,
            hesitation_triggered: false,
            marker_tail,
            loop_ring,
            loop_windows,
            loop_hash: 0,
            loop_drop,
            loop_seen: 0,
            looping: false,
            loop_armed: false,
            freeze_ring,
            freeze_counts,
            freeze_seen: 0,
            freeze_nl_count: 0,
            short_token_ring,
            short_loop_ring,
            short_loop_counts,
            short_token_hash: 0,
            short_loop_drop,
            short_token_seen: 0,
            short_loop_seen: 0,
            novelty: BigramNoveltyTracker::new(novelty_w),
            short_novelty: BigramNoveltyTracker::new(short_novelty_w),
            hesitation: HesitationTracker::new(hesitation_w),
        }
    }

    #[inline]
    pub fn phase(&self) -> BudgetPhase {
        self.phase
    }

    #[inline]
    pub fn remaining(&self) -> i32 {
        self.remaining
    }

    #[inline]
    pub fn thought_tokens(&self) -> i32 {
        self.thought_tokens
    }

    #[inline]
    pub fn naturally_closed(&self) -> bool {
        matches!(self.phase, BudgetPhase::NaturallyClosed)
    }

    #[inline]
    pub fn forced_close(&self) -> bool {
        matches!(
            self.phase,
            BudgetPhase::Injecting { .. } | BudgetPhase::ForcedSettled { .. }
        )
    }

    #[inline]
    pub fn force_closed(&self) -> bool {
        self.forced_close()
    }

    #[inline]
    pub fn freeze_triggered(&self) -> bool {
        self.freeze_triggered
    }

    #[inline]
    pub fn short_loop_triggered(&self) -> bool {
        self.short_loop_triggered
    }

    #[inline]
    pub fn novelty_triggered(&self) -> bool {
        self.novelty_triggered
    }

    #[inline]
    pub fn short_novelty_triggered(&self) -> bool {
        self.short_novelty_triggered
    }

    #[inline]
    pub fn hesitation_triggered(&self) -> bool {
        self.hesitation_triggered
    }

    #[inline]
    pub fn close_reason_enum(&self) -> CloseReason {
        match self.phase {
            BudgetPhase::Injecting { reason, .. } | BudgetPhase::ForcedSettled { reason } => reason,
            _ => CloseReason::None,
        }
    }

    #[inline]
    pub fn close_reason(&self) -> &'static str {
        self.close_reason_enum().as_str()
    }

    #[inline]
    pub fn injecting(&self) -> bool {
        matches!(self.phase, BudgetPhase::Injecting { .. })
    }

    #[inline]
    pub fn settled(&self) -> bool {
        matches!(
            self.phase,
            BudgetPhase::Disabled
                | BudgetPhase::NaturallyClosed
                | BudgetPhase::ForcedSettled { .. }
        )
    }

    #[inline]
    pub fn looping(&self) -> bool {
        self.looping && !self.settled()
    }

    pub fn needs_ar_tail(&self, max_block_tokens: i32) -> bool {
        let Some(ref h) = self.hook else {
            return false;
        };
        !self.settled()
            && (self.looping
                || self.freeze_triggered
                || self.short_loop_triggered
                || self.novelty_triggered
                || self.short_novelty_triggered
                || self.hesitation_triggered
                || self.remaining - h.hard_limit_remaining <= max_block_tokens
                || (h.max_thinking_tokens > 0
                    && h.max_thinking_tokens - self.thought_tokens <= max_block_tokens)
                || (h.soft_close_tokens > 0
                    && self.thought_tokens + max_block_tokens >= h.soft_close_tokens))
    }

    pub fn arm_loop_close(&mut self) {
        if self.looping()
            || self.freeze_triggered
            || self.short_loop_triggered
            || self.novelty_triggered
            || self.short_novelty_triggered
            || self.hesitation_triggered
        {
            self.loop_armed = true;
        }
    }

    #[inline]
    pub fn pending_close_tokens(&self) -> usize {
        match (self.phase, &self.hook) {
            (BudgetPhase::Injecting { inject_pos, .. }, Some(h)) => {
                h.close_token_ids.len().saturating_sub(inject_pos)
            }
            _ => 0,
        }
    }

    #[inline]
    pub fn pending_close_token(&self, offset: usize) -> i32 {
        match (self.phase, &self.hook) {
            (BudgetPhase::Injecting { inject_pos, .. }, Some(h)) => {
                h.close_token_ids[inject_pos + offset]
            }
            _ => 0,
        }
    }

    pub fn apply(&mut self, candidate: i32) -> ThinkingDecision {
        let remaining = self.remaining;
        self.remaining -= 1;

        match self.phase {
            BudgetPhase::Disabled
            | BudgetPhase::NaturallyClosed
            | BudgetPhase::ForcedSettled { .. } => {
                return ThinkingDecision {
                    token: candidate,
                    cut: false,
                };
            }
            BudgetPhase::Injecting { inject_pos, reason } => {
                let h = self.hook.as_ref().expect("hook present");
                let token = h.close_token_ids[inject_pos];
                let next_pos = inject_pos + 1;
                self.phase = if next_pos < h.close_token_ids.len() {
                    BudgetPhase::Injecting {
                        inject_pos: next_pos,
                        reason,
                    }
                } else {
                    BudgetPhase::ForcedSettled { reason }
                };
                return ThinkingDecision {
                    token,
                    cut: token != candidate,
                };
            }
            BudgetPhase::Thinking => {}
        }

        if self.completes_marker(candidate) {
            self.phase = BudgetPhase::NaturallyClosed;
            self.marker_tail.clear();
            return ThinkingDecision {
                token: candidate,
                cut: false,
            };
        }

        let (hard_limit, max_think, soft_close) = self
            .hook
            .as_ref()
            .map_or((0, 0, 0), |h| {
                (h.hard_limit_remaining, h.max_thinking_tokens, h.soft_close_tokens)
            });
        if remaining <= hard_limit || self.loop_armed {
            let reason = if self.loop_armed {
                if self.freeze_triggered {
                    CloseReason::FreezeChurn
                } else if self.short_loop_triggered {
                    CloseReason::ShortLoop
                } else if self.short_novelty_triggered {
                    CloseReason::ShortLowNovelty
                } else if self.novelty_triggered {
                    CloseReason::LowNovelty
                } else if self.hesitation_triggered {
                    CloseReason::HesitationRepeat
                } else {
                    CloseReason::LoopRepeat
                }
            } else {
                CloseReason::HardLimit
            };
            return self.force_close(reason);
        }
        if max_think > 0 && self.thought_tokens >= max_think {
            return self.force_close(CloseReason::ThinkingBudgetCap);
        }
        if soft_close > 0 && self.thought_tokens >= soft_close && self.is_nl_token(candidate) {
            return self.force_close(CloseReason::SoftClose);
        }

        self.remember(candidate);
        self.thought_tokens += 1;

        if !self.loop_ring.is_empty() && self.repeats(candidate) {
            self.looping = true;
            return self.force_close(CloseReason::LoopRepeat);
        }
        if !self.freeze_ring.is_empty() && self.freeze_check(candidate) {
            self.freeze_triggered = true;
            return self.force_close(CloseReason::FreezeChurn);
        }
        if !self.short_loop_ring.is_empty() && self.short_loop_check(candidate) {
            self.short_loop_triggered = true;
            return self.force_close(CloseReason::ShortLoop);
        }
        let (sn_min, sn_ratio, n_min, n_ratio) = {
            let h = self.hook.as_ref().unwrap();
            (
                h.short_novelty_min_tokens,
                h.short_novelty_min_ratio,
                h.novelty_min_tokens,
                h.novelty_min_ratio,
            )
        };
        if self
            .short_novelty
            .update(candidate, sn_min, sn_ratio, self.thought_tokens)
        {
            self.short_novelty_triggered = true;
            return self.force_close(CloseReason::ShortLowNovelty);
        }
        if self
            .novelty
            .update(candidate, n_min, n_ratio, self.thought_tokens)
        {
            self.novelty_triggered = true;
            return self.force_close(CloseReason::LowNovelty);
        }
        let (h_min, h_max) = {
            let h = self.hook.as_ref().unwrap();
            (h.hesitation_min_tokens, h.hesitation_max_4gram_repeat)
        };
        if self
            .hesitation
            .update(candidate, h_min, h_max, self.thought_tokens)
        {
            self.hesitation_triggered = true;
            return self.force_close(CloseReason::HesitationRepeat);
        }

        ThinkingDecision {
            token: candidate,
            cut: false,
        }
    }

    pub fn apply_block(&mut self, tokens: &mut [i32]) -> usize {
        for i in 0..tokens.len() {
            if self.settled() {
                self.remaining -= (tokens.len() - i) as i32;
                return tokens.len();
            }
            let d = self.apply(tokens[i]);
            tokens[i] = d.token;
            if d.cut {
                return i + 1;
            }
        }
        tokens.len()
    }

    fn force_close(&mut self, reason: CloseReason) -> ThinkingDecision {
        let h = self.hook.as_ref().expect("hook present");
        self.marker_tail.clear();
        let first = h.close_token_ids[0];
        self.phase = if h.close_token_ids.len() > 1 {
            BudgetPhase::Injecting {
                inject_pos: 1,
                reason,
            }
        } else {
            BudgetPhase::ForcedSettled { reason }
        };
        ThinkingDecision {
            token: first,
            cut: true,
        }
    }

    fn completes_marker(&self, token: i32) -> bool {
        let Some(ref h) = self.hook else {
            return false;
        };
        let Some(&last) = h.marker_token_ids.last() else {
            return false;
        };
        if token != last {
            return false;
        }
        let need = h.marker_token_ids.len() - 1;
        if self.marker_tail.len() < need {
            return false;
        }
        self.marker_tail[..need] == h.marker_token_ids[..need]
    }

    fn remember(&mut self, token: i32) {
        let size = self.hook.as_ref().map_or(0, |h| h.marker_token_ids.len());
        if size < 2 {
            return;
        }
        if self.marker_tail.len() == size - 1 {
            self.marker_tail.remove(0);
        }
        self.marker_tail.push(token);
    }

    fn repeats(&mut self, token: i32) -> bool {
        let span = self.loop_ring.len();
        let at = (self.loop_seen as usize) % span;
        if self.loop_seen >= span as i64 {
            let old = self.loop_ring[at] as u64;
            self.loop_hash = self.loop_hash.wrapping_sub(old.wrapping_mul(self.loop_drop));
        }
        self.loop_hash = self
            .loop_hash
            .wrapping_mul(LOOP_BASE)
            .wrapping_add(token as u32 as u64);
        self.loop_ring[at] = token;
        self.loop_seen += 1;
        if self.loop_seen < span as i64 {
            return false;
        }
        let req = self.hook.as_ref().unwrap().loop_repeats;
        self.loop_windows.inc(self.loop_hash) >= req
    }

    fn is_nl_token(&self, token: i32) -> bool {
        let Some(ref h) = self.hook else {
            return false;
        };
        if h.freeze_nl_is_sorted {
            h.freeze_nl_token_ids.binary_search(&token).is_ok()
        } else {
            h.freeze_nl_token_ids.contains(&token)
        }
    }

    fn freeze_check(&mut self, token: i32) -> bool {
        let w = self.freeze_ring.len();
        let at = self.freeze_seen % w;
        if self.freeze_seen >= w {
            let old = self.freeze_ring[at];
            if self.is_nl_token(old) {
                self.freeze_nl_count -= 1;
            }
            self.freeze_counts.dec_erase(old);
        }
        self.freeze_ring[at] = token;
        self.freeze_seen += 1;
        if self.is_nl_token(token) {
            self.freeze_nl_count += 1;
        }
        self.freeze_counts.inc(token);
        let h = self.hook.as_ref().unwrap();
        self.thought_tokens >= h.freeze_min_tokens
            && self.freeze_seen >= w
            && self.freeze_nl_count >= h.freeze_nl_thresh
            && (self.freeze_counts.len() as i32) <= h.freeze_distinct_max
    }

    fn short_loop_check(&mut self, token: i32) -> bool {
        let span = self.short_token_ring.len();
        let sat = self.short_token_seen % span;
        if self.short_token_seen >= span {
            let old = self.short_token_ring[sat] as u32 as u64;
            self.short_token_hash = self
                .short_token_hash
                .wrapping_sub(old.wrapping_mul(self.short_loop_drop));
        }
        self.short_token_hash = self
            .short_token_hash
            .wrapping_mul(LOOP_BASE)
            .wrapping_add(token as u32 as u64);
        self.short_token_ring[sat] = token;
        self.short_token_seen += 1;
        if self.short_token_seen < span {
            return false;
        }

        let w = self.short_loop_ring.len();
        let wat = self.short_loop_seen % w;
        if self.short_loop_seen >= w {
            self.short_loop_counts.dec_erase(self.short_loop_ring[wat]);
        }
        self.short_loop_ring[wat] = self.short_token_hash;
        self.short_loop_seen += 1;
        let req = self.hook.as_ref().unwrap().short_loop_repeats;
        self.short_loop_counts.inc(self.short_token_hash) >= req
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_hook(reserve: i32, loop_repeats: i32, freeze_enabled: bool) -> BudgetHook {
        BudgetHook {
            close_token_ids: vec![201, 128822, 271],
            marker_token_ids: vec![128822],
            hard_limit_remaining: reserve,
            loop_span: 64,
            loop_repeats,
            freeze_enabled,
            freeze_min_tokens: 512,
            freeze_window: 256,
            freeze_nl_thresh: 64,
            freeze_distinct_max: 36,
            freeze_nl_token_ids: vec![201, 271],
            ..Default::default()
        }
    }

    #[test]
    fn test_natural_hard_limit_and_loop_repeat() {
        let h = make_hook(reply_reserve_within(4096, 16384), 3, true);
        let mut b = ThinkingBudget::new(Some(h), 16384);
        for i in 0..100 {
            let d = b.apply(1000 + i);
            assert!(!d.cut && d.token == 1000 + i && !b.settled());
        }
        let d_end = b.apply(128822);
        assert!(!d_end.cut && b.naturally_closed() && b.settled() && b.close_reason().is_empty());

        let h_hl = make_hook(reply_reserve_within(4096, 64), 0, false);
        assert_eq!(h_hl.hard_limit_remaining, 32);
        let mut b64 = ThinkingBudget::new(Some(h_hl), 64);
        for i in 0..32 {
            assert!(!b64.apply(2000 + i).cut);
        }
        let dc = b64.apply(2999);
        assert!(dc.cut && dc.token == 201 && b64.close_reason() == "hard_limit");
        assert_eq!(b64.pending_close_tokens(), 2);
        assert!(!b64.apply(128822).cut);
        assert!(b64.apply(777).cut);
        assert!(b64.settled());
    }

    #[test]
    fn test_freeze_short_loop_and_novelty_breakers() {
        let h = make_hook(4096, 0, true);
        let mut b = ThinkingBudget::new(Some(h), 16384);
        for i in 0..512 {
            assert!(!b.apply(10000 + i).cut);
        }
        let churn = [41001, 41002, 41003, 41004];
        let mut fired = false;
        for i in 0..256 {
            let tok = if i % 3 == 2 { 271 } else { churn[i % 4] };
            if b.apply(tok).cut {
                fired = true;
                break;
            }
        }
        assert!(fired && b.freeze_triggered() && b.close_reason() == "freeze_churn");

        let mut h_sn = make_hook(4096, 3, true);
        h_sn.freeze_distinct_max = 56;
        h_sn.short_loop_span = 16;
        h_sn.short_loop_repeats = 3;
        h_sn.short_loop_window = 1024;
        h_sn.short_novelty_window = 128;
        h_sn.short_novelty_min_tokens = 160;
        h_sn.short_novelty_min_ratio = 0.20;
        let verbs = [8001, 8002, 8003, 8004, 8005];
        let mut b_sn = ThinkingBudget::new(Some(h_sn), 16384);
        for i in 0..32 {
            assert!(!b_sn.apply(12000 + i).cut);
        }
        let mut sn_fired = false;
        let mut step = 0i32;
        while !sn_fired && step < 260 {
            let j = step / 4;
            let v = verbs[((j * 3 + (j / 5) + (j / 7) * 2 + (j * j) / 11) % 5) as usize];
            for tok in [9001, 9002, v, 9003] {
                if b_sn.apply(tok).cut {
                    sn_fired = true;
                    break;
                }
                step += 1;
            }
        }
        assert!(sn_fired && b_sn.short_novelty_triggered() && b_sn.close_reason() == "short_low_novelty");
    }

    #[test]
    fn test_hesitation_4gram_respects_min_tokens_and_ignores_uniform() {
        let mut h = make_hook(64, 0, false);
        h.hesitation_max_4gram_repeat = 3;
        h.hesitation_min_tokens = 384;
        h.hesitation_window = 256;
        let mut b = ThinkingBudget::new(Some(h.clone()), 4096);

        // Repeat a non-uniform 4-gram 4 times before 384 tokens: must NOT trip!
        for _ in 0..4 {
            for tok in [101, 102, 103, 104] {
                assert!(!b.apply(tok).cut);
            }
        }
        // Pad with distinct tokens up to 384 (evicting earlier 4-grams from the 256-entry ring).
        let mut next = 2000;
        while b.thought_tokens() < 384 {
            assert!(!b.apply(next).cut);
            next += 1;
        }
        assert!(!b.hesitation_triggered());

        // Uniform [77, 77, 77, 77] and 2-token alternating [88, 89, 88, 89] must be ignored.
        for _ in 0..10 {
            assert!(!b.apply(77).cut);
        }
        for _ in 0..10 {
            assert!(!b.apply(88).cut);
            assert!(!b.apply(89).cut);
        }
        assert!(!b.hesitation_triggered());

        // Repeating a 4-gram with >= 3 distinct tokens 3 times at >= 384 must trip.
        let phrase = [501, 502, 503, 504];
        let mut fired = false;
        for rep in 0..3 {
            for &tok in &phrase {
                let d = b.apply(tok);
                if d.cut {
                    assert_eq!(rep, 2);
                    assert_eq!(d.token, 201);
                    assert!(b.hesitation_triggered());
                    assert_eq!(b.close_reason_enum(), CloseReason::HesitationRepeat);
                    assert_eq!(b.close_reason(), "hesitation_repeat");
                    fired = true;
                    break;
                }
            }
            if fired {
                break;
            }
        }
        assert!(fired);

        // Verify ring eviction handles None entries cleanly when window is short.
        let mut h_short = make_hook(64, 0, false);
        h_short.hesitation_max_4gram_repeat = 2;
        h_short.hesitation_min_tokens = 384;
        h_short.hesitation_window = 16;
        let mut b_short = ThinkingBudget::new(Some(h_short), 4096);
        for i in 0..384 {
            assert!(!b_short.apply(3000 + i).cut);
        }
        for &tok in &[601, 602, 603, 604] {
            assert!(!b_short.apply(tok).cut);
        }
        // Push 20 uniform tokens (pushes None entries, evicting the earlier 4-gram).
        for _ in 0..20 {
            assert!(!b_short.apply(77).cut);
        }
        // Re-emitting the evicted 4-gram once must NOT trigger repeat count 2.
        for &tok in &[601, 602, 603, 604] {
            assert!(!b_short.apply(tok).cut);
        }
    }

    #[test]
    fn test_soft_close_and_max_thinking_tokens() {
        // soft_close_tokens waits for a newline token (201 or 271).
        let mut h_soft = make_hook(64, 0, false);
        h_soft.soft_close_tokens = 10;
        let mut b_soft = ThinkingBudget::new(Some(h_soft), 256);
        for i in 0..10 {
            assert!(!b_soft.apply(1000 + i).cut);
        }
        assert!(b_soft.needs_ar_tail(4));
        // Non-newline tokens after soft_close_tokens must NOT close.
        assert!(!b_soft.apply(1050).cut);
        assert!(!b_soft.apply(1051).cut);
        assert!(!b_soft.forced_close());
        // Newline token triggers SoftClose.
        let d_nl = b_soft.apply(271);
        assert!(d_nl.cut && d_nl.token == 201);
        assert_eq!(b_soft.close_reason_enum(), CloseReason::SoftClose);
        assert_eq!(b_soft.close_reason(), "soft_close");

        // max_thinking_tokens caps <think> while preserving full remaining reply budget.
        let mut h_cap = make_hook(0, 0, false);
        h_cap.max_thinking_tokens = 20;
        let mut b_cap = ThinkingBudget::new(Some(h_cap), 100);
        for i in 0..16 {
            assert!(!b_cap.apply(4000 + i).cut);
        }
        assert!(b_cap.needs_ar_tail(4));
        for i in 16..20 {
            assert!(!b_cap.apply(4000 + i).cut);
        }
        let d_cap = b_cap.apply(4020);
        assert!(d_cap.cut && d_cap.token == 201);
        assert_eq!(b_cap.thought_tokens(), 20);
        assert_eq!(b_cap.close_reason_enum(), CloseReason::ThinkingBudgetCap);
        assert_eq!(b_cap.close_reason(), "thinking_budget");
        // Remaining budget after 20 thought tokens + 1st injected close token = 79.
        assert_eq!(b_cap.remaining(), 79);
    }

    #[test]
    fn test_effective_thinking_budget_proportional_safety() {
        let cases = [
            // (max_tokens, expected_at_075, expected_at_099_clamped_to_095)
            (64, 100_000, 100_000),
            (128, 96, 121),
            (256, 192, 243),
            (512, 384, 486),
            (1024, 768, 972),
            (4096, 3072, 3891),
            (16384, 12288, 15564),
        ];

        for &(max_tokens, exp_075, exp_095) in &cases {
            // Large requested budget (above proportional cap)
            assert_eq!(
                effective_thinking_budget(100_000, max_tokens, 0.75),
                exp_075,
                "max_tokens={max_tokens} frac=0.75"
            );
            assert_eq!(
                effective_thinking_budget(100_000, max_tokens, 0.99),
                exp_095,
                "max_tokens={max_tokens} frac=0.99"
            );
            assert_eq!(
                effective_thinking_budget(100_000, max_tokens, 0.0),
                100_000,
                "max_tokens={max_tokens} frac=0.0"
            );

            // Exact max_tokens as requested budget (e.g. max_tokens - 0 reserve)
            assert_eq!(
                effective_thinking_budget(max_tokens, max_tokens, 0.75),
                if max_tokens < 128 { max_tokens } else { exp_075 },
                "exact max_tokens={max_tokens} frac=0.75"
            );
            assert_eq!(
                effective_thinking_budget(max_tokens, max_tokens, 0.99),
                if max_tokens < 128 { max_tokens } else { exp_095 },
                "exact max_tokens={max_tokens} frac=0.99"
            );
            assert_eq!(
                effective_thinking_budget(max_tokens, max_tokens, 0.0),
                max_tokens,
                "exact max_tokens={max_tokens} frac=0.0"
            );

            // Small requested budget below proportional cap stays untouched
            assert_eq!(effective_thinking_budget(32, max_tokens, 0.75), 32);
            assert_eq!(effective_thinking_budget(32, max_tokens, 0.99), 32);
            assert_eq!(effective_thinking_budget(32, max_tokens, 0.0), 32);

            // Non-positive thinking_budget or non-positive/NaN max_frac left untouched
            assert_eq!(effective_thinking_budget(0, max_tokens, 0.75), 0);
            assert_eq!(effective_thinking_budget(-1, max_tokens, 0.75), -1);
            assert_eq!(effective_thinking_budget(500, max_tokens, -0.5), 500);
            assert_eq!(effective_thinking_budget(500, max_tokens, f32::NAN), 500);
        }

        // Tiny positive max_frac clamps to at least 1 token when max_tokens >= 128
        assert_eq!(effective_thinking_budget(500, 128, 0.001), 1);

        // End-to-end ThinkingBudget integration on short max_tokens (256 and 512)
        for &max_tokens in &[256i32, 512] {
            let eff = effective_thinking_budget(max_tokens, max_tokens, 0.75);
            let mut h = make_hook(0, 0, false);
            h.max_thinking_tokens = eff;
            let mut b = ThinkingBudget::new(Some(h), max_tokens);
            let mut closed_at = None;
            for i in 0..max_tokens {
                let d = b.apply(5000 + i);
                if d.cut && closed_at.is_none() {
                    closed_at = Some(b.thought_tokens());
                    assert_eq!(d.token, 201);
                    assert_eq!(b.close_reason_enum(), CloseReason::ThinkingBudgetCap);
                    break;
                }
            }
            assert_eq!(closed_at, Some(eff));
            // Close sequence (3 tokens total) + remaining reply tokens never starve visible reply
            assert!(b.remaining() >= max_tokens - eff - 1);
            assert!(b.remaining() > 3);
        }
    }
}

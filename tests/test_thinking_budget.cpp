#include "engine/chat_encode.h"
#include "engine/thinking_budget.h"
#include "engine/tokenizer.h"
#include "server/server.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

#ifdef AFF_WITH_RUST
extern "C" {
struct AffBudgetHookC {
  const int32_t* close_ptr;
  size_t close_len;
  const int32_t* marker_ptr;
  size_t marker_len;
  int32_t hard_limit_remaining;
  int32_t loop_span;
  int32_t loop_repeats;
  bool freeze_enabled;
  int32_t freeze_min_tokens;
  int32_t freeze_window;
  int32_t freeze_nl_thresh;
  int32_t freeze_distinct_max;
  const int32_t* freeze_nl_ptr;
  size_t freeze_nl_len;
  bool freeze_nl_is_sorted;
  int32_t short_loop_span;
  int32_t short_loop_repeats;
  int32_t short_loop_window;
  int32_t novelty_window;
  int32_t novelty_min_tokens;
  float novelty_min_ratio;
  int32_t short_novelty_window;
  int32_t short_novelty_min_tokens;
  float short_novelty_min_ratio;
};
struct AffThinkDecision {
  int32_t token;
  bool cut;
};
struct AffRustThink;
int32_t aff_rust_think_reply_reserve_within(int32_t reserve, int32_t output_cap);
AffRustThink* aff_rust_think_new(const AffBudgetHookC* hook, int32_t n_gen);
void aff_rust_think_free(AffRustThink* b);
AffThinkDecision aff_rust_think_apply(AffRustThink* b, int32_t candidate);
int32_t aff_rust_think_remaining(const AffRustThink* b);
int32_t aff_rust_think_thought_tokens(const AffRustThink* b);
bool aff_rust_think_naturally_closed(const AffRustThink* b);
bool aff_rust_think_forced_close(const AffRustThink* b);
bool aff_rust_think_freeze_triggered(const AffRustThink* b);
bool aff_rust_think_short_loop_triggered(const AffRustThink* b);
bool aff_rust_think_novelty_triggered(const AffRustThink* b);
bool aff_rust_think_short_novelty_triggered(const AffRustThink* b);
bool aff_rust_think_injecting(const AffRustThink* b);
bool aff_rust_think_settled(const AffRustThink* b);
const char* aff_rust_think_close_reason(const AffRustThink* b);
}
#endif

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

namespace {

using namespace aff;

BudgetHook make_hook(int reserve = 4096, int loop_repeats = 3, bool freeze_enabled = true) {
  BudgetHook h;
  h.close_token_ids = {201, 128822, 271};
  h.marker_token_ids = {128822};
  h.hard_limit_remaining = reserve;
  h.loop_span = 64;
  h.loop_repeats = loop_repeats;
  h.freeze_enabled = freeze_enabled;
  h.freeze_min_tokens = 512;
  h.freeze_window = 256;
  h.freeze_nl_thresh = 64;
  h.freeze_distinct_max = 36;
  h.freeze_nl_token_ids = {201, 271};
  return h;
}

// Scenario 1: Natural 128822 settles without injection.
void test_natural_close() {
  BudgetHook h = make_hook(reply_reserve_within(4096, 16384));
  ThinkingBudget b(&h, 16384);
  for (int i = 0; i < 100; ++i) {
    auto d = b.apply(1000 + i);
    REQUIRE(!d.cut);
    REQUIRE(d.token == 1000 + i);
    REQUIRE(!b.settled());
  }
  auto d_end = b.apply(128822);
  REQUIRE(!d_end.cut);
  REQUIRE(d_end.token == 128822);
  REQUIRE(b.naturally_closed());
  REQUIRE(!b.forced_close());
  REQUIRE(!b.force_closed());
  REQUIRE(!b.injecting());
  REQUIRE(b.settled());
  REQUIRE(std::strcmp(b.close_reason(), "") == 0);
  // Post-settle tokens pass through untouched.
  auto d_ans = b.apply(5555);
  REQUIRE(!d_ans.cut);
  REQUIRE(d_ans.token == 5555);
  std::printf("PASS: test_natural_close\n");
}

// Scenario 2: Hard limit total_budget=16384, reserve=4096 cuts at 12288 + injects {201, 128822, 271};
// total_budget=64 scales via reply_reserve_within(4096, 64) == 32.
void test_hard_limit() {
  REQUIRE(reply_reserve_within(4096, 16384) == 4096);
  REQUIRE(reply_reserve_within(4096, 64) == 32);

  BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/0, /*freeze_enabled=*/false);
  ThinkingBudget b(&h, 16384);
  for (int i = 0; i < 12288; ++i) {
    auto d = b.apply(1000 + i);
    REQUIRE(!d.cut);
    REQUIRE(d.token == 1000 + i);
    REQUIRE(!b.forced_close());
  }
  // Token 12289 hits remaining == 4096 <= hard_limit_remaining: cut and inject 201.
  auto d0 = b.apply(99999);
  REQUIRE(d0.cut);
  REQUIRE(d0.token == 201);
  REQUIRE(b.forced_close());
  REQUIRE(b.force_closed());
  REQUIRE(b.injecting());
  REQUIRE(b.thought_tokens() == 12288);
  REQUIRE(std::strcmp(b.close_reason(), "hard_limit") == 0);
  REQUIRE(b.pending_close_tokens() == 2);
  REQUIRE(b.pending_close_token(0) == 128822);
  REQUIRE(b.pending_close_token(1) == 271);

  // Forced close tokens (matching drafts do not cut, mismatching do).
  auto d1 = b.apply(128822);
  REQUIRE(!d1.cut);
  REQUIRE(d1.token == 128822);
  auto d2 = b.apply(777);
  REQUIRE(d2.cut);
  REQUIRE(d2.token == 271);
  REQUIRE(!b.injecting());
  REQUIRE(b.settled());

  // Scaled budget=64 -> reserve=32 -> cuts after 32 thinking tokens.
  BudgetHook h64 = make_hook(reply_reserve_within(4096, 64), 0, false);
  ThinkingBudget b64(&h64, 64);
  for (int i = 0; i < 32; ++i) {
    auto d = b64.apply(2000 + i);
    REQUIRE(!d.cut);
  }
  auto dc = b64.apply(2999);
  REQUIRE(dc.cut);
  REQUIRE(dc.token == 201);
  REQUIRE(b64.thought_tokens() == 32);
  REQUIRE(std::strcmp(b64.close_reason(), "hard_limit") == 0);
  std::printf("PASS: test_hard_limit\n");
}

// Scenario 3: 64-tok repeat loop (repeats=3) force-closes.
void test_loop_repeat() {
  BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/3, /*freeze_enabled=*/true);
  ThinkingBudget b(&h, 16384);
  for (int rep = 0; rep < 2; ++rep) {
    for (int i = 0; i < 64; ++i) {
      auto d = b.apply(5000 + i);
      REQUIRE(!d.cut);
      REQUIRE(!b.force_closed());
    }
  }
  bool fired = false;
  for (int i = 0; i < 64; ++i) {
    auto d = b.apply(5000 + i);
    if (i < 63) {
      REQUIRE(!d.cut);
    } else {
      REQUIRE(d.cut);
      REQUIRE(d.token == 201);
      fired = true;
    }
  }
  REQUIRE(fired);
  REQUIRE(b.force_closed());
  REQUIRE(std::strcmp(b.close_reason(), "loop_repeat") == 0);
  auto d1 = b.apply(128822);
  auto d2 = b.apply(271);
  REQUIRE(d1.token == 128822 && d2.token == 271);
  REQUIRE(b.settled());
  std::printf("PASS: test_loop_repeat\n");
}

// Scenario 4: Executive-freeze churn triggers "freeze_churn", while varied code with newlines (>60 distinct IDs) does NOT.
void test_executive_freeze_breaker() {
  // Positive case: 512 normal varied tokens + 256 low-diversity (Go/Now/Execute/Enough + 271 newline churn).
  {
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/0, /*freeze_enabled=*/true);
    ThinkingBudget b(&h, 16384);
    for (int i = 0; i < 512; ++i) {
      auto d = b.apply(10000 + i);
      REQUIRE(!d.cut);
      REQUIRE(!b.force_closed());
    }
    const int32_t churn_words[4] = {41001, 41002, 41003, 41004};  // Go, Now, Execute, Enough
    bool fired = false;
    for (int i = 0; i < 256; ++i) {
      const int32_t tok = (i % 3 == 2) ? 271 : churn_words[i % 4];
      auto d = b.apply(tok);
      if (d.cut) {
        REQUIRE(d.token == 201);
        fired = true;
        break;
      }
    }
    REQUIRE(fired);
    REQUIRE(b.force_closed());
    REQUIRE(b.freeze_triggered());
    REQUIRE(std::strcmp(b.close_reason(), "freeze_churn") == 0);
    REQUIRE(b.apply(128822).token == 128822);
    REQUIRE(b.apply(271).token == 271);
    REQUIRE(b.settled());
  }

  // Negative case: 512 normal tokens + 256 varied Python/C++ code tokens with >=64 newlines and >60 distinct IDs.
  {
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/0, /*freeze_enabled=*/true);
    ThinkingBudget b(&h, 16384);
    for (int i = 0; i < 512; ++i) {
      auto d = b.apply(10000 + i);
      REQUIRE(!d.cut);
    }
    for (int i = 0; i < 256; ++i) {
      const int32_t tok = (i % 3 == 2) ? 201 : (20000 + (i % 80));
      auto d = b.apply(tok);
      REQUIRE(!d.cut);
      REQUIRE(!b.force_closed());
      REQUIRE(!b.freeze_triggered());
    }
  }
  std::printf("PASS: test_executive_freeze_breaker\n");
}

// Scenario 5: Prefix-cache encode_chat invariance + server request parsing precedence.
void test_suppress_final_think_and_prefix_invariance() {
  // 5a. Server request parsing precedence.
  {
    const std::string body_ctk_none = R"({
      "model":"deepseek",
      "messages":[{"role":"user","content":"hi"}],
      "reasoning_effort":"none",
      "chat_template_kwargs":{"enable_thinking":true}
    })";
    CompletionRequest req1;
    REQUIRE(parse_completion_request(body_ctk_none, true, &req1));
    REQUIRE(req1.thinking_mode == "thinking");
    REQUIRE(req1.suppress_final_think == true);

    const std::string body_plain_none = R"({
      "model":"deepseek",
      "messages":[{"role":"user","content":"hi"}],
      "reasoning_effort":"off"
    })";
    CompletionRequest req2;
    REQUIRE(parse_completion_request(body_plain_none, true, &req2));
    REQUIRE(req2.thinking_mode == "chat");
    REQUIRE(req2.suppress_final_think == false);

    const std::string body_explicit = R"({
      "model":"deepseek",
      "messages":[{"role":"user","content":"hi"}],
      "thinking_mode":"thinking",
      "reasoning_effort":"0",
      "chat_template_kwargs":{"enable_thinking":true}
    })";
    CompletionRequest req3;
    REQUIRE(parse_completion_request(body_explicit, true, &req3));
    REQUIRE(req3.thinking_mode == "thinking");
    REQUIRE(req3.suppress_final_think == false);
  }

  // 5b. Build a minimal tokenizer.json in /tmp to verify exact token IDs end-to-end.
  char tmpl[] = "/tmp/aff_tb_tok_XXXXXX";
  int fd = ::mkstemp(tmpl);
  REQUIRE(fd >= 0);
  ::close(fd);
  const std::string tok_path(tmpl);
  {
    FILE* f = std::fopen(tok_path.c_str(), "wb");
    REQUIRE(f != nullptr);
    std::string j = R"({"model":{"vocab":{)";
    uint32_t next_id = 10;
    for (int ch = 33; ch <= 126; ++ch) {
      if (ch == '"' || ch == '\\') continue;
      char s[2] = {(char)ch, 0};
      j += "\"" + std::string(s) + "\":" + std::to_string(next_id++) + ",";
    }
    j += R"("\"":198,"\\":199,"\u0120":200,"\u010a":201,"\u010a\u010a":271})";
    j += R"(,"merges":["\u010a \u010a"]},)";
    j += R"("added_tokens":[)";
    j += R"({"id":0,"content":"<｜begin▁of▁sentence｜>"},)";
    j += R"({"id":1,"content":"<｜end▁of▁sentence｜>"},)";
    j += R"({"id":128803,"content":"<｜User｜>"},)";
    j += R"({"id":128804,"content":"<｜Assistant｜>"},)";
    j += R"({"id":128805,"content":"<｜System｜>"},)";
    j += R"({"id":128821,"content":"<think>"},)";
    j += R"({"id":128822,"content":"</think>"})";
    j += R"(]})";
    std::fwrite(j.data(), 1, j.size(), f);
    std::fclose(f);
  }

  Tokenizer tok;
  std::string err;
  REQUIRE(tok.load(tok_path, &err));
  std::remove(tok_path.c_str());

  REQUIRE((tok.encode("</think>", false) == std::vector<uint32_t>{128822}));
  REQUIRE((tok.encode("\n</think>\n\n", false) == std::vector<uint32_t>{201, 128822, 271}));

  std::vector<ChatMsg> msgs;
  {
    ChatMsg m;
    m.role = "system";
    m.content = "You are concise.";
    msgs.push_back(m);
  }
  {
    ChatMsg m;
    m.role = "user";
    m.content = "Compute 2+2.";
    msgs.push_back(m);
  }
  {
    ChatMsg m;
    m.role = "assistant";
    m.reasoning_content = "2 plus 2 equals 4.";
    m.content = "4";
    msgs.push_back(m);
  }
  {
    ChatMsg m;
    m.role = "user";
    m.content = "Now compute 3+3.";
    msgs.push_back(m);
  }

  EncodeOpts eo_think;
  eo_think.v41 = true;
  eo_think.thinking_mode = ThinkingMode::Thinking;
  eo_think.effort_budget = 75;
  eo_think.drop_thinking = false;
  eo_think.suppress_final_think = false;

  EncodeOpts eo_sup = eo_think;
  eo_sup.suppress_final_think = true;

  const std::string p_think = encode_messages(msgs, eo_think);
  const std::string p_sup = encode_messages(msgs, eo_sup);

  REQUIRE(p_sup.find("Reasoning Effort: 75") != std::string::npos);
  REQUIRE(p_sup.find("2 plus 2 equals 4.</think>4") != std::string::npos);

  const std::vector<uint32_t> ids_think = tok.encode(p_think, false);
  const std::vector<uint32_t> ids_sup = tok.encode(p_sup, false);

  REQUIRE(ids_think.size() == ids_sup.size());
  REQUIRE(ids_think.size() > 10);
  for (size_t i = 0; i + 1 < ids_think.size(); ++i) {
    REQUIRE(ids_think[i] == ids_sup[i]);
  }
  REQUIRE(ids_think.back() == 128821);
  REQUIRE(ids_sup.back() == 128822);

  std::vector<ChatMsg> non_gen = msgs;
  {
    ChatMsg m;
    m.role = "assistant";
    m.reasoning_content = "3 plus 3 is 6.";
    m.content = "6";
    non_gen.push_back(m);
  }
  REQUIRE(encode_messages(non_gen, eo_think) == encode_messages(non_gen, eo_sup));

  std::printf("PASS: test_suppress_final_think_and_prefix_invariance\n");
}

void test_full_vocab_freeze_short_loop_low_novelty_and_clean_trace() {
  // 1) Executive-freeze spiral using merged ".\n\n" token (990) & DRY-varied wording (~42 distinct tokens)
  {
    std::vector<int32_t> sorted_nl = {201, 271, 990, 1500};
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/3, /*freeze_enabled=*/true);
    h.freeze_distinct_max = 56;
    h.freeze_nl_sorted = &sorted_nl;
    h.short_loop_span = 24;
    h.short_loop_repeats = 4;
    h.short_loop_window = 1024;
    h.novelty_window = 512;
    h.novelty_min_tokens = 1024;
    h.novelty_min_ratio = 0.28f;

    ThinkingBudget b(&h, 16384);
    for (int i = 0; i < 350; ++i) {
      auto d = b.apply(10000 + i);
      REQUIRE(!d.cut);
    }
    // 41 distinct word tokens + merged ".\n\n" token 990 = 42 distinct tokens (<= 56), >= 64 nl per 256.
    // Perturb cycle periodically so 24-tok short_loop does not trigger before freeze_churn.
    bool fired = false;
    for (int i = 0; i < 340; ++i) {
      const int32_t tok = (i % 3 == 2) ? 990 : (40000 + ((i * 7 + (i / 19)) % 41));
      auto d = b.apply(tok);
      if (d.cut) {
        fired = true;
        break;
      }
    }
    REQUIRE(fired);
    REQUIRE(b.force_closed());
    REQUIRE(b.thought_tokens() < 700);
    REQUIRE(std::strcmp(b.close_reason(), "freeze_churn") == 0);
  }

  // 2) Short-loop (span=24, repeats=4, window=1024) triggers early on 24-tok repeat.
  {
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/3, /*freeze_enabled=*/true);
    h.freeze_distinct_max = 56;
    h.short_loop_span = 24;
    h.short_loop_repeats = 4;
    h.short_loop_window = 1024;
    h.novelty_window = 512;
    h.novelty_min_tokens = 1024;
    h.novelty_min_ratio = 0.28f;

    ThinkingBudget b(&h, 16384);
    for (int i = 0; i < 50; ++i) REQUIRE(!b.apply(1000 + i).cut);
    bool fired = false;
    for (int rep = 0; rep < 4 && !fired; ++rep) {
      for (int j = 0; j < 24; ++j) {
        auto d = b.apply(30000 + j);
        if (d.cut) {
          fired = true;
          break;
        }
      }
    }
    REQUIRE(fired);
    REQUIRE(b.short_loop_triggered());
    REQUIRE(std::strcmp(b.close_reason(), "short_loop") == 0);
  }

  // 3) Bigram low-novelty spiral with DRY perturbations (no newlines, period > 1024 -> no short_loop).
  {
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/3, /*freeze_enabled=*/true);
    h.freeze_distinct_max = 56;
    h.short_loop_span = 24;
    h.short_loop_repeats = 4;
    h.short_loop_window = 1024;
    h.novelty_window = 512;
    h.novelty_min_tokens = 1024;
    h.novelty_min_ratio = 0.28f;

    ThinkingBudget b(&h, 16384);
    bool fired = false;
    for (int t = 0; t < 1500; ++t) {
      const int32_t tok = (t % 17 == 0) ? (7100 + ((t / 17) % 13)) : (7000 + (t % 12));
      auto d = b.apply(tok);
      if (d.cut) {
        fired = true;
        break;
      }
    }
    REQUIRE(fired);
    REQUIRE(b.novelty_triggered());
    REQUIRE(std::strcmp(b.close_reason(), "low_novelty") == 0);
  }

  // 4) Normal diverse math/code trace (2,000+ tokens) triggers ZERO false positives across all breakers.
  {
    std::vector<int32_t> sorted_nl = {201, 271, 990};
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/3, /*freeze_enabled=*/true);
    h.freeze_distinct_max = 56;
    h.freeze_nl_sorted = &sorted_nl;
    h.short_loop_span = 24;
    h.short_loop_repeats = 4;
    h.short_loop_window = 1024;
    h.novelty_window = 512;
    h.novelty_min_tokens = 1024;
    h.novelty_min_ratio = 0.28f;

    ThinkingBudget b(&h, 16384);
    for (int t = 0; t < 2400; ++t) {
      const int32_t tok = (t % 20 == 19) ? 201 : (20000 + ((t * 131 + (t / 7) * 17) % 600));
      auto d = b.apply(tok);
      REQUIRE(!d.cut);
      REQUIRE(!b.force_closed());
    }
    auto end_dec = b.apply(128822);
    REQUIRE(!end_dec.cut);
    REQUIRE(b.naturally_closed());
    REQUIRE(!b.force_closed());
  }

  std::printf("PASS: test_full_vocab_freeze_short_loop_low_novelty_and_clean_trace\n");
}

// Scenario 7: Short mantra permutations (20-tok Let me execute/call/do/write/go) trigger
// short_loop (span=16, repeats=3) or short_low_novelty (window=128, min_tokens=160, min_ratio=0.20),
// while normal diverse reasoning over 2400 tokens stays clean.
void test_short_mantra_loop_and_short_novelty() {
  // 1) Exact 16-token span repeated 3x triggers short_loop.
  {
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/3, /*freeze_enabled=*/true);
    h.freeze_distinct_max = 56;
    h.short_loop_span = 16;
    h.short_loop_repeats = 3;
    h.short_loop_window = 1024;
    h.short_novelty_window = 128;
    h.short_novelty_min_tokens = 160;
    h.short_novelty_min_ratio = 0.20f;

    ThinkingBudget b(&h, 16384);
    for (int i = 0; i < 40; ++i) REQUIRE(!b.apply(1000 + i).cut);
    bool fired = false;
    for (int rep = 0; rep < 3 && !fired; ++rep) {
      for (int j = 0; j < 16; ++j) {
        if (b.apply(25000 + j).cut) { fired = true; break; }
      }
    }
    REQUIRE(fired);
    REQUIRE(b.short_loop_triggered());
    REQUIRE(std::strcmp(b.close_reason(), "short_loop") == 0);
  }

  // 2) Varying 20-token mantra permutations (~8-12 tokens, low bigram novelty) triggers short_low_novelty around ~160 tokens.
  {
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/3, /*freeze_enabled=*/true);
    h.freeze_distinct_max = 56;
    h.short_loop_span = 16;
    h.short_loop_repeats = 3;
    h.short_loop_window = 1024;
    h.short_novelty_window = 128;
    h.short_novelty_min_tokens = 160;
    h.short_novelty_min_ratio = 0.20f;

    const int32_t verbs[5] = {8001, 8002, 8003, 8004, 8005}; // execute, call, do, write, go
    ThinkingBudget b(&h, 16384);
    for (int i = 0; i < 32; ++i) REQUIRE(!b.apply(12000 + i).cut);
    bool fired = false;
    int step = 0;
    while (!fired && step < 260) {
      const int j = step / 4;
      const int v = verbs[(j * 3 + (j / 5) + (j / 7) * 2 + (j * j) / 11) % 5];
      const int32_t phrase[4] = {9001, 9002, v, 9003}; // "\n\nLet me <verb>."
      for (int k = 0; k < 4; ++k) {
        if (b.apply(phrase[k]).cut) { fired = true; break; }
        ++step;
      }
    }
    REQUIRE(fired);
    REQUIRE(b.short_novelty_triggered());
    REQUIRE(b.thought_tokens() >= 160 && b.thought_tokens() < 240);
    REQUIRE(std::strcmp(b.close_reason(), "short_low_novelty") == 0);
  }

  // 3) Diverse reasoning over 2400 tokens triggers ZERO false positives.
  {
    std::vector<int32_t> sorted_nl = {201, 271, 990};
    BudgetHook h = make_hook(reply_reserve_within(4096, 16384), /*loop_repeats=*/3, /*freeze_enabled=*/true);
    h.freeze_distinct_max = 56;
    h.freeze_nl_sorted = &sorted_nl;
    h.short_loop_span = 16;
    h.short_loop_repeats = 3;
    h.short_loop_window = 1024;
    h.novelty_window = 512;
    h.novelty_min_tokens = 1024;
    h.novelty_min_ratio = 0.28f;
    h.short_novelty_window = 128;
    h.short_novelty_min_tokens = 160;
    h.short_novelty_min_ratio = 0.20f;

    ThinkingBudget b(&h, 16384);
    for (int t = 0; t < 2400; ++t) {
      const int32_t tok = (t % 20 == 19) ? 201 : (20000 + ((t * 131 + (t / 7) * 17) % 600));
      auto d = b.apply(tok);
      REQUIRE(!d.cut);
      REQUIRE(!b.force_closed());
    }
    REQUIRE(!b.apply(128822).cut);
    REQUIRE(b.naturally_closed());
  }

  std::printf("PASS: test_short_mantra_loop_and_short_novelty\n");
}

void load_synthetic_tokenizer(Tokenizer* tok) {
  char tmpl[] = "/tmp/aff_tb_ckpt_tok_XXXXXX";
  int fd = ::mkstemp(tmpl);
  REQUIRE(fd >= 0);
  ::close(fd);
  const std::string tok_path(tmpl);
  {
    FILE* f = std::fopen(tok_path.c_str(), "wb");
    REQUIRE(f != nullptr);
    std::string j = R"({"model":{"vocab":{)";
    uint32_t next_id = 10;
    for (int ch = 33; ch <= 126; ++ch) {
      if (ch == '"' || ch == '\\') continue;
      char s[2] = {(char)ch, 0};
      j += "\"" + std::string(s) + "\":" + std::to_string(next_id++) + ",";
    }
    j += R"("\"":198,"\\":199,"\u0120":200,"\u010a":201,"\u010a\u010a":271,".\u010a":603})";
    j += R"(,"merges":["\u010a \u010a",". \u010a"]},)";
    j += R"("added_tokens":[)";
    j += R"({"id":0,"content":"<｜begin▁of▁sentence｜>"},)";
    j += R"({"id":1,"content":"<｜end▁of▁sentence｜>"},)";
    j += R"({"id":128803,"content":"<｜User｜>"},)";
    j += R"({"id":128804,"content":"<｜Assistant｜>"},)";
    j += R"({"id":128805,"content":"<｜System｜>"},)";
    j += R"({"id":128821,"content":"<think>"},)";
    j += R"({"id":128822,"content":"</think>"},)";
    j += R"({"id":128825,"content":"｜DSML｜"})";
    j += R"(]})";
    std::fwrite(j.data(), 1, j.size(), f);
    std::fclose(f);
  }

  std::string err;
  REQUIRE(tok->load(tok_path, &err));
  std::remove(tok_path.c_str());
}

void test_forced_close_prefix_cache_bpe_invariance() {
  Tokenizer tok;
  load_synthetic_tokenizer(&tok);

  // (a) Forced-close sequence starts directly with </think> (128822), followed by \n\n (271).
  const std::vector<uint32_t> close_ids = tok.encode(std::string(kThinkEnd) + "\n\n", false);
  REQUIRE((close_ids == std::vector<uint32_t>{128822, 271}));

  // (b) ThinkingBudget cuts on hard_limit with 128822, queues 271, and settles after 271.
  BudgetHook h;
  for (uint32_t id : close_ids) h.close_token_ids.push_back((int32_t)id);
  h.marker_token_ids = {128822};
  h.hard_limit_remaining = 4;
  ThinkingBudget b(&h, 12);
  for (int i = 0; i < 8; ++i) {
    auto d = b.apply(100 + i);
    REQUIRE(!d.cut);
    REQUIRE(!b.force_closed());
  }
  auto d_cut = b.apply(999);
  REQUIRE(d_cut.cut);
  REQUIRE(d_cut.token == 128822);
  REQUIRE(b.force_closed());
  REQUIRE(b.injecting());
  REQUIRE(b.pending_close_tokens() == 1);
  REQUIRE(b.pending_close_token(0) == 271);
  auto d_tail = b.apply(271);
  REQUIRE(!d_tail.cut);
  REQUIRE(d_tail.token == 271);
  REQUIRE(!b.injecting());
  REQUIRE(b.settled());

  // (c) Turn-1 forced close -> parse_completion -> Turn-2 encode_messages keeps identical prefix
  //     tokens up to </think> without trailing '.' + '\n' BPE merge.
  ChatMsg sys_m;
  sys_m.role = "system";
  sys_m.content = "Check weather.";

  ChatMsg usr_m;
  usr_m.role = "user";
  usr_m.content = "Zurich weather?";
  usr_m.tools.push_back(ToolDef{
      R"({"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"location":{"type":"string"}}}})"});

  EncodeOpts eo;
  eo.v41 = true;
  eo.thinking_mode = ThinkingMode::Thinking;
  eo.effort_budget = 75;

  const std::string t1_prompt = encode_messages({sys_m, usr_m}, eo);
  std::vector<uint32_t> t1_toks = tok.encode(t1_prompt, false);
  const std::string t1_thought = "2 plus 2 equals 4.";
  const std::vector<uint32_t> thought_toks = tok.encode(t1_thought, false);
  t1_toks.insert(t1_toks.end(), thought_toks.begin(), thought_toks.end());
  const size_t ckpt_len = t1_toks.size();  // Pre-</think> checkpoint length.
  t1_toks.insert(t1_toks.end(), close_ids.begin(), close_ids.end());

  const std::string dsml =
      "<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"get_weather\">\n"
      "<｜DSML｜ parameter name=\"location\" string=\"true\">Zurich</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n"
      "</｜DSML｜ calls>";
  const ParsedMessage pm =
      parse_completion(t1_thought + "</think>\n\n" + dsml + kEosStr, ThinkingMode::Thinking);
  REQUIRE(pm.ok);
  REQUIRE(pm.reasoning_content == t1_thought);
  REQUIRE(pm.tool_calls.size() == 1);

  ChatMsg asst_m;
  asst_m.role = "assistant";
  asst_m.content = pm.content;
  asst_m.reasoning_content = pm.reasoning_content;
  asst_m.tool_calls = pm.tool_calls;

  ChatMsg tool_m;
  tool_m.role = "tool";
  tool_m.content = R"({"location":"Zurich"})";

  const std::string t2_prompt = encode_messages({sys_m, usr_m, asst_m, tool_m}, eo);
  const std::vector<uint32_t> t2_toks = tok.encode(t2_prompt, false);
  REQUIRE(t2_toks.size() > ckpt_len + 2);
  for (size_t i = 0; i < ckpt_len; ++i) {
    REQUIRE(t2_toks[i] == t1_toks[i]);
  }
  REQUIRE(t2_toks[ckpt_len] == 128822);
  std::printf("PASS: test_forced_close_prefix_cache_bpe_invariance\n");
}

void test_unframed_thinking_fallback_prefix_invariance() {
  Tokenizer tok;
  load_synthetic_tokenizer(&tok);
  const std::vector<uint32_t> close_ids = tok.encode(std::string(kThinkEnd) + "\n\n", false);
  REQUIRE((close_ids == std::vector<uint32_t>{128822, 271}));

  ChatMsg sys_m;
  sys_m.role = "system";
  sys_m.content = "Check weather.";

  ChatMsg usr_m;
  usr_m.role = "user";
  usr_m.content = "Zurich weather?";
  usr_m.tools.push_back(ToolDef{
      R"({"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"location":{"type":"string"}}}})"});

  EncodeOpts eo;
  eo.v41 = true;
  eo.thinking_mode = ThinkingMode::Thinking;
  eo.effort_budget = 75;

  const std::string t1_prompt = encode_messages({sys_m, usr_m}, eo);
  std::vector<uint32_t> t1_toks = tok.encode(t1_prompt, false);
  const std::string t1_thought = "Analyze Zurich alpine microclimate.";
  const std::vector<uint32_t> thought_toks = tok.encode(t1_thought, false);
  t1_toks.insert(t1_toks.end(), thought_toks.begin(), thought_toks.end());
  const size_t ckpt_len = t1_toks.size();
  t1_toks.insert(t1_toks.end(), close_ids.begin(), close_ids.end());

  const std::string trunc_dsml =
      "<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"get_weather\">\n"
      "<｜DSML｜ parameter name=\"location\" string=\"true\">Zurich";
  const std::string raw = t1_thought + "</think>\n\n" + trunc_dsml;
  const ParsedMessage pm = parse_completion(raw + kEosStr, ThinkingMode::Thinking);
  REQUIRE(!pm.ok);

  ChatMsg asst_m;
  asst_m.role = "assistant";
  split_thinking_fallback(raw, ThinkingMode::Thinking, &asst_m.reasoning_content, &asst_m.content);
  REQUIRE(asst_m.reasoning_content == t1_thought);
  REQUIRE(asst_m.content.rfind("\n\n<｜DSML｜ calls>", 0) == 0);
  REQUIRE(asst_m.content.find(kThinkEnd) == std::string::npos);

  ChatMsg tool_m;
  tool_m.role = "tool";
  tool_m.content = R"({"location":"Zurich"})";

  const std::string t2_prompt = encode_messages({sys_m, usr_m, asst_m, tool_m}, eo);
  const std::vector<uint32_t> t2_toks = tok.encode(t2_prompt, false);
  REQUIRE(t2_toks.size() > ckpt_len + 2);
  for (size_t i = 0; i <= ckpt_len; ++i) {
    REQUIRE(t2_toks[i] == t1_toks[i]);
  }
  REQUIRE(t2_toks[ckpt_len] == 128822);

  // Chat mode and unclosed thinking text both fall back cleanly to raw content.
  std::string chat_r = "stale", chat_c;
  split_thinking_fallback(raw, ThinkingMode::Chat, &chat_r, &chat_c);
  REQUIRE(chat_r.empty());
  REQUIRE(chat_c == raw);

  std::string noclose_r = "stale", noclose_c;
  split_thinking_fallback("plain thought without tag", ThinkingMode::Thinking, &noclose_r, &noclose_c);
  REQUIRE(noclose_r.empty());
  REQUIRE(noclose_c == "plain thought without tag");

  std::printf("PASS: test_unframed_thinking_fallback_prefix_invariance\n");
}

}  // namespace

int main() {
  test_natural_close();
  test_hard_limit();
  test_loop_repeat();
  test_executive_freeze_breaker();
  test_suppress_final_think_and_prefix_invariance();
  test_full_vocab_freeze_short_loop_low_novelty_and_clean_trace();
  test_short_mantra_loop_and_short_novelty();
  test_forced_close_prefix_cache_bpe_invariance();
  test_unframed_thinking_fallback_prefix_invariance();

#ifdef AFF_WITH_RUST
  // Differential parity: Rust aff-draft ThinkingBudget vs C++ ThinkingBudget across scenarios.
  {
    REQUIRE(aff_rust_think_reply_reserve_within(4096, 16384) == reply_reserve_within(4096, 16384));
    REQUIRE(aff_rust_think_reply_reserve_within(4096, 64) == reply_reserve_within(4096, 64));

    auto run_lockstep = [](const BudgetHook& h, int n_gen, const std::vector<int32_t>& stream) {
      const auto* nl_vec = (h.freeze_nl_sorted && !h.freeze_nl_sorted->empty())
                               ? h.freeze_nl_sorted
                               : &h.freeze_nl_token_ids;
      AffBudgetHookC ch{
          h.close_token_ids.data(), h.close_token_ids.size(),
          h.marker_token_ids.data(), h.marker_token_ids.size(),
          h.hard_limit_remaining, h.loop_span, h.loop_repeats,
          h.freeze_enabled, h.freeze_min_tokens, h.freeze_window,
          h.freeze_nl_thresh, h.freeze_distinct_max,
          nl_vec->data(), nl_vec->size(),
          (h.freeze_nl_sorted && !h.freeze_nl_sorted->empty()),
          h.short_loop_span, h.short_loop_repeats, h.short_loop_window,
          h.novelty_window, h.novelty_min_tokens, h.novelty_min_ratio,
          h.short_novelty_window, h.short_novelty_min_tokens, h.short_novelty_min_ratio,
      };
      ThinkingBudget cpp(&h, n_gen);
      AffRustThink* rust = aff_rust_think_new(&ch, n_gen);
      for (int32_t tok : stream) {
        auto dc = cpp.apply(tok);
        auto dr = aff_rust_think_apply(rust, tok);
        REQUIRE(dc.token == dr.token);
        REQUIRE(dc.cut == dr.cut);
        REQUIRE(cpp.remaining() == aff_rust_think_remaining(rust));
        REQUIRE(cpp.thought_tokens() == aff_rust_think_thought_tokens(rust));
        REQUIRE(cpp.naturally_closed() == aff_rust_think_naturally_closed(rust));
        REQUIRE(cpp.forced_close() == aff_rust_think_forced_close(rust));
        REQUIRE(cpp.freeze_triggered() == aff_rust_think_freeze_triggered(rust));
        REQUIRE(cpp.short_loop_triggered() == aff_rust_think_short_loop_triggered(rust));
        REQUIRE(cpp.novelty_triggered() == aff_rust_think_novelty_triggered(rust));
        REQUIRE(cpp.short_novelty_triggered() == aff_rust_think_short_novelty_triggered(rust));
        REQUIRE(cpp.injecting() == aff_rust_think_injecting(rust));
        REQUIRE(cpp.settled() == aff_rust_think_settled(rust));
        REQUIRE(std::strcmp(cpp.close_reason(), aff_rust_think_close_reason(rust)) == 0);
      }
      aff_rust_think_free(rust);
    };

    // (a) Natural close
    {
      BudgetHook h = make_hook(4096, 3, true);
      std::vector<int32_t> s;
      for (int i = 0; i < 100; ++i) s.push_back(1000 + i);
      s.push_back(128822);
      s.push_back(5555);
      run_lockstep(h, 16384, s);
    }
    // (b) Hard limit
    {
      BudgetHook h = make_hook(32, 0, false);
      std::vector<int32_t> s;
      for (int i = 0; i < 32; ++i) s.push_back(2000 + i);
      s.push_back(2999);
      s.push_back(128822);
      s.push_back(777);
      run_lockstep(h, 64, s);
    }
    // (c) Loop repeat
    {
      BudgetHook h = make_hook(4096, 3, true);
      std::vector<int32_t> s;
      for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 64; ++i) s.push_back(5000 + i);
      s.push_back(128822);
      s.push_back(271);
      run_lockstep(h, 16384, s);
    }
    // (d) Freeze + short_loop + low_novelty + short_low_novelty
    {
      BudgetHook h = make_hook(4096, 3, true);
      h.freeze_distinct_max = 56;
      h.short_loop_span = 16;
      h.short_loop_repeats = 3;
      h.short_loop_window = 1024;
      h.short_novelty_window = 128;
      h.short_novelty_min_tokens = 160;
      h.short_novelty_min_ratio = 0.20f;
      const int32_t verbs[5] = {8001, 8002, 8003, 8004, 8005};
      std::vector<int32_t> s;
      for (int i = 0; i < 32; ++i) s.push_back(12000 + i);
      for (int j = 0; j < 70; ++j) {
        int32_t v = verbs[(j * 3 + (j / 5) + (j / 7) * 2 + (j * j) / 11) % 5];
        s.push_back(9001); s.push_back(9002); s.push_back(v); s.push_back(9003);
      }
      run_lockstep(h, 16384, s);
    }
  }
#endif

  std::printf("ALL thinking_budget tests passed\n");
  return 0;
}

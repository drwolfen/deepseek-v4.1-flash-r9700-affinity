#include "server/server.h"
#include "engine/chat_encode.h"
#include "engine/cpu_dispatch.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef AFF_WITH_RUST
extern "C" {
void aff_rust_bytes_free(uint8_t* ptr, size_t len);
bool aff_rust_server_dechunk_http_body(const uint8_t* in_ptr, size_t in_len, uint8_t** out_ptr,
                                       size_t* out_len);
size_t aff_rust_server_utf8_safe_end(const uint8_t* ptr, size_t len, size_t limit);
uint8_t* aff_rust_server_sanitize_utf8(const uint8_t* ptr, size_t len, size_t* out_len);
uint8_t* aff_rust_server_json_escape(const uint8_t* ptr, size_t len, size_t* out_len);
bool aff_rust_server_fd_alive(int fd);
uint8_t* aff_rust_server_make_sse_keepalive_chunk(const uint8_t* env_ptr, size_t env_len,
                                                  const uint8_t* obj_ptr, size_t obj_len,
                                                  const uint8_t* model_ptr, size_t model_len,
                                                  bool is_chat, size_t* out_len);
void* aff_rust_server_parse_completion_request(const uint8_t* body_ptr, size_t body_len, bool chat);
void aff_rust_server_req_free(void* r);
bool aff_rust_server_req_stream(const void* r);
size_t aff_rust_server_req_messages_len(const void* r);
size_t aff_rust_server_req_tools_len(const void* r);
const uint8_t* aff_rust_server_req_message_content(const void* r, size_t idx, size_t* out_len);

struct AffRustVramStatus {
  bool enabled;
  int64_t reserve_mib;
  int32_t device;
  uint64_t expert_slots;
  uint64_t expert_slots_full;
  uint64_t expert_cache_mib;
  uint64_t expert_cache_full_mib;
  uint64_t vram_free_mib;
  uint64_t vram_free_on_device_mib;
  const aff::VramElasticDeviceStatus* per_device;
  size_t per_device_len;
  const uint8_t* note_ptr;
  size_t note_len;
};
struct AffRustToolCall {
  const uint8_t* id_ptr;
  size_t id_len;
  const uint8_t* name_ptr;
  size_t name_len;
  const uint8_t* args_ptr;
  size_t args_len;
  const uint8_t* ns_ptr;
  size_t ns_len;
};
struct AffRustGenResult {
  const uint8_t* content_ptr;
  size_t content_len;
  const uint8_t* reasoning_ptr;
  size_t reasoning_len;
  const uint8_t* finish_reason_ptr;
  size_t finish_reason_len;
  const uint8_t* error_ptr;
  size_t error_len;
  const AffRustToolCall* tool_calls;
  size_t tool_calls_len;
  uint32_t prompt_tokens;
  uint32_t completion_tokens;
  uint32_t cached_tokens;
  uint32_t reasoning_tokens;
  void (*post_send_cb)(void*);
  void* post_send_ctx;
  void (*cleanup_cb)(void*);
  void* cleanup_ctx;
};
typedef bool (*AffRustTokenSinkFn)(void* sink_ctx, const uint8_t* piece_ptr, size_t piece_len,
                                   uint8_t chan, bool done);
typedef void (*AffRustServerGenFn)(void* ctx, const void* req, AffRustTokenSinkFn sink,
                                   void* sink_ctx, uint32_t slot, AffRustGenResult* out);
struct AffRustServerCallbacks {
  void* cb_ctx;
  uint32_t vram_wait_ms;
  bool (*preflight_cb)(void* ctx, const void* req, char* err_buf, size_t err_cap);
  bool (*resize_vram_cb)(void* ctx, int64_t reserve_mib, int32_t device, AffRustVramStatus* out,
                         char* err_buf, size_t err_cap);
  void (*get_vram_elastic_status_cb)(void* ctx, AffRustVramStatus* out);
};
void* aff_rust_server_new();
void aff_rust_server_free(void* s);
void aff_rust_server_set_model_name(void* s, const uint8_t* name_ptr, size_t name_len);
void aff_rust_server_set_slots(void* s, uint32_t n_slots);
void aff_rust_server_set_callbacks(void* s, const AffRustServerCallbacks* cbs);
bool aff_rust_server_start(void* s, const char* host, uint16_t port, AffRustServerGenFn gen_cb,
                           void* gen_ctx, char* err_buf, size_t err_cap);
void aff_rust_server_stop(void* s);
uint16_t aff_rust_server_port(const void* s);
}
#endif

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      std::abort();                                                               \
    }                                                                             \
  } while (0)

namespace {

int connect_loopback(uint16_t port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  CHECK(::connect(fd, (sockaddr*)&a, sizeof(a)) == 0);
  return fd;
}

void write_all(int fd, const std::string& s) {
  size_t off = 0;
  while (off < s.size()) {
    ssize_t w = ::send(fd, s.data() + off, s.size() - off, 0);
    CHECK(w > 0);
    off += (size_t)w;
  }
}

std::string read_until_eof(int fd) {
  std::string out;
  char buf[4096];
  for (;;) {
    ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
    if (r <= 0) break;
    out.append(buf, (size_t)r);
  }
  return out;
}

std::string make_chunked(const std::string& body, size_t split_at) {
  std::string out;
  auto emit_chunk = [&](const std::string& piece) {
    if (piece.empty()) return;
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%zx\r\n", piece.size());
    out += hex;
    out += piece;
    out += "\r\n";
  };
  if (split_at > 0 && split_at < body.size()) {
    emit_chunk(body.substr(0, split_at));
    emit_chunk(body.substr(split_at));
  } else {
    emit_chunk(body);
  }
  out += "0\r\n\r\n";
  return out;
}

void test_messages_inside_tools_and_json_validation() {
  // "messages" inside a tool schema parameter must NOT hijack top-level "messages" lookup!
  const std::string body = R"({
    "model": "DeepSeek-V4.1-Flash",
    "temperature": 0.7,
    "stream": true,
    "tools": [{
      "type": "function",
      "function": {
        "name": "send_batch",
        "parameters": {
          "type": "object",
          "properties": {
            "messages": {"type": "array", "description": "nested messages field"}
          }
        }
      }
    }],
    "messages": [
      {"role": "system", "content": "Be concise."},
      {"role": "user", "content": "Real user prompt"}
    ]
  })";
  aff::CompletionRequest req;
  CHECK(aff::parse_completion_request(body, true, &req));
  CHECK(req.stream == true);
  CHECK(req.tools.size() == 1);
  CHECK(req.messages.size() == 2);
  CHECK(req.messages[0].role == "system");
  CHECK(req.messages[1].role == "user");
  CHECK(req.messages[1].content == "Real user prompt");

  // Truncated / malformed JSON must fail parse_completion_request
  CHECK(!aff::parse_completion_request(R"({"messages":[{"role":"user","content":"hi"}] )", true, &req));
  CHECK(!aff::parse_completion_request("not json", true, &req));
  CHECK(!aff::parse_completion_request(R"({"model":"x"})", true, &req));

  std::printf("PASS: test_messages_inside_tools_and_json_validation\n");
}

void test_chunked_with_embedded_zero_crlf() {
  const std::string payload =
      R"({"model":"m","messages":[{"role":"user","content":"line1)" "\r\n0\r\n" R"(line2"}]})";
  const std::string chunked = make_chunked(payload, payload.size() / 2);
  std::string decoded;
  CHECK(aff::dechunk_http_body(chunked, &decoded));
  CHECK(decoded == payload);

  // Incomplete chunked body returns false
  std::string partial;
  CHECK(!aff::dechunk_http_body(chunked.substr(0, chunked.size() - 5), &partial));

  std::printf("PASS: test_chunked_with_embedded_zero_crlf\n");
}

void test_sse_keepalive_and_fd_alive() {
  const std::string ka = aff::make_sse_keepalive_chunk(
      "\"id\":\"chatcmpl-1\",\"created\":12345,\"object\":\"",
      "chat.completion.chunk", "DeepSeek-V4.1-Flash", true);
  CHECK(ka ==
        "data: {\"id\":\"chatcmpl-1\",\"created\":12345,\"object\":\"chat.completion.chunk\","
        "\"model\":\"DeepSeek-V4.1-Flash\",\"choices\":[{\"index\":0,\"delta\":{}}]}\n\n");

  int sv[2] = {-1, -1};
  CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  CHECK(aff::fd_alive(sv[0]));
  ::close(sv[1]);
  CHECK(!aff::fd_alive(sv[0]));
  ::close(sv[0]);

  std::printf("PASS: test_sse_keepalive_and_fd_alive\n");
}

void test_server_http_preflight_chunked_and_content_length() {
  aff::Server srv;
  srv.set_model_name("DeepSeek-V4.1-Flash");
  srv.set_slots(1);
  aff::ServerContext ctx;
  ctx.preflight_check = [](const aff::CompletionRequest& r) -> std::string {
    if (r.n > 1) return "n > 1 not allowed";
    return {};
  };
  srv.set_context(ctx);

  std::string err;
  CHECK(srv.start("127.0.0.1", 0,
                  [](const aff::CompletionRequest& r, const aff::TokenSink&, aff::GenResult* res,
                     uint32_t) {
                    res->content = "echo:" + r.messages.back().content;
                    res->finish_reason = "stop";
                  },
                  &err));
  const uint16_t port = srv.port();

  // 1. Pre-flight HTTP 400 on invalid JSON even when stream=true (no 200 OK header!)
  {
    int fd = connect_loopback(port);
    const std::string bad = "{\"stream\":true,\"messages\":";
    const std::string http = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "Content-Length: " + std::to_string(bad.size()) + "\r\n\r\n" + bad;
    write_all(fd, http);
    const std::string resp = read_until_eof(fd);
    ::close(fd);
    CHECK(resp.rfind("HTTP/1.1 400 Bad Request", 0) == 0);
  }

  // 2. Pre-flight validator failure returns HTTP 400 even when stream=true
  {
    int fd = connect_loopback(port);
    const std::string body = R"({"stream":true,"n":3,"messages":[{"role":"user","content":"hi"}]})";
    const std::string http = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    write_all(fd, http);
    const std::string resp = read_until_eof(fd);
    ::close(fd);
    CHECK(resp.rfind("HTTP/1.1 400 Bad Request", 0) == 0);
    CHECK(resp.find("n > 1 not allowed") != std::string::npos);
  }

  // 3. X-Content-Length: 0 must NOT hijack real Content-Length
  {
    int fd = connect_loopback(port);
    const std::string body = R"({"messages":[{"role":"user","content":"header-match"}]})";
    const std::string http = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "X-Content-Length: 0\r\n"
                             "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    write_all(fd, http);
    const std::string resp = read_until_eof(fd);
    ::close(fd);
    CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0);
    CHECK(resp.find("echo:header-match") != std::string::npos);
  }

  // 4. Chunked HTTP request containing literal \r\n0\r\n inside chunk payload
  {
    int fd = connect_loopback(port);
    const std::string body =
        R"({"messages":[{"role":"user","content":"before\r\n0\r\nafter"}]})";
    // Also test literal raw \r\n0\r\n bytes inside chunk (using escaped or literal):
    const std::string raw_body =
        std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"before") +
        "\r\n0\r\n" + "after\"}]}";
    (void)body;
    const std::string chunked = make_chunked(raw_body, raw_body.size() / 2);
    const std::string http = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "Transfer-Encoding: chunked\r\n\r\n" + chunked;
    write_all(fd, http);
    const std::string resp = read_until_eof(fd);
    ::close(fd);
    CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0);
    CHECK(resp.find("after") != std::string::npos);
  }

  srv.stop();
  std::printf("PASS: test_server_http_preflight_chunked_and_content_length\n");
}

void test_server_fifo_and_disconnect_abort() {
  aff::Server srv;
  srv.set_model_name("DeepSeek-V4.1-Flash");
  srv.set_slots(1);

  std::mutex order_mu;
  std::vector<std::string> served_order;
  std::atomic<bool> req0_entered{false};
  std::atomic<bool> release_req0{false};
  std::atomic<bool> dead_client_ran{false};
  std::atomic<bool> nonstream_aborted{false};

  std::string err;
  CHECK(srv.start("127.0.0.1", 0,
                  [&](const aff::CompletionRequest& r, const aff::TokenSink& sink,
                      aff::GenResult* res, uint32_t) {
                    const std::string tag = r.messages.back().content;
                    if (tag == "dead-queued") {
                      dead_client_ran = true;
                      return;
                    }
                    if (tag == "req0") {
                      req0_entered = true;
                      while (!release_req0.load()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                      }
                    }
                    if (tag == "abort-nonstream") {
                      for (int i = 0; i < 100; ++i) {
                        if (!sink("", aff::Delta::Content, false)) {
                          nonstream_aborted = true;
                          return;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                      }
                    }
                    {
                      std::lock_guard<std::mutex> lk(order_mu);
                      served_order.push_back(tag);
                    }
                    res->content = tag;
                    res->finish_reason = "stop";
                  },
                  &err));
  const uint16_t port = srv.port();

  auto send_req = [&](const std::string& tag) -> int {
    int fd = connect_loopback(port);
    const std::string body = R"({"messages":[{"role":"user","content":")" + tag + R"("}]})";
    const std::string http = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    write_all(fd, http);
    return fd;
  };

  // Occupy slot 0 with req0
  int fd0 = send_req("req0");
  while (!req0_entered.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));

  // Queue req1, dead-queued, req2, req3 in order; sleep briefly between connects so
  // accept_thread_ preserves queue entry order deterministically.
  int fd1 = send_req("req1");
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  int fd_dead = send_req("dead-queued");
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  int fd2 = send_req("req2");
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  int fd3 = send_req("req3");
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  // Disconnect dead-queued while it is queued behind req0!
  ::close(fd_dead);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));

  // Release req0 -> req1, req2, req3 should run in strict FIFO order, and dead-queued must NOT run!
  release_req0 = true;

  CHECK(read_until_eof(fd0).find("\"req0\"") != std::string::npos);
  CHECK(read_until_eof(fd1).find("\"req1\"") != std::string::npos);
  CHECK(read_until_eof(fd2).find("\"req2\"") != std::string::npos);
  CHECK(read_until_eof(fd3).find("\"req3\"") != std::string::npos);
  ::close(fd0); ::close(fd1); ::close(fd2); ::close(fd3);

  CHECK(!dead_client_ran.load());
  {
    std::lock_guard<std::mutex> lk(order_mu);
    CHECK((served_order == std::vector<std::string>{"req0", "req1", "req2", "req3"}));
  }

  // Test non-streaming disconnect abort via fd_alive(fd)
  int fd_abort = send_req("abort-nonstream");
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  ::close(fd_abort);

  // Server::stop() must join the active abort-nonstream worker cleanly before returning
  srv.stop();
  CHECK(nonstream_aborted.load());

  std::printf("PASS: test_server_fifo_and_disconnect_abort\n");
}

void test_post_send_ordering_and_slot_hold() {
  for (bool stream : {false, true}) {
    aff::Server srv;
    srv.set_model_name("DeepSeek-V4.1-Flash");
    srv.set_slots(1);

    std::atomic<bool> post_entered{false};
    std::atomic<bool> allow_post_finish{false};
    std::atomic<bool> post_finished{false};
    std::atomic<bool> req2_entered{false};
    std::atomic<bool> err_post_ran{false};

    std::string err;
    CHECK(srv.start("127.0.0.1", 0,
                    [&](const aff::CompletionRequest& r, const aff::TokenSink& sink,
                        aff::GenResult* res, uint32_t) {
                      const std::string tag = r.messages.back().content;
                      if (tag == "req1") {
                        if (stream) sink("hello", aff::Delta::Content, false);
                        res->content = "hello";
                        res->finish_reason = "stop";
                        res->post_send = [&]() {
                          post_entered = true;
                          while (!allow_post_finish.load()) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                          }
                          post_finished = true;
                        };
                      } else if (tag == "req2") {
                        req2_entered = true;
                        if (stream) sink("world", aff::Delta::Content, false);
                        res->content = "world";
                        res->finish_reason = "stop";
                      } else if (tag == "err") {
                        res->error = "boom";
                        res->post_send = [&]() { err_post_ran = true; };
                      }
                    },
                    &err));
    const uint16_t port = srv.port();

    auto send_req = [&](const std::string& tag) -> int {
      int fd = connect_loopback(port);
      const std::string body = std::string("{\"stream\":") + (stream ? "true" : "false") +
                               ",\"messages\":[{\"role\":\"user\",\"content\":\"" + tag + "\"}]}";
      const std::string http = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                               "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
      write_all(fd, http);
      return fd;
    };

    // 1. Client gets complete reply + EOF BEFORE post_send unblocks!
    int fd1 = send_req("req1");
    const std::string resp1 = read_until_eof(fd1);
    ::close(fd1);
    CHECK(resp1.find("hello") != std::string::npos);
    if (stream) CHECK(resp1.find("data: [DONE]") != std::string::npos);
    while (!post_entered.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK(!post_finished.load());

    // 2. While slot 0 is held in post_send, req2 cannot enter gen_!
    int fd2 = send_req("req2");
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    CHECK(!req2_entered.load());

    // 3. Unblock post_send -> slot releases -> req2 runs and completes.
    allow_post_finish = true;
    const std::string resp2 = read_until_eof(fd2);
    ::close(fd2);
    CHECK(post_finished.load());
    CHECK(req2_entered.load());
    CHECK(resp2.find("world") != std::string::npos);

    // 4. Error responses must NOT invoke post_send.
    int fd_err = send_req("err");
    (void)read_until_eof(fd_err);
    ::close(fd_err);
    CHECK(!err_post_ran.load());

    srv.stop();
  }
  std::printf("PASS: test_post_send_ordering_and_slot_hold\n");
}

void test_preencoded_ids_and_json_string_edges() {
  aff::CompletionRequest def_req;
  CHECK(!def_req.has_preencoded_ids);
  CHECK(def_req.preencoded_ids.empty());

  // Large unescaped string (> 64 KiB) + escapes + BMP + surrogate pair
  std::string big(70000, 'x');
  const std::string body =
      std::string(R"({"model":"m","messages":[{"role":"user","content":")") + big +
      R"(\n\t\r\"\\\u0041\uD83D\uDE00\a"}]})";
  aff::CompletionRequest req;
  CHECK(aff::parse_completion_request(body, true, &req));
  CHECK(req.messages.size() == 1);
  const std::string expected = big + "\n\t\r\"\\A\xF0\x9F\x98\x80" "a";
  CHECK(req.messages[0].content == expected);

  // encode_messages reserve invariance on tool conversation
  std::vector<aff::ChatMsg> msgs;
  aff::ChatMsg sys;
  sys.role = "system";
  sys.content = "System instructions";
  sys.tools.push_back({R"({"name":"calc","description":"Compute"})", "math", "Math tools"});
  msgs.push_back(sys);
  aff::ChatMsg usr;
  usr.role = "user";
  usr.content = std::string(4096, 'y');
  msgs.push_back(usr);
  aff::ChatMsg asst;
  asst.role = "assistant";
  asst.reasoning_content = "Thinking...";
  asst.tool_calls.push_back({"call_1", "calc", R"({"expr":"1+1"})", "math"});
  msgs.push_back(asst);
  aff::EncodeOpts eo;
  eo.v41 = true;
  const std::string encoded = aff::encode_messages(msgs, eo);
  CHECK(encoded.find("System instructions") != std::string::npos);
  CHECK(encoded.find(std::string(4096, 'y')) != std::string::npos);
  CHECK(encoded.find("Thinking...") != std::string::npos);

  // Verify completion_tokens_details.reasoning_tokens in HTTP usage JSON (non-stream & SSE).
  {
    aff::Server srv;
    srv.set_model_name("DeepSeek-V4.1-Flash");
    srv.set_slots(1);
    std::string err;
    CHECK(srv.start("127.0.0.1", 0,
                    [](const aff::CompletionRequest&, const aff::TokenSink& sink,
                       aff::GenResult* res, uint32_t) {
                      sink("ok", aff::Delta::Content, false);
                      res->content = "ok";
                      res->prompt_tokens = 10;
                      res->completion_tokens = 25;
                      res->cached_tokens = 4;
                      res->reasoning_tokens = 18;
                      res->finish_reason = "stop";
                    },
                    &err));
    const uint16_t port = srv.port();
    for (bool st : {false, true}) {
      int fd = connect_loopback(port);
      const std::string body =
          std::string("{\"stream\":") + (st ? "true" : "false") +
          R"(,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]})";
      const std::string http = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                               "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
      write_all(fd, http);
      const std::string resp = read_until_eof(fd);
      ::close(fd);
      CHECK(resp.find(R"("prompt_tokens_details":{"cached_tokens":4})") != std::string::npos);
      CHECK(resp.find(R"("completion_tokens_details":{"reasoning_tokens":18})") != std::string::npos);
    }
    srv.stop();
  }

  std::printf("PASS: test_preencoded_ids_and_json_string_edges\n");
}

void test_vram_elastic_endpoint_and_health() {
  auto send_req = [](uint16_t port, const std::string& raw) {
    int fd = connect_loopback(port);
    write_all(fd, raw);
    const std::string resp = read_until_eof(fd);
    ::close(fd);
    return resp;
  };
  auto post_vram = [&](uint16_t port, const std::string& body,
                       const std::string& ctype = "application/json") {
    std::string req = "POST /v1/vram HTTP/1.1\r\nHost: localhost\r\n";
    if (!ctype.empty()) req += "Content-Type: " + ctype + "\r\n";
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    return send_req(port, req);
  };

  // Disabled elastic callback -> /v1/vram returns 400 and /health omits "vram_elastic".
  {
    aff::Server srv;
    aff::ServerContext ctx;
    ctx.get_vram_elastic_status = []() {
      aff::VramElasticStatus st;
      st.enabled = false;
      return st;
    };
    srv.set_context(ctx);
    srv.set_slots(1);
    std::string err;
    CHECK(srv.start("127.0.0.1", 0,
                    [](const aff::CompletionRequest&, const aff::TokenSink&, aff::GenResult*,
                       uint32_t) {},
                    &err));
    const uint16_t port = srv.port();

    const std::string h_resp = send_req(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(h_resp.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(h_resp.find("\"vram_elastic\"") == std::string::npos);

    const std::string get_resp = send_req(port, "GET /v1/vram HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(get_resp.find("HTTP/1.1 405 Method Not Allowed") != std::string::npos);
    CHECK(get_resp.find("Allow: POST") != std::string::npos);

    const std::string bad_ct = post_vram(port, R"({"reserve_mib":1024})", "text/plain");
    CHECK(bad_ct.find("HTTP/1.1 415 Unsupported Media Type") != std::string::npos);

    const std::string no_ct = post_vram(port, R"({"reserve_mib":1024})", "");
    CHECK(no_ct.find("HTTP/1.1 415 Unsupported Media Type") != std::string::npos);

    const std::string no_cb = post_vram(port, R"({"reserve_mib":1024})");
    CHECK(no_cb.find("HTTP/1.1 400 Bad Request") != std::string::npos);
    srv.stop();
  }

  // Enabled elastic callback: validation, resize all/single/null, /health, and 409 model_busy.
  {
    std::mutex busy_mu;
    std::condition_variable busy_cv;
    bool gen_started = false;
    bool gen_release = false;

    std::atomic<bool> resize_enabled{true};
    std::mutex state_mu;
    int64_t cur_reserve = 256;
    uint64_t cur_slots = 4000;

    aff::Server srv;
    aff::ServerContext ctx;
    ctx.vram_wait_ms = 0;
    ctx.resize_vram = [&](int64_t reserve_mib, int device, aff::VramElasticStatus* out,
                          std::string* err) -> bool {
      std::lock_guard<std::mutex> lk(state_mu);
      if (!resize_enabled.load()) {
        if (err) *err = "vram_elastic disabled";
        return false;
      }
      if (device < -1 || device > 1) {
        if (err) *err = "invalid device";
        return false;
      }
      cur_reserve = (reserve_mib < 0) ? 256 : reserve_mib;
      if (reserve_mib < 0) cur_slots = 4000;
      else if (reserve_mib >= 4096) cur_slots = (device >= 0) ? 3500 : 3000;
      else cur_slots = 4000;

      out->enabled = true;
      out->reserve_mib = cur_reserve;
      out->device = device;
      out->expert_slots = cur_slots;
      out->expert_slots_full = 4000;
      out->expert_cache_mib = cur_slots * 8;
      out->expert_cache_full_mib = 4000ull * 8;
      out->per_device = {
          {0, (device == 1 ? 16000ull : cur_slots * 4), 16000,
           (uint64_t)(device == 1 ? 256 : cur_reserve),
           (device == 1 ? 4000 : cur_slots), 4000},
          {1, (device == 0 ? 16000ull : cur_slots * 4), 16000,
           (uint64_t)(device == 0 ? 256 : cur_reserve),
           (device == 0 ? 4000 : cur_slots), 4000},
      };
      out->vram_free_mib = (device >= 0) ? out->per_device[(size_t)device].free_mib : cur_reserve;
      if (device >= 0) {
        out->vram_free_on_device_mib = out->per_device[(size_t)device].free_mib;
      }
      return true;
    };
    ctx.get_vram_elastic_status = [&]() {
      std::lock_guard<std::mutex> lk(state_mu);
      aff::VramElasticStatus st;
      st.enabled = true;
      st.reserve_mib = cur_reserve;
      st.expert_slots = cur_slots;
      st.expert_slots_full = 4000;
      st.expert_cache_mib = cur_slots * 8;
      st.expert_cache_full_mib = 4000ull * 8;
      st.vram_free_mib = (uint64_t)cur_reserve;
      st.per_device = {{0, cur_slots * 4, 16000, (uint64_t)cur_reserve, cur_slots, 4000},
                       {1, cur_slots * 4, 16000, (uint64_t)cur_reserve, cur_slots, 4000}};
      return st;
    };

    srv.set_context(ctx);
    srv.set_slots(1);
    std::string err;
    CHECK(srv.start("127.0.0.1", 0,
                    [&](const aff::CompletionRequest&, const aff::TokenSink& sink,
                        aff::GenResult* res, uint32_t) {
                      {
                        std::lock_guard<std::mutex> lk(busy_mu);
                        gen_started = true;
                      }
                      busy_cv.notify_all();
                      {
                        std::unique_lock<std::mutex> lk(busy_mu);
                        busy_cv.wait(lk, [&] { return gen_release; });
                      }
                      sink("ok", aff::Delta::Content, false);
                      res->content = "ok";
                      res->completion_tokens = 1;
                    },
                    &err));
    const uint16_t port = srv.port();

    // Validation checks -> 400
    for (const char* bad_json : {
             "[]",
             "{}",
             R"({"reserve_mib":-1})",
             R"({"reserve_mib":12.5})",
             R"({"reserve_mib":"4096"})",
             R"({"reserve_mib":true})",
             R"({"reserve_mib":4096,"device":-1})",
             R"({"reserve_mib":4096,"device":"0"})",
             R"({"reserve_mib":null,"device":0})",
             R"({"reserve_mib":4096,"device":5})",
         }) {
      const std::string r = post_vram(port, bad_json);
      CHECK(r.find("HTTP/1.1 400 Bad Request") != std::string::npos);
    }

    // Valid shrink with charset parameter on Content-Type
    const std::string shrink_r =
        post_vram(port, R"({"reserve_mib":4096})", "application/json; charset=utf-8");
    CHECK(shrink_r.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(shrink_r.find(R"("status":"ok")") != std::string::npos);
    CHECK(shrink_r.find(R"("reserve_mib":4096)") != std::string::npos);
    CHECK(shrink_r.find(R"("expert_slots":3000)") != std::string::npos);
    CHECK(shrink_r.find(R"("per_device":[)") != std::string::npos);
    CHECK(shrink_r.find(R"("vram_free_on_device_mib")") == std::string::npos);

    // Health check reflects vram_elastic status
    const std::string health_r = send_req(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(health_r.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(health_r.find(R"("vram_elastic":{"enabled":true)") != std::string::npos);
    CHECK(health_r.find(R"("reserve_mib":4096)") != std::string::npos);

    // Single-device resize adds device + vram_free_on_device_mib
    const std::string dev_r = post_vram(port, R"({"reserve_mib":4096,"device":1})");
    CHECK(dev_r.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(dev_r.find(R"("device":1,"vram_free_on_device_mib":4096)") != std::string::npos);

    // Null reserve restores default reserve
    const std::string null_r = post_vram(port, R"({"reserve_mib":null})");
    CHECK(null_r.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(null_r.find(R"("reserve_mib":256)") != std::string::npos);
    CHECK(null_r.find(R"("expert_slots":4000)") != std::string::npos);

    // Busy inference returns 409 model_busy
    std::string chat_resp;
    std::thread chat_th([&] {
      const std::string cbody = R"({"messages":[{"role":"user","content":"hi"}]})";
      chat_resp = send_req(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                 "Content-Length: " +
                                     std::to_string(cbody.size()) + "\r\n\r\n" + cbody);
    });
    {
      std::unique_lock<std::mutex> lk(busy_mu);
      busy_cv.wait(lk, [&] { return gen_started; });
    }
    const std::string busy_r = post_vram(port, R"({"reserve_mib":4096})");
    CHECK(busy_r.find("HTTP/1.1 409 Conflict") != std::string::npos);
    CHECK(busy_r.find(R"("type":"model_busy")") != std::string::npos);

    {
      std::lock_guard<std::mutex> lk(busy_mu);
      gen_release = true;
    }
    busy_cv.notify_all();
    chat_th.join();
    CHECK(chat_resp.find("HTTP/1.1 200 OK") != std::string::npos);

    // Once idle again, POST /v1/vram succeeds
    const std::string after_r = post_vram(port, R"({"reserve_mib":4096})");
    CHECK(after_r.find("HTTP/1.1 200 OK") != std::string::npos);

    srv.stop();
  }

  std::printf("PASS: test_vram_elastic_endpoint_and_health\n");
}

#ifdef AFF_WITH_RUST
struct RustSrvTestCtx {
  std::atomic<bool> in_gen{false};
  std::atomic<bool> release_gen{false};
  std::atomic<bool> post_entered{false};
  std::atomic<bool> allow_post{false};
  std::atomic<bool> post_done{false};
  std::vector<aff::VramElasticDeviceStatus> devs = {{0, 12000, 16000, 4096, 3000, 4000}};
};

void rust_post_send(void* p) {
  auto* ctx = static_cast<RustSrvTestCtx*>(p);
  ctx->post_entered = true;
  while (!ctx->allow_post.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  ctx->post_done = true;
}

void rust_gen_cb(void* p, const void* req, AffRustTokenSinkFn sink, void* sink_ctx, uint32_t,
                 AffRustGenResult* out) {
  auto* ctx = static_cast<RustSrvTestCtx*>(p);
  size_t n_msgs = aff_rust_server_req_messages_len(req);
  size_t clen = 0;
  const uint8_t* cptr = aff_rust_server_req_message_content(req, n_msgs - 1, &clen);
  std::string msg(reinterpret_cast<const char*>(cptr), clen);
  if (msg == "hold") {
    ctx->in_gen = true;
    while (!ctx->release_gen.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    ctx->in_gen = false;
  }
  const char* tok = "rust-ok";
  sink(sink_ctx, reinterpret_cast<const uint8_t*>(tok), 7, 0, false);
  out->content_ptr = reinterpret_cast<const uint8_t*>(tok);
  out->content_len = 7;
  const char* fr = "stop";
  out->finish_reason_ptr = reinterpret_cast<const uint8_t*>(fr);
  out->finish_reason_len = 4;
  out->prompt_tokens = 11;
  out->completion_tokens = 22;
  out->cached_tokens = 5;
  out->reasoning_tokens = 9;
  if (msg == "post") {
    out->post_send_cb = &rust_post_send;
    out->post_send_ctx = ctx;
  }
}

bool rust_resize_cb(void* p, int64_t reserve_mib, int32_t device, AffRustVramStatus* out, char*,
                    size_t) {
  auto* ctx = static_cast<RustSrvTestCtx*>(p);
  out->enabled = true;
  out->reserve_mib = reserve_mib < 0 ? 256 : reserve_mib;
  out->device = device;
  out->expert_slots = (out->reserve_mib >= 4096) ? 3000 : 4000;
  out->expert_slots_full = 4000;
  out->expert_cache_mib = out->expert_slots * 8;
  out->expert_cache_full_mib = 32000;
  out->vram_free_mib = (uint64_t)out->reserve_mib;
  out->vram_free_on_device_mib = device >= 0 ? (uint64_t)out->reserve_mib : 0;
  out->per_device = ctx->devs.data();
  out->per_device_len = ctx->devs.size();
  return true;
}

void rust_status_cb(void* p, AffRustVramStatus* out) {
  auto* ctx = static_cast<RustSrvTestCtx*>(p);
  out->enabled = true;
  out->reserve_mib = 256;
  out->device = -1;
  out->expert_slots = 4000;
  out->expert_slots_full = 4000;
  out->expert_cache_mib = 32000;
  out->expert_cache_full_mib = 32000;
  out->vram_free_mib = 256;
  out->per_device = ctx->devs.data();
  out->per_device_len = ctx->devs.size();
}

void test_rust_server_differential() {
  auto take_rust_str = [](uint8_t* ptr, size_t len) -> std::string {
    if (!ptr || !len) return {};
    std::string s(reinterpret_cast<const char*>(ptr), len);
    aff_rust_bytes_free(ptr, len);
    return s;
  };

  // 1. Helper parity: dechunk, utf8_safe_end, sanitize_utf8, json_escape, keepalive, parse
  const std::string payload = "{\"messages\":[{\"role\":\"user\",\"content\":\"a\r\n0\r\nb\"}]}";
  const std::string chunked = make_chunked(payload, payload.size() / 2);
  uint8_t* dec_p = nullptr;
  size_t dec_n = 0;
  CHECK(aff_rust_server_dechunk_http_body(reinterpret_cast<const uint8_t*>(chunked.data()),
                                          chunked.size(), &dec_p, &dec_n));
  CHECK(take_rust_str(dec_p, dec_n) == payload);

  const std::string bad_utf8 = "ok\xFF\xE0\x80!";
  size_t san_n = 0;
  uint8_t* san_p = aff_rust_server_sanitize_utf8(reinterpret_cast<const uint8_t*>(bad_utf8.data()),
                                                 bad_utf8.size(), &san_n);
  CHECK(take_rust_str(san_p, san_n) == aff::sanitize_utf8(bad_utf8));

  const std::string dirty = std::string(40, 'x') + "\"hello\"\n\\world\\" + std::string(45, 'z');
  size_t esc_n = 0;
  uint8_t* esc_p = aff_rust_server_json_escape(reinterpret_cast<const uint8_t*>(dirty.data()),
                                               dirty.size(), &esc_n);
  CHECK(take_rust_str(esc_p, esc_n) == aff::json_escape(dirty));
  CHECK(aff_rust_server_utf8_safe_end(reinterpret_cast<const uint8_t*>("a\xF0\x9F\x98\x80"), 3, 3) == 1);

  const std::string env = "\"id\":\"c1\",\"created\":1,\"object\":\"";
  const std::string obj = "chat.completion.chunk";
  const std::string model = "DeepSeek-V4.1-Flash";
  size_t ka_n = 0;
  uint8_t* ka_p = aff_rust_server_make_sse_keepalive_chunk(
      reinterpret_cast<const uint8_t*>(env.data()), env.size(),
      reinterpret_cast<const uint8_t*>(obj.data()), obj.size(),
      reinterpret_cast<const uint8_t*>(model.data()), model.size(), true, &ka_n);
  CHECK(take_rust_str(ka_p, ka_n) == aff::make_sse_keepalive_chunk(env, obj, model, true));

  const std::string req_json =
      R"({"stream":true,"tools":[{"type":"function","function":{"name":"f"}}],"messages":[{"role":"user","content":"hi\a"}]})";
  void* rreq = aff_rust_server_parse_completion_request(
      reinterpret_cast<const uint8_t*>(req_json.data()), req_json.size(), true);
  CHECK(rreq != nullptr);
  CHECK(aff_rust_server_req_stream(rreq));
  CHECK(aff_rust_server_req_messages_len(rreq) == 1);
  CHECK(aff_rust_server_req_tools_len(rreq) == 1);
  size_t mc_n = 0;
  const uint8_t* mc_p = aff_rust_server_req_message_content(rreq, 0, &mc_n);
  CHECK(std::string(reinterpret_cast<const char*>(mc_p), mc_n) == "hia");
  aff_rust_server_req_free(rreq);

  // 2. End-to-end Rust HTTP/SSE + /v1/vram + post_send slot hold
  void* srv = aff_rust_server_new();
  CHECK(srv != nullptr);
  aff_rust_server_set_model_name(srv, reinterpret_cast<const uint8_t*>(model.data()), model.size());
  aff_rust_server_set_slots(srv, 1);

  RustSrvTestCtx tctx;
  AffRustServerCallbacks cbs{};
  cbs.cb_ctx = &tctx;
  cbs.resize_vram_cb = &rust_resize_cb;
  cbs.get_vram_elastic_status_cb = &rust_status_cb;
  aff_rust_server_set_callbacks(srv, &cbs);

  char err[512] = {};
  CHECK(aff_rust_server_start(srv, "127.0.0.1", 0, &rust_gen_cb, &tctx, err, sizeof(err)));
  const uint16_t port = aff_rust_server_port(srv);
  CHECK(port != 0);

  auto send_raw = [&](const std::string& raw) {
    int fd = connect_loopback(port);
    write_all(fd, raw);
    std::string resp = read_until_eof(fd);
    ::close(fd);
    return resp;
  };

  const std::string hr = send_raw("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
  CHECK(hr.find("HTTP/1.1 200 OK") != std::string::npos);
  CHECK(hr.find(R"("vram_elastic":{"enabled":true)") != std::string::npos);

  const std::string sse_body =
      R"({"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"post"}]})";
  const std::string sse_resp = send_raw(
      "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
      std::to_string(sse_body.size()) + "\r\n\r\n" + sse_body);
  CHECK(sse_resp.find("rust-ok") != std::string::npos);
  CHECK(sse_resp.find(R"("reasoning_tokens":9)") != std::string::npos);
  CHECK(sse_resp.find("data: [DONE]") != std::string::npos);
  while (!tctx.post_entered.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  CHECK(!tctx.post_done.load());
  tctx.allow_post = true;
  while (!tctx.post_done.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));

  // Verify 409 model_busy on POST /v1/vram
  std::string hold_resp;
  std::thread hold_th([&] {
    const std::string hb = R"({"messages":[{"role":"user","content":"hold"}]})";
    hold_resp = send_raw("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                         std::to_string(hb.size()) + "\r\n\r\n" + hb);
  });
  while (!tctx.in_gen.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  const std::string vb = R"({"reserve_mib":4096})";
  const std::string busy = send_raw(
      "POST /v1/vram HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(vb.size()) + "\r\n\r\n" + vb);
  CHECK(busy.find("HTTP/1.1 409 Conflict") != std::string::npos);
  CHECK(busy.find(R"("type":"model_busy")") != std::string::npos);
  tctx.release_gen = true;
  hold_th.join();
  CHECK(hold_resp.find("rust-ok") != std::string::npos);

  const std::string vram_ok = send_raw(
      "POST /v1/vram HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(vb.size()) + "\r\n\r\n" + vb);
  CHECK(vram_ok.find("HTTP/1.1 200 OK") != std::string::npos);
  CHECK(vram_ok.find(R"("expert_slots":3000)") != std::string::npos);

  aff_rust_server_stop(srv);
  aff_rust_server_free(srv);
  std::printf("PASS: test_rust_server_differential\n");
}
#endif

} // namespace

int main() {
  test_messages_inside_tools_and_json_validation();
  test_chunked_with_embedded_zero_crlf();
  test_sse_keepalive_and_fd_alive();
  test_server_http_preflight_chunked_and_content_length();
  test_server_fifo_and_disconnect_abort();
  test_post_send_ordering_and_slot_hold();
  test_preencoded_ids_and_json_string_edges();
  test_vram_elastic_endpoint_and_health();
#ifdef AFF_WITH_RUST
  test_rust_server_differential();
#endif
  std::printf("PASS: all server tests passed.\n");
  return 0;
}

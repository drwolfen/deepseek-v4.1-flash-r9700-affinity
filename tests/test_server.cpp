#include "engine/cpu_dispatch.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct AffRustVramDevice {
  int32_t device;
  uint64_t mapped_mib;
  uint64_t full_mib;
  uint64_t free_mib;
  uint64_t slots;
  uint64_t slots_full;
};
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
  const AffRustVramDevice* per_device;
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

#ifdef AFF_WITH_RUST
struct RustSrvTestCtx {
  std::atomic<bool> in_gen{false};
  std::atomic<bool> release_gen{false};
  std::atomic<bool> post_entered{false};
  std::atomic<bool> allow_post{false};
  std::atomic<bool> post_done{false};
  std::vector<AffRustVramDevice> devs = {{0, 12000, 16000, 4096, 3000, 4000}};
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

void test_rust_server_ffi() {
  auto take_rust_str = [](uint8_t* ptr, size_t len) -> std::string {
    if (!ptr || !len) return {};
    std::string s(reinterpret_cast<const char*>(ptr), len);
    aff_rust_bytes_free(ptr, len);
    return s;
  };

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
  CHECK(take_rust_str(san_p, san_n) == "ok\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD!");

  const std::string dirty = std::string(40, 'x') + "\"hello\"\n\\world\\" + std::string(45, 'z');
  size_t esc_n = 0;
  uint8_t* esc_p = aff_rust_server_json_escape(reinterpret_cast<const uint8_t*>(dirty.data()),
                                               dirty.size(), &esc_n);
  CHECK(take_rust_str(esc_p, esc_n) ==
        std::string(40, 'x') + "\\\"hello\\\"\\n\\\\world\\\\" + std::string(45, 'z'));
  CHECK(aff_rust_server_utf8_safe_end(reinterpret_cast<const uint8_t*>("a\xF0\x9F\x98\x80"), 3, 3) == 1);

  const std::string env = "\"id\":\"c1\",\"created\":1,\"object\":\"";
  const std::string obj = "chat.completion.chunk";
  const std::string model = "DeepSeek-V4.1-Flash";
  size_t ka_n = 0;
  uint8_t* ka_p = aff_rust_server_make_sse_keepalive_chunk(
      reinterpret_cast<const uint8_t*>(env.data()), env.size(),
      reinterpret_cast<const uint8_t*>(obj.data()), obj.size(),
      reinterpret_cast<const uint8_t*>(model.data()), model.size(), true, &ka_n);
  CHECK(take_rust_str(ka_p, ka_n).find("chat.completion.chunk") != std::string::npos);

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
  std::printf("PASS: test_rust_server_ffi\n");
}
#endif

} // namespace

int main() {
#ifdef AFF_WITH_RUST
  test_rust_server_ffi();
#endif
  std::printf("PASS: all server FFI tests passed.\n");
  return 0;
}

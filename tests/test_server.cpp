// Coffin.cpp -- non-socket route tests for the OpenAI-compatible server.
//
// Uses a hand-written FakeModel (deterministic logits) and a minimal tokenizer.json
// written into a per-test temp directory. All routing goes through
// http_route_for_test(), so no real socket is involved.
//
// NOTE: these tests link against the engine / model / tokenizer / protocol
// implementations from the parallel tasks; until those .cpp files land, the
// translation unit is checked with -fsyntax-only only.

#include "test_util.hpp"

#include "coffin/engine.hpp"
#include "coffin/json.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/model.hpp"
#include "coffin/model_types.hpp"
#include "coffin/protocol.hpp"
#include "coffin/server.hpp"
#include "coffin/tokenizer.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Deterministic stand-in model: every forward returns a one-hot logits vector
// whose winner cycles through the vocabulary. Records paging/reset calls.
class FakeModel : public coffin::Model {
 public:
  explicit FakeModel(int vocab = 8) : vocab_(vocab) {}

  std::string architecture() const override { return "fake"; }
  int vocab_size() const override { return vocab_; }
  int max_seq() const override { return 128; }
  int num_layers() const override { return 1; }
  bool supports_linear_states() const override { return true; }

  void enable_paging(int num_blocks, int block_size, int rows) override {
    ++paging_calls_;
    cache_ = std::make_unique<coffin::PagedKVCache>(1, 1, 8, num_blocks, block_size,
                                                    max_seq(), rows);
  }
  coffin::PagedKVCache* paged_kv() override { return cache_.get(); }

  void reset() override { ++resets_; }
  void reset_row(int row) override { reset_row_calls_.push_back(row); }

  std::vector<float> forward(const coffin::ForwardRequest& /*req*/) override {
    std::vector<float> logits(vocab_, -1e30f);
    const int winner = counter_++ % vocab_;
    logits[winner] = 0.0f;
    return logits;
  }

  coffin::LinearStateSnapshot snapshot_linear_state(int) override { return {}; }
  void restore_linear_state(int, const coffin::LinearStateSnapshot&) override {}

  int paging_calls() const { return paging_calls_; }
  int resets() const { return resets_; }

 private:
  int vocab_;
  int counter_ = 0;
  int paging_calls_ = 0;
  int resets_ = 0;
  std::vector<int> reset_row_calls_;
  std::unique_ptr<coffin::PagedKVCache> cache_;
};

// Writes a small HF-style tokenizer.json (base byte tokens for printable ASCII
// + ChatML special tokens) so Tokenizer::load(cfg.model_dir) has something to
// read once the tokenizer implementation lands.
void write_tokenizer(const fs::path& path) {
  // The GPT-2 byte map is identity for printable ASCII, so these raw
  // characters round-trip through encode()/decode().
  const std::string letters = "abcdefghijklmnopqrstuvwxyz ";
  std::ostringstream os;
  os << "{\n";
  os << "  \"model\": {\n";
  os << "    \"type\": \"BPE\",\n";
  os << "    \"vocab\": {\n";
  for (size_t i = 0; i < letters.size(); ++i) {
    os << "      \"" << letters[i] << "\": " << static_cast<int>(i)
       << (i + 1 == letters.size() ? "\n" : ",\n");
  }
  os << "    },\n";
  os << "    \"merges\": []\n";
  os << "  },\n";
  const int im_start = static_cast<int>(letters.size());
  const int im_end = im_start + 1;
  const int endoftext = im_start + 2;
  os << "  \"added_tokens\": [\n";
  os << "    {\"id\": " << im_start << ", \"content\": \"<|im_start|>\", \"special\": true, \"normalized\": false},\n";
  os << "    {\"id\": " << im_end << ", \"content\": \"<|im_end|>\", \"special\": true, \"normalized\": false},\n";
  os << "    {\"id\": " << endoftext << ", \"content\": \"<|endoftext|>\", \"special\": true, \"normalized\": false}\n";
  os << "  ],\n";
  os << "  \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": true, \"trim_offsets\": true}\n";
  os << "}\n";
  std::ofstream f(path, std::ios::binary);
  f << os.str();
}

struct TestFixture {
  coffin::ServerConfig cfg;
  std::unique_ptr<coffin::LLMEngine> engine;
  fs::path dir;

  TestFixture() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = coffin::test::test_tmp_root() / ("coffin_server_test_" + std::to_string(now));
    fs::create_directories(dir);
    write_tokenizer(dir / "tokenizer.json");

    cfg.model_dir = dir.string();
    cfg.served_model_name = "fake-model";
    cfg.max_seq = 128;
    cfg.num_blocks = 4;
    cfg.block_size = 16;
    cfg.default_max_tokens = 8;

    auto model = std::make_unique<FakeModel>(8);
    engine.reset(new coffin::LLMEngine(cfg.to_engine_config(), std::move(model)));
    engine->build();
  }

  ~TestFixture() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

}  // namespace

TEST(server_health) {
  TestFixture fx;
  int status = 0;
  const std::string body = coffin::http_route_for_test("GET", "/health", "",
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 200);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK(j.is_object());
  CHECK_EQ(j["status"].as_string(), std::string("ok"));
}

TEST(server_models_list) {
  TestFixture fx;
  int status = 0;
  const std::string body = coffin::http_route_for_test("GET", "/v1/models", "",
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 200);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK_EQ(j["object"].as_string(), std::string("list"));
  CHECK_EQ(j["data"].size(), static_cast<size_t>(1));
  CHECK_EQ(j["data"][0]["id"].as_string(), std::string("fake-model"));
  CHECK_EQ(j["data"][0]["object"].as_string(), std::string("model"));
}

TEST(server_chat_completion_non_stream) {
  TestFixture fx;
  const std::string req =
      "{\"model\":\"fake-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],"
      "\"max_tokens\":4,\"temperature\":0,\"enable_thinking\":false}";
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions", req,
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 200);
  const coffin::Json j = coffin::Json::parse(body);
  const auto& choices = j["choices"].items();
  CHECK(!choices.empty());
  const std::string content = choices[0]["message"]["content"].as_string(std::string());
  CHECK(!content.empty());

  CHECK(j["usage"].contains("prompt_tokens"));
  CHECK(j["usage"].contains("completion_tokens"));
  CHECK(j["usage"].contains("total_tokens"));
  CHECK(j["usage"]["prompt_tokens"].as_int() > 0);
  CHECK(j["usage"]["completion_tokens"].as_int() > 0);
  CHECK(j["usage"].contains("reasoning_tokens"));
}

TEST(server_image_request_without_vision_is_503) {
  TestFixture fx;
  const std::string req =
      R"({"messages":[{"role":"user","content":[
        {"type":"text","text":"what"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})";
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions", req,
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 503);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK(j["error"]["message"].as_string().find("vision") != std::string::npos);
}

TEST(server_image_request_with_no_vision_flag_is_503) {
  TestFixture fx;
  fx.cfg.vision = false;
  const std::string req =
      R"({"messages":[{"role":"user","content":[
        {"type":"text","text":"what"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})";
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions", req,
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 503);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK(j["error"]["message"].as_string().find("--no-vision") != std::string::npos);
  CHECK(j["error"]["message"].as_string().find("disabled") != std::string::npos);
}

TEST(server_image_http_url_is_400) {
  TestFixture fx;
  const std::string req =
      R"({"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]})";
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions", req,
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 400);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK(j.contains("error"));
}

TEST(server_text_only_path_unchanged) {
  TestFixture fx;
  const std::string req =
      R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":3})";
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions", req,
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 200);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK(j["usage"]["prompt_tokens"].as_int() > 0);
}

TEST(server_stream_include_usage_chunk) {
  TestFixture fx;
  const std::string req =
      R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":3,
         "stream":true,"stream_options":{"include_usage":true}})";
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions", req,
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 200);

  bool saw_usage_chunk = false;
  size_t pos = 0;
  while (true) {
    size_t at = body.find("data: ", pos);
    if (at == std::string::npos) break;
    size_t end = body.find("\n\n", at);
    std::string frame = body.substr(at + 6, (end == std::string::npos ? body.size() : end) - at - 6);
    if (frame == "[DONE]") break;
    const coffin::Json j = coffin::Json::parse(frame);
    if (j.contains("usage") && j["usage"].is_object()) {
      CHECK(j["choices"].is_array());
      CHECK(j["choices"].items().empty());
      CHECK(j["usage"].contains("reasoning_tokens"));
      saw_usage_chunk = true;
    }
    pos = at + 6;
  }
  CHECK(saw_usage_chunk);
}

TEST(server_stop_sequence_truncates_non_stream) {
  TestFixture fx;
  const std::string req =
      R"({"model":"fake-model","messages":[{"role":"user","content":"hello"}],
          "max_tokens":4,"temperature":0,"enable_thinking":false,"stop":["c"]})";
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions", req,
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 200);
  const coffin::Json j = coffin::Json::parse(body);
  const auto& choices = j["choices"].items();
  CHECK(!choices.empty());
  CHECK_EQ(choices[0]["message"]["content"].as_string(), std::string("b"));
  CHECK_EQ(choices[0]["finish_reason"].as_string(), std::string("stop"));
}

TEST(server_stop_sequence_holds_back_prefix_in_stream) {
  TestFixture fx;
  const std::string req =
      R"({"model":"fake-model","messages":[{"role":"user","content":"hello"}],
          "max_tokens":4,"temperature":0,"enable_thinking":false,"stop":"cd","stream":true})";
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions", req,
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 200);
  std::string content;
  bool saw_stop = false;
  size_t pos = 0;
  while (true) {
    size_t at = body.find("data: ", pos);
    if (at == std::string::npos) break;
    size_t end = body.find("\n\n", at);
    std::string frame = body.substr(at + 6, (end == std::string::npos ? body.size() : end) - at - 6);
    if (frame == "[DONE]") break;
    const coffin::Json j = coffin::Json::parse(frame);
    if (j.contains("choices") && !j["choices"].items().empty()) {
      const auto& c = j["choices"].items()[0];
      if (c.contains("delta") && c["delta"].contains("content")) {
        content += c["delta"]["content"].as_string();
      }
      if (c.contains("finish_reason") && c["finish_reason"].is_string() &&
          c["finish_reason"].as_string() == "stop") {
        saw_stop = true;
      }
    }
    pos = at + 6;
  }
  CHECK_EQ(content, std::string("b"));
  CHECK(saw_stop);
}

TEST(server_chat_bad_json) {  TestFixture fx;
  int status = 0;
  const std::string body = coffin::http_route_for_test("POST", "/v1/chat/completions",
                                                       "{not-json", fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 400);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK(j.contains("error"));
}

TEST(server_unknown_route) {
  TestFixture fx;
  int status = 0;
  const std::string body = coffin::http_route_for_test("GET", "/does/not/exist", "",
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 404);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK(j.contains("error"));
}

TEST(server_method_not_allowed) {
  TestFixture fx;
  int status = 0;
  const std::string body = coffin::http_route_for_test("GET", "/v1/chat/completions", "",
                                                       fx.engine.get(), fx.cfg, &status);
  CHECK_EQ(status, 405);
  const coffin::Json j = coffin::Json::parse(body);
  CHECK(j.contains("error"));
}

#include "test_util.hpp"

#include "coffin/tokenizer.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace coffin;

namespace {

std::string fixture_dir() {
  if (const char* e = std::getenv("COFFIN_TEST_DIR")) {
    std::string p = std::string(e) + "/fixtures/tiny_tokenizer";
    if (std::ifstream(p + "/tokenizer.json").good()) return p;
  }
  std::vector<std::string> roots = {
      "tests/fixtures/tiny_tokenizer", "cpp/tests/fixtures/tiny_tokenizer", "fixtures/tiny_tokenizer"};
  for (const std::string& r : roots) {
    if (std::ifstream(r + "/tokenizer.json").good()) return r;
  }
  namespace fs = std::filesystem;
  auto cur = fs::current_path();
  for (int i = 0; i < 5; ++i) {
    fs::path p = cur / "tests" / "fixtures" / "tiny_tokenizer";
    if (fs::exists(p / "tokenizer.json")) return p.string();
    if (cur.has_parent_path()) cur = cur.parent_path();
    else break;
  }
  return "tests/fixtures/tiny_tokenizer";
}

}  // namespace

TEST(tokenizer_loads_fixture) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  CHECK_EQ(t.vocab_size(), 274);
  CHECK_EQ(t.eos_id(), 273);
  CHECK_EQ(t.bos_id(), 271);
  CHECK_EQ(t.pad_id(), 271);
  CHECK_EQ(t.im_start_id(), 272);
  CHECK_EQ(t.im_end_id(), 273);
  CHECK_EQ(t.eos_ids().size(), size_t(2));
  CHECK_EQ(t.eos_ids()[0], 273);
  CHECK_EQ(t.eos_ids()[1], 271);
}

TEST(tokenizer_id_lookup) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  CHECK_EQ(t.token_to_id("hello"), 259);
  CHECK_EQ(t.id_to_token(259), std::string("hello"));
  CHECK_EQ(t.token_to_id("no-such-token"), -1);
  CHECK_EQ(t.id_to_token(99999), std::string(""));
}

TEST(tokenizer_roundtrip_ascii) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  const std::vector<std::string> cases = {
      "hello world", "Hello, hi!", "abc 123", "a b c", "hello", "world"};
  for (const std::string& s : cases) {
    std::vector<int> ids = t.encode(s);
    CHECK_EQ(t.decode(ids), s);
  }
}

TEST(tokenizer_roundtrip_chinese_emoji) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  const std::vector<std::string> cases = {
      "你好，世界", "你好hello", "👋🚀", "你好 👋", "a 你好 b"};
  for (const std::string& s : cases) {
    std::vector<int> ids = t.encode(s);
    CHECK_EQ(t.decode(ids), s);
  }
}

TEST(tokenizer_roundtrip_whitespace) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  const std::string s = "a  b\tc\nd ";
  std::vector<int> ids = t.encode(s);
  CHECK_EQ(t.decode(ids), s);
}

TEST(tokenizer_bpe_merges) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  CHECK_EQ(t.encode("hello"), (std::vector<int>{259}));
  CHECK_EQ(t.encode("hello world"), (std::vector<int>{259, 264}));
  CHECK_EQ(t.encode("你好"), (std::vector<int>{270}));
  // "hello world" merges into the whole fused token when both parts present.
  CHECK_EQ(t.encode("hello world"), (std::vector<int>{259, 264}));
}

TEST(tokenizer_bpe_merges_pair_arrays) {
  // Real HuggingFace tokenizers serialize merges as [["a","b"], ...], while
  // older fixtures use "a b" strings. Both must produce identical encodings.
  Json j = Json::parse_file(fixture_dir() + "/tokenizer.json");
  Json legacy = j["model"]["merges"];
  Json pairs = Json::array();
  for (const Json& mg : legacy.items()) {
    const std::string m = mg.as_string();
    const size_t sp = m.find(' ');
    CHECK(sp != std::string::npos);
    Json pair = Json::array();
    pair.push_back(m.substr(0, sp));
    pair.push_back(m.substr(sp + 1));
    pairs.push_back(std::move(pair));
  }
  j["model"]["merges"] = std::move(pairs);
  Tokenizer from_pairs = Tokenizer::from_json(j);
  Tokenizer from_strings = Tokenizer::load(fixture_dir());
  for (const std::string& s : {"hello", "hello world", "你好", "hello, hi!"}) {
    CHECK_EQ(from_pairs.encode(s), from_strings.encode(s));
  }
}

TEST(tokenizer_special_split_and_decode) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  int sid = t.token_to_id("<|im_start|>");
  CHECK(sid >= 0);
  CHECK(t.is_special_id(sid));
  CHECK(!t.is_special_id(259));

  std::vector<int> ids = t.encode("a<|im_start|>b");
  CHECK_EQ(t.decode(ids, false), std::string("a<|im_start|>b"));
  CHECK_EQ(t.decode(ids, true), std::string("ab"));
}

TEST(tokenizer_add_special) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  std::vector<int> ids = t.encode("hi", true);
  CHECK_EQ(ids.front(), 271);
  CHECK_EQ(ids.back(), 273);
}

TEST(tokenizer_chat_template_basic) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  std::vector<ChatMessage> msgs;
  ChatMessage sys;
  sys.role = "system";
  sys.content = "You are helpful.";
  ChatMessage u;
  u.role = "user";
  u.content = "Hi";
  msgs.push_back(sys);
  msgs.push_back(u);

  std::string s = t.apply_chat_template(msgs, true, false, {});
  std::string expect = "<|im_start|>system\nYou are helpful.<|im_end|>\n";
  expect += "<|im_start|>user\nHi<|im_end|>\n";
  expect += "<|im_start|>assistant\n";
  CHECK_EQ(s, expect);
}

TEST(tokenizer_chat_template_thinking_flag) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  std::vector<ChatMessage> msgs;
  ChatMessage u;
  u.role = "user";
  u.content = "Hi";
  msgs.push_back(u);

  std::string off = t.apply_chat_template(msgs, true, false, {});
  std::string on = t.apply_chat_template(msgs, true, true, {});
  std::string tail = "<|im_start|>assistant\n";
  CHECK_EQ(off.substr(off.size() - tail.size()), tail);
  CHECK_EQ(on, off + "<think>\n");

  // No generation prompt: nothing appended.
  std::string plain = t.apply_chat_template(msgs, false, true, {});
  CHECK(plain.find("<|im_start|>assistant") == std::string::npos);
}

TEST(tokenizer_chat_template_assistant_history) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  ChatMessage a;
  a.role = "assistant";
  a.reasoning_content = "hmm";
  a.content = "Hi there.";
  std::string s = t.apply_chat_template({a}, false, false, {});
  std::string expect = "<|im_start|>assistant\n<think>\nhmm\n</think>\nHi there.<|im_end|>\n";
  CHECK_EQ(s, expect);
}

TEST(tokenizer_chat_template_tool_message) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  ChatMessage tl;
  tl.role = "tool";
  tl.name = "search";
  tl.content = "result";
  std::string s = t.apply_chat_template({tl}, false, false, {});
  std::string expect = "<|im_start|>tool\nsearch: result<|im_end|>\n";
  CHECK_EQ(s, expect);
}

TEST(tokenizer_chat_template_tools_rendered) {
  Tokenizer t = Tokenizer::load(fixture_dir());
  Json tool = Json::object();
  Json fn = Json::object();
  fn["name"] = "lookup";
  tool["type"] = "function";
  tool["function"] = fn;
  std::vector<Json> tools;
  tools.push_back(tool);

  std::vector<ChatMessage> msgs;
  ChatMessage u;
  u.role = "user";
  u.content = "Hi";
  msgs.push_back(u);

  std::string s = t.apply_chat_template(msgs, true, false, tools);
  CHECK(s.find("lookup") != std::string::npos);
  CHECK(s.find("<|im_start|>system") != std::string::npos);
}

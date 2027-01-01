// Standalone benchmark & correctness probe for Qwen3.5 and Qwen4 on CoreX.
#include "coffin/backend_registry.hpp"
#include "coffin/engine.hpp"
#include "coffin/model.hpp"
#include "coffin/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#ifndef _WIN32
#include <execinfo.h>
#endif
#include <iostream>
#include <string>
#include <vector>

#ifndef _WIN32
static void crash_bt(int sig) {
  void* bt[64];
  const int n = backtrace(bt, 64);
  std::fprintf(stderr, "\n=== SIGNAL %d backtrace (%d frames) ===\n", sig, n);
  backtrace_symbols_fd(bt, n, 2);
  std::_Exit(128 + sig);
}
#endif

static double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int argmax(const std::vector<float>& v) {
  if (v.empty() || !std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); })) {
    std::fprintf(stderr, "Empty or non-finite logits\n");
    std::exit(1);
  }
  int b = 0;
  float bv = v[0];
  for (int i = 1; i < static_cast<int>(v.size()); ++i)
    if (v[i] > bv) { bv = v[i]; b = i; }
  return b;
}

int main(int argc, char** argv) {
#ifndef _WIN32
  signal(SIGSEGV, crash_bt);
  signal(SIGABRT, crash_bt);
#endif
  if (argc < 3) {
    std::cerr << "usage: bench_q35 <model_dir> <direct|engine> [spec_k] [n_dec] [prompt] [engine_runs] [prefill_budget]\n";
    return 2;
  }
  const std::string dir = argv[1];
  const std::string mode = argv[2];
  if (mode != "engine" && mode != "direct" && mode != "spectime" &&
      mode != "tracetest" && mode != "verifytest") {
    std::cerr << "Unknown benchmark mode " << mode << "\n";
    return 2;
  }
  const int spec_k = argc > 3 ? std::atoi(argv[3]) : 0;
  const int n_dec = argc > 4 ? std::atoi(argv[4]) : 64;
  const std::string prompt = argc > 5 ? argv[5] : "The capital of France is";

  std::string err;
  if (!coffin::select_backend("corex", &err)) {
    std::cerr << "select_backend failed: " << err << "\n";
    return 1;
  }
  coffin::Tokenizer tok = coffin::Tokenizer::load(dir);
  std::vector<int> ids = tok.encode(prompt, false);

  if (ids.empty() || n_dec < 1 || (mode == "direct" && n_dec <= 5) ||
      ids.size() + n_dec - 1 > 4096) {
    std::cerr << "Need a nonempty prompt and a positive generation length (direct >= 6) "
                 "within the 4096-token context.\n";
    return 2;
  }

  if (mode == "engine") {
    coffin::EngineConfig ec;
    ec.model_dir = dir;
    ec.max_seq = 4096;
    ec.prefix_cache = false;
    ec.spec_k = spec_k;
    if (argc > 7) {
      ec.prefill_quantum = ec.max_num_batched_tokens = std::atoi(argv[7]);
      if (ec.prefill_quantum <= 0) {
        std::cerr << "Prefill budget must be positive\n";
        return 2;
      }
    }
    auto model = coffin::create_model(dir, 4096, true, 1);
    coffin::LLMEngine engine(ec, std::move(model));
    const double t0 = now_ms();
    engine.build();
    std::printf("engine build ms=%.1f\n", now_ms() - t0);
    coffin::SamplingParams sp;
    sp.temperature = 0.0;
    sp.max_tokens = n_dec;
    sp.ignore_eos = true;
    const int runs = argc > 6 ? std::max(1, std::atoi(argv[6])) : 1;
    for (int run = 0; run < runs; ++run) {
      const auto before = engine.stats();
      coffin::Sequence* s = engine.add_request(ids, sp);
      std::vector<double> step_ms;
      double prefill_ms = 0;
      const double start = now_ms();
      while (!s->finished()) {
        const bool decoding = s->num_generated() > 0;
        const double a = now_ms();
        engine.step();
        const double elapsed = now_ms() - a;
        if (decoding) step_ms.push_back(elapsed);
        else prefill_ms += elapsed;
      }
      const double total_ms = now_ms() - start;
      std::sort(step_ms.begin(), step_ms.end());
      double sum = 0;
      for (double v : step_ms) sum += v;
      const auto after = engine.stats();
      const auto drafted = after.spec_drafted - before.spec_drafted;
      const auto accepted = after.spec_accepted - before.spec_accepted;
      // First token is sampled by the final prefill step, including with spec_k=0.
      std::printf("ENGINE spec_k=%d prompt=%zu gen=%d total_ms=%.1f prefill_ms=%.2f "
                  "dec_steps=%zu dec_mean=%.3f ms p50=%.3f ms eff_dec_tok_s=%.2f "
                  "prefill_tok_s=%.2f run=%d budget=%d\n",
                  spec_k, ids.size(), s->num_generated(), total_ms, prefill_ms, step_ms.size(),
                  step_ms.empty() ? 0 : sum / step_ms.size(),
                  step_ms.empty() ? 0 : step_ms[step_ms.size() / 2],
                  sum > 0 ? std::max(0, s->num_generated() - 1) * 1000.0 / sum : 0.0,
                  prefill_ms > 0 ? ids.size() * 1000.0 / prefill_ms : 0.0, run, ec.prefill_quantum);
      std::printf("SPEC stats: steps=%d drafted=%d accepted=%d accept_rate=%.3f\n",
                  static_cast<int>(after.spec_steps - before.spec_steps),
                  static_cast<int>(drafted), static_cast<int>(accepted),
                  drafted > 0 ? static_cast<double>(accepted) / drafted : 0.0);
      if (run == runs - 1) {
        std::printf("prompt ids:");
        for (int t : ids) std::printf(" %d", t);
        std::vector<int> gen(s->token_ids.begin() + s->num_prompt_tokens, s->token_ids.end());
        std::printf("\ngen ids:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\ndecoded: %s\n", tok.decode(gen, true).c_str());
      }
    }
    return 0;
  }

  if (mode == "spectime") {
    std::unique_ptr<coffin::Model> m = coffin::create_model(dir, 4096, true, 1);
    const int max_seq = 4096, bs = 64;
    m->enable_paging((max_seq + bs - 1) / bs + 8, bs, 1);
    m->reset();
    std::vector<int32_t> slot_row(max_seq);
    for (int i = 0; i < max_seq; ++i) slot_row[i] = i;
    coffin::ForwardRequest req;
    req.row = 0; req.slot_row = slot_row.data();
    req.tokens = ids; req.start_pos = 0;
    auto vr = m->verify_forward(req, 1, true);
    std::vector<float> last_h = vr.hidden.back();
    std::vector<float> lg = vr.logits.front();
    int t0 = argmax(lg);
    double d_ms = 0, v_ms = 0;
    int steps = 20, acc_sum = 0, draft_sum = 0;
    for (int it = 0; it < steps; ++it) {
      const int ctx = (int)ids.size() + it * 2;
      if (ctx + spec_k + 2 >= max_seq) break;
      req.tokens = {t0}; req.start_pos = (int)ids.size() + it;
      auto a0 = now_ms();
      auto drafts = m->mtp_draft_chain(last_h, t0, ctx, spec_k);
      auto a1 = now_ms();
      coffin::ForwardRequest vreq;
      vreq.row = 0; vreq.slot_row = slot_row.data();
      vreq.tokens.push_back(t0);
      for (int d : drafts) vreq.tokens.push_back(d);
      vreq.start_pos = ctx;
      auto b0 = now_ms();
      auto sv = m->verify_forward(vreq, spec_k + 1, true);
      auto b1 = now_ms();
      int acc = 0;
      for (int j = 0; j < spec_k; ++j) if (argmax(sv.logits[j]) == drafts[j]) ++acc; else break;
      // Manual commit via snapshot/restore + replay like engine:
      // (we use restore_linear_state marker path only if snapshot was taken before verify; here time commit directly)
      (void)a0; (void)b0;
      d_ms += a1 - a0; v_ms += b1 - b0;
      acc_sum += acc; draft_sum += spec_k;
      last_h = sv.hidden[acc];
      t0 = argmax(sv.logits[acc]);
      lg = sv.logits[acc];
    }
    std::printf("SPECTIME K=%d draft=%.2f ms verify=%.2f ms acc_rate=%.3f\n",
                spec_k, d_ms / steps, v_ms / steps, (double)acc_sum / draft_sum);
    return 0;
  }
  if (mode == "tracetest") {
    std::unique_ptr<coffin::Model> m = coffin::create_model(dir, 4096, true, 1);
    const int max_seq = 4096, bs = 64;
    m->enable_paging((max_seq + bs - 1) / bs + 8, bs, 1);
    std::vector<int32_t> slot_row(max_seq);
    for (int i = 0; i < max_seq; ++i) slot_row[i] = i;
    coffin::ForwardRequest req;
    req.row = 0; req.slot_row = slot_row.data();
    m->reset();
    req.tokens = ids; req.start_pos = 0;
    m->verify_forward(req, 1, false);
    std::vector<int> batch = {198, 248045, 248068, 198};
    if (n_dec == 1) batch.resize(1);
    req.tokens = batch; req.start_pos = (int)ids.size();
    auto vr = m->verify_forward(req, (int)batch.size(), false);
    std::printf("tracetest T=%zu top0=%d\n", batch.size(), argmax(vr.logits[0]));
    return 0;
  }
  if (mode == "verifytest") {
    std::unique_ptr<coffin::Model> m = coffin::create_model(dir, 4096, true, 1);
    const int max_seq = 4096, bs = 64;
    m->enable_paging((max_seq + bs - 1) / bs + 8, bs, 1);
    std::vector<int32_t> slot_row(max_seq);
    for (int i = 0; i < max_seq; ++i) slot_row[i] = i;
    coffin::ForwardRequest req;
    req.row = 0; req.slot_row = slot_row.data();

    // 1. Sequential ground-truth greedy
    m->reset();
    req.tokens = ids; req.start_pos = 0;
    std::vector<std::vector<float>> ref_lg;
    auto vr0 = m->verify_forward(req, 1, false);
    std::vector<int> seq_ids = ids;
    int t = argmax(vr0.logits.front());
    std::vector<int> g1;
    g1.push_back(t);
    std::vector<float> last_lg = vr0.logits.front();
    for (int s = 0; s < 12; ++s) {
      req.tokens.assign(1, t);
      req.start_pos = (int)ids.size() + s;
      std::vector<float> lg = m->forward(req);
      ref_lg.push_back(lg);
      t = argmax(lg);
      g1.push_back(t);
    }
    // Also record hidden state logits right after prompt: ref_lg[0] is logits after g1[0].

    // 2. Verify multi-token forward on known tokens [g0, g1, g2, g3] starting at ctx=len(ids)
    m->reset();
    req.tokens = ids; req.start_pos = 0;
    m->verify_forward(req, 1, false);
    const int ctx = (int)ids.size();
    req.tokens = {g1[0], g1[1], g1[2], g1[3]};
    req.start_pos = ctx;
    auto vr4 = m->verify_forward(req, 4, true);
    for (int j = 0; j < 4; ++j) {
      // ref_lg[j-1] is logits AFTER consuming token g1[j-1], so logits predicting g1[j+? ]:
      // ref_lg[0] after g1[0]; for verify row j (token g1[j]) logits should equal ref_lg[j] (row j of verify is after token j).
      float md = 0;
      const auto& a = vr4.logits[j];
      const auto& b = ref_lg[j];
      for (size_t k = 0; k < a.size(); ++k) md = std::max(md, std::fabs(a[k] - b[k]));
      int rt1 = argmax(b);
      std::printf("verify row j=%d top1=%d ref_top1=%d ref_v_at_top=%.3f got_v_at_rt1=%.3f max_logit_diff=%.4f\n",
                  j, argmax(a), rt1, b[rt1], a[rt1], md);
    }
    // 3. Continue with T=1 after verify without rollback: feed g1[4] at pos ctx+4
    req.tokens = {g1[4]}; req.start_pos = ctx + 4;
    std::vector<float> lg5 = m->forward(req);
    {
      float md = 0;
      for (size_t k = 0; k < lg5.size(); ++k) md = std::max(md, std::fabs(lg5[k] - ref_lg[4][k]));
      std::printf("post-verify T=1 (after 5 tokens) top1=%d ref_top1=%d max_logit_diff=%.4f\n",
                  argmax(lg5), argmax(ref_lg[4]), md);
    }
    std::printf("g1[:8]:"); for (int i = 0; i < 8; ++i) std::printf(" %d", g1[i]); std::printf("\n");
    return 0;
  }

  // direct mode
  std::unique_ptr<coffin::Model> m = coffin::create_model(dir, 4096, true, 1);
  const int max_seq = 4096, bs = 64;
  const int num_blocks = (max_seq + bs - 1) / bs + 8;
  m->enable_paging(num_blocks, bs, 1);
  m->reset();

  std::vector<int32_t> slot_row(max_seq);
  for (int i = 0; i < max_seq; ++i) slot_row[i] = i;

  coffin::ForwardRequest req;
  req.row = 0;
  req.slot_row = slot_row.data();

  // Cold then warm prefill at same shape
  for (int r = 0; r < 3; ++r) {
    m->reset();
    req.tokens = ids;
    req.start_pos = 0;
    const double a = now_ms();
    auto vr = m->verify_forward(req, 1, false);
    const double b = now_ms();
    std::printf("prefill run %d T=%d ms=%.2f first=%d\n", r, (int)ids.size(), b - a, argmax(vr.logits.front()));
  }

  // Larger prefill T=512 warm
  {
    std::vector<int> p512;
    while ((int)p512.size() < 512) p512.push_back(ids.back());
    p512.resize(512);
    for (int r = 0; r < 2; ++r) {
      m->reset();
      req.tokens = p512;
      req.start_pos = 0;
      const double a = now_ms();
      m->verify_forward(req, 1, false);
      const double b = now_ms();
      std::printf("prefill T=512 run %d ms=%.2f (%.1f tok/s)\n", r, b - a, 512000.0 / (b - a));
    }
  }

  m->reset();
  req.tokens = ids;
  req.start_pos = 0;
  std::vector<float> logits = m->verify_forward(req, 1, false).logits.front();
  int tok_id = argmax(logits);
  std::vector<int> gen;
  gen.push_back(tok_id);
  std::vector<double> fw_ms;
  for (int s = 0; s < n_dec - 1; ++s) {
    req.tokens.assign(1, tok_id);
    req.start_pos = static_cast<int>(ids.size()) + s;
    const double a = now_ms();
    logits = m->forward(req);
    const double b = now_ms();
    if (s >= 4) fw_ms.push_back(b - a);
    tok_id = argmax(logits);
    gen.push_back(tok_id);
  }
  double sum = 0;
  for (double v : fw_ms) sum += v;
  std::sort(fw_ms.begin(), fw_ms.end());
  std::printf("decode tight-loop mean=%.3f ms p50=%.3f ms (%.2f tok/s)\n",
              sum / fw_ms.size(), fw_ms[fw_ms.size() / 2], 1000.0 / (sum / fw_ms.size()));
  std::printf("gen ids:");
  for (int t : gen) std::printf(" %d", t);
  std::printf("\ndecoded: %s\n", tok.decode(gen, true).c_str());
  return 0;
}

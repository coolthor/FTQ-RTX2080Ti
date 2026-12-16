// Standalone experiment. Access private DP routines without changing the
// library ABI.
#include "../../src/core/ftq_encode.cpp"
#include <array>
#include <memory>
#ifdef NDEBUG
#error "The benchmark requires assertions for its correctness checks"
#endif
#ifndef CLOSURE_BUDGET
#define CLOSURE_BUDGET 6
#endif
static_assert(CLOSURE_BUDGET >= 3);
#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <ftq/ftq.hpp>
#include <queue>
#include <tuple>
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}
using I = int64_t;
constexpr int S = 65536;
constexpr I Q = 1LL << 40, INF = 1LL << 60;
template <int N> void run(const char *path, int rate) {
  constexpr bool row = N == 64;
  constexpr int tiles = 1024 / N;
  float x[2048];
  std::ifstream in(path, std::ios::binary);
  in.read((char *)x, sizeof x);
  assert(in);
  auto start = Clock::now();
  auto base = ftq::encode_f32(x, 16, 128, rate, row ? FTQ_FLAG_ROW_TILE : 0,
                              FTQ_QUALITY_EXACT, nullptr, nullptr,
                              FTQ_LUT_DEFAULT, FTQ_SCALE_FP32);
  double base_ms = elapsed(start) / tiles;
  auto multi = base, adaptive = base;
  auto tv = base.view();
  ftq_internal::PairLutF32 lut{};
  ftq_internal::resolve_lut_f32(&tv, lut);
  auto tab = std::make_unique<StateTable>();
  auto &st = *tab;
  build_state_table(lut, ftq_internal::is_lut_int8(tv.fmt.lut_kind), st);
  std::vector<uint8_t> work(10 << 20);
  auto ws = bind_worker_scratch(work.data(), FTQ_QUALITY_EXACT, 0, 128, false);
  ftq_rate_spec rs{};
  ftq_rate_info(rate, &rs);
  int nc = rs.nc, fb = rs.fine_bits;
  float d = tv.fmt.fine_delta;
  int bytes = base.payload.size() / tiles;
  int bits[N], offset = 0;
  for (int j = 0; j < N; j++) {
    int end = ftq_internal::ftq_pair_end_bit(j, nc);
    bits[j] = end - offset;
    offset = end;
  }
  struct Result {
    double b, m, a, tm, ta;
    int passes = 0;
    bool cert = false;
  };
  Result results[tiles]{};
  auto index = [](int t, int i) {
    return row ? t * 128 + i : (i / 16) * 128 + t * 16 + i % 16;
  };
  for (int t = 0; t < tiles; t++) {
    auto &r = results[t];
    float y[2 * N], w[2 * N], rot[2 * N];
    for (int i = 0; i < 2 * N; i++) {
      int k = index(t, i);
      float scale;
      memcpy(&scale, base.scales.data() + 4 * (k / 128), 4);
      y[i] = x[k] * (1.f / scale);
      w[i] = 1;
    }
    uint16_t states[N], original[N];
    uint8_t buf[256];
    auto pack = [&]() {
      return pack_and_recon_tile_impl<N>(st, states, y, w, nc, fb, d, buf,
                                         nullptr, nullptr, nullptr);
    };
    auto trace = [&](int cur, int cut, bool compact) {
      for (int j = N - 1; j >= 0; j--) {
        states[(j + cut) % N] = cur;
        int f = bits[j];
        int top = ws.bp[j * S + (compact ? cur >> f : cur)];
        cur = (cur >> f) | (top << (16 - f));
      }
      return cur;
    };
    std::vector<float> open(S);
    auto solve = [&](int cut) {
      std::rotate_copy(y, y + 2 * cut, y + 2 * N, rot);
      int end = viterbi_exact_pass<N>(st, rot, w, nc, fb, d, -1, false, ws);
      if (!cut)
        std::copy_n(ws.cost, S, open.begin());
      viterbi_exact_pass<N>(st, rot, w, nc, fb, d, end, true, ws);
      int first = trace(end, cut, false);
      assert(first == end);
      return pack();
    };
    r.b = r.m = r.a = solve(0);
    assert(!memcmp(buf, base.payload.data() + t * bytes, bytes));
    std::copy_n(states, N, original);
    start = Clock::now();
    for (int cut = N / 4; cut < N; cut += N / 4) {
      double score = solve(cut);
      if (score < r.m) {
        r.m = score;
        memcpy(multi.payload.data() + t * bytes, buf, bytes);
      }
    }
    r.tm = elapsed(start);
    start = Clock::now();
    // Quantize pair errors downwards. With fixed scales the objective differs
    // by < N/Q.
    std::vector<I> err(N * 4096), p(S), cost(S), next(S);
    for (int s = 0; s < S; s++) {
      assert(open[s] >= 0 && open[s] < 8192);
      p[s] = I(open[s] * double(Q));
    }
    float mx = (1 << fb) - 1, inv = fb ? 1.f / d : 0;
    int half_step = st.use_i8_lut && fb ? std::lrintf(d * 32.f) : 0;
    for (int j = 0; j < N; j++)
      for (unsigned k = 0; k < 4 * st.lut_entries; k++) {
        int m = k >> 2, a = k & 2 ? -1 : 1, b = k & 1 ? -1 : 1;
        auto diff = [&](float c, int q, int i) -> double {
          return double(quant_fine_one(c, y[i], fb, d, inv, mx * .5f, mx,
                                       st.use_i8_lut, q, half_step, nullptr)) -
                 y[i];
        };
        double u = diff(a * st.lut_a[m], a * st.lut_a_i8[m], 2 * j);
        double v = diff(b * st.lut_b[m], b * st.lut_b_i8[m], 2 * j + 1);
        assert(u * u + v * v < 4096);
        err[j * 4096 + k] = I((u * u + v * v) * Q);
      }
    auto score = [&](const uint16_t *seq) {
      I sum = 0;
      for (int j = 0; j < N; j++)
        sum += err[j * 4096 + st.signed_pair_index[seq[j]]];
      return sum;
    };
    I upper = score(original);
    assert(std::abs(double(upper) / Q - r.b) < (N + 1.) / Q);
    // Balance the open forward and backward costs to avoid nearly tied
    // endpoints.
    for (int j = N - 1; j >= 0; j--) {
      int H = 1 << bits[j], G = S / H;
      auto *e = err.data() + 4096 * j;
      for (int g = 0; g < G; g++) {
        I best = INF;
        for (int k = g * H; k < (g + 1) * H; k++)
          best = std::min(best, cost[k] + e[st.signed_pair_index[k]]);
        for (int h = 0; h < H; h++)
          next[g + h * G] = best;
      }
      cost.swap(next);
    }
    int seed = 0;
    for (int s = 1; s < S; s++)
      if (p[s] + cost[s] < p[seed] + cost[seed])
        seed = s;
    for (int s = 0; s < S; s++)
      p[s] = (p[s] - cost[s]) / 2;
    r.passes++;
    // For i=j the potential cancels. Min over independent endpoints in
    // the same subset is a lower bound for every closed path in that subset.
    using Node = std::tuple<I, int, int>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> todo;
    todo.emplace(0, 0, 0);
    while (!todo.empty() && todo.top() < Node(upper, 0, 0) &&
           r.passes < CLOSURE_BUDGET) {
      auto [bound, mask, val] = todo.top();
      todo.pop();
      r.passes++;
      for (int s = 0; s < S; s++)
        cost[s] = (s & mask) == val ? p[s] : INF;
      for (int j = 0; j < N; j++) {
        int H = 1 << bits[j], G = S / H;
        auto *e = err.data() + 4096 * j;
        for (int g = 0; g < G; g++) {
          I best = cost[g];
          int arg = 0;
          for (int h = 1; h < H; h++) {
            I z = cost[g + h * G];
            if (z < best) {
              best = z;
              arg = h;
            }
          }
          ws.bp[j * S + g] = arg;
          for (int k = g * H; k < (g + 1) * H; k++)
            next[k] = best + e[st.signed_pair_index[k]];
        }
        cost.swap(next);
      }
      I lb = INF;
      int end = -1;
      for (int s = 0; s < S; s++)
        if ((s & mask) == val && cost[s] - p[s] < lb) {
          end = s;
          lb = cost[s] - p[s];
        }
      assert(lb >= bound || !mask);
      if (lb >= upper)
        continue;
      int first = trace(end, 0, true);
      assert((first & mask) == val && score(states) + p[first] - p[end] == lb);
      if (first == end) {
        upper = lb;
        r.a = pack();
        assert(std::abs(double(upper) / Q - r.a) < (N + 1.) / Q);
        memcpy(adaptive.payload.data() + t * bytes, buf, bytes);
      } else {
        // Try the most promising feasible boundary once before branching.
        if (!mask && seed != original[N - 1]) {
          viterbi_exact_pass<N>(st, y, w, nc, fb, d, seed, true, ws);
          r.passes++;
          int begin = trace(seed, 0, false);
          assert(begin == seed);
          I candidate = score(states);
          if (candidate < upper) {
            upper = candidate;
            r.a = pack();
            memcpy(adaptive.payload.data() + t * bytes, buf, bytes);
          }
        }
        int diff = first ^ end, bit = diff & -diff;
        todo.emplace(lb, mask | bit, val);
        todo.emplace(lb, mask | bit, val | bit);
      }
    }
    r.cert = todo.empty() || std::get<0>(todo.top()) >= upper;
    r.ta = elapsed(start);
  }
  auto decode = [](const ftq::OwnedTensor &tensor) {
    auto tv = tensor.view();
    std::array<float, 2048> out{};
    auto rc = ftq_decode_f32(&tv, 0, row ? 16 : 1, out.data(),
                             128 * sizeof(float), 0, nullptr);
    assert(rc == FTQ_OK);
    return out;
  };
  auto b = decode(base), m = decode(multi), a = decode(adaptive);
  for (int t = 0; t < tiles; t++) {
    auto sse = [&](const auto &z) {
      double sum = 0;
      for (int i = 0; i < 2 * N; i++) {
        int k = index(t, i);
        double e = double(z[k]) - x[k];
        sum += e * e;
      }
      return sum;
    };
    auto &r = results[t];
    printf("%s,%d,%d,%d,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%d,%d,%.7g,%.7g,%."
           "7g\n",
           path, rate, row, t, sse(b), sse(m), sse(a), r.b, r.m, r.a, r.passes,
           r.cert, base_ms, r.tm, r.ta);
  }
}
int main(int argc, char **argv) {
  if (argc != 4)
    return 1;
  if (atoi(argv[2]) < 8 || atoi(argv[2]) > 64)
    return 1;
  if (atoi(argv[3]))
    run<64>(argv[1], atoi(argv[2]));
  else
    run<128>(argv[1], atoi(argv[2]));
}

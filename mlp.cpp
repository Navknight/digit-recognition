// Build: g++ -O2 -march=native -std=c++17 -pthread -o build/mlp mlp.cpp
// Run:   build/mlp --epochs 40 --dropout 0.2 --seed 1 --test
//        (tuning runs leave out --test; --help-style options are in parse())
//
// MNIST multilayer perceptron, from scratch: only the C++ standard library,
// hand-written AVX2/FMA kernels, std::thread for the cores.
//
// Compared with fnn.cpp (the v1 784-16-16-10 sigmoid net, kept unchanged):
//   - wider hidden layers (default 784-800-800-10), ReLU, He init
//   - softmax output with cross-entropy cost
//   - SGD with momentum, cosine learning-rate decay, dropout 0.2 on hidden
//   - data augmentation: a fresh random affine + elastic distortion of every
//     training image every epoch (Simard et al. 2003)
//   - all matrix work is one AVX2/FMA micro-kernel (6 images x 16 neurons of
//     sums kept in 12 registers), split across cores with a small thread pool
//
// Evaluation: the last 5,000 training images are held out as a
// validation set and are never trained on. The 10,000 test images are only
// loaded and scored when --test is passed, so tuning runs never see them.
//
// Every output value is summed in the same order whatever the thread count,
// and every random draw is keyed on (seed, epoch, image), so a run is
// bit-for-bit repeatable for a given seed.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if !defined(__AVX2__) || !defined(__FMA__)
#error "needs AVX2 and FMA: compile with -march=native (or -mavx2 -mfma)"
#endif

using namespace std;

constexpr int SIDE = 28, INPUT = 784, CLASSES = 10;
constexpr int pad16(int n) { return (n + 15) / 16 * 16; }

// ============================================================
// Options
// ============================================================

struct Options {
  string data = "data";
  vector<int> hidden = {800, 800};
  int epochs = 40;
  int batch = 128;
  float lr = 0.05f;
  float momentum = 0.9f;
  float weight_decay = 0.0f;
  float dropout = 0.2f; // on hidden activations
  int warmup = 1;       // epochs of linear warm-up before the cosine decay
  // augmentation
  bool augment = true;
  float rotate = 12.0f;    // degrees, uniform +-
  float scale = 0.12f;     // per axis, uniform 1 +- scale
  float shear = 0.15f;     // uniform +-
  float shift = 2.0f;      // pixels, uniform +-
  float elastic_alpha = 34.0f;
  float elastic_sigma = 5.0f;
  uint64_t seed = 1;
  int threads = 6;
  bool test = false; // score the test set at the end
  bool full = false; // train on all 60,000 (no validation set)
};

vector<int> parse_list(const string &s) {
  vector<int> v;
  size_t p = 0;
  while (p < s.size()) {
    size_t q = s.find(',', p);
    if (q == string::npos)
      q = s.size();
    if (q > p)
      v.push_back(stoi(s.substr(p, q - p)));
    p = q + 1;
  }
  return v;
}

Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; i++) {
    string k = argv[i];
    auto val = [&]() -> string {
      if (i + 1 >= argc) {
        cerr << "missing value for " << k << '\n';
        exit(1);
      }
      return argv[++i];
    };
    if (k == "--data") o.data = val();
    else if (k == "--hidden") o.hidden = parse_list(val());
    else if (k == "--epochs") o.epochs = stoi(val());
    else if (k == "--batch") o.batch = stoi(val());
    else if (k == "--lr") o.lr = stof(val());
    else if (k == "--momentum") o.momentum = stof(val());
    else if (k == "--wd") o.weight_decay = stof(val());
    else if (k == "--dropout") o.dropout = stof(val());
    else if (k == "--warmup") o.warmup = stoi(val());
    else if (k == "--no-augment") o.augment = false;
    else if (k == "--rotate") o.rotate = stof(val());
    else if (k == "--scale") o.scale = stof(val());
    else if (k == "--shear") o.shear = stof(val());
    else if (k == "--shift") o.shift = stof(val());
    else if (k == "--alpha") o.elastic_alpha = stof(val());
    else if (k == "--sigma") o.elastic_sigma = stof(val());
    else if (k == "--seed") o.seed = stoull(val());
    else if (k == "--threads") o.threads = stoi(val());
    else if (k == "--test") o.test = true;
    else if (k == "--full") o.full = true;
    else {
      cerr << "unknown option " << k << '\n';
      exit(1);
    }
  }
  for (int h : o.hidden)
    if (h % 16) {
      cerr << "hidden sizes must be multiples of 16\n";
      exit(1);
    }
  return o;
}

// ============================================================
// MNIST loading
// ============================================================

uint32_t read_uint32(ifstream &f) {
  unsigned char b[4];
  f.read(reinterpret_cast<char *>(b), 4);
  return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) |
         (uint32_t(b[2]) << 8) | uint32_t(b[3]);
}

// Raw bytes, image n at pixels[n * 784].
struct Dataset {
  int count = 0;
  vector<uint8_t> pixels;
  vector<int> labels;
};

Dataset load(const string &images, const string &labels) {
  Dataset d;
  ifstream fi(images, ios::binary), fl(labels, ios::binary);
  if (!fi || !fl) {
    cerr << "Could not open " << images << " / " << labels << '\n';
    exit(1);
  }
  uint32_t magic = read_uint32(fi), n = read_uint32(fi);
  uint32_t rows = read_uint32(fi), cols = read_uint32(fi);
  if (magic != 2051 || rows * cols != INPUT) {
    cerr << "Invalid MNIST image file\n";
    exit(1);
  }
  if (read_uint32(fl) != 2049 || read_uint32(fl) != n) {
    cerr << "Invalid MNIST label file\n";
    exit(1);
  }
  d.count = n;
  d.pixels.resize(size_t(n) * INPUT);
  fi.read(reinterpret_cast<char *>(d.pixels.data()), d.pixels.size());
  vector<uint8_t> raw(n);
  fl.read(reinterpret_cast<char *>(raw.data()), n);
  d.labels.assign(raw.begin(), raw.end());
  return d;
}

// ============================================================
// Random numbers: splitmix64, cheap to seed per image
// ============================================================

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float uniform() { return float(next() >> 40) * (1.0f / 16777216.0f); }
  float uniform(float a, float b) { return a + (b - a) * uniform(); }
};

uint64_t key(uint64_t a, uint64_t b, uint64_t c = 0, uint64_t d = 0) {
  Rng r(a);
  uint64_t h = r.next() ^ b;
  r.s = h;
  h = r.next() ^ c;
  r.s = h;
  h = r.next() ^ d;
  r.s = h;
  return r.next();
}

// ============================================================
// Thread pool: the calling thread is worker 0
// ============================================================

class Pool {
public:
  explicit Pool(int n) : n_(max(1, n)) {
    for (int i = 1; i < n_; i++)
      threads_.emplace_back([this] { loop(); });
  }
  ~Pool() {
    {
      lock_guard<mutex> l(m_);
      stop_ = true;
      gen_++;
    }
    cv_.notify_all();
    for (auto &t : threads_)
      t.join();
  }
  int size() const { return n_; }

  // f(i) for every i in [0, count), handed out dynamically. Each i writes
  // its own outputs, so which thread runs it never changes the result.
  template <class F> void parallel_for(int count, F &&f) {
    if (n_ == 1 || count <= 1) {
      for (int i = 0; i < count; i++)
        f(i);
      return;
    }
    atomic<int> next{0};
    function<void()> body = [&] {
      for (int i; (i = next.fetch_add(1, memory_order_relaxed)) < count;)
        f(i);
    };
    {
      lock_guard<mutex> l(m_);
      job_ = &body;
      pending_ = n_ - 1;
      gen_++;
    }
    cv_.notify_all();
    body();
    unique_lock<mutex> l(m_);
    done_.wait(l, [&] { return pending_ == 0; });
  }

private:
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      const function<void()> *job;
      {
        unique_lock<mutex> l(m_);
        cv_.wait(l, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_)
          return;
        job = job_;
      }
      (*job)();
      lock_guard<mutex> l(m_);
      if (--pending_ == 0)
        done_.notify_one();
    }
  }
  int n_;
  vector<thread> threads_;
  mutex m_;
  condition_variable cv_, done_;
  const function<void()> *job_ = nullptr;
  uint64_t gen_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};

// ============================================================
// The one AVX2/FMA kernel: C = A * B (+ epilogue), row-major
// ============================================================
//
// A tile of MR rows x 16 columns of C lives in 2*MR registers (12 for MR=6)
// for the whole k loop. Each step loads one 16-wide row of B (2 registers),
// broadcasts one value from each of the MR rows of A, and does 2*MR fused
// multiply-adds. N must be a multiple of 16 (every layer is padded).

enum Epi {
  PLAIN,     // C = A*B
  BIAS,      // C = bias + A*B
  BIAS_RELU, // C = max(0, bias + A*B)
  GATE       // C = (H > 0 ? scale : 0) * A*B   (ReLU backward, with dropout)
};

struct EpiArgs {
  const float *bias = nullptr;
  const float *H = nullptr;
  int ldh = 0;
  float scale = 1.0f;
};

template <int MR, Epi E>
void kernel(int K, const float *A, int lda, const float *B, int ldb, float *C,
            int ldc, const EpiArgs &e, int row0, int col0) {
  __m256 c0[MR], c1[MR];
  for (int r = 0; r < MR; r++) {
    if (E == BIAS || E == BIAS_RELU) {
      c0[r] = _mm256_loadu_ps(e.bias + col0);
      c1[r] = _mm256_loadu_ps(e.bias + col0 + 8);
    } else {
      c0[r] = _mm256_setzero_ps();
      c1[r] = _mm256_setzero_ps();
    }
  }
  for (int k = 0; k < K; k++) {
    __m256 b0 = _mm256_loadu_ps(B + size_t(k) * ldb);
    __m256 b1 = _mm256_loadu_ps(B + size_t(k) * ldb + 8);
    for (int r = 0; r < MR; r++) {
      __m256 a = _mm256_broadcast_ss(A + size_t(r) * lda + k);
      c0[r] = _mm256_fmadd_ps(a, b0, c0[r]);
      c1[r] = _mm256_fmadd_ps(a, b1, c1[r]);
    }
  }
  const __m256 zero = _mm256_setzero_ps();
  for (int r = 0; r < MR; r++) {
    __m256 x0 = c0[r], x1 = c1[r];
    if (E == BIAS_RELU) {
      x0 = _mm256_max_ps(x0, zero);
      x1 = _mm256_max_ps(x1, zero);
    } else if (E == GATE) {
      const float *h = e.H + size_t(row0 + r) * e.ldh + col0;
      __m256 s = _mm256_set1_ps(e.scale);
      __m256 g0 = _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(h), zero, _CMP_GT_OQ), s);
      __m256 g1 = _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(h + 8), zero, _CMP_GT_OQ), s);
      x0 = _mm256_mul_ps(x0, g0);
      x1 = _mm256_mul_ps(x1, g1);
    }
    _mm256_storeu_ps(C + size_t(r) * ldc, x0);
    _mm256_storeu_ps(C + size_t(r) * ldc + 8, x1);
  }
}

template <Epi E>
void tile(int rows, int K, const float *A, int lda, const float *B, int ldb,
          float *C, int ldc, const EpiArgs &e, int row0, int col0) {
  switch (rows) {
  case 6: kernel<6, E>(K, A, lda, B, ldb, C, ldc, e, row0, col0); break;
  case 5: kernel<5, E>(K, A, lda, B, ldb, C, ldc, e, row0, col0); break;
  case 4: kernel<4, E>(K, A, lda, B, ldb, C, ldc, e, row0, col0); break;
  case 3: kernel<3, E>(K, A, lda, B, ldb, C, ldc, e, row0, col0); break;
  case 2: kernel<2, E>(K, A, lda, B, ldb, C, ldc, e, row0, col0); break;
  case 1: kernel<1, E>(K, A, lda, B, ldb, C, ldc, e, row0, col0); break;
  }
}

// C[M x N] = A[M x K] * B[K x N] with the epilogue, split over the cores in
// (16-column panel, run of 6-row blocks) units.
template <Epi E>
void gemm(Pool &pool, int M, int N, int K, const float *A, int lda,
          const float *B, int ldb, float *C, int ldc, EpiArgs e = {}) {
  const int panels = N / 16, blocks = (M + 5) / 6;
  int want = 4 * pool.size();
  int per = max(1, blocks * panels / want);
  per = min(per, blocks);
  const int runs = (blocks + per - 1) / per;
  pool.parallel_for(panels * runs, [&](int u) {
    int p = u / runs, run = u % runs, col = p * 16;
    int b_end = min(blocks, (run + 1) * per);
    for (int b = run * per; b < b_end; b++) {
      int row = b * 6, rows = min(6, M - row);
      tile<E>(rows, K, A + size_t(row) * lda, lda, B + col, ldb,
              C + size_t(row) * ldc + col, ldc, e, row, col);
    }
  });
}

// dst[c][r] = src[r][c] for an R x Cn block, in 16x16 tiles.
void transpose(Pool &pool, int R, int Cn, const float *src, int lds, float *dst,
               int ldd) {
  const int tiles = (Cn + 15) / 16;
  pool.parallel_for(tiles, [&](int t) {
    int c0 = t * 16, c1 = min(Cn, c0 + 16);
    for (int r0 = 0; r0 < R; r0 += 16) {
      int r1 = min(R, r0 + 16);
      for (int c = c0; c < c1; c++)
        for (int r = r0; r < r1; r++)
          dst[size_t(c) * ldd + r] = src[size_t(r) * lds + c];
    }
  });
}

// ============================================================
// Network
// ============================================================

// Layer l maps in -> out. Weights and bias share one (in + 1) x stride array:
// rows 0..in-1 are w[i][j] (input i -> neuron j), row `in` is the bias. The
// gradient has the same shape, so the bias gradient comes out of the same
// matrix product (a row of ones appended to the inputs).
struct Layer {
  int in, out, stride;
  vector<float> w, g, v; // weights, gradient, momentum
  vector<float> wt;      // transposed weights, for the backward pass
  Layer(int in, int out)
      : in(in), out(out), stride(pad16(out)), w(size_t(in + 1) * stride),
        g(w.size()), v(w.size()), wt(size_t(stride) * in) {}
  const float *bias() const { return &w[size_t(in) * stride]; }
};

struct Network {
  vector<Layer> layers;
  Network(const vector<int> &hidden, uint64_t seed) {
    int in = INPUT;
    for (int h : hidden) {
      layers.emplace_back(in, h);
      in = h;
    }
    layers.emplace_back(in, CLASSES);
    // He initialisation: normal, std sqrt(2 / fan_in); biases 0.
    mt19937_64 gen(key(seed, 0xC0FFEE));
    for (auto &L : layers) {
      normal_distribution<double> dist(0.0, sqrt(2.0 / L.in));
      for (int i = 0; i < L.in; i++)
        for (int j = 0; j < L.out; j++)
          L.w[size_t(i) * L.stride + j] = float(dist(gen));
    }
  }
};

// Per-batch work buffers, sized for the largest batch.
struct Work {
  int rows;
  vector<vector<float>> act;   // act[0] input, act[l+1] output of layer l
  vector<vector<float>> delta; // delta[l]: d cost / d pre-activation of layer l
  vector<float> xt;            // transposed input of a layer, plus a ones row
  Work(const Network &net, int rows) : rows(rows) {
    act.emplace_back(size_t(rows) * INPUT);
    size_t widest = INPUT;
    for (auto &L : net.layers) {
      act.emplace_back(size_t(rows) * L.stride);
      delta.emplace_back(size_t(rows) * L.stride);
      widest = max<size_t>(widest, L.in);
    }
    xt.resize((widest + 1) * rows);
  }
};

void forward(Pool &pool, const Network &net, Work &w, int M, bool train,
             float dropout, uint64_t drop_key) {
  int L = net.layers.size();
  int ldx = INPUT;
  for (int l = 0; l < L; l++) {
    const Layer &ly = net.layers[l];
    EpiArgs e;
    e.bias = ly.bias();
    if (l + 1 < L)
      gemm<BIAS_RELU>(pool, M, ly.stride, ly.in, w.act[l].data(), ldx,
                      ly.w.data(), ly.stride, w.act[l + 1].data(), ly.stride, e);
    else
      gemm<BIAS>(pool, M, ly.stride, ly.in, w.act[l].data(), ldx, ly.w.data(),
                 ly.stride, w.act[l + 1].data(), ly.stride, e);
    if (train && dropout > 0.0f && l + 1 < L) {
      float keep = 1.0f / (1.0f - dropout);
      float *h = w.act[l + 1].data();
      pool.parallel_for(M, [&](int r) {
        Rng rng(key(drop_key, l, r));
        float *row = h + size_t(r) * ly.stride;
        for (int j = 0; j < ly.out; j++)
          row[j] = rng.uniform() < dropout ? 0.0f : row[j] * keep;
      });
    }
    ldx = ly.stride;
  }
}

// Softmax + cross-entropy on the last layer's outputs. Writes the output
// delta (p - onehot) / M and returns the summed loss; counts correct answers.
double softmax_xent(const Network &net, Work &w, int M, const int *labels,
                    int &correct) {
  const Layer &out = net.layers.back();
  const float *z = w.act.back().data();
  float *d = w.delta.back().data();
  double loss = 0.0;
  for (int r = 0; r < M; r++) {
    const float *zr = z + size_t(r) * out.stride;
    float *dr = d + size_t(r) * out.stride;
    int best = int(max_element(zr, zr + CLASSES) - zr);
    correct += best == labels[r];
    float mx = zr[best], sum = 0.0f;
    for (int j = 0; j < CLASSES; j++)
      sum += (dr[j] = exp(zr[j] - mx));
    loss += log(sum) - (zr[labels[r]] - mx);
    for (int j = 0; j < CLASSES; j++)
      dr[j] = (dr[j] / sum - (j == labels[r] ? 1.0f : 0.0f)) / M;
    for (int j = CLASSES; j < out.stride; j++)
      dr[j] = 0.0f;
  }
  return loss;
}

void backward(Pool &pool, Network &net, Work &w, int M, float dropout) {
  int L = net.layers.size();
  for (int l = L - 1; l >= 0; l--) {
    Layer &ly = net.layers[l];
    int ldx = l == 0 ? INPUT : net.layers[l - 1].stride;
    // gradient: [x^T; 1] (in+1 x M) times delta (M x stride)
    transpose(pool, M, ly.in, w.act[l].data(), ldx, w.xt.data(), M);
    fill_n(w.xt.data() + size_t(ly.in) * M, M, 1.0f);
    gemm<PLAIN>(pool, ly.in + 1, ly.stride, M, w.xt.data(), M,
                w.delta[l].data(), ly.stride, ly.g.data(), ly.stride);
    if (l == 0)
      break;
    // delta of the layer below: (delta * w^T), gated by ReLU' (and dropout)
    transpose(pool, ly.in, ly.stride, ly.w.data(), ly.stride, ly.wt.data(),
              ly.in);
    EpiArgs e;
    e.H = w.act[l].data();
    e.ldh = ldx;
    e.scale = dropout > 0.0f ? 1.0f / (1.0f - dropout) : 1.0f;
    gemm<GATE>(pool, M, ly.in, ly.stride, w.delta[l].data(), ly.stride,
               ly.wt.data(), ly.in, w.delta[l - 1].data(), ldx, e);
  }
}

// v = momentum * v - lr * (g + wd * w);  w += v   (8 at a time)
void update(Pool &pool, Network &net, float lr, float momentum, float wd) {
  for (auto &ly : net.layers) {
    size_t n = ly.w.size();
    const size_t chunk = 16384;
    int parts = int((n + chunk - 1) / chunk);
    pool.parallel_for(parts, [&](int p) {
      size_t a = size_t(p) * chunk, b = min(n, a + chunk);
      __m256 mu = _mm256_set1_ps(momentum), nlr = _mm256_set1_ps(-lr),
             vwd = _mm256_set1_ps(wd);
      for (size_t k = a; k < b; k += 8) {
        __m256 wv = _mm256_loadu_ps(&ly.w[k]);
        __m256 g = _mm256_fmadd_ps(vwd, wv, _mm256_loadu_ps(&ly.g[k]));
        __m256 v = _mm256_fmadd_ps(nlr, g, _mm256_mul_ps(mu, _mm256_loadu_ps(&ly.v[k])));
        _mm256_storeu_ps(&ly.v[k], v);
        _mm256_storeu_ps(&ly.w[k], _mm256_add_ps(wv, v));
      }
    });
    // padding columns must stay exactly 0 (they are, since their gradient is 0)
  }
}

// ============================================================
// Input: normalise, and for training distort
// ============================================================

struct Distorter {
  const Options &o;
  vector<float> gauss; // 1-D Gaussian kernel for the elastic field
  int radius;
  explicit Distorter(const Options &o) : o(o) {
    radius = max(1, int(ceil(3.0f * o.elastic_sigma)));
    gauss.resize(2 * radius + 1);
    float s = 0.0f;
    for (int i = -radius; i <= radius; i++)
      s += gauss[i + radius] =
          exp(-0.5f * i * i / (o.elastic_sigma * o.elastic_sigma));
    for (auto &g : gauss)
      g /= s;
  }

  // Smooth a 28x28 field of uniform(-1, 1) noise with the Gaussian (zero
  // outside the image), separably.
  void smooth_field(Rng &rng, float *out) const {
    float raw[INPUT], tmp[INPUT];
    for (float &x : raw)
      x = rng.uniform(-1.0f, 1.0f);
    for (int y = 0; y < SIDE; y++)
      for (int x = 0; x < SIDE; x++) {
        float s = 0.0f;
        for (int k = -radius; k <= radius; k++) {
          int xx = x + k;
          if (xx >= 0 && xx < SIDE)
            s += gauss[k + radius] * raw[y * SIDE + xx];
        }
        tmp[y * SIDE + x] = s;
      }
    for (int y = 0; y < SIDE; y++)
      for (int x = 0; x < SIDE; x++) {
        float s = 0.0f;
        for (int k = -radius; k <= radius; k++) {
          int yy = y + k;
          if (yy >= 0 && yy < SIDE)
            s += gauss[k + radius] * tmp[yy * SIDE + x];
        }
        out[y * SIDE + x] = s;
      }
  }

  // out = distorted copy of img in [0, 1]: random rotation, scale, shear and
  // shift about the centre, plus an elastic displacement field; bilinear
  // sampling, black outside the image.
  void distort(const uint8_t *img, Rng &rng, float *out) const {
    const float deg = 3.14159265f / 180.0f;
    float th = rng.uniform(-o.rotate, o.rotate) * deg;
    float sx = rng.uniform(1 - o.scale, 1 + o.scale);
    float sy = rng.uniform(1 - o.scale, 1 + o.scale);
    float sh = rng.uniform(-o.shear, o.shear);
    float tx = rng.uniform(-o.shift, o.shift);
    float ty = rng.uniform(-o.shift, o.shift);
    // forward map M = R * Shear * S; we need its inverse to pull pixels
    float c = cos(th), s = sin(th);
    float m00 = c * sx, m01 = c * sh * sy - s * sy;
    float m10 = s * sx, m11 = s * sh * sy + c * sy;
    float det = m00 * m11 - m01 * m10;
    float i00 = m11 / det, i01 = -m01 / det, i10 = -m10 / det, i11 = m00 / det;

    float dx[INPUT], dy[INPUT];
    bool elastic = o.elastic_alpha > 0.0f;
    if (elastic) {
      smooth_field(rng, dx);
      smooth_field(rng, dy);
    }
    const float ctr = (SIDE - 1) / 2.0f;
    for (int y = 0; y < SIDE; y++)
      for (int x = 0; x < SIDE; x++) {
        float u = x - ctr - tx, v = y - ctr - ty;
        float px = i00 * u + i01 * v + ctr, py = i10 * u + i11 * v + ctr;
        if (elastic) {
          px += o.elastic_alpha * dx[y * SIDE + x];
          py += o.elastic_alpha * dy[y * SIDE + x];
        }
        int x0 = int(floor(px)), y0 = int(floor(py));
        float fx = px - x0, fy = py - y0;
        auto at = [&](int yy, int xx) -> float {
          return (xx < 0 || yy < 0 || xx >= SIDE || yy >= SIDE)
                     ? 0.0f
                     : img[yy * SIDE + xx] * (1.0f / 255.0f);
        };
        out[y * SIDE + x] =
            (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x0 + 1)) +
            fy * ((1 - fx) * at(y0 + 1, x0) + fx * at(y0 + 1, x0 + 1));
      }
  }
};

// ============================================================
// Evaluation
// ============================================================

int count_correct(Pool &pool, const Network &net, Work &w, const Dataset &d,
                  const vector<int> &idx, float mean, float inv_std) {
  int correct = 0;
  for (size_t start = 0; start < idx.size(); start += w.rows) {
    int M = int(min<size_t>(w.rows, idx.size() - start));
    float *x = w.act[0].data();
    pool.parallel_for(M, [&](int r) {
      const uint8_t *img = &d.pixels[size_t(idx[start + r]) * INPUT];
      for (int k = 0; k < INPUT; k++)
        x[size_t(r) * INPUT + k] = (img[k] / 255.0f - mean) * inv_std;
    });
    forward(pool, net, w, M, false, 0.0f, 0);
    const Layer &out = net.layers.back();
    for (int r = 0; r < M; r++) {
      const float *z = &w.act.back()[size_t(r) * out.stride];
      correct += (max_element(z, z + CLASSES) - z) == d.labels[idx[start + r]];
    }
  }
  return correct;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char **argv) {
  Options o = parse(argc, argv);
  Dataset train = load(o.data + "/train-images-idx3-ubyte",
                       o.data + "/train-labels-idx1-ubyte");

  // Fixed split: the last 5,000 training images are the validation set.
  const int VAL = 5000;
  vector<int> train_idx, val_idx;
  for (int i = 0; i < train.count; i++)
    (o.full || i < train.count - VAL ? train_idx : val_idx).push_back(i);

  // Input normalisation from the training split only.
  double s = 0, s2 = 0;
  for (int i : train_idx)
    for (int k = 0; k < INPUT; k++) {
      double v = train.pixels[size_t(i) * INPUT + k] / 255.0;
      s += v;
      s2 += v * v;
    }
  double n_px = double(train_idx.size()) * INPUT;
  float mean = float(s / n_px);
  float inv_std = float(1.0 / sqrt(s2 / n_px - (s / n_px) * (s / n_px)));

  cout << "layers 784";
  for (int h : o.hidden)
    cout << '-' << h;
  cout << "-10 relu/softmax | train " << train_idx.size() << " val "
       << val_idx.size() << " | epochs " << o.epochs << " batch " << o.batch
       << " lr " << o.lr << " mom " << o.momentum << " wd " << o.weight_decay
       << " dropout " << o.dropout << " | augment "
       << (o.augment ? "on" : "off");
  if (o.augment)
    cout << " (rot " << o.rotate << " scale " << o.scale << " shear "
         << o.shear << " shift " << o.shift << " elastic " << o.elastic_alpha
         << "/" << o.elastic_sigma << ")";
  cout << " | seed " << o.seed << " threads " << o.threads << endl;

  Pool pool(o.threads);
  Network net(o.hidden, o.seed);
  Work work(net, max(o.batch, 500));
  Distorter distorter(o);

  vector<int> order = train_idx;
  mt19937_64 shuffler(key(o.seed, 0x5EED));
  const int steps_per_epoch = int((order.size() + o.batch - 1) / o.batch);
  const long total_steps = long(steps_per_epoch) * o.epochs;
  long step = 0;
  vector<int> batch_labels(o.batch);

  auto t0 = chrono::steady_clock::now();
  for (int epoch = 1; epoch <= o.epochs; epoch++) {
    shuffle(order.begin(), order.end(), shuffler);
    double loss = 0;
    int correct = 0;
    float lr = 0;
    for (size_t start = 0; start < order.size(); start += o.batch, step++) {
      int M = int(min<size_t>(o.batch, order.size() - start));
      // learning rate: linear warm-up, then cosine decay to 0
      long warm = long(o.warmup) * steps_per_epoch;
      if (step < warm)
        lr = o.lr * float(step + 1) / warm;
      else
        lr = o.lr * 0.5f *
             (1.0f + cos(3.14159265f * float(step - warm) / (total_steps - warm)));

      float *x = work.act[0].data();
      pool.parallel_for(M, [&](int r) {
        int id = order[start + r];
        const uint8_t *img = &train.pixels[size_t(id) * INPUT];
        float *row = x + size_t(r) * INPUT;
        if (o.augment) {
          Rng rng(key(o.seed, epoch, id));
          distorter.distort(img, rng, row);
          for (int k = 0; k < INPUT; k++)
            row[k] = (row[k] - mean) * inv_std;
        } else {
          for (int k = 0; k < INPUT; k++)
            row[k] = (img[k] / 255.0f - mean) * inv_std;
        }
      });
      for (int r = 0; r < M; r++)
        batch_labels[r] = train.labels[order[start + r]];

      forward(pool, net, work, M, true, o.dropout, key(o.seed, 0xD209, step));
      loss += softmax_xent(net, work, M, batch_labels.data(), correct);
      backward(pool, net, work, M, o.dropout);
      update(pool, net, lr, o.momentum, o.weight_decay);
    }
    double secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    printf("epoch %3d  lr %.4f  loss %.4f  train(aug) %.2f%%", epoch, lr,
           loss / order.size(), 100.0 * correct / order.size());
    if (!val_idx.empty()) {
      // validation scoring is outside the timed training work
      auto v0 = chrono::steady_clock::now();
      int vc = count_correct(pool, net, work, train, val_idx, mean, inv_std);
      t0 += chrono::steady_clock::now() - v0;
      printf("  val %.2f%%", 100.0 * vc / val_idx.size());
    }
    printf("  %.1fs\n", secs);
    fflush(stdout);
  }
  double train_secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
  printf("training wall clock: %.1f s for %d epochs (%.2f s/epoch)\n",
         train_secs, o.epochs, train_secs / o.epochs);

  if (o.test) {
    Dataset test = load(o.data + "/t10k-images-idx3-ubyte",
                        o.data + "/t10k-labels-idx1-ubyte");
    vector<int> all(test.count);
    iota(all.begin(), all.end(), 0);
    int c = count_correct(pool, net, work, test, all, mean, inv_std);
    printf("test accuracy: %.2f%% (%d / %d)\n", 100.0 * c / test.count, c,
           test.count);
  }
}

// Build: g++ -O2 -march=native -std=c++17 -o fnn fnn.cpp
//
// The maths is unchanged from the plain version: sigmoid layers, squared-error
// cost, backprop, mini-batch gradient descent. What changed is how the work is
// laid out for the CPU:
//   - floats in flat arrays, so one AVX2 register holds 8 neighbouring values
//   - explicit AVX2/FMA intrinsics for the three hot loops
//   - tiling: TILE images go through each layer together, so every weight row
//     is loaded once and used TILE times while the sums stay in registers

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#if !defined(__AVX2__) || !defined(__FMA__)
#error "needs AVX2 and FMA: compile with -march=native (or -mavx2 -mfma)"
#endif

using namespace std;

const int BATCH_SIZE = 100;
const double LEARNING_RATE = 2.0;

const int INPUT = 784;
const int HIDDEN1 = 16;
const int HIDDEN2 = 16;
const int OUTPUT = 10;

// Images processed together. 4 images x 2 registers of sums, plus the 2
// registers of the weight row, fits comfortably in AVX2's 16 registers.
const int TILE = 4;

// Each layer's neurons are padded to a multiple of 8 (one register), so the
// output layer's 10 become 16. Padding weights stay 0 and are never read out.
constexpr int pad8(int n) { return (n + 7) / 8 * 8; }
constexpr int S1 = pad8(HIDDEN1), S2 = pad8(HIDDEN2), S3 = pad8(OUTPUT);

// ============================================================
// MNIST loading
// ============================================================

uint32_t read_uint32(ifstream &file) {
  unsigned char bytes[4];
  file.read(reinterpret_cast<char *>(bytes), 4);

  return (uint32_t(bytes[0]) << 24) | (uint32_t(bytes[1]) << 16) |
         (uint32_t(bytes[2]) << 8) | uint32_t(bytes[3]);
}

// All images back to back: image n is pixels[n * 784 .. n * 784 + 783].
struct Images {
  uint32_t count = 0;
  vector<float> pixels;
  const float *operator[](size_t n) const { return &pixels[n * INPUT]; }
};

Images load_images(const string &filename) {
  ifstream file(filename, ios::binary);

  if (!file) {
    cerr << "Could not open " << filename << '\n';
    exit(1);
  }

  uint32_t magic = read_uint32(file);
  uint32_t count = read_uint32(file);
  uint32_t rows = read_uint32(file);
  uint32_t cols = read_uint32(file);

  if (magic != 2051 || rows * cols != INPUT) {
    cerr << "Invalid MNIST image file\n";
    exit(1);
  }

  // One read for the whole file instead of one call per pixel.
  vector<unsigned char> raw(size_t(count) * INPUT);
  file.read(reinterpret_cast<char *>(raw.data()), raw.size());

  Images images{count, vector<float>(raw.size())};
  for (size_t k = 0; k < raw.size(); k++)
    images.pixels[k] = raw[k] / 255.0f;

  return images;
}

vector<int> load_labels(const string &filename) {
  ifstream file(filename, ios::binary);

  if (!file) {
    cerr << "Could not open " << filename << '\n';
    exit(1);
  }

  uint32_t magic = read_uint32(file);
  uint32_t count = read_uint32(file);

  if (magic != 2049) {
    cerr << "Invalid MNIST label file\n";
    exit(1);
  }

  vector<unsigned char> raw(count);
  file.read(reinterpret_cast<char *>(raw.data()), count);

  return vector<int>(raw.begin(), raw.end());
}

// ============================================================
// Network
// ============================================================

float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

float sigmoid_gradient(float a) { return a * (1.0f - a); }

// One layer, stored input-first and flat: w[i * stride + j] is the weight
// from input i to neuron j, so all of input i's weights sit side by side and
// load straight into registers. Gradients use the same shape.
struct Layer {
  int in, out, stride;
  vector<float> w, b;

  Layer(int in, int out)
      : in(in), out(out), stride(pad8(out)), w(size_t(in) * pad8(out)),
        b(pad8(out)) {}

  float &at(int i, int j) { return w[size_t(i) * stride + j]; }
  float at(int i, int j) const { return w[size_t(i) * stride + j]; }
  void clear() {
    fill(w.begin(), w.end(), 0.0f);
    fill(b.begin(), b.end(), 0.0f);
  }
};

struct Network {
  Layer l1{INPUT, HIDDEN1}, l2{HIDDEN1, HIDDEN2}, l3{HIDDEN2, OUTPUT};

  // Same generator, range and order as before, so the starting weights are
  // the same numbers (rounded to float).
  Network() {
    mt19937 gen(42);
    uniform_real_distribution<double> dist(-0.1, 0.1);

    for (Layer *L : {&l1, &l2, &l3})
      for (int i = 0; i < L->in; i++)
        for (int j = 0; j < L->out; j++)
          L->at(i, j) = dist(gen);

    for (Layer *L : {&l1, &l2, &l3})
      for (int j = 0; j < L->out; j++)
        L->b[j] = dist(gen);
  }
};

struct Gradients {
  Layer l1{INPUT, HIDDEN1}, l2{HIDDEN1, HIDDEN2}, l3{HIDDEN2, OUTPUT};

  void clear() {
    l1.clear();
    l2.clear();
    l3.clear();
  }
};

// ============================================================
// SIMD kernels
// ============================================================
//
// T is how many images are in the tile, S the layer's padded width. Both are
// compile-time constants, so the small loops over t and v unroll completely
// and the accumulators stay in registers.

// Add up the 8 lanes of a register.
float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

// out[t][j] = sigmoid(b[j] + sum_i x[t][i] * w[i][j]) for T images at once.
// For each input i, the row w[i][0..S) is loaded once and multiplied into
// every image's sums with a fused multiply-add. An input that is 0 in every
// image of the tile (the blank border of MNIST) adds nothing, so it's skipped.
template <int T, int S>
void forward_tile(const Layer &L, const float *const *x, float (*out)[S]) {
  constexpr int V = S / 8;
  __m256 acc[T][V];

  for (int t = 0; t < T; t++)
    for (int v = 0; v < V; v++)
      acc[t][v] = _mm256_loadu_ps(&L.b[v * 8]);

  for (int i = 0; i < L.in; i++) {
    bool any = false;
    for (int t = 0; t < T; t++)
      any |= x[t][i] != 0.0f;
    if (!any)
      continue;

    __m256 w[V];
    for (int v = 0; v < V; v++)
      w[v] = _mm256_loadu_ps(&L.w[size_t(i) * S + v * 8]);

    for (int t = 0; t < T; t++) {
      __m256 xi = _mm256_set1_ps(x[t][i]);
      for (int v = 0; v < V; v++)
        acc[t][v] = _mm256_fmadd_ps(xi, w[v], acc[t][v]);
    }
  }

  // 42 sigmoids per image are nothing next to the 12,960 multiply-adds, so
  // they stay scalar (AVX2 has no exp instruction).
  for (int t = 0; t < T; t++) {
    for (int v = 0; v < V; v++)
      _mm256_storeu_ps(&out[t][v * 8], acc[t][v]);
    for (int j = 0; j < S; j++)
      out[t][j] = sigmoid(out[t][j]);
  }
}

// Gradient of one layer, summed over the tile:
//   g.w[i][j] += sum_t prev[t][i] * d[t][j]      g.b[j] += sum_t d[t][j]
// The tile's deltas stay in registers while the loop walks down the rows.
template <int T, int S>
void accumulate_tile(Layer &G, const float *const *prev, const float (*d)[S]) {
  constexpr int V = S / 8;
  __m256 dv[T][V];

  for (int t = 0; t < T; t++)
    for (int v = 0; v < V; v++)
      dv[t][v] = _mm256_loadu_ps(&d[t][v * 8]);

  for (int i = 0; i < G.in; i++) {
    bool any = false;
    for (int t = 0; t < T; t++)
      any |= prev[t][i] != 0.0f;
    if (!any)
      continue;

    for (int v = 0; v < V; v++) {
      float *row = &G.w[size_t(i) * S + v * 8];
      __m256 g = _mm256_loadu_ps(row);
      for (int t = 0; t < T; t++)
        g = _mm256_fmadd_ps(_mm256_set1_ps(prev[t][i]), dv[t][v], g);
      _mm256_storeu_ps(row, g);
    }
  }

  for (int v = 0; v < V; v++) {
    __m256 g = _mm256_loadu_ps(&G.b[v * 8]);
    for (int t = 0; t < T; t++)
      g = _mm256_add_ps(g, dv[t][v]);
    _mm256_storeu_ps(&G.b[v * 8], g);
  }
}

// Pass the blame back one layer:
//   dprev[t][i] = sigmoid'(prev[t][i]) * sum_j w[i][j] * d[t][j]
// The sum over j is a dot product of row i with the tile's delta, done 8
// lanes at a time and then added across the register.
template <int T, int S, int SP>
void backprop_tile(const Layer &L, const float *const *prev,
                   const float (*d)[S], float (*dprev)[SP]) {
  constexpr int V = S / 8;

  for (int t = 0; t < T; t++) {
    for (int i = 0; i < L.in; i++) {
      __m256 s = _mm256_setzero_ps();
      for (int v = 0; v < V; v++)
        s = _mm256_fmadd_ps(_mm256_loadu_ps(&L.w[size_t(i) * S + v * 8]),
                            _mm256_loadu_ps(&d[t][v * 8]), s);
      dprev[t][i] = hsum(s) * sigmoid_gradient(prev[t][i]);
    }
    for (int i = L.in; i < SP; i++)
      dprev[t][i] = 0.0f;
  }
}

// w -= scale * g over a whole layer, 8 weights per instruction. The arrays
// are always a multiple of 8 long because of the padding.
void update_layer(Layer &L, const Layer &G, float scale) {
  __m256 s = _mm256_set1_ps(-scale);
  for (size_t k = 0; k < L.w.size(); k += 8)
    _mm256_storeu_ps(&L.w[k], _mm256_fmadd_ps(s, _mm256_loadu_ps(&G.w[k]),
                                              _mm256_loadu_ps(&L.w[k])));
  for (size_t k = 0; k < L.b.size(); k += 8)
    _mm256_storeu_ps(&L.b[k], _mm256_fmadd_ps(s, _mm256_loadu_ps(&G.b[k]),
                                              _mm256_loadu_ps(&L.b[k])));
}

void update(Network &net, const Gradients &g, int batch_size) {
  float scale = LEARNING_RATE / batch_size;
  update_layer(net.l1, g.l1, scale);
  update_layer(net.l2, g.l2, scale);
  update_layer(net.l3, g.l3, scale);
}

// ============================================================
// One tile: forward, cost, backprop
// ============================================================

struct TileActivations {
  alignas(32) float h1[TILE][S1];
  alignas(32) float h2[TILE][S2];
  alignas(32) float h3[TILE][S3];
};

template <int T>
void forward(const Network &net, const float *const *x, TileActivations &a) {
  const float *p1[T], *p2[T];
  for (int t = 0; t < T; t++) {
    p1[t] = a.h1[t];
    p2[t] = a.h2[t];
  }
  forward_tile<T, S1>(net.l1, x, a.h1);
  forward_tile<T, S2>(net.l2, p1, a.h2);
  forward_tile<T, S3>(net.l3, p2, a.h3);
}

// Runs T images forward, adds their gradients into g and returns their total
// cost (squared error / 2, as before).
template <int T>
double train_tile(const Network &net, Gradients &g, const float *const *x,
                  const int *label) {
  TileActivations a;
  forward<T>(net, x, a);

  alignas(32) float d3[TILE][S3], d2[TILE][S2], d1[TILE][S1];
  double total = 0.0;

  for (int t = 0; t < T; t++) {
    for (int j = 0; j < S3; j++) {
      if (j >= OUTPUT) {
        d3[t][j] = 0.0f; // padding neurons never contribute
        continue;
      }
      float diff = a.h3[t][j] - (j == label[t] ? 1.0f : 0.0f);
      total += 0.5 * diff * diff;
      d3[t][j] = diff * sigmoid_gradient(a.h3[t][j]);
    }
  }

  const float *p1[T], *p2[T];
  for (int t = 0; t < T; t++) {
    p1[t] = a.h1[t];
    p2[t] = a.h2[t];
  }

  accumulate_tile<T, S3>(g.l3, p2, d3);
  backprop_tile<T, S3, S2>(net.l3, p2, d3, d2);
  accumulate_tile<T, S2>(g.l2, p1, d2);
  backprop_tile<T, S2, S1>(net.l2, p1, d2, d1);
  accumulate_tile<T, S1>(g.l1, x, d1);

  return total;
}

template <int T> void predict(const Network &net, const float *const *x, int *out) {
  TileActivations a;
  forward<T>(net, x, a);
  for (int t = 0; t < T; t++)
    out[t] = max_element(a.h3[t], a.h3[t] + OUTPUT) - a.h3[t];
}

// ============================================================
// Export
// ============================================================

// The site reads W neuron-first (W[j][k]: input k -> neuron j), but this
// network stores w[i][j] input-first, so each layer is written transposed.
void write_layer(ofstream &out, const Layer &L) {
  auto num = [&](double x) { out << round(x * 1e4) / 1e4; };

  out << "{\"W\":[";
  for (int j = 0; j < L.out; j++) {
    out << (j ? ",[" : "[");
    for (int i = 0; i < L.in; i++) {
      if (i)
        out << ',';
      num(L.at(i, j));
    }
    out << ']';
  }
  out << "],\"b\":[";
  for (int j = 0; j < L.out; j++) {
    if (j)
      out << ',';
    num(L.b[j]);
  }
  out << "]}";
}

void export_weights(const Network &net, const string &filename) {
  filesystem::create_directories(filesystem::path(filename).parent_path());
  ofstream out(filename);

  out << "{\"sizes\":[" << INPUT << ',' << HIDDEN1 << ',' << HIDDEN2 << ','
      << OUTPUT << "],\"activation\":\"sigmoid\",\"output\":\"sigmoid\","
      << "\"layers\":[";
  write_layer(out, net.l1);
  out << ',';
  write_layer(out, net.l2);
  out << ',';
  write_layer(out, net.l3);
  out << "]}";

  cout << "wrote " << filename << '\n';
}

// ============================================================
// Main
// ============================================================

int main() {

  // CHANGE THIS TO YOUR MNIST DIRECTORY
  string data_dir = "/home/navknight/.cache/kagglehub/datasets/hojjatk/"
                    "mnist-dataset/versions/1";

  auto images = load_images(data_dir +
                            "/train-images-idx3-ubyte/train-images-idx3-ubyte");
  auto test_images =
      load_images(data_dir + "/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte");

  auto labels = load_labels(data_dir +
                            "/train-labels-idx1-ubyte/train-labels-idx1-ubyte");
  auto test_labels =
      load_labels(data_dir + "/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte");
  cout << "Loaded " << images.count << " images\n";

  Network net;
  Gradients gradients;

  vector<int> order(images.count);

  iota(order.begin(), order.end(), 0);

  mt19937 rng(42);

  for (int epoch = 1; epoch <= 100; epoch++) {

    shuffle(order.begin(), order.end(), rng);

    double epoch_cost = 0.0;

    for (int start = 0; start < (int)images.count; start += BATCH_SIZE) {

      gradients.clear();

      int end = min(start + BATCH_SIZE, (int)images.count);

      int batch_size = end - start;

      // Full tiles of TILE images, then any leftovers one at a time.
      int p = start;
      for (; p + TILE <= end; p += TILE) {
        const float *x[TILE];
        int label[TILE];
        for (int t = 0; t < TILE; t++) {
          x[t] = images[order[p + t]];
          label[t] = labels[order[p + t]];
        }
        epoch_cost += train_tile<TILE>(net, gradients, x, label);
      }
      for (; p < end; p++) {
        const float *x[1] = {images[order[p]]};
        int label[1] = {labels[order[p]]};
        epoch_cost += train_tile<1>(net, gradients, x, label);
      }

      update(net, gradients, batch_size);

      if (start % 1000 == 0) {

        cout << "epoch " << epoch << " batch " << start << " cost "
             << epoch_cost / (start + batch_size) << '\n';
      }
    }
  }

  int correct = 0;
  int n = test_images.count;
  int i = 0;

  for (; i + TILE <= n; i += TILE) {
    const float *x[TILE];
    int prediction[TILE];
    for (int t = 0; t < TILE; t++)
      x[t] = test_images[i + t];
    predict<TILE>(net, x, prediction);
    for (int t = 0; t < TILE; t++)
      correct += prediction[t] == test_labels[i + t];
  }
  for (; i < n; i++) {
    const float *x[1] = {test_images[i]};
    int prediction[1];
    predict<1>(net, x, prediction);
    correct += prediction[0] == test_labels[i];
  }

  cout << "test accuracy: " << 100.0 * correct / n << "%\n";

  export_weights(net, "../navknight.github.io/public/nn/digits.json");
}

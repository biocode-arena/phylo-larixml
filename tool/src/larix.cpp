// LarixML: maximum-likelihood phylogenetic tree inference.
// Written from scratch: NJ start tree, GTR+G4 / LG+G4, Newton-Raphson branch
// lengths, ML NNI + lazy SPR hill climbing, site-parallel likelihood kernels.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <mutex>
#include <limits>
#include <climits>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_RELAX() _mm_pause()
#else
#define CPU_RELAX() do {} while (0)
#endif
#include <sys/resource.h>
#include <unistd.h>
#include "lg.h"

using namespace std;

typedef double v4d __attribute__((vector_size(32)));
typedef double v4du __attribute__((vector_size(32), aligned(8)));

static const int NCAT = 4;
// CLV storage precision: double by default, float build (-DLARIX_FLOAT) halves memory
#ifdef LARIX_FLOAT
typedef float real;
static const double SCALE_THR = 5.421010862427522e-20;  // 2^-64
static const double SCALE_FAC = 1.8446744073709552e+19; // 2^64
static const double LOG_SCALE = -44.3614195558365;      // ln(2^-64)
#else
typedef double real;
static const double SCALE_THR = 8.636168555094445e-78;  // 2^-256
static const double SCALE_FAC = 1.157920892373162e+77;  // 2^256
static const double LOG_SCALE = -177.445678223346;      // ln(2^-256)
#endif
static double BL_MIN = 1e-6, BL_MAX = 15.0;

static chrono::steady_clock::time_point T0;
static double elapsed() { return chrono::duration<double>(chrono::steady_clock::now() - T0).count(); }
static int g_verbose = 1;
#define LOG(...)                                         \
  do {                                                   \
    if (g_verbose) {                                     \
      fprintf(stderr, "[%9.2fs] ", elapsed());           \
      fprintf(stderr, __VA_ARGS__);                      \
      fputc('\n', stderr);                               \
      fflush(stderr);                                    \
    }                                                    \
  } while (0)

static double* dalloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, max<size_t>(n, 4) * sizeof(double)) != 0) {
    fprintf(stderr, "out of memory (%zu doubles)\n", n);
    exit(2);
  }
  return (double*)p;
}

// ============================================================ thread pool
struct alignas(64) Part {
  double v[8];
};

struct Pool {
  int T = 1;
  vector<thread> th;
  alignas(64) atomic<uint64_t> gen{0};
  alignas(64) atomic<int> pending{0};
  void (*fn)(void*, int) = nullptr;
  void* ctx = nullptr;
  atomic<bool> quit{false};
  void start(int t) {
    T = max(1, t);
    quit.store(false);
    gen.store(0);
    pending.store(0);
    for (int i = 1; i < T; i++) th.emplace_back(&Pool::worker, this, i);
  }
  void worker(int tid) {
    uint64_t seen = 0;
    for (;;) {
      uint64_t g;
      unsigned spins = 0;
      while ((g = gen.load(memory_order_acquire)) == seen) {
        if (quit.load(memory_order_relaxed)) return;
        CPU_RELAX();
        if (++spins > 20000) {
          this_thread::yield();
          spins = 0;
        }
      }
      seen = g;
      fn(ctx, tid);
      pending.fetch_sub(1, memory_order_acq_rel);
    }
  }
  template <class F>
  void run(F& f) {
    if (T == 1) {
      f(0);
      return;
    }
    fn = [](void* c, int t) { (*(F*)c)(t); };
    ctx = (void*)&f;
    pending.store(T - 1, memory_order_relaxed);
    gen.fetch_add(1, memory_order_acq_rel);
    f(0);
    while (pending.load(memory_order_acquire) != 0) CPU_RELAX();
  }
  void stop() {
    quit.store(true);
    for (auto& t : th) t.join();
    th.clear();
  }
};

// ============================================================ alignment
static const char* AA_ORDER = "ARNDCQEGHILKMFPSTWYV";

struct Alignment {
  vector<string> names;
  vector<string> seqs;
  int n = 0, len = 0;
  bool protein = false;
  int S = 4, NC = 16;
  int npat = 0;
  vector<double> w;          // pattern weights
  vector<uint8_t> codes;     // n * npat
  vector<double> codevec;    // NC * S indicator vectors
  vector<double> empfreq;    // S
  vector<vector<uint8_t>> sitecodes;  // n x len (codes per site), kept for distances
};

static int dna_mask(char c) {
  switch (c) {
    case 'A': return 1;
    case 'C': return 2;
    case 'G': return 4;
    case 'T': case 'U': return 8;
    case 'R': return 5;
    case 'Y': return 10;
    case 'S': return 6;
    case 'W': return 9;
    case 'K': return 12;
    case 'M': return 3;
    case 'B': return 14;
    case 'D': return 13;
    case 'H': return 11;
    case 'V': return 7;
    default: return 15;
  }
}
static int aa_code(char c) {
  if (c >= 'A' && c <= 'Z') {
    const char* p = strchr(AA_ORDER, c);
    if (p) return (int)(p - AA_ORDER);
    if (c == 'B') return 20;
    if (c == 'Z') return 21;
    if (c == 'J') return 22;
  }
  return 23;
}

static void read_fasta(const char* path, Alignment& A) {
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    exit(1);
  }
  string buf;
  {
    char tmp[1 << 16];
    size_t k;
    while ((k = fread(tmp, 1, sizeof tmp, f)) > 0) buf.append(tmp, k);
  }
  fclose(f);
  size_t i = 0;
  long cur = -1;
  while (i < buf.size()) {
    size_t j = buf.find('\n', i);
    if (j == string::npos) j = buf.size();
    size_t e = j;
    while (e > i && isspace((unsigned char)buf[e - 1])) e--;
    if (e > i && buf[i] == '>') {
      size_t s = i + 1;
      while (s < e && isspace((unsigned char)buf[s])) s++;
      size_t t = s;
      while (t < e && !isspace((unsigned char)buf[t])) t++;
      A.names.push_back(buf.substr(s, t - s));
      A.seqs.emplace_back();
      cur = (long)A.seqs.size() - 1;
    } else if (cur >= 0) {
      string& sq = A.seqs[cur];
      for (size_t k = i; k < e; k++) {
        char c = buf[k];
        if (!isspace((unsigned char)c)) sq.push_back((char)toupper((unsigned char)c));
      }
    }
    i = j + 1;
  }
  A.n = (int)A.seqs.size();
  A.len = 0;
  for (auto& s : A.seqs) A.len = max(A.len, (int)s.size());
  for (auto& s : A.seqs)
    if ((int)s.size() < A.len) s.append(A.len - s.size(), '-');
}

static void encode_alignment(Alignment& A) {
  // detect alphabet
  long long letters = 0, nuc = 0;
  for (auto& s : A.seqs)
    for (char c : s) {
      if (c >= 'A' && c <= 'Z') {
        letters++;
        if (c == 'A' || c == 'C' || c == 'G' || c == 'T' || c == 'U' || c == 'N') nuc++;
      }
    }
  A.protein = !(letters == 0 || nuc >= 0.9 * letters);
  A.S = A.protein ? 20 : 4;
  A.NC = A.protein ? 24 : 16;
  int S = A.S, NC = A.NC;
  A.codevec.assign((size_t)NC * S, 0.0);
  if (!A.protein) {
    for (int c = 0; c < 16; c++)
      for (int s = 0; s < 4; s++) A.codevec[c * 4 + s] = (c >> s) & 1 ? 1.0 : 0.0;
    for (int s = 0; s < 4; s++) A.codevec[0 * 4 + s] = 1.0;  // code 0 never used; make it "unknown"
  } else {
    for (int c = 0; c < 20; c++) A.codevec[c * 20 + c] = 1.0;
    A.codevec[20 * 20 + 2] = A.codevec[20 * 20 + 3] = 1.0;  // B = N|D
    A.codevec[21 * 20 + 5] = A.codevec[21 * 20 + 6] = 1.0;  // Z = Q|E
    A.codevec[22 * 20 + 9] = A.codevec[22 * 20 + 10] = 1.0; // J = I|L
    for (int s = 0; s < 20; s++) A.codevec[23 * 20 + s] = 1.0;
  }
  int n = A.n, L = A.len;
  A.sitecodes.assign(n, vector<uint8_t>(L));
  vector<double> cnt(S, 0.0);
  for (int t = 0; t < n; t++) {
    const string& s = A.seqs[t];
    for (int j = 0; j < L; j++) {
      int c = A.protein ? aa_code(s[j]) : dna_mask(s[j]);
      A.sitecodes[t][j] = (uint8_t)c;
      int k = 0;
      for (int x = 0; x < S; x++) k += A.codevec[c * S + x] > 0;
      if (k < S)
        for (int x = 0; x < S; x++)
          if (A.codevec[c * S + x] > 0) cnt[x] += 1.0 / k;
    }
  }
  double tot = 0;
  for (int x = 0; x < S; x++) tot += cnt[x] + 1.0;
  A.empfreq.resize(S);
  for (int x = 0; x < S; x++) A.empfreq[x] = (cnt[x] + 1.0) / tot;
  A.seqs.clear();
  A.seqs.shrink_to_fit();
  // compress patterns
  unordered_map<string, int> pm;
  pm.reserve((size_t)L * 2 + 16);
  vector<string> pats;
  string col(n, '\0');
  for (int j = 0; j < L; j++) {
    for (int t = 0; t < n; t++) col[t] = (char)A.sitecodes[t][j];
    auto it = pm.find(col);
    if (it == pm.end()) {
      pm.emplace(col, (int)pats.size());
      pats.push_back(col);
      A.w.push_back(1.0);
    } else {
      A.w[it->second] += 1.0;
    }
  }
  A.npat = (int)pats.size();
  A.codes.assign((size_t)n * A.npat, 0);
  for (int p = 0; p < A.npat; p++)
    for (int t = 0; t < n; t++) A.codes[(size_t)t * A.npat + p] = (uint8_t)pats[p][t];
}

// ============================================================ numerics
static double gammp(double a, double x) {
  if (x <= 0) return 0.0;
  double gln = lgamma(a);
  if (x < a + 1.0) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int i = 0; i < 100000; i++) {
      ap += 1.0;
      del *= x / ap;
      sum += del;
      if (fabs(del) < fabs(sum) * 1e-16) break;
    }
    return min(1.0, sum * exp(-x + a * log(x) - gln));
  } else {
    double b = x + 1.0 - a, c = 1.0 / 1e-300, d = 1.0 / b, h = d;
    for (int i = 1; i < 100000; i++) {
      double an = -i * (i - a);
      b += 2.0;
      d = an * d + b;
      if (fabs(d) < 1e-300) d = 1e-300;
      c = b + an / c;
      if (fabs(c) < 1e-300) c = 1e-300;
      d = 1.0 / d;
      double del = d * c;
      h *= del;
      if (fabs(del - 1.0) < 1e-16) break;
    }
    return max(0.0, 1.0 - exp(-x + a * log(x) - gln) * h);
  }
}

// mean rates of K equiprobable categories of Gamma(alpha, alpha)
static void gamma_rates(double alpha, int K, double* r) {
  if (K == 1) {
    r[0] = 1.0;
    return;
  }
  vector<double> y(K + 1, 0.0);
  for (int i = 1; i < K; i++) {
    double p = (double)i / K;
    double lo = -700.0, hi = log(1e4 + 100.0 * alpha);
    for (int it = 0; it < 120; it++) {
      double mid = 0.5 * (lo + hi);
      if (gammp(alpha, exp(mid)) < p) lo = mid; else hi = mid;
    }
    y[i] = exp(0.5 * (lo + hi));
  }
  double prev = 0, sum = 0;
  for (int i = 0; i < K; i++) {
    double cur = (i == K - 1) ? 1.0 : gammp(alpha + 1.0, y[i + 1]);
    r[i] = K * (cur - prev);
    if (r[i] < 1e-12) r[i] = 1e-12;
    prev = cur;
    sum += r[i];
  }
  for (int i = 0; i < K; i++) r[i] *= K / sum;
}

static void jacobi_eigen(int n, vector<double> a, vector<double>& d, vector<double>& v) {
  v.assign((size_t)n * n, 0.0);
  for (int i = 0; i < n; i++) v[i * n + i] = 1.0;
  for (int sweep = 0; sweep < 100; sweep++) {
    double off = 0;
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++) off += a[i * n + j] * a[i * n + j];
    if (off < 1e-34) break;
    for (int p = 0; p < n; p++)
      for (int q = p + 1; q < n; q++) {
        double apq = a[p * n + q];
        if (fabs(apq) < 1e-300) continue;
        double app = a[p * n + p], aqq = a[q * n + q];
        double theta = (aqq - app) / (2.0 * apq);
        double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < n; k++) {
          double akp = a[k * n + p], akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (int k = 0; k < n; k++) {
          double apk = a[p * n + k], aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        for (int k = 0; k < n; k++) {
          double vkp = v[k * n + p], vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
  }
  d.resize(n);
  for (int i = 0; i < n; i++) d[i] = a[i * n + i];
}

// Brent minimisation of f on [a,b] starting from x0
template <class F>
static double brent_min(F&& f, double a, double b, double x0, double tol, int maxit, double& fbest) {
  const double CG = 0.3819660112501051;
  double x = x0, w = x0, v = x0, fx = f(x0), fw = fx, fv = fx;
  double d = 0, e = 0;
  for (int it = 0; it < maxit; it++) {
    double xm = 0.5 * (a + b), tol1 = tol * fabs(x) + 1e-10, tol2 = 2 * tol1;
    if (fabs(x - xm) <= tol2 - 0.5 * (b - a)) break;
    if (fabs(e) > tol1) {
      double r = (x - w) * (fx - fv), q = (x - v) * (fx - fw), p = (x - v) * q - (x - w) * r;
      q = 2 * (q - r);
      if (q > 0) p = -p;
      q = fabs(q);
      double etemp = e;
      e = d;
      if (fabs(p) >= fabs(0.5 * q * etemp) || p <= q * (a - x) || p >= q * (b - x)) {
        e = (x >= xm) ? a - x : b - x;
        d = CG * e;
      } else {
        d = p / q;
        double u = x + d;
        if (u - a < tol2 || b - u < tol2) d = (xm - x >= 0 ? tol1 : -tol1);
      }
    } else {
      e = (x >= xm) ? a - x : b - x;
      d = CG * e;
    }
    double u = (fabs(d) >= tol1) ? x + d : x + (d >= 0 ? tol1 : -tol1);
    double fu = f(u);
    if (fu <= fx) {
      if (u >= x) a = x; else b = x;
      v = w; fv = fw; w = x; fw = fx; x = u; fx = fu;
    } else {
      if (u < x) a = u; else b = u;
      if (fu <= fw || w == x) { v = w; fv = fw; w = u; fw = fu; }
      else if (fu <= fv || v == x || v == w) { v = u; fv = fu; }
    }
  }
  fbest = fx;
  return x;
}

// ============================================================ model
struct Model {
  int S = 4;
  bool protein = false;
  vector<double> pi, exch;   // exch: S*S symmetric
  vector<double> lam, V, W, Wcol;
  double alpha = 1.0;
  double rate[NCAT];
  double gtr[6] = {1, 1, 1, 1, 1, 1};  // AC AG AT CG CT GT

  void init_dna(const vector<double>& f) {
    S = 4;
    protein = false;
    pi = f;
    set_gtr(gtr);
  }
  void set_gtr(const double* r) {
    for (int i = 0; i < 6; i++) gtr[i] = r[i];
    exch.assign(16, 0.0);
    int k = 0;
    for (int i = 0; i < 4; i++)
      for (int j = i + 1; j < 4; j++) {
        exch[i * 4 + j] = exch[j * 4 + i] = gtr[k];
        k++;
      }
    setup();
  }
  void init_lg() {
    S = 20;
    protein = true;
    pi.assign(LG_FREQ, LG_FREQ + 20);
    double s = 0;
    for (double x : pi) s += x;
    for (double& x : pi) x /= s;
    exch.assign(400, 0.0);
    int k = 0;
    for (int i = 1; i < 20; i++)
      for (int j = 0; j < i; j++) {
        exch[i * 20 + j] = exch[j * 20 + i] = LG_EXCH[k];
        k++;
      }
    setup();
  }
  void setup() {
    vector<double> Q((size_t)S * S, 0.0);
    for (int i = 0; i < S; i++) {
      double rs = 0;
      for (int j = 0; j < S; j++)
        if (i != j) {
          Q[i * S + j] = exch[i * S + j] * pi[j];
          rs += Q[i * S + j];
        }
      Q[i * S + i] = -rs;
    }
    double mu = 0;
    for (int i = 0; i < S; i++) mu -= pi[i] * Q[i * S + i];
    vector<double> Asym((size_t)S * S);
    for (int i = 0; i < S; i++)
      for (int j = 0; j < S; j++) Asym[i * S + j] = sqrt(pi[i]) * Q[i * S + j] / sqrt(pi[j]) / mu;
    // symmetrize numerically
    for (int i = 0; i < S; i++)
      for (int j = i + 1; j < S; j++) {
        double m = 0.5 * (Asym[i * S + j] + Asym[j * S + i]);
        Asym[i * S + j] = Asym[j * S + i] = m;
      }
    vector<double> U;
    jacobi_eigen(S, Asym, lam, U);
    V.assign((size_t)S * S, 0.0);
    W.assign((size_t)S * S, 0.0);
    Wcol.assign((size_t)S * S, 0.0);
    for (int i = 0; i < S; i++)
      for (int k = 0; k < S; k++) {
        V[i * S + k] = U[i * S + k] / sqrt(pi[i]);
        W[k * S + i] = U[i * S + k] * sqrt(pi[i]);
      }
    for (int k = 0; k < S; k++)
      for (int j = 0; j < S; j++) Wcol[j * S + k] = W[k * S + j];
    // the stationary eigenvalue should be exactly 0
    int z = 0;
    for (int k = 1; k < S; k++)
      if (fabs(lam[k]) < fabs(lam[z])) z = k;
    lam[z] = 0.0;
  }
  void set_alpha(double a) {
    alpha = a;
    gamma_rates(a, NCAT, rate);
  }
  // column-major P per category: P[c*S*S + j*S + i] = P_ij(rate_c * t)
  void pmat(double t, double* P) const {
    double VE[400];
    for (int c = 0; c < NCAT; c++) {
      double e[20];
      for (int k = 0; k < S; k++) e[k] = exp(lam[k] * rate[c] * t);
      for (int i = 0; i < S; i++)
        for (int k = 0; k < S; k++) VE[i * S + k] = V[i * S + k] * e[k];
      double* Pc = P + (size_t)c * S * S;
      for (int i = 0; i < S; i++)
        for (int j = 0; j < S; j++) {
          double s = 0;
          for (int k = 0; k < S; k++) s += VE[i * S + k] * W[k * S + j];
          Pc[j * S + i] = s > 0 ? s : 0.0;
        }
    }
  }
};

// ============================================================ engine
struct Side {
  const real* clv;
  const int* scl;
  const uint8_t* tip;
};

struct NVOp {
  Side a, b;
  const double *ma, *mb;
  real* out;
  int* oscl;
};

static real* ralloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, max<size_t>(n, 8) * sizeof(real)) != 0) {
    fprintf(stderr, "out of memory (%zu values)\n", n);
    exit(2);
  }
  return (real*)p;
}

template <int S, typename XT>
static inline void matvec(const double* __restrict P, const XT* __restrict x, double* __restrict y) {
  constexpr int V = S / 4;
  v4d a0[V], a1[V];
  for (int v = 0; v < V; v++) {
    a0[v] = v4d{0, 0, 0, 0};
    a1[v] = v4d{0, 0, 0, 0};
  }
  for (int j = 0; j < S; j += 2) {
    const v4du* c0 = (const v4du*)(P + j * S);
    const v4du* c1 = (const v4du*)(P + (j + 1) * S);
    double x0 = (double)x[j], x1 = (double)x[j + 1];
    for (int v = 0; v < V; v++) {
      a0[v] += c0[v] * x0;
      a1[v] += c1[v] * x1;
    }
  }
  for (int v = 0; v < V; v++) ((v4du*)y)[v] = a0[v] + a1[v];
}

// A side is "all-gap" at a pattern if it is a tip with the fully ambiguous code
// or an inner CLV whose scale count is the sentinel -1. Such a CLV is a vector
// of ones (P*1 = 1), so it is neither computed nor stored.
template <int S>
static inline bool is_gap(const Side& x, int p) {
  constexpr int GAPC = S == 4 ? 15 : 23;
  return x.tip ? x.tip[p] == GAPC : x.scl[p] < 0;
}

// P (or tip table) applied to one side, category c -> double vector
template <int S>
static inline const double* side_apply(const Side& x, const double* m, int NC, int p, int c, double* buf) {
  constexpr int span = NCAT * S;
  if (x.tip) return m + ((size_t)c * NC + x.tip[p]) * S;
  matvec<S>(m + c * S * S, x.clv + (size_t)p * span + c * S, buf);
  return buf;
}

template <int S>
static void k_newview(const NVOp& o, int NC, int lo, int hi) {
  constexpr int span = NCAT * S;
  const Side& a = o.a;
  const Side& b = o.b;
  alignas(32) double ya[S], yb[S];
  for (int p = lo; p < hi; p++) {
    bool ga = is_gap<S>(a, p), gb = is_gap<S>(b, p);
    if (ga && gb) {
      o.oscl[p] = -1;
      continue;
    }
    real* out = o.out + (size_t)p * span;
    int sc;
    if (ga || gb) {
      const Side& x = ga ? b : a;
      const double* m = ga ? o.mb : o.ma;
      for (int c = 0; c < NCAT; c++) {
        const double* px = side_apply<S>(x, m, NC, p, c, ya);
        for (int s = 0; s < S; s++) out[c * S + s] = (real)px[s];
      }
      sc = x.tip ? 0 : x.scl[p];
    } else {
      for (int c = 0; c < NCAT; c++) {
        const double* pa = side_apply<S>(a, o.ma, NC, p, c, ya);
        const double* pb = side_apply<S>(b, o.mb, NC, p, c, yb);
        for (int s = 0; s < S; s++) out[c * S + s] = (real)(pa[s] * pb[s]);
      }
      sc = (a.tip ? 0 : a.scl[p]) + (b.tip ? 0 : b.scl[p]);
    }
    real mx = 0;
    for (int s = 0; s < span; s++) mx = out[s] > mx ? out[s] : mx;
    if (mx < SCALE_THR) {
      for (int s = 0; s < span; s++) out[s] *= (real)SCALE_FAC;
      sc++;
    }
    o.oscl[p] = sc;
  }
}

// sum_c w_c sum_i pi_i z_ci for a side z (likelihood when the other side is all-gap)
template <int S>
static inline double side_marginal(const Side& z, const double* pi, const double* cv, int p) {
  constexpr int span = NCAT * S;
  double L = 0;
  if (z.tip) {
    const double* px = cv + (size_t)z.tip[p] * S;
    for (int i = 0; i < S; i++) L += pi[i] * px[i];
    return L;
  }
  const real* px = z.clv + (size_t)p * span;
  for (int c = 0; c < NCAT; c++)
    for (int i = 0; i < S; i++) L += pi[i] * (double)px[c * S + i];
  return L * (1.0 / NCAT);
}

// log-likelihood at an edge: x side (CLV or tip), y side with matrix my (P or tip table)
template <int S>
static double k_eval(const Side& x, const Side& y, const double* my, const double* pi, const double* cv,
                     const double* w, int NC, int lo, int hi) {
  constexpr int span = NCAT * S;
  double lnl = 0;
  alignas(32) double yy[S];
  for (int p = lo; p < hi; p++) {
    bool gx = is_gap<S>(x, p), gy = is_gap<S>(y, p);
    if (gx && gy) continue;
    double L = 0;
    int sc;
    if (gx || gy) {
      const Side& z = gx ? y : x;
      L = side_marginal<S>(z, pi, cv, p);
      sc = z.tip ? 0 : z.scl[p];
    } else {
      for (int c = 0; c < NCAT; c++) {
        const double* py = side_apply<S>(y, my, NC, p, c, yy);
        double s = 0;
        if (x.tip) {
          const double* px = cv + (size_t)x.tip[p] * S;
          for (int i = 0; i < S; i++) s += pi[i] * px[i] * py[i];
        } else {
          const real* px = x.clv + (size_t)p * span + c * S;
          for (int i = 0; i < S; i++) s += pi[i] * (double)px[i] * py[i];
        }
        L += s;
      }
      L *= 1.0 / NCAT;
      sc = (x.tip ? 0 : x.scl[p]) + (y.tip ? 0 : y.scl[p]);
    }
    lnl += w[p] * (log(L > 1e-300 ? L : 1e-300) + sc * LOG_SCALE);
  }
  return lnl;
}

template <int S>
static void k_sumtab(const Side& x, const Side& y, const double* Wcol, const double* Wtip, double* st, int* sst,
                     int lo, int hi) {
  constexpr int span = NCAT * S;
  constexpr int GAPC = S == 4 ? 15 : 23;
  alignas(32) double wx[S], wy[S];
  for (int p = lo; p < hi; p++) {
    double* o = st + (size_t)p * span;
    bool gx = is_gap<S>(x, p), gy = is_gap<S>(y, p);
    for (int c = 0; c < NCAT; c++) {
      const double *px, *py;
      if (gx) px = Wtip + (size_t)GAPC * S;
      else if (x.tip) px = Wtip + (size_t)x.tip[p] * S;
      else {
        matvec<S>(Wcol, x.clv + (size_t)p * span + c * S, wx);
        px = wx;
      }
      if (gy) py = Wtip + (size_t)GAPC * S;
      else if (y.tip) py = Wtip + (size_t)y.tip[p] * S;
      else {
        matvec<S>(Wcol, y.clv + (size_t)p * span + c * S, wy);
        py = wy;
      }
      for (int k = 0; k < S; k++) o[c * S + k] = px[k] * py[k];
    }
    sst[p] = ((x.tip || gx) ? 0 : x.scl[p]) + ((y.tip || gy) ? 0 : y.scl[p]);
  }
}

template <int S>
static void k_deriv(const double* st, const int* sst, const double* E, const double* w, int lo, int hi,
                    double* out) {
  constexpr int span = NCAT * S;
  double lnl = 0, d1 = 0, d2 = 0;
  for (int p = lo; p < hi; p++) {
    const double* s = st + (size_t)p * span;
    double L = 0, L1 = 0, L2 = 0;
    for (int k = 0; k < span; k++) {
      L += s[k] * E[k];
      L1 += s[k] * E[span + k];
      L2 += s[k] * E[2 * span + k];
    }
    if (!(L > 1e-300)) L = 1e-300;
    double g = L1 / L;
    lnl += w[p] * (log(L) + sst[p] * LOG_SCALE);
    d1 += w[p] * g;
    d2 += w[p] * (L2 / L - g * g);
  }
  out[0] = lnl;
  out[1] = d1;
  out[2] = d2;
}

// insertion of a pruned subtree into an edge: near (inner CLV), far side, S side vector (already P applied)
template <int S>
static double k_insert(const Side& near, const double* mnear, const Side& far, const double* mfar,
                       const real* sv, const int* svs, const double* pi, const double* w, int NC, int lo,
                       int hi) {
  constexpr int span = NCAT * S;
  alignas(32) double ya[S], yb[S];
  double lnl = 0;
  for (int p = lo; p < hi; p++) {
    bool gn = near.scl[p] < 0, gf = is_gap<S>(far, p), gs = svs[p] < 0;
    double L = 0;
    if (gn && gf && gs) continue;
    for (int c = 0; c < NCAT; c++) {
      const double* pa = gn ? nullptr : side_apply<S>(near, mnear, NC, p, c, ya);
      const double* pb = gf ? nullptr : side_apply<S>(far, mfar, NC, p, c, yb);
      const real* s3 = gs ? nullptr : sv + (size_t)p * span + c * S;
      double s = 0;
      for (int i = 0; i < S; i++) {
        double v = pi[i];
        if (pa) v *= pa[i];
        if (pb) v *= pb[i];
        if (s3) v *= (double)s3[i];
        s += v;
      }
      L += s;
    }
    L *= 1.0 / NCAT;
    int sc = (gn ? 0 : near.scl[p]) + ((gf || far.tip) ? 0 : far.scl[p]) + (gs ? 0 : svs[p]);
    lnl += w[p] * (log(L > 1e-300 ? L : 1e-300) + sc * LOG_SCALE);
  }
  return lnl;
}

// apply P to a side, store result (with scaling count) — used for the pruned subtree vector
template <int S>
static void k_apply(const Side& a, const double* ma, real* out, int* oscl, int NC, int lo, int hi) {
  constexpr int span = NCAT * S;
  alignas(32) double y[S];
  for (int p = lo; p < hi; p++) {
    if (is_gap<S>(a, p)) {
      oscl[p] = -1;
      continue;
    }
    real* o = out + (size_t)p * span;
    for (int c = 0; c < NCAT; c++) {
      const double* t = side_apply<S>(a, ma, NC, p, c, y);
      for (int s = 0; s < S; s++) o[c * S + s] = (real)t[s];
    }
    oscl[p] = a.tip ? 0 : a.scl[p];
  }
}

struct SprStep {
  int xc, xs;     // record of X toward candidate edge, and toward sibling subtree
  int parent;     // index of parent step (-1: base)
  int base;       // 0: up side is side(b) (we are in a's subtree); 1: up side is side(a)
  int depth;      // 1..radius
  double upLen;
  const double *mup, *msib, *mnear, *mfar;
};

struct Engine {
  Alignment& A;
  Model& M;
  Pool& pool;
  int n, S, NC, span, npat, nin;
  size_t MSZ;
  vector<int> back, nxt;
  vector<double> blen;
  vector<double> w;  // pattern weights (per engine: the ratchet perturbs them)
  vector<real*> clv;
  vector<int*> scl;
  vector<int> orient;
  vector<int> slo, shi;
  int nsl = 1;
  vector<Part> parts;
  double* sumtab = nullptr;
  int* sumscl = nullptr;
  vector<double> Wtip;
  double* arena = nullptr;
  size_t arena_cap = 0;
  vector<int> ops, stk;
  vector<NVOp> nvops;
  double evmat_buf[2048];
  // SPR buffers
  int spr_maxdepth = 0;
  vector<real*> tmpclv;
  vector<int*> tmpscl;
  real* svbuf = nullptr;
  int* svscl = nullptr;
  vector<double> sprpart;  // T * maxsteps
  long long cnt_nv = 0;

  Engine(Alignment& a, Model& m, Pool& p) : A(a), M(m), pool(p) {
    n = A.n;
    S = A.S;
    NC = A.NC;
    span = NCAT * S;
    npat = A.npat;
    nin = n - 2;
    w = A.w;
    MSZ = max((size_t)NCAT * S * S, (size_t)NCAT * NC * S);
    int nrec = n + 3 * nin;
    back.assign(nrec, -1);
    nxt.assign(nrec, -1);
    blen.assign(nrec, 0.1);
    for (int i = 0; i < n; i++) nxt[i] = i;
    for (int i = 0; i < nin; i++) {
      int r = n + 3 * i;
      nxt[r] = r + 1;
      nxt[r + 1] = r + 2;
      nxt[r + 2] = r;
    }
    clv.resize(nin);
    scl.resize(nin);
    for (int i = 0; i < nin; i++) {
      clv[i] = ralloc((size_t)npat * span);
      scl[i] = (int*)malloc(sizeof(int) * max(npat, 1));
    }
    orient.assign(nin, -1);
    sumtab = dalloc((size_t)npat * span);
    sumscl = (int*)malloc(sizeof(int) * max(npat, 1));
    svbuf = ralloc((size_t)npat * span);
    svscl = (int*)malloc(sizeof(int) * max(npat, 1));
    // slices
    int T = pool.T;
    int minp = S == 4 ? 96 : 24;
    nsl = max(1, min(T, npat / minp));
    slo.assign(T, 0);
    shi.assign(T, 0);
    for (int t = 0; t < nsl; t++) {
      slo[t] = (int)((long long)npat * t / nsl);
      shi[t] = (int)((long long)npat * (t + 1) / nsl);
    }
    parts.resize(T);
    update_model();
  }
  ~Engine() {
    for (auto p : clv) free(p);
    for (auto p : scl) free(p);
    for (auto p : tmpclv) free(p);
    for (auto p : tmpscl) free(p);
    free(sumtab);
    free(sumscl);
    free(svbuf);
    free(svscl);
    free(arena);
  }
  // free / re-create the CLV buffers (the main engine releases them while the
  // island engines run, to keep peak memory down)
  void release_clvs() {
    for (auto& p : clv) {
      free(p);
      p = nullptr;
    }
    for (auto& p : scl) {
      free(p);
      p = nullptr;
    }
    invalidate_all();
  }
  void alloc_clvs() {
    for (int i = 0; i < nin; i++) {
      if (!clv[i]) clv[i] = ralloc((size_t)npat * span);
      if (!scl[i]) scl[i] = (int*)malloc(sizeof(int) * max(npat, 1));
    }
    invalidate_all();
  }
  void update_model() {
    Wtip.assign((size_t)NC * S, 0.0);
    for (int c = 0; c < NC; c++)
      for (int k = 0; k < S; k++) {
        double s = 0;
        for (int j = 0; j < S; j++) s += M.W[k * S + j] * A.codevec[c * S + j];
        Wtip[c * S + k] = s;
      }
  }
  inline int inner_of(int r) const { return (r - n) / 3; }
  inline int node_of(int r) const { return r < n ? r : n + (r - n) / 3; }
  inline void connect(int r1, int r2, double b) {
    back[r1] = r2;
    back[r2] = r1;
    blen[r1] = blen[r2] = b;
  }
  inline Side side(int r) const {
    if (r < n) return Side{nullptr, nullptr, &A.codes[(size_t)r * npat]};
    int v = inner_of(r);
    return Side{clv[v], scl[v], nullptr};
  }
  void invalidate_all() { fill(orient.begin(), orient.end(), -1); }
  inline void invalidate_rec(int r) {
    if (r >= n) orient[inner_of(r)] = -1;
  }
  inline void invalidate_node(int v) {
    if (v >= n) orient[v - n] = -1;
  }

  template <class F>
  void run(F& f) {
    if (nsl == 1) f(0);
    else pool.run(f);
  }

  double* arena_get(size_t nslots) {
    size_t need = nslots * MSZ;
    if (need > arena_cap) {
      free(arena);
      arena_cap = max(need, arena_cap * 2);
      arena = dalloc(arena_cap);
    }
    return arena;
  }
  // P-matrix cache (direct mapped, keyed on the exact branch length)
  static const int PC_SLOTS = 4096;
  vector<double> pc_mat;
  vector<double> pc_t;
  vector<int> pc_gen;
  int model_gen = 1;
  void model_changed() {
    model_gen++;
    update_model();
  }
  void get_pmat(double t, double* P) {
    if (pc_mat.empty()) {
      pc_mat.assign((size_t)PC_SLOTS * NCAT * S * S, 0.0);
      pc_t.assign(PC_SLOTS, -1.0);
      pc_gen.assign(PC_SLOTS, 0);
    }
    uint64_t x;
    memcpy(&x, &t, 8);
    x ^= x >> 31;
    x *= 0x9E3779B97F4A7C15ULL;
    size_t h = (size_t)(x >> 52) & (PC_SLOTS - 1);
    size_t sz = (size_t)NCAT * S * S;
    double* slot = &pc_mat[h * sz];
    if (pc_gen[h] == model_gen && pc_t[h] == t) {
      memcpy(P, slot, sz * sizeof(double));
      return;
    }
    M.pmat(t, P);
    memcpy(slot, P, sz * sizeof(double));
    pc_t[h] = t;
    pc_gen[h] = model_gen;
  }
  void prep_mat(double t, bool tip, double* out) {
    if (!tip) {
      get_pmat(t, out);
    } else {
      alignas(64) double P[NCAT * 400];
      get_pmat(t, P);
      for (int c = 0; c < NCAT; c++) {
        const double* Pc = P + c * S * S;
        for (int code = 0; code < NC; code++) {
          const double* cv = &A.codevec[(size_t)code * S];
          double* o = out + ((size_t)c * NC + code) * S;
          for (int i = 0; i < S; i++) o[i] = 0.0;
          for (int j = 0; j < S; j++)
            if (cv[j] > 0)
              for (int i = 0; i < S; i++) o[i] += Pc[j * S + i];
        }
      }
    }
  }

  // ---- CLV dependency collection (lazy orientation scheme)
  void collect(int r) {
    if (r < n) return;
    if (orient[inner_of(r)] == r) return;
    stk.clear();
    stk.push_back(r);
    while (!stk.empty()) {
      int x = stk.back();
      if (x >= 0) {
        stk.back() = ~x;
        int c1 = back[nxt[x]], c2 = back[nxt[nxt[x]]];
        if (c1 >= n && orient[inner_of(c1)] != c1) stk.push_back(c1);
        if (c2 >= n && orient[inner_of(c2)] != c2) stk.push_back(c2);
      } else {
        x = ~x;
        stk.pop_back();
        ops.push_back(x);
        orient[inner_of(x)] = x;
      }
    }
  }
  // build NVOps from ops; uses arena slots starting at slot0
  size_t prepare_ops(size_t slot0) {
    size_t nops = ops.size();
    nvops.resize(nops);
    double* ar = arena;
    for (size_t i = 0; i < nops; i++) {
      int r = ops[i];
      int r1 = nxt[r], r2 = nxt[r1];
      int c1 = back[r1], c2 = back[r2];
      NVOp& o = nvops[i];
      o.a = side(c1);
      o.b = side(c2);
      double* m1 = ar + (slot0 + 2 * i) * MSZ;
      double* m2 = ar + (slot0 + 2 * i + 1) * MSZ;
      prep_mat(blen[r1], c1 < n, m1);
      prep_mat(blen[r2], c2 < n, m2);
      o.ma = m1;
      o.mb = m2;
      int v = inner_of(r);
      o.out = clv[v];
      o.oscl = scl[v];
    }
    cnt_nv += nops;
    return slot0 + 2 * nops;
  }
  void exec_nv(int lo, int hi) {
    if (lo >= hi) return;
    if (S == 4)
      for (auto& o : nvops) k_newview<4>(o, NC, lo, hi);
    else
      for (auto& o : nvops) k_newview<20>(o, NC, lo, hi);
  }
  void flush_ops() {
    if (ops.empty()) return;
    arena_get(2 * ops.size());
    prepare_ops(0);
    auto job = [&](int tid) { exec_nv(slo[tid], shi[tid]); };
    run(job);
    ops.clear();
    nvops.clear();
  }

  double evaluate(int r) {
    int q = back[r];
    ops.clear();
    collect(r);
    collect(q);
    arena_get(2 * ops.size() + 1);
    size_t slot = prepare_ops(0);
    Side x = side(r), y = side(q);
    if (x.tip) swap(x, y);
    double* my = arena + slot * MSZ;
    prep_mat(blen[r], y.tip != nullptr, my);
    const double* pi = M.pi.data();
    auto job = [&](int tid) {
      int lo = slo[tid], hi = shi[tid];
      exec_nv(lo, hi);
      double v = 0;
      if (lo < hi) {
        if (S == 4) v = k_eval<4>(x, y, my, pi, A.codevec.data(), w.data(), NC, lo, hi);
        else v = k_eval<20>(x, y, my, pi, A.codevec.data(), w.data(), NC, lo, hi);
      }
      parts[tid].v[0] = v;
    };
    run(job);
    ops.clear();
    double s = 0;
    for (int t = 0; t < pool.T; t++) s += (t < nsl) ? parts[t].v[0] : 0.0;
    return s;
  }

  void prep_branch(int r) {
    int q = back[r];
    ops.clear();
    collect(r);
    collect(q);
    arena_get(2 * ops.size() + 1);
    prepare_ops(0);
    Side x = side(r), y = side(q);
    auto job = [&](int tid) {
      int lo = slo[tid], hi = shi[tid];
      exec_nv(lo, hi);
      if (lo < hi) {
        if (S == 4) k_sumtab<4>(x, y, M.Wcol.data(), Wtip.data(), sumtab, sumscl, lo, hi);
        else k_sumtab<20>(x, y, M.Wcol.data(), Wtip.data(), sumtab, sumscl, lo, hi);
      }
    };
    run(job);
    ops.clear();
  }
  void derivs(double t, double& lnl, double& d1, double& d2) {
    alignas(64) double E[3 * NCAT * 20];
    for (int c = 0; c < NCAT; c++)
      for (int k = 0; k < S; k++) {
        double lr = M.lam[k] * M.rate[c];
        double e = exp(lr * t) / NCAT;
        E[c * S + k] = e;
        E[span + c * S + k] = e * lr;
        E[2 * span + c * S + k] = e * lr * lr;
      }
    auto job = [&](int tid) {
      int lo = slo[tid], hi = shi[tid];
      double o[3] = {0, 0, 0};
      if (lo < hi) {
        if (S == 4) k_deriv<4>(sumtab, sumscl, E, w.data(), lo, hi, o);
        else k_deriv<20>(sumtab, sumscl, E, w.data(), lo, hi, o);
      }
      parts[tid].v[0] = o[0];
      parts[tid].v[1] = o[1];
      parts[tid].v[2] = o[2];
    };
    run(job);
    lnl = d1 = d2 = 0;
    for (int t = 0; t < nsl; t++) {
      lnl += parts[t].v[0];
      d1 += parts[t].v[1];
      d2 += parts[t].v[2];
    }
  }
  // Newton-Raphson on one branch; returns log-likelihood at the optimum
  double opt_branch(int r, int maxit = 20) {
    prep_branch(r);
    double t = blen[r];
    double lnl, d1, d2;
    derivs(t, lnl, d1, d2);
    for (int it = 0; it < maxit; it++) {
      double tn;
      if (d2 < 0) tn = t - d1 / d2;
      else tn = d1 > 0 ? t * 4.0 : t * 0.25;
      if (tn < BL_MIN) tn = BL_MIN;
      if (tn > BL_MAX) tn = BL_MAX;
      if (tn > t * 50 + 0.5) tn = t * 50 + 0.5;
      if (fabs(tn - t) < 1e-7 * max(1.0, t)) break;
      double l2, e1, e2;
      derivs(tn, l2, e1, e2);
      int bt = 0;
      while (l2 < lnl - 1e-9 && bt < 12) {
        tn = 0.5 * (t + tn);
        derivs(tn, l2, e1, e2);
        bt++;
      }
      if (l2 < lnl - 1e-9) break;
      bool small = fabs(tn - t) < 1e-6 * max(1.0, t);
      t = tn;
      lnl = l2;
      d1 = e1;
      d2 = e2;
      if (small) break;
    }
    blen[r] = blen[back[r]] = t;
    return lnl;
  }

  // DFS edge order starting at the edge of leaf 0
  void edge_order(vector<int>& order, bool inner_only) {
    order.clear();
    vector<int> st;
    if (!inner_only) order.push_back(0);
    st.push_back(back[0]);
    while (!st.empty()) {
      int x = st.back();
      st.pop_back();
      if (x < n) continue;
      int y1 = nxt[x], y2 = nxt[y1];
      // push in reverse so that y1 is processed first
      for (int y : {y2, y1}) {
        if (!inner_only || back[y] >= n) order.push_back(y);
        st.push_back(back[y]);
      }
    }
  }
  void inner_order(vector<int>& nodes) {
    nodes.clear();
    vector<int> st;
    st.push_back(back[0]);
    while (!st.empty()) {
      int x = st.back();
      st.pop_back();
      if (x < n) continue;
      nodes.push_back(node_of(x));
      int y1 = nxt[x], y2 = nxt[y1];
      st.push_back(back[y2]);
      st.push_back(back[y1]);
    }
  }

  double optimize_all_branches(int passes, double tol, double cur) {
    vector<int> order;
    edge_order(order, false);
    double lnl = cur;
    for (int ps = 0; ps < passes; ps++) {
      double before = lnl;
      for (int r : order) lnl = opt_branch(r, ps == 0 ? 8 : 20);
      if (lnl - before < tol) break;
    }
    return lnl;
  }

  double full_lnl() {
    invalidate_all();
    return evaluate(0);
  }

  // ---------------------------------------------------------------- newick
  static string newick_name(const string& nm) {
    bool q = nm.empty();
    for (char c : nm)
      if (strchr(" \t()[]':;,", c)) q = true;
    if (!q) return nm;
    string o = "'";
    for (char c : nm) {
      if (c == '\'') o += "''";
      else o += c;
    }
    return o + "'";
  }
  string newick() const {
    string out;
    char buf[64];
    int root = back[0];  // inner record adjacent to leaf 0
    // iterative traversal
    struct Fr { int rec; int state; };
    vector<Fr> st;
    out.push_back('(');
    int rr[3] = {root, nxt[root], nxt[nxt[root]]};
    for (int k = 0; k < 3; k++) {
      if (k) out.push_back(',');
      st.clear();
      st.push_back({back[rr[k]], 0});
      while (!st.empty()) {
        Fr& f = st.back();
        int x = f.rec;
        if (x < n) {
          out += newick_name(A.names[x]);
          snprintf(buf, sizeof buf, ":%.10g", blen[x]);
          out += buf;
          st.pop_back();
          continue;
        }
        if (f.state == 0) {
          out.push_back('(');
          f.state = 1;
          st.push_back({back[nxt[x]], 0});
        } else if (f.state == 1) {
          out.push_back(',');
          f.state = 2;
          st.push_back({back[nxt[nxt[x]]], 0});
        } else {
          snprintf(buf, sizeof buf, "):%.10g", blen[x]);
          out += buf;
          st.pop_back();
        }
      }
    }
    out += ");\n";
    return out;
  }

  // ---------------------------------------------------------------- SPR
  void ensure_spr_buffers(int radius) {
    if (radius <= spr_maxdepth) return;
    for (int d = spr_maxdepth; d < radius; d++) {
      tmpclv.push_back(ralloc((size_t)npat * span));
      tmpscl.push_back((int*)malloc(sizeof(int) * max(npat, 1)));
    }
    spr_maxdepth = radius;
  }
};

// ============================================================ distances + NJ
struct Join {
  int a, b;
  double ba, bb;
};

// D: gamma-corrected distances; Vr (if non-null): delta-method variances
// (larger for pairs that share few sites), used to weight BIONJ updates
static void compute_distances(const Alignment& A, Pool& pool, vector<float>& D, double alpha,
                              vector<float>* Vr = nullptr) {
  int n = A.n, L = A.len;
  D.assign((size_t)n * n, 0.0f);
  if (Vr) Vr->assign((size_t)n * n, 0.0f);
  auto var_of = [&](double p, long m, double b) -> float {
    double q = max(1e-6, 1.0 - p / b);
    double dd = pow(q, -1.0 / alpha - 1.0);
    return (float)(dd * dd * max(p * (1 - p), 1.0 / (m + 1.0)) / (double)m);
  };
  atomic<int> next{0};
  if (!A.protein) {
    int nw = (L + 63) / 64;
    vector<uint64_t> planes((size_t)n * 5 * nw, 0);
    for (int t = 0; t < n; t++) {
      uint64_t* pl = &planes[(size_t)t * 5 * nw];
      for (int j = 0; j < L; j++) {
        int c = A.sitecodes[t][j];
        int s = (c == 1) ? 0 : (c == 2) ? 1 : (c == 4) ? 2 : (c == 8) ? 3 : -1;
        if (s >= 0) {
          pl[s * nw + j / 64] |= 1ULL << (j % 64);
          pl[4 * nw + j / 64] |= 1ULL << (j % 64);
        }
      }
    }
    auto job = [&](int tid) {
      for (;;) {
        int i = next.fetch_add(1);
        if (i >= n) break;
        const uint64_t* pi_ = &planes[(size_t)i * 5 * nw];
        for (int j = i + 1; j < n; j++) {
          const uint64_t* pj = &planes[(size_t)j * 5 * nw];
          long m = 0, same = 0;
          for (int k = 0; k < nw; k++) {
            m += __builtin_popcountll(pi_[4 * nw + k] & pj[4 * nw + k]);
            same += __builtin_popcountll(pi_[k] & pj[k]) + __builtin_popcountll(pi_[nw + k] & pj[nw + k]) +
                    __builtin_popcountll(pi_[2 * nw + k] & pj[2 * nw + k]) +
                    __builtin_popcountll(pi_[3 * nw + k] & pj[3 * nw + k]);
          }
          float d, v = -1.0f;
          if (m == 0) d = -1.0f;
          else {
            double p = (double)(m - same) / m;
            const double b = 0.75;
            if (p > b * 0.98) p = b * 0.98;
            d = (float)(b * alpha * (pow(1.0 - p / b, -1.0 / alpha) - 1.0));
            v = var_of(p, m, b);
          }
          D[(size_t)i * n + j] = D[(size_t)j * n + i] = d;
          if (Vr) (*Vr)[(size_t)i * n + j] = (*Vr)[(size_t)j * n + i] = v;
        }
      }
    };
    pool.run(job);
  } else {
    auto job = [&](int tid) {
      for (;;) {
        int i = next.fetch_add(1);
        if (i >= n) break;
        const uint8_t* a = A.sitecodes[i].data();
        for (int j = i + 1; j < n; j++) {
          const uint8_t* b = A.sitecodes[j].data();
          int m = 0, diff = 0;
          for (int k = 0; k < L; k++) {
            int v = (a[k] < 20) & (b[k] < 20);
            m += v;
            diff += v & (a[k] != b[k]);
          }
          float d, v = -1.0f;
          if (m == 0) d = -1.0f;
          else {
            double p = (double)diff / m;
            const double b = 0.95;
            if (p > b * 0.98) p = b * 0.98;
            d = (float)(b * alpha * (pow(1.0 - p / b, -1.0 / alpha) - 1.0));
            v = var_of(p, m, b);
          }
          D[(size_t)i * n + j] = D[(size_t)j * n + i] = d;
          if (Vr) (*Vr)[(size_t)i * n + j] = (*Vr)[(size_t)j * n + i] = v;
        }
      }
    };
    pool.run(job);
  }
  // fill missing distances with the maximum observed
  float mx = 0;
  for (size_t k = 0; k < D.size(); k++) mx = max(mx, D[k]);
  if (mx <= 0) mx = 1.0f;
  for (size_t k = 0; k < D.size(); k++)
    if (D[k] < 0) D[k] = mx;
  for (int i = 0; i < n; i++) D[(size_t)i * n + i] = 0.0f;
  if (Vr) {
    float vmx = 0;
    for (size_t k = 0; k < Vr->size(); k++) vmx = max(vmx, (*Vr)[k]);
    if (vmx <= 0) vmx = 1.0f;
    for (size_t k = 0; k < Vr->size(); k++)
      if ((*Vr)[k] < 0) (*Vr)[k] = 100.0f * vmx;  // no shared sites: nearly no weight
    for (int i = 0; i < n; i++) (*Vr)[(size_t)i * n + i] = 0.0f;
  }
}

// Neighbor joining (Saitou & Nei) on a full float matrix, O(n^3)
// Neighbor joining (Saitou & Nei 1987); with bionj=true the distance update
// uses BIONJ variance weighting (Gascuel 1997), variances initialised to D.
static void neighbor_joining(int n, vector<float>& D, Pool& pool, vector<Join>& joins, int last[3],
                             double lastb[3], bool bionj, vector<float>* Vin = nullptr) {
  vector<float> V;
  if (bionj) {
    if (Vin && Vin->size() == D.size()) V.swap(*Vin);
    else V = D;
  }
  vector<double> R(n, 0.0);
  vector<float> Rf(n);
  vector<int> id(n);
  for (int i = 0; i < n; i++) {
    double s = 0;
    for (int j = 0; j < n; j++) s += D[(size_t)i * n + j];
    R[i] = s;
    id[i] = i;
  }
  int next_id = n;
  int T = pool.T;
  vector<double> bq(T);
  vector<int> bi(T), bj(T);
  for (int m = n; m > 3; m--) {
    for (int i = 0; i < m; i++) Rf[i] = (float)R[i];
    float a = (float)(m - 2);
    atomic<int> nextrow{1};
    auto job = [&](int tid) {
      double best = 1e300;
      int besti = -1, bestj = -1;
      for (;;) {
        int i0 = nextrow.fetch_add(16);
        if (i0 >= m) break;
        int i1 = min(m, i0 + 16);
        for (int i = i0; i < i1; i++) {
          const float* row = &D[(size_t)i * n];
          const float* rf = Rf.data();
          float mn = 1e30f;
#pragma omp simd reduction(min : mn)
          for (int j = 0; j < i; j++) {
            float q = a * row[j] - rf[j];
            mn = q < mn ? q : mn;
          }
          double qi = (double)mn - Rf[i];
          if (qi < best) {
            for (int j = 0; j < i; j++) {
              float q = a * row[j] - rf[j];
              if (q == mn) {
                best = qi;
                besti = i;
                bestj = j;
                break;
              }
            }
          }
        }
      }
      bq[tid] = best;
      bi[tid] = besti;
      bj[tid] = bestj;
    };
    pool.run(job);
    int I = -1, J = -1;
    double best = 1e300;
    for (int t = 0; t < T; t++)
      if (bi[t] >= 0 && bq[t] < best) {
        best = bq[t];
        I = bi[t];
        J = bj[t];
      }
    if (I < 0) { I = 1; J = 0; }
    // I > J
    double dij = D[(size_t)I * n + J];
    double b1r = 0.5 * dij + (R[I] - R[J]) / (2.0 * (m - 2));
    double b2r = dij - b1r;
    double b1 = max(0.0, b1r), b2 = max(0.0, b2r);
    joins.push_back({id[I], id[J], b1, b2});
    double lambda = 0.5, vij = 0;
    if (bionj) {
      vij = V[(size_t)I * n + J];
      if (vij > 1e-12 && m > 3) {
        double sum = 0;
        for (int k = 0; k < m; k++)
          if (k != I && k != J) sum += (double)V[(size_t)J * n + k] - V[(size_t)I * n + k];
        lambda = 0.5 + sum / (2.0 * (m - 2) * vij);
        lambda = min(1.0, max(0.0, lambda));
      }
    }
    int u = next_id++;
    // new cluster stored at J; remove I (move m-1 into I)
    double Ru = 0;
    for (int k = 0; k < m; k++) {
      if (k == I || k == J) continue;
      double dik = D[(size_t)I * n + k], djk = D[(size_t)J * n + k];
      double duk = lambda * (dik - b1r) + (1.0 - lambda) * (djk - b2r);
      if (duk < 0) duk = 0;
      if (bionj) {
        double vuk = lambda * V[(size_t)I * n + k] + (1.0 - lambda) * V[(size_t)J * n + k] -
                     lambda * (1.0 - lambda) * vij;
        if (vuk < 0) vuk = 0;
        V[(size_t)J * n + k] = V[(size_t)k * n + J] = (float)vuk;
      }
      R[k] += duk - dik - djk;
      D[(size_t)J * n + k] = D[(size_t)k * n + J] = (float)duk;
      Ru += duk;
    }
    R[J] = Ru;
    id[J] = u;
    D[(size_t)J * n + J] = 0;
    int lastI = m - 1;
    if (I != lastI) {
      for (int k = 0; k < m; k++) {
        D[(size_t)I * n + k] = D[(size_t)lastI * n + k];
        D[(size_t)k * n + I] = D[(size_t)k * n + lastI];
      }
      D[(size_t)I * n + I] = 0;
      if (bionj) {
        for (int k = 0; k < m; k++) {
          V[(size_t)I * n + k] = V[(size_t)lastI * n + k];
          V[(size_t)k * n + I] = V[(size_t)k * n + lastI];
        }
        V[(size_t)I * n + I] = 0;
      }
      R[I] = R[lastI];
      id[I] = id[lastI];
    }
  }
  double d01 = D[1], d02 = D[2], d12 = D[(size_t)1 * n + 2];
  last[0] = id[0];
  last[1] = id[1];
  last[2] = id[2];
  lastb[0] = max(0.0, 0.5 * (d01 + d02 - d12));
  lastb[1] = max(0.0, 0.5 * (d01 + d12 - d02));
  lastb[2] = max(0.0, 0.5 * (d02 + d12 - d01));
}

static void build_tree_from_joins(Engine& E, const vector<Join>& joins, const int last[3], const double lastb[3]) {
  int n = E.n;
  auto up = [&](int c) { return c < n ? c : n + 3 * (c - n); };
  for (size_t k = 0; k < joins.size(); k++) {
    int base = n + 3 * (int)k;
    E.connect(base + 1, up(joins[k].a), max(BL_MIN, joins[k].ba));
    E.connect(base + 2, up(joins[k].b), max(BL_MIN, joins[k].bb));
  }
  int base = n + 3 * (n - 3);
  for (int k = 0; k < 3; k++) E.connect(base + k, up(last[k]), max(BL_MIN, lastb[k]));
}

// ============================================================ newick input (development/testing)
struct PNode {
  vector<int> ch;
  double len = 0.1;
  int leaf = -1;
};
static bool build_from_pnodes(Engine& E, vector<PNode>& P, int root);
static bool load_newick(Engine& E, const string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  string s;
  char buf[1 << 16];
  size_t k;
  while ((k = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k);
  fclose(f);
  unordered_map<string, int> idx;
  for (int i = 0; i < E.n; i++) idx[E.A.names[i]] = i;
  vector<PNode> P;
  vector<int> st;
  P.push_back(PNode());
  st.push_back(0);
  size_t i = s.find('(');
  if (i == string::npos) return false;
  i++;
  int last = -1;
  while (i < s.size() && !st.empty()) {
    char c = s[i];
    if (c == '(') {
      P.push_back(PNode());
      int v = (int)P.size() - 1;
      P[st.back()].ch.push_back(v);
      st.push_back(v);
      i++;
    } else if (c == ')') {
      last = st.back();
      st.pop_back();
      i++;
      while (i < s.size() && s[i] != ':' && s[i] != ',' && s[i] != ')' && s[i] != ';') i++;
      if (i < s.size() && s[i] == ':') {
        i++;
        P[last].len = atof(s.c_str() + i);
        while (i < s.size() && s[i] != ',' && s[i] != ')' && s[i] != ';') i++;
      }
    } else if (c == ',' || isspace((unsigned char)c)) {
      i++;
    } else if (c == ';') {
      break;
    } else {
      size_t j = i;
      while (j < s.size() && s[j] != ':' && s[j] != ',' && s[j] != ')') j++;
      string name = s.substr(i, j - i);
      P.push_back(PNode());
      int v = (int)P.size() - 1;
      auto it = idx.find(name);
      if (it == idx.end()) {
        fprintf(stderr, "unknown taxon %s\n", name.c_str());
        return false;
      }
      P[v].leaf = it->second;
      P[st.back()].ch.push_back(v);
      i = j;
      if (i < s.size() && s[i] == ':') {
        i++;
        P[v].len = atof(s.c_str() + i);
        while (i < s.size() && s[i] != ',' && s[i] != ')') i++;
      }
    }
  }
  return build_from_pnodes(E, P, 0);
}

// convert a (possibly rooted / multifurcating) node list into the engine's
// unrooted binary record structure
static bool build_from_pnodes(Engine& E, vector<PNode>& P, int root) {
  // unroot: if root has 2 children, merge
  if (P[root].ch.size() == 2) {
    int c1 = P[root].ch[0], c2 = P[root].ch[1];
    if (P[c1].leaf >= 0) swap(c1, c2);
    P[c2].len += P[c1].len;
    P[c1].ch.push_back(c2);
    root = c1;
  }
  int n = E.n, nextin = 0;
  // assign records: each inner PNode gets an inner index; recursively connect
  vector<int> rec_up(P.size(), -1);
  // iterative: process nodes in preorder from root
  vector<pair<int, int>> todo;  // (pnode, record of parent pointing to it or -1)
  todo.push_back({root, -1});
  while (!todo.empty()) {
    auto [v, prec] = todo.back();
    todo.pop_back();
    if (P[v].leaf >= 0) {
      if (prec >= 0) E.connect(prec, P[v].leaf, max(BL_MIN, P[v].len));
      continue;
    }
    // binarise if needed
    while ((prec < 0 && P[v].ch.size() > 3) || (prec >= 0 && P[v].ch.size() > 2)) {
      PNode q;
      q.len = BL_MIN;
      q.ch.push_back(P[v].ch.back());
      P[v].ch.pop_back();
      q.ch.push_back(P[v].ch.back());
      P[v].ch.pop_back();
      P.push_back(q);
      P[v].ch.push_back((int)P.size() - 1);
    }
    if (nextin >= E.nin) return false;
    int base = n + 3 * (nextin++);
    int k = 0;
    if (prec >= 0) {
      E.connect(prec, base, max(BL_MIN, P[v].len));
      k = 1;
    }
    for (int c : P[v].ch) todo.push_back({c, base + (k++)});
  }
  return nextin == E.nin;
}

// ============================================================ parsimony start tree
// Randomised stepwise addition under Fitch parsimony (informative sites only,
// bit-sliced state sets). Each taxon is inserted on the edge with the smallest
// exact length increase, computed from directional (down/up) Fitch sets.
struct ParsTree {
  int n, S, W;
  vector<uint64_t> tipv;     // n * W * S
  vector<uint64_t> dn, upv;  // (2n) * W * S
  vector<int> par, c0, c1;
  int root = -1, nnodes = 0;
  inline uint64_t* D(int v) { return &dn[(size_t)v * W * S]; }
  inline uint64_t* U(int v) { return &upv[(size_t)v * W * S]; }
  inline const uint64_t* Tp(int t) const { return &tipv[(size_t)t * W * S]; }
  void merge(const uint64_t* a, const uint64_t* b, uint64_t* o) const {
    for (int w = 0; w < W; w++) {
      const uint64_t* x = a + w * S;
      const uint64_t* y = b + w * S;
      uint64_t* z = o + w * S;
      uint64_t any = 0;
      for (int s = 0; s < S; s++) any |= x[s] & y[s];
      for (int s = 0; s < S; s++) z[s] = (x[s] & y[s]) | ((x[s] | y[s]) & ~any);
    }
  }
  long cost(const uint64_t* t, const uint64_t* a, const uint64_t* b) const {
    // number of sites where t does not intersect fitch_merge(a, b)
    long c = 0;
    for (int w = 0; w < W; w++) {
      const uint64_t* x = a + w * S;
      const uint64_t* y = b + w * S;
      const uint64_t* q = t + w * S;
      uint64_t any = 0, hit = 0;
      for (int s = 0; s < S; s++) any |= x[s] & y[s];
      for (int s = 0; s < S; s++) hit |= q[s] & ((x[s] & y[s]) | ((x[s] | y[s]) & ~any));
      c += __builtin_popcountll(~hit);
    }
    return c;
  }
};

static void parsimony_tree(const Alignment& A, Pool& pool, uint64_t seed, vector<PNode>& P, int& proot) {
  int n = A.n, L = A.len, S = A.S;
  // informative sites
  vector<int> sites;
  vector<int> cnt(S);
  for (int j = 0; j < L; j++) {
    fill(cnt.begin(), cnt.end(), 0);
    for (int t = 0; t < n; t++) {
      int c = A.sitecodes[t][j];
      int k = -1, m = 0;
      for (int x = 0; x < S; x++)
        if (A.codevec[c * S + x] > 0) {
          k = x;
          m++;
        }
      if (m == 1) cnt[k]++;
    }
    int big = 0;
    for (int x = 0; x < S; x++) big += cnt[x] >= 2;
    if (big >= 2) sites.push_back(j);
  }
  int ns = (int)sites.size();
  ParsTree T;
  T.n = n;
  T.S = S;
  T.W = max(1, (ns + 63) / 64);
  int W = T.W;
  T.tipv.assign((size_t)n * W * S, 0);
  for (int t = 0; t < n; t++)
    for (int k = 0; k < ns; k++) {
      int c = A.sitecodes[t][sites[k]];
      for (int x = 0; x < S; x++)
        if (A.codevec[c * S + x] > 0) T.tipv[((size_t)t * W + k / 64) * S + x] |= 1ULL << (k % 64);
    }
  // padding bits (sites >= ns): make every taxon "all states" so they never cost
  for (int t = 0; t < n; t++)
    for (int k = ns; k < W * 64; k++)
      for (int x = 0; x < S; x++) T.tipv[((size_t)t * W + k / 64) * S + x] |= 1ULL << (k % 64);
  int maxn = 2 * n;
  T.dn.assign((size_t)maxn * W * S, 0);
  T.upv.assign((size_t)maxn * W * S, 0);
  T.par.assign(maxn, -1);
  T.c0.assign(maxn, -1);
  T.c1.assign(maxn, -1);
  vector<int> order(n);
  for (int i = 0; i < n; i++) order[i] = i;
  mt19937_64 rng(seed);
  shuffle(order.begin(), order.end(), rng);
  for (int t = 0; t < n; t++) memcpy(T.D(t), T.Tp(t), sizeof(uint64_t) * W * S);
  int next = n;
  // start: root joins first two taxa
  int r0 = next++;
  T.c0[r0] = order[0];
  T.c1[r0] = order[1];
  T.par[order[0]] = r0;
  T.par[order[1]] = r0;
  T.root = r0;
  vector<int> post, pre;
  int Tn = pool.T;
  vector<long> bc(Tn);
  vector<int> bv(Tn);
  vector<uint64_t> tmpF((size_t)Tn * W * S);
  for (int k = 2; k < n; k++) {
    int t = order[k];
    // post-order of current tree
    post.clear();
    pre.clear();
    {
      vector<int> st{T.root};
      while (!st.empty()) {
        int v = st.back();
        st.pop_back();
        pre.push_back(v);
        if (v >= n) {
          st.push_back(T.c1[v]);
          st.push_back(T.c0[v]);
        }
      }
      post.assign(pre.rbegin(), pre.rend());
    }
    for (int v : post)
      if (v >= n) T.merge(T.D(T.c0[v]), T.D(T.c1[v]), T.D(v));
    for (int v : pre) {
      if (v == T.root) continue;
      int p = T.par[v];
      int sib = T.c0[p] == v ? T.c1[p] : T.c0[p];
      if (p == T.root) memcpy(T.U(v), T.D(sib), sizeof(uint64_t) * W * S);
      else T.merge(T.U(p), T.D(sib), T.U(v));
    }
    // evaluate all edges (above every non-root node) in parallel
    atomic<int> nextv{0};
    int npre = (int)pre.size();
    const uint64_t* tv = T.Tp(t);
    auto job = [&](int tid) {
      long best = LONG_MAX;
      int bestv = -1;
      for (;;) {
        int i0 = nextv.fetch_add(64);
        if (i0 >= npre) break;
        for (int i = i0; i < min(npre, i0 + 64); i++) {
          int v = pre[i];
          if (v == T.root) continue;
          long c = T.cost(tv, T.D(v), T.U(v));
          if (c < best || (c == best && v < bestv)) {
            best = c;
            bestv = v;
          }
        }
      }
      bc[tid] = best;
      bv[tid] = bestv;
    };
    if (npre > 256) pool.run(job);
    else {
      for (int i = 1; i < Tn; i++) bv[i] = -1;
      int saveT = pool.T;
      (void)saveT;
      job(0);
    }
    long best = LONG_MAX;
    int v = -1;
    for (int i = 0; i < Tn; i++)
      if (bv[i] >= 0 && (bc[i] < best || (bc[i] == best && bv[i] < v))) {
        best = bc[i];
        v = bv[i];
      }
    // insert t above v
    int w = next++;
    int p = T.par[v];
    T.par[w] = p;
    if (p >= 0) {
      if (T.c0[p] == v) T.c0[p] = w;
      else T.c1[p] = w;
    } else {
      T.root = w;
    }
    T.c0[w] = v;
    T.c1[w] = t;
    T.par[v] = w;
    T.par[t] = w;
  }
  // export as PNode list
  P.assign(next, PNode());
  for (int v = 0; v < next; v++) {
    if (v < n) P[v].leaf = v;
    else {
      P[v].ch.push_back(T.c0[v]);
      P[v].ch.push_back(T.c1[v]);
    }
    P[v].len = 0.1;
  }
  proot = T.root;
}

// ============================================================ search
struct Search {
  Engine& E;
  Model& M;
  Alignment& A;
  double cur = -1e300;
  mt19937_64 rng{12345};
  Search(Engine& e, Model& m, Alignment& a) : E(e), M(m), A(a) {}
  // minimum log-likelihood gain to accept a move (float CLVs carry rounding noise)
  double acc_eps() const { return sizeof(real) == 4 ? max(1e-3, 3e-8 * fabs(cur)) : 1e-4; }

  // ---- model parameters
  double optimize_model(int rounds, double tol = 0.5) {
    double lnl = E.full_lnl();
    for (int rd = 0; rd < rounds; rd++) {
      double start = lnl;
      if (!M.protein) {
        // coordinate directions: the five free exchangeabilities, then a joint
        // scaling of all five (equivalent to moving GT; speeds up convergence)
        for (int k = 0; k < 6; k++) {
          double r0[6], r[6];
          for (int i = 0; i < 6; i++) r0[i] = r[i] = M.gtr[i];
          auto f = [&](double x) {
            if (k < 5) r[k] = exp(x);
            else
              for (int i = 0; i < 5; i++) r[i] = min(1e3, max(1e-3, r0[i] * exp(x)));
            M.set_gtr(r);
            E.model_changed();
            return -E.full_lnl();
          };
          double fb;
          double xb;
          if (k < 5) xb = brent_min(f, log(1e-3), log(1e3), log(M.gtr[k]), 1e-3, 30, fb);
          else xb = brent_min(f, -2.0, 2.0, 0.0, 1e-3, 30, fb);
          f(xb);
          lnl = -fb;
        }
      }
      {
        auto f = [&](double x) {
          M.set_alpha(exp(x));
          E.model_changed();
          return -E.full_lnl();
        };
        double fb;
        double xb = brent_min(f, log(0.02), log(100.0), log(M.alpha), 1e-3, 30, fb);
        M.set_alpha(exp(xb));
        E.model_changed();
        lnl = -fb;
      }
      lnl = E.full_lnl();
      LOG("model round %d: lnL=%.4f alpha=%.4f rates=%.3f %.3f %.3f %.3f %.3f %.3f", rd, lnl, M.alpha,
          M.gtr[0], M.gtr[1], M.gtr[2], M.gtr[3], M.gtr[4], M.gtr[5]);
      if (lnl - start < tol) break;
    }
    return lnl;
  }

  // ---- NNI
  inline void swap_sub(int x, int y) {
    int bx = E.back[x], by = E.back[y];
    double lx = E.blen[x], ly = E.blen[y];
    E.connect(x, by, ly);
    E.connect(y, bx, lx);
  }
  // NNI at internal edge p; returns true if topology changed
  bool nni_at(int p, double eps) {
    int q = E.back[p];
    int p2 = E.nxt[E.nxt[p]];
    int q1 = E.nxt[q], q2 = E.nxt[q1];
    double l0 = E.opt_branch(p, 10);
    double b0 = E.blen[p];
    double best = l0;
    int bestk = 0;
    double bestb = b0;
    for (int k = 1; k <= 2; k++) {
      int qq = (k == 1) ? q1 : q2;
      swap_sub(p2, qq);
      E.invalidate_rec(p);
      E.invalidate_rec(q);
      double lk = E.opt_branch(p, 10);
      if (lk > best + max(eps, acc_eps())) {
        best = lk;
        bestk = k;
        bestb = E.blen[p];
      }
      swap_sub(p2, qq);
      E.invalidate_rec(p);
      E.invalidate_rec(q);
      E.blen[p] = E.blen[q] = b0;
    }
    if (bestk == 0) {
      cur = l0;
      return false;
    }
    int qq = (bestk == 1) ? q1 : q2;
    swap_sub(p2, qq);
    E.invalidate_rec(p);
    E.invalidate_rec(q);
    E.blen[p] = E.blen[q] = bestb;
    // optimise the four adjacent branches and the central one again
    double l = best;
    int p1 = E.nxt[p];
    l = E.opt_branch(p1, 10);
    l = E.opt_branch(E.nxt[p1], 10);
    l = E.opt_branch(q1, 10);
    l = E.opt_branch(E.nxt[q1], 10);
    l = E.opt_branch(p, 10);
    cur = l;
    return true;
  }
  int nni_round(double eps) {
    vector<int> order;
    E.edge_order(order, true);
    int nacc = 0;
    for (int r : order) {
      if (r < E.n || E.back[r] < E.n) continue;
      if (nni_at(r, eps)) nacc++;
      if (elapsed() > abort_time) break;
    }
    return nacc;
  }

  // ---- SPR (lazy evaluation, then thorough check of the best candidate)
  vector<SprStep> steps;
  vector<pair<double, int>> cands;
  vector<int> path;
  int spr_topk = 1;
  size_t max_steps = 4000;
  void enum_steps(int xr, int parent, double upLen, int depth, int base, int radius) {
    if (xr < E.n || steps.size() >= max_steps) return;
    int x1 = E.nxt[xr], x2 = E.nxt[x1];
    int pair[2][2] = {{x1, x2}, {x2, x1}};
    for (int k = 0; k < 2; k++) {
      int xc = pair[k][0], xs = pair[k][1];
      SprStep s;
      s.xc = xc;
      s.xs = xs;
      s.parent = parent;
      s.base = base;
      s.depth = depth;
      s.upLen = upLen;
      int idx = (int)steps.size();
      steps.push_back(s);
      if (depth < radius) enum_steps(E.back[xc], idx, E.blen[xc], depth + 1, base, radius);
    }
  }

  // returns true if a move was applied
  bool spr_prune(int r, int radius, double thresh, long long& ncand) {
    int n = E.n;
    int s = E.back[r];
    int r1 = E.nxt[r], r2 = E.nxt[r1];
    int a = E.back[r1], b = E.back[r2];
    if (a < n && b < n) return false;
    double bA = E.blen[r1], bB = E.blen[r2], bS = E.blen[r];
    steps.clear();
    enum_steps(a, -1, bA + bB, 1, 0, radius);
    enum_steps(b, -1, bA + bB, 1, 1, radius);
    if (steps.empty()) return false;
    ncand += steps.size();
    // ensure stored CLVs needed
    E.ops.clear();
    E.collect(s);
    E.collect(a);
    E.collect(b);
    for (auto& st : steps) {
      E.collect(E.back[st.xc]);
      E.collect(E.back[st.xs]);
    }
    size_t nslots = 2 * E.ops.size() + 1 + 4 * steps.size();
    E.arena_get(nslots);
    size_t slot = E.prepare_ops(0);
    double* msv = E.arena + (slot++) * E.MSZ;
    Side sS = E.side(s);
    E.prep_mat(bS, sS.tip != nullptr, msv);
    Side sA = E.side(a), sB = E.side(b);
    for (auto& st : steps) {
      Side up = st.parent >= 0 ? Side{nullptr, nullptr, nullptr} : (st.base == 0 ? sB : sA);
      double* m;
      m = E.arena + (slot++) * E.MSZ;
      E.prep_mat(st.upLen, up.tip != nullptr, m);
      st.mup = m;
      int sib = E.back[st.xs];
      m = E.arena + (slot++) * E.MSZ;
      E.prep_mat(E.blen[st.xs], sib < n, m);
      st.msib = m;
      double h = 0.5 * E.blen[st.xc];
      m = E.arena + (slot++) * E.MSZ;
      E.prep_mat(h, false, m);
      st.mnear = m;
      int far = E.back[st.xc];
      if (far < n) {
        m = E.arena + (slot++) * E.MSZ;
        E.prep_mat(h, true, m);
        st.mfar = m;
      } else {
        st.mfar = st.mnear;
        slot++;
      }
    }
    E.ensure_spr_buffers(radius);
    int T = E.pool.T;
    size_t ns = steps.size();
    if (E.sprpart.size() < (size_t)T * ns) E.sprpart.resize((size_t)T * ns);
    const double* pi = M.pi.data();
    const double* w = E.w.data();
    int NC = E.NC;
    auto job = [&](int tid) {
      int lo = E.slo[tid], hi = E.shi[tid];
      double* res = &E.sprpart[(size_t)tid * ns];
      if (lo >= hi) {
        for (size_t i = 0; i < ns; i++) res[i] = 0;
        return;
      }
      E.exec_nv(lo, hi);
      if (E.S == 4) k_apply<4>(sS, msv, E.svbuf, E.svscl, NC, lo, hi);
      else k_apply<20>(sS, msv, E.svbuf, E.svscl, NC, lo, hi);
      for (size_t i = 0; i < ns; i++) {
        const SprStep& st = steps[i];
        NVOp o;
        if (st.parent >= 0) o.a = Side{E.tmpclv[st.depth - 2], E.tmpscl[st.depth - 2], nullptr};
        else o.a = (st.base == 0) ? sB : sA;
        o.ma = st.mup;
        o.b = E.side(E.back[st.xs]);
        o.mb = st.msib;
        o.out = E.tmpclv[st.depth - 1];
        o.oscl = E.tmpscl[st.depth - 1];
        Side nearS{o.out, o.oscl, nullptr};
        Side farS = E.side(E.back[st.xc]);
        if (E.S == 4) {
          k_newview<4>(o, NC, lo, hi);
          res[i] = k_insert<4>(nearS, st.mnear, farS, st.mfar, E.svbuf, E.svscl, pi, w, NC, lo, hi);
        } else {
          k_newview<20>(o, NC, lo, hi);
          res[i] = k_insert<20>(nearS, st.mnear, farS, st.mfar, E.svbuf, E.svscl, pi, w, NC, lo, hi);
        }
      }
    };
    E.run(job);
    E.ops.clear();
    E.nvops.clear();
    cands.clear();
    for (size_t i = 0; i < ns; i++) {
      double l = 0;
      for (int t = 0; t < E.nsl; t++) l += E.sprpart[(size_t)t * ns + i];
      if (l > cur - thresh) cands.push_back({l, (int)i});
    }
    if (cands.empty()) return false;
    sort(cands.begin(), cands.end(), [](const pair<double, int>& x, const pair<double, int>& y) { return x.first > y.first; });
    if ((int)cands.size() > spr_topk) cands.resize(spr_topk);
    // thorough evaluation of the best candidates: apply the move, optimise the 3 local branches
    double bestgain = acc_eps();
    int bestc = -1;
    for (int ci = 0; ci < (int)cands.size(); ci++) {
      double l = spr_try(r, a, b, s, bA, bB, bS, cands[ci].second, false);
      if (l > cur + bestgain) {
        bestgain = l - cur;
        bestc = cands[ci].second;
      }
    }
    if (bestc < 0) return false;
    cur = spr_try(r, a, b, s, bA, bB, bS, bestc, true);
    return true;
  }

  // apply SPR move (prune beyond r, regraft into steps[si]); optimise; keep or revert
  double spr_try(int r, int a, int b, int s, double bA, double bB, double bS, int si, bool keep) {
    int r1 = E.nxt[r], r2 = E.nxt[r1];
    path.clear();
    for (int i = si; i >= 0; i = steps[i].parent) path.push_back(E.node_of(steps[i].xc));
    int xc = steps[si].xc, y = E.back[xc];
    double bXY = E.blen[xc];
    E.connect(a, b, bA + bB);
    E.connect(xc, r1, 0.5 * bXY);
    E.connect(y, r2, 0.5 * bXY);
    for (int v : path) E.invalidate_node(v);
    E.invalidate_rec(r);
    double l = E.opt_branch(r1, 10);
    l = E.opt_branch(r2, 10);
    l = E.opt_branch(r, 10);
    if (keep) return l;
    E.connect(xc, y, bXY);
    E.connect(r1, a, bA);
    E.connect(r2, b, bB);
    E.blen[r] = E.blen[s] = bS;
    for (int v : path) E.invalidate_node(v);
    E.invalidate_rec(r);
    return l;
  }

  // ---- iterated perturbation (random NNIs) + NNI hill climbing
  struct TreeState {
    vector<int> back;
    vector<double> blen;
    double lnl = -1e300;
  };
  void save_state(TreeState& t) {
    t.back = E.back;
    t.blen = E.blen;
    t.lnl = cur;
  }
  void restore_state(const TreeState& t) {
    E.back = t.back;
    E.blen = t.blen;
    cur = t.lnl;
    E.invalidate_all();
  }
  void random_nni_perturb(double frac) {
    vector<int> edges;
    E.edge_order(edges, true);
    shuffle(edges.begin(), edges.end(), rng);
    int m = max(1, (int)(frac * edges.size()));
    vector<char> used(E.nin, 0);
    int done = 0;
    for (int r : edges) {
      if (done >= m) break;
      int q = E.back[r];
      if (r < E.n || q < E.n) continue;
      int vp = E.inner_of(r), vq = E.inner_of(q);
      if (used[vp] || used[vq]) continue;
      used[vp] = used[vq] = 1;
      int p2 = E.nxt[E.nxt[r]];
      int qq = (rng() & 1) ? E.nxt[q] : E.nxt[E.nxt[q]];
      swap_sub(p2, qq);
      done++;
    }
    E.invalidate_all();
  }
  int nni_converge(int maxrounds) {
    int tot = 0;
    for (int k = 0; k < maxrounds; k++) {
      double b = cur;
      int acc = nni_round(1e-4);
      tot += acc;
      if (acc == 0 || cur - b < 0.01) break;
    }
    return tot;
  }
  int pmode = 0;
  bool quiet = false;
  double abort_time = 1e30;
  // one ratchet iteration: upweight a random fraction of sites, climb, restore weights, climb
  void ratchet_iter(double frac, int spr_radius) {
    vector<double> w0 = E.w;
    for (int p = 0; p < A.npat; p++) {
      binomial_distribution<int> bd((int)w0[p], frac);
      E.w[p] = w0[p] + bd(rng);
    }
    E.invalidate_all();
    cur = E.optimize_all_branches(1, 0.1, E.full_lnl());
    nni_converge(10);
    if (spr_radius > 0) spr_round(spr_radius, 3.0);
    E.w = w0;
    E.invalidate_all();
    cur = E.optimize_all_branches(1, 0.1, E.full_lnl());
    nni_converge(10);
    if (spr_radius > 0) {
      spr_round(spr_radius, 3.0);
      nni_converge(3);
    }
  }
  void perturb_search(int maxiter, int maxfail, double frac, double tlimit, int spr_radius) {
    TreeState best;
    save_state(best);
    int fails = 0, it = 0;
    abort_time = tlimit + 0.25 * max(0.0, tlimit - elapsed());
    for (; it < maxiter && fails < maxfail && elapsed() < tlimit; it++) {
      if (pmode == 0) {
        random_nni_perturb(frac);
        cur = E.optimize_all_branches(1, 0.1, E.full_lnl());
        nni_converge(10);
      } else {
        ratchet_iter(frac, spr_radius);
      }
      if (cur > best.lnl + max(1e-3, acc_eps())) {
        LOG("  perturb iter %d: improved %.4f -> %.4f", it, best.lnl, cur);
        save_state(best);
        fails = 0;
      } else {
        restore_state(best);
        fails++;
      }
    }
    abort_time = 1e30;
    if (cur < best.lnl) restore_state(best);
    LOG("perturbation search: %d iterations, lnL=%.4f", it, cur);
  }

  bool last_aborted = false;
  int spr_round(int radius, double thresh) {
    vector<int> nodes;
    E.inner_order(nodes);
    int nacc = 0;
    long long ncand = 0;
    last_aborted = false;
    for (int v : nodes) {
      if (elapsed() > abort_time) {
        last_aborted = true;
        break;
      }
      int base = E.n + 3 * (v - E.n);
      for (int k = 0; k < 3; k++) {
        if (spr_prune(base + k, radius, thresh, ncand)) {
          nacc++;
          break;
        }
      }
    }
    if (!quiet) LOG("  SPR round radius %d: %d moves, %lld candidates, lnL=%.4f", radius, nacc, ncand, cur);
    return nacc;
  }
};

// ============================================================ island-parallel ratchet
// K independent searches (each with its own engine, pattern weights and T/K
// threads) repeatedly take the shared best tree, apply one ratchet iteration
// and publish the result if it improves the likelihood.
struct SharedBest {
  mutex mu;
  vector<int> back;
  vector<double> blen;
  double lnl;
  int fails = 0, iters = 0;
};
static void island_phase(Alignment& A, Model& M, Engine& mainE, Search& mainS, Pool& mainPool, int T, int K,
                         double deadline, int maxfail, double frac, int spr_radius) {
  SharedBest sb;
  sb.back = mainE.back;
  sb.blen = mainE.blen;
  sb.lnl = mainS.cur;
  mainPool.stop();
  mainE.release_clvs();
  auto island = [&](int id) {
    Pool pool;
    pool.start(T / K);
    {
      Engine E(A, M, pool);
      Search S(E, M, A);
      S.rng.seed(7919 * (id + 1));
      S.quiet = true;
      S.abort_time = deadline + 0.25 * max(0.0, deadline - elapsed());
      for (;;) {
        {
          lock_guard<mutex> g(sb.mu);
          if (elapsed() > deadline || sb.fails >= maxfail) break;
          E.back = sb.back;
          E.blen = sb.blen;
          S.cur = sb.lnl;
        }
        E.invalidate_all();
        S.ratchet_iter(frac, spr_radius);
        {
          lock_guard<mutex> g(sb.mu);
          sb.iters++;
          if (S.cur > sb.lnl + max(1e-3, S.acc_eps())) {
            LOG("  island %d: improved %.4f -> %.4f", id, sb.lnl, S.cur);
            sb.back = E.back;
            sb.blen = E.blen;
            sb.lnl = S.cur;
            sb.fails = 0;
          } else {
            sb.fails++;
          }
        }
      }
    }
    pool.stop();
  };
  vector<thread> ths;
  for (int k = 1; k < K; k++) ths.emplace_back(island, k);
  island(0);
  for (auto& t : ths) t.join();
  mainPool.start(T);
  mainE.alloc_clvs();
  mainE.back = sb.back;
  mainE.blen = sb.blen;
  mainE.invalidate_all();
  mainS.cur = sb.lnl;
  LOG("island ratchet: %d islands x %d threads, %d iterations, lnL=%.4f", K, T / K, sb.iters, sb.lnl);
}

// ============================================================ main
// write via a temporary file + rename so the output is never half-written
static bool write_tree(const char* path, const string& nw) {
  string tmp = string(path) + ".tmp";
  FILE* f = fopen(tmp.c_str(), "w");
  if (!f) {
    f = fopen(path, "w");
    if (!f) return false;
    fputs(nw.c_str(), f);
    fclose(f);
    return true;
  }
  bool ok = fputs(nw.c_str(), f) >= 0;
  ok = (fclose(f) == 0) && ok;
  if (!ok || rename(tmp.c_str(), path) != 0) {
    remove(tmp.c_str());
    f = fopen(path, "w");
    if (!f) return false;
    fputs(nw.c_str(), f);
    fclose(f);
  }
  return true;
}

static double detect_mem_limit() {
  double lim = 1e18;
  if (const char* e = getenv("LARIX_MEM_GB")) return atof(e) * 1073741824.0;
  if (FILE* f = fopen("/proc/meminfo", "r")) {
    char line[256];
    while (fgets(line, sizeof line, f)) {
      double kb;
      if (sscanf(line, "MemAvailable: %lf kB", &kb) == 1) lim = min(lim, kb * 1024.0);
    }
    fclose(f);
  }
  struct rlimit rl;
  if (getrlimit(RLIMIT_AS, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) lim = min(lim, (double)rl.rlim_cur);
  if (getrlimit(RLIMIT_RSS, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) lim = min(lim, (double)rl.rlim_cur);
  const char* cg[] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
  for (const char* path : cg) {
    if (FILE* f = fopen(path, "r")) {
      double v;
      if (fscanf(f, "%lf", &v) == 1 && v > 0) lim = min(lim, v);
      fclose(f);
    }
  }
  return lim;
}

int main(int argc, char** argv) {
  T0 = chrono::steady_clock::now();
  if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) {
    // exercise the vectorised kernels so that an incompatible build crashes here
    Model M;
    M.init_lg();
    M.set_alpha(0.7);
    vector<double> P(NCAT * 400), x(20, 0.5), y(20);
    M.pmat(0.3, P.data());
    matvec<20>(P.data(), x.data(), y.data());
    double s = 0;
    for (double v : y) s += v;
    printf("ok %.6f\n", s);
    return fabs(s - 10.0) < 1e-6 ? 0 : 3;
  }
  if (argc < 3) {
    fprintf(stderr, "usage: %s <msa.fasta> <out.nwk> [threads]\n", argv[0]);
    return 1;
  }
  const char* inpath = argv[1];
  const char* outpath = argv[2];
  int threads = argc > 3 ? atoi(argv[3]) : 1;
  string start_tree;
  bool no_search = false;
  int opt_radius = 5;
  double opt_thresh = 3.0;
  int opt_topk = 1;
  int opt_pert = 100000, opt_pfail = 20, opt_pspr = 5, opt_pmode = 1;
  double opt_pfrac = 0.3, opt_ptime = -1;
  int opt_islands = 0;
  bool opt_bionj = true;
  int opt_start = 0;  // 0: BIONJ, 1: parsimony
  int opt_rmax = 0;
  int opt_vweight = 0;
  for (int i = 4; i < argc; i++) {
    if (!strcmp(argv[i], "-t") && i + 1 < argc) start_tree = argv[++i];
    else if (!strcmp(argv[i], "--no-search")) no_search = true;
    else if (!strcmp(argv[i], "--radius") && i + 1 < argc) opt_radius = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--thresh") && i + 1 < argc) opt_thresh = atof(argv[++i]);
    else if (!strcmp(argv[i], "--topk") && i + 1 < argc) opt_topk = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pert") && i + 1 < argc) opt_pert = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pfail") && i + 1 < argc) opt_pfail = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pfrac") && i + 1 < argc) opt_pfrac = atof(argv[++i]);
    else if (!strcmp(argv[i], "--pspr") && i + 1 < argc) opt_pspr = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pmode") && i + 1 < argc) opt_pmode = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ptime") && i + 1 < argc) opt_ptime = atof(argv[++i]);
    else if (!strcmp(argv[i], "--islands") && i + 1 < argc) opt_islands = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--nj")) opt_bionj = false;
    else if (!strcmp(argv[i], "--start") && i + 1 < argc) opt_start = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--rmax") && i + 1 < argc) opt_rmax = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--vweight") && i + 1 < argc) opt_vweight = atoi(argv[++i]);
  }
  if (threads < 1) threads = 1;
  if (threads > 256) threads = 256;
  if (getenv("LARIX_QUIET")) g_verbose = 0;

  Alignment A;
  read_fasta(inpath, A);
  if (A.n == 0) {
    fprintf(stderr, "no sequences\n");
    return 1;
  }
  if (A.n < 3) {
    FILE* f = fopen(outpath, "w");
    if (A.n == 1) fprintf(f, "(%s:0.0);\n", A.names[0].c_str());
    else fprintf(f, "(%s:0.05,%s:0.05);\n", A.names[0].c_str(), A.names[1].c_str());
    fclose(f);
    return 0;
  }
  encode_alignment(A);
  LOG("%d sequences, %d sites, %d patterns, %s", A.n, A.len, A.npat, A.protein ? "protein" : "DNA");
  double clvbytes = (double)(A.n - 2 + 12) * A.npat * NCAT * A.S * sizeof(real);
  double memlim = detect_mem_limit();
  {
    double lim = memlim;
    LOG("estimated CLV memory %.2f GB, memory limit %.1f GB, %s storage", clvbytes / 1073741824.0,
        lim / 1073741824.0, sizeof(real) == 4 ? "float" : "double");
#ifndef LARIX_FLOAT
    if (clvbytes > 0.45 * lim || getenv("LARIX_FORCE_FLOAT")) {
      string self = string(argv[0]) + "-f";
      LOG("switching to single-precision CLV storage: %s", self.c_str());
      fflush(stderr);
      execv(self.c_str(), argv);
      LOG("exec failed, continuing in double precision");
    }
#endif
  }

  Model M;
  if (A.protein) M.init_lg();
  else M.init_dna(A.empfreq);
  M.set_alpha(1.0);

  Pool pool;
  pool.start(threads);

  Engine E(A, M, pool);
  if (!start_tree.empty()) {
    if (!load_newick(E, start_tree)) {
      fprintf(stderr, "failed to load tree %s\n", start_tree.c_str());
      return 1;
    }
    LOG("loaded start tree %s", start_tree.c_str());
  } else if (opt_start == 1) {
    vector<PNode> P;
    int proot;
    parsimony_tree(A, pool, 12345, P, proot);
    if (!build_from_pnodes(E, P, proot)) {
      fprintf(stderr, "parsimony tree construction failed\n");
      return 1;
    }
    LOG("parsimony stepwise-addition tree done");
  } else {
    vector<float> D, V;
    compute_distances(A, pool, D, 1.0, (opt_bionj && opt_vweight) ? &V : nullptr);
    LOG("distances done");
    vector<Join> joins;
    int last[3];
    double lastb[3];
    neighbor_joining(A.n, D, pool, joins, last, lastb, opt_bionj, V.empty() ? nullptr : &V);
    LOG("NJ done");
    build_tree_from_joins(E, joins, last, lastb);
  }
  A.sitecodes.clear();
  A.sitecodes.shrink_to_fit();

  Search Sx(E, M, A);
  Sx.spr_topk = opt_topk;
  Sx.pmode = opt_pmode;
  double lnl = E.full_lnl();
  LOG("start lnL=%.4f", lnl);
  lnl = E.optimize_all_branches(2, 0.1, lnl);
  LOG("after BL opt lnL=%.4f", lnl);
  for (int k = 0; k < 4; k++) {
    double l0 = lnl;
    lnl = Sx.optimize_model(4, 0.5);
    double gain = lnl - l0;
    lnl = E.optimize_all_branches(2, 0.1, lnl);
    LOG("after model+BL lnL=%.4f", lnl);
    if (gain < 1.0) break;
  }
  Sx.cur = lnl;
  for (int it = 0; it < 30 && !no_search; it++) {
    double before = Sx.cur;
    int acc = Sx.nni_round(1e-4);
    LOG("NNI round %d: %d accepted, lnL=%.4f", it, acc, Sx.cur);
    if (acc == 0 || Sx.cur - before < max(0.01, 1e-8 * fabs(Sx.cur))) break;
  }
  Sx.cur = Sx.optimize_model(2);
  Sx.cur = E.optimize_all_branches(1, 0.1, Sx.cur);
  // SPR rounds; when moves dry up at one radius and the tree was unstable,
  // escalate the radius (long-range moves matter on gappy alignments). Each
  // escalated round is time-capped.
  int spr_moves = 0, radius = opt_radius, moves_at_radius = 0;
  int rmax = opt_rmax > 0 ? opt_rmax : (A.n <= 3000 ? 15 : 10);
  double round_cap = A.n <= 3000 ? 120.0 : 600.0;
  for (int it = 0; it < 40 && !no_search; it++) {
    double before = Sx.cur;
    Sx.abort_time = radius > opt_radius ? elapsed() + round_cap : 1e30;
    int acc = Sx.spr_round(radius, opt_thresh);
    bool aborted = Sx.last_aborted;
    Sx.abort_time = 1e30;
    spr_moves += acc;
    moves_at_radius += acc;
    Sx.cur = E.optimize_all_branches(1, 0.1, Sx.cur);
    LOG("SPR round %d (radius %d): %d accepted, lnL=%.4f", it, radius, acc, Sx.cur);
    if (aborted) {
      // too expensive at this radius: later rounds use the previous one
      if (radius > opt_radius) radius -= 5;
      break;
    }
    if (acc == 0 || Sx.cur - before < max(0.1, 1e-7 * fabs(Sx.cur))) {
      if (radius + 5 <= rmax && moves_at_radius >= 0.005 * A.n) {
        radius += 5;
        moves_at_radius = 0;
        continue;
      }
      break;
    }
  }
  // safety net: write the current tree now (overwritten at the end)
  write_tree(outpath, E.newick());
  if (opt_pert > 0 && !no_search && A.n >= 5) {
    double base = elapsed();
    double budget = A.n <= 3000 ? min(600.0, max(60.0, 2.0 * base)) : min(2400.0, max(120.0, 2.0 * base));
    // a tree that SPR barely changed is well determined by the data: the
    // ratchet rarely helps there, so scale its budget by the SPR activity
    double instab = (double)spr_moves / A.n;
    if (instab < 0.005) budget = 0;
    else if (instab < 0.02) budget *= 0.5;
    LOG("SPR moves %d (%.4f per taxon)", spr_moves, instab);
    if (opt_ptime >= 0) budget = opt_ptime;
    LOG("perturbation phase: budget %.0fs", budget);
    int K = 1;
    double work = (double)A.npat * A.S;
    double island_mem = min(4.0 * 1073741824.0, 0.25 * memlim);
    if (threads >= 2 && work < 100000 && opt_islands != 1) {
      for (int k = threads; k >= 2; k--)
        if (threads % k == 0 && k * clvbytes <= island_mem) {
          K = k;
          break;
        }
    }
    if (opt_islands > 0 && threads % opt_islands == 0) K = opt_islands;
    if (budget > 0) {
      if (K > 1) island_phase(A, M, E, Sx, pool, threads, K, elapsed() + budget, opt_pfail * K, opt_pfrac, opt_pspr);
      else Sx.perturb_search(opt_pert, opt_pfail, opt_pfrac, elapsed() + budget, opt_pspr);
      Sx.cur = E.full_lnl();
      Sx.abort_time = elapsed() + round_cap;
      Sx.spr_round(radius, opt_thresh);
      Sx.abort_time = 1e30;
      Sx.cur = E.optimize_all_branches(1, 0.1, Sx.cur);
    }
  }
  Sx.cur = Sx.optimize_model(3);
  Sx.cur = E.optimize_all_branches(3, 0.01, Sx.cur);
  LOG("final lnL=%.4f (newviews: %lld)", Sx.cur, E.cnt_nv);

  if (!write_tree(outpath, E.newick())) {
    fprintf(stderr, "cannot write %s\n", outpath);
    return 1;
  }
  pool.stop();
  return 0;
}

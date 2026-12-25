// C++ version of phase9/tools/board_bench.py: per-stage CPU latency of the pipeline around the NPU on the QCS6490.
//   read   JPEG decode of the original frame (libjpeg-turbo, the board's libjpeg.so.62)
//   pre    letterbox: bilinear resize (OpenCV INTER_LINEAR mapping, 11-bit fixed point) + pad 114 + /255 -> float32 NHWC RGB
//   post   YOLOv5 anchor decode (objectness logit gate, as in the vendor reference post-processing) + per-class greedy NMS + scale back
//   track  OC-SORT, line-by-line port of Yolov5_StrongSORT_OSNet/trackers/ocsort (KalmanFilterNew with ORU freeze/unfreeze,
//          OCM direction cost, OCR second round, scipy linear_sum_assignment algorithm), double precision like NumPy
// Same inputs as the Python bench (frame JPEGs + float32 QNN outputs Result_<k>/output_s{8,16,32}.raw), so outputs can be
// compared one to one with --dump (MOT txt of detections and tracks).
// Build (WSL Ubuntu 20.04): see phase9/cpp/build.sh
#include <jpeglib.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/resource.h>

using std::string;
using std::vector;

// ----------------------------------------------------------------------------------------------- small utils
static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static vector<string> list_dir(const string& d, const string& prefix, const string& suffix) {
  vector<string> v;
  if (DIR* dp = opendir(d.c_str())) {
    while (dirent* e = readdir(dp)) {
      string n = e->d_name;
      if (n.rfind(prefix, 0) == 0 && n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0)
        v.push_back(n);
    }
    closedir(dp);
  }
  return v;
}
static bool read_file(const string& p, vector<unsigned char>& buf) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  buf.resize(n);
  bool ok = fread(buf.data(), 1, n, f) == (size_t)n;
  fclose(f);
  return ok;
}

// ----------------------------------------------------------------------------------------------- meta (tiny JSON reader)
struct Meta {
  int no = 6, na = 3;
  bool sigmoid_in_graph = false;
  vector<float> strides;
  vector<vector<float>> anchors;  // [level][na*2]
  vector<string> names;
  vector<std::array<int, 3>> hwc;  // per level (h, w, c)
};
static string slurp(const string& p) {
  std::ifstream f(p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
static vector<double> numbers_after(const string& js, const string& key) {
  vector<double> v;
  size_t k = js.find("\"" + key + "\"");
  if (k == string::npos) return v;
  size_t i = js.find(':', k) + 1;
  int depth = 0;
  bool started = false;
  while (i < js.size()) {
    char c = js[i];
    if (c == '[') { depth++; started = true; i++; continue; }
    if (c == ']') { depth--; i++; if (depth == 0) break; continue; }
    if (!started && (isdigit(c) || c == '-')) {  // scalar
      v.push_back(strtod(js.c_str() + i, nullptr));
      break;
    }
    if (started && (isdigit(c) || c == '-' || c == '.')) {
      char* e;
      v.push_back(strtod(js.c_str() + i, &e));
      i = e - js.c_str();
      continue;
    }
    i++;
  }
  return v;
}
static Meta load_meta(const string& p) {
  string js = slurp(p);
  Meta m;
  m.no = (int)numbers_after(js, "no")[0];
  m.na = (int)numbers_after(js, "na")[0];
  for (double s : numbers_after(js, "strides")) m.strides.push_back((float)s);
  vector<double> a = numbers_after(js, "anchors");
  size_t L = m.strides.size();
  for (size_t l = 0; l < L; l++) m.anchors.push_back(vector<float>(a.begin() + l * m.na * 2, a.begin() + (l + 1) * m.na * 2));
  vector<double> sh = numbers_after(js, "output_shapes");
  for (size_t l = 0; l < L; l++) m.hwc.push_back({(int)sh[l * 4 + 2], (int)sh[l * 4 + 3], (int)sh[l * 4 + 1]});
  size_t k = js.find("\"sigmoid_in_graph\"");
  m.sigmoid_in_graph = k != string::npos && js.compare(js.find(':', k) + 1, 5, " true") == 0;
  size_t o = js.find("\"output_names\"");
  size_t e = js.find(']', o);
  for (size_t i = js.find('"', js.find('[', o)); i < e; i = js.find('"', i + 1)) {
    size_t j = js.find('"', i + 1);
    m.names.push_back(js.substr(i + 1, j - i - 1));
    i = j;
    if (js.find('"', i + 1) > e) break;
  }
  return m;
}

// ----------------------------------------------------------------------------------------------- read + preprocess
struct Image { int w = 0, h = 0; vector<unsigned char> rgb; };
static bool decode_jpeg(const vector<unsigned char>& buf, Image& img) {
  jpeg_decompress_struct cinfo;
  jpeg_error_mgr jerr;
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, buf.data(), buf.size());
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) { jpeg_destroy_decompress(&cinfo); return false; }
  cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&cinfo);
  img.w = cinfo.output_width; img.h = cinfo.output_height;
  img.rgb.resize((size_t)img.w * img.h * 3);
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row = img.rgb.data() + (size_t)cinfo.output_scanline * img.w * 3;
    jpeg_read_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  return true;
}

struct LB { int orig_w, orig_h; float ratio, pad_w, pad_h; };
// Python round() is round-half-to-even, nearbyint() under the default rounding mode is the same.
static int pyround(double x) { return (int)std::nearbyint(x); }

struct Letterbox {
  int size;
  vector<int> xofs, yofs;           // source index pairs
  vector<short> xalpha, yalpha;     // 11-bit weights
  vector<int> hbuf0, hbuf1;         // horizontally resized rows (value * 2048)
  int cached0 = -1, cached1 = -1;
  explicit Letterbox(int s) : size(s) {}

  // mapping of cv::resize INTER_LINEAR: fx = (dx + 0.5) * scale - 0.5, clamped to the border
  static void coeffs(int dsize, int ssize, vector<int>& ofs, vector<short>& alpha) {
    double scale = (double)ssize / dsize;
    ofs.resize(dsize * 2); alpha.resize(dsize * 2);
    for (int d = 0; d < dsize; d++) {
      double f = (d + 0.5) * scale - 0.5;
      int s = (int)std::floor(f);
      double a = f - s;
      if (s < 0) { s = 0; a = 0; }
      if (s >= ssize - 1) { s = ssize - 1; a = 0; }
      int s1 = std::min(s + 1, ssize - 1);
      short a1 = (short)std::lrint(a * 2048), a0 = (short)(2048 - a1);
      ofs[2 * d] = s; ofs[2 * d + 1] = s1; alpha[2 * d] = a0; alpha[2 * d + 1] = a1;
    }
  }
  void hrow(const Image& img, int sy, int nw, vector<int>& out) {
    const unsigned char* row = img.rgb.data() + (size_t)sy * img.w * 3;
    out.resize(nw * 3);
    for (int x = 0; x < nw; x++) {
      const unsigned char* p0 = row + xofs[2 * x] * 3;
      const unsigned char* p1 = row + xofs[2 * x + 1] * 3;
      int a0 = xalpha[2 * x], a1 = xalpha[2 * x + 1];
      out[3 * x] = p0[0] * a0 + p1[0] * a1;
      out[3 * x + 1] = p0[1] * a0 + p1[1] * a1;
      out[3 * x + 2] = p0[2] * a0 + p1[2] * a1;
    }
  }
  // img RGB -> tensor float32 NHWC RGB in [0,1], padded with 114
  LB run(const Image& img, float* tensor) {
    double r = std::min((double)size / img.h, (double)size / img.w);
    int nw = pyround(img.w * r), nh = pyround(img.h * r);
    double dw = (size - nw) / 2.0, dh = (size - nh) / 2.0;
    int top = pyround(dh - 0.1), left = pyround(dw - 0.1);
    if ((int)xofs.size() != nw * 2) coeffs(nw, img.w, xofs, xalpha);
    if ((int)yofs.size() != nh * 2) coeffs(nh, img.h, yofs, yalpha);
    const float pad = 114.f / 255.f, inv = 1.f / 255.f;
    float* t = tensor;
    for (size_t i = 0; i < (size_t)size * size * 3; i++) t[i] = pad;
    cached0 = cached1 = -1;
    for (int y = 0; y < nh; y++) {
      int s0 = yofs[2 * y], s1 = yofs[2 * y + 1];
      if (cached0 != s0) {
        if (cached1 == s0) { std::swap(hbuf0, hbuf1); std::swap(cached0, cached1); }
        else { hrow(img, s0, nw, hbuf0); cached0 = s0; }
      }
      if (cached1 != s1) { hrow(img, s1, nw, hbuf1); cached1 = s1; }
      int b0 = yalpha[2 * y], b1 = yalpha[2 * y + 1];
      float* out = tensor + ((size_t)(top + y) * size + left) * 3;
      for (int i = 0; i < nw * 3; i++) {
        int v = (hbuf0[i] * b0 + hbuf1[i] * b1 + (1 << 21)) >> 22;  // FixedPtCast<int, uchar, 22>
        out[i] = (float)(v > 255 ? 255 : v) * inv;
      }
    }
    return {img.w, img.h, (float)r, (float)dw, (float)dh};
  }
};

// ----------------------------------------------------------------------------------------------- postprocess
struct Det { float x1, y1, x2, y2, conf, cls; };
static inline float sigm(float x) { x = std::min(std::max(x, -80.f), 80.f); return 1.f / (1.f + std::exp(-x)); }

static void decode_head(const float* raw, int h, int w, int c, const vector<float>& anchors, float stride, int na, int no,
                        float conf_thr, bool apply_sig, vector<Det>& out) {
  // raw objectness gate: score = obj * cls <= obj, so obj < conf_thr can never pass (exact, same as the vendor reference)
  const float gate = apply_sig ? std::log(conf_thr / (1.f - conf_thr)) - 1e-4f : conf_thr - 1e-6f;
  const int nc = no - 5;
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int a = 0; a < na; a++) {
        const float* p = raw + ((size_t)(y * w + x) * c) + a * no;
        if (p[4] < gate) continue;
        float obj = apply_sig ? sigm(p[4]) : p[4];
        float best = -1.f; int bc = 0;
        if (nc == 0) best = obj;
        for (int k = 0; k < nc; k++) {
          float s = obj * (apply_sig ? sigm(p[5 + k]) : p[5 + k]);
          if (s > best) { best = s; bc = k; }  // np.argmax: first max
        }
        if (!(best >= conf_thr)) continue;
        float bx = apply_sig ? sigm(p[0]) : p[0], by = apply_sig ? sigm(p[1]) : p[1];
        float bw = apply_sig ? sigm(p[2]) : p[2], bh = apply_sig ? sigm(p[3]) : p[3];
        float cx = (bx * 2.f - 0.5f + (float)x) * stride, cy = (by * 2.f - 0.5f + (float)y) * stride;
        float ww = (bw * 2.f) * (bw * 2.f) * (anchors[2 * a] * stride), hh = (bh * 2.f) * (bh * 2.f) * (anchors[2 * a + 1] * stride);
        out.push_back({cx - ww / 2.f, cy - hh / 2.f, cx + ww / 2.f, cy + hh / 2.f, best, (float)bc});
      }
}
static float iou1(const Det& a, const Det& b) {
  float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1), x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
  float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
  float a1 = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1), a2 = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
  return inter / std::max(a1 + a2 - inter, 1e-6f);
}
static vector<Det> nms(vector<Det>& d, float thr, int max_det) {
  vector<Det> out;
  std::stable_sort(d.begin(), d.end(), [](const Det& a, const Det& b) { return a.cls < b.cls || (a.cls == b.cls && a.conf > b.conf); });
  size_t i = 0;
  vector<char> dead(d.size(), 0);
  while (i < d.size()) {
    size_t j = i;
    while (j < d.size() && d[j].cls == d[i].cls) j++;
    for (size_t k = i; k < j && (int)out.size() < max_det; k++) {
      if (dead[k]) continue;
      out.push_back(d[k]);
      for (size_t m = k + 1; m < j; m++)
        if (!dead[m] && iou1(d[k], d[m]) > thr) dead[m] = 1;
    }
    i = j;
  }
  return out;
}

// ----------------------------------------------------------------------------------------------- OC-SORT
// scipy.optimize.linear_sum_assignment (Crouse 2016, the algorithm scipy >= 1.4 uses), minimisation.
static long augmenting_path(long nc, const vector<double>& cost, vector<double>& u, vector<double>& v, vector<long>& path,
                            vector<long>& row4col, vector<double>& spc, long i, vector<char>& SR, vector<char>& SC,
                            vector<long>& remaining, double* p_minVal) {
  double minVal = 0;
  long num_remaining = nc;
  for (long it = 0; it < nc; it++) remaining[it] = nc - it - 1;
  std::fill(SR.begin(), SR.end(), 0);
  std::fill(SC.begin(), SC.end(), 0);
  std::fill(spc.begin(), spc.end(), INFINITY);
  long sink = -1;
  while (sink == -1) {
    long index = -1;
    double lowest = INFINITY;
    SR[i] = 1;
    for (long it = 0; it < num_remaining; it++) {
      long j = remaining[it];
      double r = minVal + cost[i * nc + j] - u[i] - v[j];
      if (r < spc[j]) { path[j] = i; spc[j] = r; }
      if (spc[j] < lowest || (spc[j] == lowest && row4col[j] == -1)) { lowest = spc[j]; index = it; }
    }
    minVal = lowest;
    if (minVal == INFINITY) return -1;
    long j = remaining[index];
    if (row4col[j] == -1) sink = j; else i = row4col[j];
    SC[j] = 1;
    remaining[index] = remaining[--num_remaining];
  }
  *p_minVal = minVal;
  return sink;
}
static vector<std::pair<int, int>> lsa(int nr0, int nc0, const vector<double>& cost0) {
  vector<std::pair<int, int>> res;
  if (nr0 == 0 || nc0 == 0) return res;
  bool tr = nc0 < nr0;
  long nr = tr ? nc0 : nr0, nc = tr ? nr0 : nc0;
  vector<double> cost(nr * nc);
  for (long i = 0; i < nr; i++)
    for (long j = 0; j < nc; j++) cost[i * nc + j] = tr ? cost0[j * nc0 + i] : cost0[i * nc0 + j];
  vector<double> u(nr, 0), v(nc, 0), spc(nc);
  vector<long> path(nc, -1), col4row(nr, -1), row4col(nc, -1), remaining(nc);
  vector<char> SR(nr), SC(nc);
  for (long cur = 0; cur < nr; cur++) {
    double minVal;
    long sink = augmenting_path(nc, cost, u, v, path, row4col, spc, cur, SR, SC, remaining, &minVal);
    if (sink < 0) return res;
    u[cur] += minVal;
    for (long i = 0; i < nr; i++) if (SR[i] && i != cur) u[i] += minVal - spc[col4row[i]];
    for (long j = 0; j < nc; j++) if (SC[j]) v[j] -= minVal - spc[j];
    long j = sink;
    while (true) {
      long i = path[j];
      row4col[j] = i;
      std::swap(col4row[i], j);
      if (i == cur) break;
    }
  }
  if (tr) {
    vector<long> order(nr);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](long a, long b) { return col4row[a] < col4row[b]; });
    for (long k : order) res.push_back({(int)col4row[k], (int)k});
  } else {
    for (long i = 0; i < nr; i++) res.push_back({(int)i, (int)col4row[i]});
  }
  return res;
}

typedef std::array<double, 7> V7;
typedef std::array<double, 49> M7;
typedef std::array<double, 4> V4;
typedef std::array<double, 5> Box5;  // x1 y1 x2 y2 score

static V4 bbox_to_z(const Box5& b) {
  double w = b[2] - b[0], h = b[3] - b[1];
  return {b[0] + w / 2., b[1] + h / 2., w * h, w / (h + 1e-6)};
}
static std::array<double, 4> x_to_bbox(const V7& x) {
  double w = std::sqrt(x[2] * x[3]), h = x[2] / w;
  return {x[0] - w / 2., x[1] - h / 2., x[0] + w / 2., x[1] + h / 2.};
}

// KalmanFilterNew, dim_x 7, dim_z 4, with the ORU freeze / unfreeze of OC-SORT
struct KF {
  V7 x{};
  M7 P{}, Q{};
  double R[16]{};
  struct Saved { V7 x; M7 P; vector<std::pair<bool, V4>> hist; bool observed; };
  vector<std::pair<bool, V4>> hist;  // history_obs: (present, z)
  bool observed = false;
  bool has_saved = false;
  Saved saved;

  KF() {
    for (int i = 0; i < 7; i++) { P[i * 7 + i] = 1; Q[i * 7 + i] = 1; }
    for (int i = 0; i < 4; i++) R[i * 4 + i] = 1;
  }
  void predict() {
    // F: x[i] += x[i+4] for i < 3
    V7 nx = x;
    for (int i = 0; i < 3; i++) nx[i] = x[i] + x[i + 4];
    x = nx;
    M7 FP{}, N{};
    for (int r = 0; r < 7; r++)
      for (int c = 0; c < 7; c++) FP[r * 7 + c] = P[r * 7 + c] + (r < 3 ? P[(r + 4) * 7 + c] : 0.0);
    for (int r = 0; r < 7; r++)
      for (int c = 0; c < 7; c++) N[r * 7 + c] = FP[r * 7 + c] + (c < 3 ? FP[r * 7 + c + 4] : 0.0) + Q[r * 7 + c];
    P = N;
  }
  static bool inv4(const double* m, double* o) {
    double inv[16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    double det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (det == 0) return false;
    for (int i = 0; i < 16; i++) o[i] = inv[i] / det;
    return true;
  }
  void kalman_update(const V4& z) {
    // H selects x[0..3]: y = z - x[:4]; S = P[:4,:4] + R; K = P[:, :4] S^-1; x += K y; P = (I-KH) P (I-KH)^T + K R K^T
    double S[16], SI[16], K[28];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) S[r * 4 + c] = P[r * 7 + c] + R[r * 4 + c];
    inv4(S, SI);
    for (int r = 0; r < 7; r++)
      for (int c = 0; c < 4; c++) { double s = 0; for (int k = 0; k < 4; k++) s += P[r * 7 + k] * SI[k * 4 + c]; K[r * 4 + c] = s; }
    double y[4];
    for (int i = 0; i < 4; i++) y[i] = z[i] - x[i];
    for (int r = 0; r < 7; r++) { double s = 0; for (int k = 0; k < 4; k++) s += K[r * 4 + k] * y[k]; x[r] += s; }
    M7 A{}, AP{}, N{};
    for (int r = 0; r < 7; r++) for (int c = 0; c < 7; c++) A[r * 7 + c] = (r == c ? 1.0 : 0.0) - (c < 4 ? K[r * 4 + c] : 0.0);
    for (int r = 0; r < 7; r++) for (int c = 0; c < 7; c++) { double s = 0; for (int k = 0; k < 7; k++) s += A[r * 7 + k] * P[k * 7 + c]; AP[r * 7 + c] = s; }
    double KR[28];
    for (int r = 0; r < 7; r++) for (int c = 0; c < 4; c++) { double s = 0; for (int k = 0; k < 4; k++) s += K[r * 4 + k] * R[k * 4 + c]; KR[r * 4 + c] = s; }
    for (int r = 0; r < 7; r++)
      for (int c = 0; c < 7; c++) {
        double s = 0;
        for (int k = 0; k < 7; k++) s += AP[r * 7 + k] * A[c * 7 + k];
        double t = 0;
        for (int k = 0; k < 4; k++) t += KR[r * 4 + k] * K[c * 4 + k];
        N[r * 7 + c] = s + t;
      }
    P = N;
  }
  void unfreeze() {
    if (!has_saved) return;
    vector<std::pair<bool, V4>> new_hist = hist;
    x = saved.x; P = saved.P; hist = saved.hist; observed = saved.observed;
    hist.pop_back();
    vector<int> idx;
    for (int i = 0; i < (int)new_hist.size(); i++) if (new_hist[i].first) idx.push_back(i);
    int i1 = idx[idx.size() - 2], i2 = idx.back();
    const V4 &b1 = new_hist[i1].second, &b2 = new_hist[i2].second;
    double w1 = std::sqrt(b1[2] * b1[3]), h1 = std::sqrt(b1[2] / b1[3]);
    double w2 = std::sqrt(b2[2] * b2[3]), h2 = std::sqrt(b2[2] / b2[3]);
    int gap = i2 - i1;
    double dx = (b2[0] - b1[0]) / gap, dy = (b2[1] - b1[1]) / gap, dw = (w2 - w1) / gap, dh = (h2 - h1) / gap;
    for (int i = 0; i < gap; i++) {
      double xx = b1[0] + (i + 1) * dx, yy = b1[1] + (i + 1) * dy, ww = w1 + (i + 1) * dw, hh = h1 + (i + 1) * dh;
      update(V4{xx, yy, ww * hh, ww / hh}, true);
      if (i != gap - 1) predict();
    }
  }
  void update(const V4& z, bool present) {
    hist.push_back({present, z});
    if (!present) {
      if (observed) { saved = {x, P, hist, observed}; has_saved = true; }  // freeze (after appending, like Python)
      observed = false;
      return;
    }
    if (!observed) unfreeze();
    observed = true;
    kalman_update(z);
  }
};

struct Track {
  KF kf;
  int time_since_update = 0, id, hits = 0, hit_streak = 0, age = 0;
  double conf, cls;
  Box5 last_obs{-1, -1, -1, -1, -1};
  std::map<int, Box5> obs;
  bool has_vel = false;
  double vel[2] = {0, 0};
  int delta_t;
  Track(const Box5& b, double c, int id_, int dt) : id(id_), conf(b[4]), cls(c), delta_t(dt) {
    for (int i = 0; i < 4; i++) kf.R[(2 + (i >= 2 ? i - 2 : 0)) * 4 + 2 + (i >= 2 ? i - 2 : 0)] = kf.R[0];  // no-op placeholder
    kf.R[2 * 4 + 2] *= 10.; kf.R[3 * 4 + 3] *= 10.;
    for (int r = 4; r < 7; r++) for (int c = 4; c < 7; c++) kf.P[r * 7 + c] *= 1000.;
    for (double& p : kf.P) p *= 10.;
    kf.Q[6 * 7 + 6] *= 0.01;
    for (int r = 4; r < 7; r++) for (int c = 4; c < 7; c++) kf.Q[r * 7 + c] *= 0.01;
    V4 z = bbox_to_z(b);
    for (int i = 0; i < 4; i++) kf.x[i] = z[i];
  }
  static double sum5(const Box5& b) { return b[0] + b[1] + b[2] + b[3] + b[4]; }
  void update(const Box5* b, double c) {
    if (b) {
      conf = (*b)[4]; cls = c;
      if (sum5(last_obs) >= 0) {
        const Box5* prev = nullptr;
        for (int i = 0; i < delta_t; i++) {
          int dt = delta_t - i;
          auto it = obs.find(age - dt);
          if (it != obs.end()) { prev = &it->second; break; }
        }
        if (!prev) prev = &last_obs;
        double cx1 = ((*prev)[0] + (*prev)[2]) / 2.0, cy1 = ((*prev)[1] + (*prev)[3]) / 2.0;
        double cx2 = ((*b)[0] + (*b)[2]) / 2.0, cy2 = ((*b)[1] + (*b)[3]) / 2.0;
        double n = std::sqrt((cy2 - cy1) * (cy2 - cy1) + (cx2 - cx1) * (cx2 - cx1)) + 1e-6;
        vel[0] = (cy2 - cy1) / n; vel[1] = (cx2 - cx1) / n; has_vel = true;
      }
      last_obs = *b;
      obs[age] = *b;
      time_since_update = 0; hits++; hit_streak++;
      kf.update(bbox_to_z(*b), true);
    } else {
      kf.update(V4{0, 0, 0, 0}, false);
    }
  }
  std::array<double, 4> predict() {
    if (kf.x[6] + kf.x[2] <= 0) kf.x[6] *= 0.0;
    kf.predict();
    age++;
    if (time_since_update > 0) hit_streak = 0;
    time_since_update++;
    return x_to_bbox(kf.x);
  }
  Box5 k_previous_obs(int k) const {
    if (obs.empty()) return {-1, -1, -1, -1, -1};
    for (int i = 0; i < k; i++) {
      auto it = obs.find(age - (k - i));
      if (it != obs.end()) return it->second;
    }
    return obs.rbegin()->second;
  }
};

struct Row { double v[6]; };  // x1 y1 x2 y2 conf cls
static double iou_d(const double* a, const double* b) {
  double xx1 = std::max(a[0], b[0]), yy1 = std::max(a[1], b[1]), xx2 = std::min(a[2], b[2]), yy2 = std::min(a[3], b[3]);
  double wh = std::max(0., xx2 - xx1) * std::max(0., yy2 - yy1);
  return wh / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - wh);
}

struct OCSort {
  double det_thresh, iou_threshold, inertia = 0.2;
  int max_age, min_hits = 3, delta_t = 3, frame_count = 0, count = 0;
  vector<Track> trackers;
  OCSort(double dt, double iou, int ma) : det_thresh(dt), iou_threshold(iou), max_age(ma) {}

  struct Out { double box[4]; int id; double cls, conf; };
  vector<Out> update(const vector<Det>& in) {
    frame_count++;
    vector<Row> dets;
    for (const Det& d : in)
      if ((float)d.conf > (float)det_thresh) dets.push_back({{d.x1, d.y1, d.x2, d.y2, d.conf, d.cls}});  // float32 compare like NumPy
    // predict
    vector<std::array<double, 5>> trks;
    vector<int> to_del;
    for (size_t t = 0; t < trackers.size(); t++) {
      auto p = trackers[t].predict();
      trks.push_back({p[0], p[1], p[2], p[3], 0});
      if (std::isnan(p[0]) || std::isnan(p[1]) || std::isnan(p[2]) || std::isnan(p[3])) to_del.push_back((int)t);
    }
    for (auto it = to_del.rbegin(); it != to_del.rend(); ++it) { trks.erase(trks.begin() + *it); trackers.erase(trackers.begin() + *it); }
    int T = (int)trackers.size(), D = (int)dets.size();
    vector<Box5> last_boxes(T), kobs(T);
    vector<std::array<double, 2>> vel(T);
    for (int t = 0; t < T; t++) {
      last_boxes[t] = trackers[t].last_obs;
      kobs[t] = trackers[t].k_previous_obs(delta_t);
      vel[t] = trackers[t].has_vel ? std::array<double, 2>{trackers[t].vel[0], trackers[t].vel[1]} : std::array<double, 2>{0, 0};
    }
    // first round (associate)
    vector<std::pair<int, int>> matches;
    vector<int> um_d, um_t;
    if (T == 0) {
      for (int d = 0; d < D; d++) um_d.push_back(d);
    } else {
      vector<double> iou(D * T), cost(D * T);
      vector<std::pair<int, int>> mi;
      for (int d = 0; d < D; d++)
        for (int t = 0; t < T; t++) {
          iou[d * T + t] = iou_d(dets[d].v, trks[t].data());
          double cx1 = (dets[d].v[0] + dets[d].v[2]) / 2.0, cy1 = (dets[d].v[1] + dets[d].v[3]) / 2.0;
          double cx2 = (kobs[t][0] + kobs[t][2]) / 2.0, cy2 = (kobs[t][1] + kobs[t][3]) / 2.0;
          double dx = cx1 - cx2, dy = cy1 - cy2, n = std::sqrt(dx * dx + dy * dy) + 1e-6;
          dx /= n; dy /= n;
          double c = std::min(1.0, std::max(-1.0, vel[t][1] * dx + vel[t][0] * dy));
          double ang = (M_PI / 2.0 - std::fabs(std::acos(c))) / M_PI;
          double valid = kobs[t][4] < 0 ? 0.0 : 1.0;
          // the fork scales the direction cost by detections[:, -1], which is the class column (see association.py)
          cost[d * T + t] = -(iou[d * T + t] + valid * ang * inertia * dets[d].v[5]);
        }
      if (D > 0) {
        vector<int> rs(D, 0), cs(T, 0);
        for (int d = 0; d < D; d++) for (int t = 0; t < T; t++) if (iou[d * T + t] > iou_threshold) { rs[d]++; cs[t]++; }
        int rmax = *std::max_element(rs.begin(), rs.end()), cmax = *std::max_element(cs.begin(), cs.end());
        if (rmax == 1 && cmax == 1) {
          for (int d = 0; d < D; d++) for (int t = 0; t < T; t++) if (iou[d * T + t] > iou_threshold) mi.push_back({d, t});
        } else {
          mi = lsa(D, T, cost);
        }
      }
      vector<char> md(D, 0), mt(T, 0);
      for (auto& m : mi) { md[m.first] = 1; mt[m.second] = 1; }
      for (int d = 0; d < D; d++) if (!md[d]) um_d.push_back(d);
      for (int t = 0; t < T; t++) if (!mt[t]) um_t.push_back(t);
      for (auto& m : mi) {
        if (iou[m.first * T + m.second] < iou_threshold) { um_d.push_back(m.first); um_t.push_back(m.second); }
        else matches.push_back(m);
      }
    }
    for (auto& m : matches) { Box5 b{dets[m.first].v[0], dets[m.first].v[1], dets[m.first].v[2], dets[m.first].v[3], dets[m.first].v[4]};
                              trackers[m.second].update(&b, dets[m.first].v[5]); }
    // second round (OCR) on last observations
    if (!um_d.empty() && !um_t.empty()) {
      int nd = (int)um_d.size(), nt = (int)um_t.size();
      vector<double> il(nd * nt), neg(nd * nt);
      double mx = -INFINITY;
      for (int a = 0; a < nd; a++)
        for (int b = 0; b < nt; b++) {
          il[a * nt + b] = iou_d(dets[um_d[a]].v, last_boxes[um_t[b]].data());
          neg[a * nt + b] = -il[a * nt + b];
          mx = std::max(mx, il[a * nt + b]);
        }
      if (mx > iou_threshold) {
        vector<int> rm_d, rm_t;
        for (auto& m : lsa(nd, nt, neg)) {
          if (il[m.first * nt + m.second] < iou_threshold) continue;
          int di = um_d[m.first], ti = um_t[m.second];
          Box5 b{dets[di].v[0], dets[di].v[1], dets[di].v[2], dets[di].v[3], dets[di].v[4]};
          trackers[ti].update(&b, dets[di].v[5]);
          rm_d.push_back(di); rm_t.push_back(ti);
        }
        auto setdiff = [](vector<int> a, const vector<int>& r) {  // np.setdiff1d: sorted unique
          std::sort(a.begin(), a.end());
          a.erase(std::unique(a.begin(), a.end()), a.end());
          vector<int> o;
          for (int x : a) if (std::find(r.begin(), r.end(), x) == r.end()) o.push_back(x);
          return o;
        };
        um_d = setdiff(um_d, rm_d);
        um_t = setdiff(um_t, rm_t);
      }
    }
    for (int t : um_t) trackers[t].update(nullptr, 0);
    for (int d : um_d) {
      Box5 b{dets[d].v[0], dets[d].v[1], dets[d].v[2], dets[d].v[3], dets[d].v[4]};
      trackers.emplace_back(b, dets[d].v[5], count++, delta_t);
    }
    vector<Out> ret;
    for (int i = (int)trackers.size() - 1; i >= 0; i--) {
      Track& trk = trackers[i];
      std::array<double, 4> d;
      if (Track::sum5(trk.last_obs) < 0) d = x_to_bbox(trk.kf.x);
      else d = {trk.last_obs[0], trk.last_obs[1], trk.last_obs[2], trk.last_obs[3]};
      if (trk.time_since_update < 1 && (trk.hit_streak >= min_hits || frame_count <= min_hits))
        ret.push_back({{d[0], d[1], d[2], d[3]}, trk.id + 1, trk.cls, trk.conf});
      if (trk.time_since_update > max_age) trackers.erase(trackers.begin() + i);
    }
    return ret;
  }
};

// ----------------------------------------------------------------------------------------------- main
static vector<int> parse_ints(const char* s) {
  vector<int> v;
  std::stringstream ss(s);
  string t;
  while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(atoi(t.c_str()));
  return v;
}
int main(int argc, char** argv) {
  string tag, frames, outputs, meta_p, dump, dump_tensor;
  int size = 640, n = 300, warmup = 5;
  float conf = 0.5f, iou = 0.5f;
  vector<int> classes;
  for (int i = 1; i < argc; i++) {
    string a = argv[i];
    auto nx = [&]() { return string(argv[++i]); };
    if (a == "--tag") tag = nx(); else if (a == "--frames") frames = nx(); else if (a == "--outputs") outputs = nx();
    else if (a == "--meta") meta_p = nx(); else if (a == "--size") size = atoi(nx().c_str()); else if (a == "--n") n = atoi(nx().c_str());
    else if (a == "--conf") conf = (float)atof(nx().c_str()); else if (a == "--iou") iou = (float)atof(nx().c_str());
    else if (a == "--classes") classes = parse_ints(nx().c_str()); else if (a == "--dump") dump = nx();
    else if (a == "--dump-tensor") dump_tensor = nx(); else if (a == "--warmup") warmup = atoi(nx().c_str());
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  Meta meta = load_meta(meta_p);
  vector<string> jpgs = list_dir(frames, "frame_", ".jpg");
  std::sort(jpgs.begin(), jpgs.end());
  vector<string> res = list_dir(outputs, "Result_", "");
  std::sort(res.begin(), res.end(), [](const string& a, const string& b) { return atoi(a.c_str() + 7) < atoi(b.c_str() + 7); });
  int N = std::min({(int)jpgs.size(), (int)res.size(), n});
  Letterbox lb(size);
  vector<float> tensor((size_t)size * size * 3);
  OCSort tracker(0.45, 0.2, 30);
  vector<double> tr, tp, tq, tt;
  double nd = 0, nt = 0;
  FILE* fd = nullptr; FILE* ft = nullptr;
  if (!dump.empty()) { fd = fopen((dump + "_det.txt").c_str(), "w"); ft = fopen((dump + "_trk.txt").c_str(), "w"); }
  vector<unsigned char> jbuf;
  Image img;
  vector<vector<float>> raws(meta.names.size());
  for (int i = 0; i < N; i++) {
    read_file(frames + "/" + jpgs[i], jbuf);
    double t0 = now_s();
    decode_jpeg(jbuf, img);
    double t1 = now_s();
    LB l = lb.run(img, tensor.data());
    double t2 = now_s();
    if (i == 0 && !dump_tensor.empty()) { FILE* f = fopen(dump_tensor.c_str(), "wb"); fwrite(tensor.data(), 4, tensor.size(), f); fclose(f); }
    for (size_t k = 0; k < meta.names.size(); k++) {  // file read outside the timed post, like the Python bench
      auto& s = meta.hwc[k];
      raws[k].resize((size_t)s[0] * s[1] * s[2]);
      FILE* f = fopen((outputs + "/" + res[i] + "/" + meta.names[k] + ".raw").c_str(), "rb");
      if (!f || fread(raws[k].data(), 4, raws[k].size(), f) != raws[k].size()) { fprintf(stderr, "bad output %s\n", res[i].c_str()); return 1; }
      fclose(f);
    }
    double t3 = now_s();
    vector<Det> cand;
    for (size_t k = 0; k < meta.names.size(); k++)
      decode_head(raws[k].data(), meta.hwc[k][0], meta.hwc[k][1], meta.hwc[k][2], meta.anchors[k], meta.strides[k], meta.na, meta.no,
                  conf, !meta.sigmoid_in_graph, cand);
    vector<Det> dets = nms(cand, iou, 1000);
    if (!classes.empty()) {
      vector<Det> f;
      for (auto& d : dets) if (std::find(classes.begin(), classes.end(), (int)d.cls) != classes.end()) f.push_back(d);
      dets.swap(f);
    }
    for (auto& d : dets) {  // scale_boxes_back
      d.x1 = std::min(std::max((d.x1 - l.pad_w) / l.ratio, 0.f), (float)l.orig_w);
      d.x2 = std::min(std::max((d.x2 - l.pad_w) / l.ratio, 0.f), (float)l.orig_w);
      d.y1 = std::min(std::max((d.y1 - l.pad_h) / l.ratio, 0.f), (float)l.orig_h);
      d.y2 = std::min(std::max((d.y2 - l.pad_h) / l.ratio, 0.f), (float)l.orig_h);
    }
    double t4 = now_s();
    vector<Det> td = dets;
    for (auto& d : td) d.cls = 0;  // as the Python pipeline: class column passed as 0.0 to OC-SORT
    auto trks = tracker.update(td);
    double t5 = now_s();
    if (i >= warmup) { tr.push_back(t1 - t0); tp.push_back(t2 - t1); tq.push_back(t4 - t3); tt.push_back(t5 - t4); nd += dets.size(); nt += trks.size(); }
    if (fd) {
      for (auto& d : dets) fprintf(fd, "%d,-1,%.3f,%.3f,%.3f,%.3f,%.6f,1,1\n", i + 1, d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1, d.conf);
      for (auto& o : trks)
        fprintf(ft, "%d,%d,%.3f,%.3f,%.3f,%.3f,%.6f,1,1\n", i + 1, o.id, o.box[0], o.box[1], std::max(0.0, o.box[2] - o.box[0]),
                std::max(0.0, o.box[3] - o.box[1]), o.conf);
    }
  }
  if (fd) { fclose(fd); fclose(ft); }
  auto stat = [](vector<double> v) {
    char b[96];
    if (v.empty()) return string("nan");
    double m = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    std::sort(v.begin(), v.end());
    double p50 = v[v.size() / 2], p95 = v[std::min(v.size() - 1, (size_t)(v.size() * 0.95))];
    snprintf(b, sizeof b, "%.3f/%.3f/%.3f", m * 1e3, p50 * 1e3, p95 * 1e3);
    return string(b);
  };
  rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  int m = std::max(N - warmup, 1);
  printf("BENCH %s n=%d read_ms=%s pre_ms=%s post_ms=%s track_ms=%s dets_per_frame=%.1f tracks_per_frame=%.1f maxrss_mb=%ld\n",
         tag.c_str(), m, stat(tr).c_str(), stat(tp).c_str(), stat(tq).c_str(), stat(tt).c_str(), nd / m, nt / m, ru.ru_maxrss / 1024);
  return 0;
}

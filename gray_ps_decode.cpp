/**
 * gray_ps_decode.cpp
 * ------------------------------------------------------------------
 * 格雷码（Gray Code）+ 正弦相移（Phase Shifting）结构光
 *   1) 生成投影图案：N 位格雷码条纹（含反相图）+ M 步正弦相移条纹
 *   2) 解码：格雷码用【全局阈值】二值化 -> 格雷码转二进制 -> 条纹序号
 *            正弦图用 N 步相移最小二乘解包裹相位 -> 相位主值 [0,2pi)
 *            以格雷码序号定级次 k，合成绝对相位 / 绝对投影坐标 x
 *   3) 无实拍图时自动做仿真拍摄（离焦+渐晕+环境光+噪声），
 *      与真值比对，输出精度指标，用于验证解码链路是否正确
 *
 * 关键约定：
 *   - 格雷码第 0 张图为最高位（MSB），条纹序号 = 投影列 / 条纹宽
 *   - 一个正弦周期 = stripes_per_period 个格雷码条纹（默认 2），
 *     所以相位级次 k = 条纹序号 / 2，绝对坐标 x = (k + 相位主值/2pi) * 周期
 *   - 格雷码与相位失配的点（多出现在条纹跳变边界）会被判为无效点并剔除
 *
 * 依赖：仅 OpenCV 4.x（core / imgproc / imgcodecs）
 *
 * 用法：
 *   str_light_gray_ps                    默认：生成图案 + 仿真拍摄 + 解码 + 精度评价
 *   str_light_gray_ps --bits 8 --proj 1280x800 --out patterns
 *   str_light_gray_ps --in capture       解码已有实拍图（capture/gray_00.bmp, ps_00.bmp ...）
 *   str_light_gray_ps --thr fixed --fixed-thr 120   格雷码改用全局固定阈值
 *   str_light_gray_ps --thr inverse      用正反图归一化后全局阈值（抗光照最稳）
 * ------------------------------------------------------------------
 */

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const double kPi = 3.14159265358979323846;

// ==================================================================
// 0. 全局配置
// ==================================================================
struct AppConfig
{
    int proj_w = 1280;   // 投影仪宽度（像素）
    int proj_h = 800;    // 投影仪高度（像素）
    int gray_bits = 8;   // 格雷码位数：2^8 = 256 条条纹
    int phase_steps = 4; // 正弦相移步数（>=3）
    int stripes_per_period = 2; // 一个正弦周期覆盖的格雷码条纹数（标准配置=2）

    int cam_w = 1200;    // 仿真相机宽度
    int cam_h = 800;     // 仿真相机高度

    std::string out_dir = "patterns"; // 投影图案输出目录
    std::string res_dir = "result";   // 解码结果输出目录
    std::string in_dir = "";          // 实拍图输入目录（空=用仿真）

    // 格雷码二值化模式：0=全局 Otsu 1=全局固定阈值 2=正反图归一化后全局阈值
    int thr_mode = 0;
    double fixed_thr = 127.0;

    double stripeWidth() const { return static_cast<double>(proj_w) / static_cast<double>(1 << gray_bits); }
    double period() const { return stripeWidth() * stripes_per_period; }
    int codeCount() const { return 1 << gray_bits; }
};

// ==================================================================
// 1. 格雷码基础运算
// ==================================================================
static int bin2gray(int bin) { return bin ^ (bin >> 1); }

// 格雷码 -> 二进制（前缀异或）
static int gray2bin(int gray)
{
    int bin = 0;
    for (; gray != 0; gray >>= 1) bin ^= gray;
    return bin;
}

// 3 抽头中值，用于去掉条纹边界处的单像素误判（不改动真实的码字台阶）
static void medianIndex3(cv::Mat& index)
{
    const cv::Mat src = index.clone();
    for (int v = 0; v < src.rows; ++v)
    {
        const int* s = src.ptr<int>(v);
        int* d = index.ptr<int>(v);
        for (int u = 0; u < src.cols; ++u)
        {
            const int a = (u > 0) ? s[u - 1] : s[u];
            const int b = s[u];
            const int c = (u + 1 < src.cols) ? s[u + 1] : s[u];
            d[u] = std::max(std::min(a, b), std::min(std::max(a, b), c));
        }
    }
}

// ==================================================================
// 2. 投影图案生成
// ==================================================================
// 生成 gray_bits 张格雷码条纹图；第 0 张对应最高位（MSB 先投）
static std::vector<cv::Mat> generateGrayPatterns(const AppConfig& cfg)
{
    const int n_codes = cfg.codeCount();
    const double s = cfg.stripeWidth();

    // 每一列属于第几号格雷码（列中心归属）
    std::vector<int> code_of_col(cfg.proj_w);
    for (int x = 0; x < cfg.proj_w; ++x)
    {
        int idx = static_cast<int>(std::floor(x / s));
        idx = std::max(0, std::min(n_codes - 1, idx));
        code_of_col[x] = bin2gray(idx);
    }

    std::vector<cv::Mat> pats;
    pats.reserve(cfg.gray_bits);
    for (int p = 0; p < cfg.gray_bits; ++p)
    {
        const int bit = cfg.gray_bits - 1 - p; // 先投 MSB
        cv::Mat pat(cfg.proj_h, cfg.proj_w, CV_8UC1, cv::Scalar(0));
        for (int x = 0; x < cfg.proj_w; ++x)
            pat.col(x).setTo(((code_of_col[x] >> bit) & 1) ? 255 : 0);
        pats.push_back(pat);
    }
    return pats;
}

// 生成 phase_steps 张正弦相移图：I_n(x) = 127.5 + 127.5 * cos(2*pi*x/T - 2*pi*n/N)
static std::vector<cv::Mat> generatePhasePatterns(const AppConfig& cfg)
{
    const double T = cfg.period();
    const int N = cfg.phase_steps;

    std::vector<cv::Mat> pats;
    pats.reserve(N);
    for (int n = 0; n < N; ++n)
    {
        const double delta = 2.0 * kPi * n / N;
        cv::Mat pat(cfg.proj_h, cfg.proj_w, CV_8UC1, cv::Scalar(0));
        for (int x = 0; x < cfg.proj_w; ++x)
        {
            double v = 127.5 + 127.5 * std::cos(2.0 * kPi * x / T - delta);
            int iv = static_cast<int>(std::lround(v));
            iv = std::max(0, std::min(255, iv));
            pat.col(x).setTo(static_cast<uchar>(iv));
        }
        pats.push_back(pat);
    }
    return pats;
}

// 反相图：255 - I，用于 (I-Iinv)/(I+Iinv) 归一化二值化
static std::vector<cv::Mat> makeInversePatterns(const std::vector<cv::Mat>& pats)
{
    std::vector<cv::Mat> inv;
    inv.reserve(pats.size());
    for (const auto& p : pats)
    {
        cv::Mat i;
        cv::subtract(cv::Scalar::all(255), p, i);
        inv.push_back(i);
    }
    return inv;
}

static void saveSeries(const std::string& dir, const std::string& prefix,
                       const std::vector<cv::Mat>& imgs, const std::string& ext)
{
    fs::create_directories(dir);
    for (size_t i = 0; i < imgs.size(); ++i)
    {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%s_%02d%s", dir.c_str(), prefix.c_str(),
                      static_cast<int>(i), ext.c_str());
        cv::imwrite(name, imgs[i]);
    }
}

// ==================================================================
// 3. 仿真拍摄（无实拍图时用于自验证）
// ==================================================================
struct CaptureSim
{
    // 相机列 u -> 投影仪列 x 的真值映射（含轻微非线性的投影/镜头畸变）
    static double mapX(double u, const AppConfig& cfg)
    {
        const double r = u / static_cast<double>(cfg.cam_w);
        return (cfg.proj_w - 1) * (0.94 * r + 0.06 * r * r);
    }

    // 按映射关系对投影图做亚像素重采样
    static cv::Mat sample(const cv::Mat& proj, const AppConfig& cfg)
    {
        cv::Mat cam(cfg.cam_h, cfg.cam_w, CV_8UC1);
        const int max_x = proj.cols - 2;

        for (int v = 0; v < cfg.cam_h; ++v)
        {
            int py = static_cast<int>(static_cast<double>(v) * proj.rows / cfg.cam_h);
            py = std::min(py, proj.rows - 1);
            const uchar* prow = proj.ptr<uchar>(py);
            uchar* row = cam.ptr<uchar>(v);

            for (int u = 0; u < cfg.cam_w; ++u)
            {
                double x = mapX(u + 0.5, cfg);
                x = std::max(0.0, std::min(static_cast<double>(max_x), x));
                int x0 = static_cast<int>(x);
                double a = x - x0;
                double val = prow[x0] * (1.0 - a) + prow[x0 + 1] * a;
                row[u] = static_cast<uchar>(std::lround(val));
            }
        }
        return cam;
    }

    // 成像环节：渐晕 + 离焦模糊 + 环境光 + 噪声
    static cv::Mat imaging(const cv::Mat& cam, const AppConfig& cfg)
    {
        cv::Mat f;
        cam.convertTo(f, CV_32F);

        for (int v = 0; v < f.rows; ++v)
        {
            float* p = f.ptr<float>(v);
            const double dv = (v + 0.5) / cfg.cam_h - 0.5;
            for (int u = 0; u < f.cols; ++u)
            {
                const double du = (u + 0.5) / cfg.cam_w - 0.5;
                const double r2 = du * du + dv * dv;
                p[u] = static_cast<float>(p[u] * (1.0 - 0.35 * r2));
            }
        }

        cv::GaussianBlur(f, f, cv::Size(3, 3), 1.1); // 离焦

        cv::Mat noise(f.size(), CV_32F);
        cv::randn(noise, 0.0, 2.5);                  // 传感器噪声
        f = f * 0.95 + 6.0 + noise;                  // 曝光 + 环境光

        cv::Mat out8;
        f.convertTo(out8, CV_8U);                    // 自动饱和截断到 [0,255]
        return out8;
    }
};

// ==================================================================
// 4. 解码：格雷码（全局阈值）
// ==================================================================
struct GrayResult
{
    cv::Mat index;                  // CV_32S，每像素的格雷码序号（0 ~ 2^bits-1）
    std::vector<double> thresholds; // 每张图实际使用的全局阈值
};

static GrayResult decodeGrayCode(const std::vector<cv::Mat>& gray_imgs,
                                 const std::vector<cv::Mat>& inv_imgs,
                                 const AppConfig& cfg)
{
    GrayResult res;
    const int bits = cfg.gray_bits;
    CV_Assert(static_cast<int>(gray_imgs.size()) >= bits);

    res.index = cv::Mat::zeros(gray_imgs[0].size(), CV_32S);
    res.thresholds.reserve(bits);

    for (int p = 0; p < bits; ++p)
    {
        cv::Mat mask; // 255 = 该位为 1（白），0 = 该位为 0（黑）
        double thr = 0.0;

        if (cfg.thr_mode == 2 && static_cast<int>(inv_imgs.size()) >= bits)
        {
            // 正反图归一化 I' = (I - Iinv) / (I + Iinv)，整幅图仍用同一个阈值 0
            cv::Mat a, b;
            gray_imgs[p].convertTo(a, CV_32F);
            inv_imgs[p].convertTo(b, CV_32F);
            cv::Mat norm = (a - b) / (a + b + 1.0f);
            cv::compare(norm, 0.0, mask, cv::CMP_GT); // 输出必为 CV_8U，>0 即该位为 1
            thr = 0.0;
        }
        else if (cfg.thr_mode == 1)
        {
            // 全局固定阈值
            thr = cfg.fixed_thr;
            cv::threshold(gray_imgs[p], mask, thr, 255, cv::THRESH_BINARY);
        }
        else
        {
            // 全局 Otsu 阈值（整幅图只算一个阈值，最常用的“全局阈值”做法）
            thr = cv::threshold(gray_imgs[p], mask, 0, 255,
                                cv::THRESH_BINARY | cv::THRESH_OTSU);
            thr = std::floor(thr); // Otsu 返回的是浮点分界值
        }
        res.thresholds.push_back(thr);

        // 累加格雷码字：第 p 张图对应第 (bits-1-p) 位
        const int shift = bits - 1 - p;
        for (int v = 0; v < res.index.rows; ++v)
        {
            const uchar* m = mask.ptr<uchar>(v);
            int* idx = res.index.ptr<int>(v);
            for (int u = 0; u < res.index.cols; ++u)
                if (m[u]) idx[u] |= (1 << shift);
        }
    }

    // 格雷码 -> 二进制序号
    for (int v = 0; v < res.index.rows; ++v)
    {
        int* idx = res.index.ptr<int>(v);
        for (int u = 0; u < res.index.cols; ++u)
            idx[u] = gray2bin(idx[u]);
    }
    return res;
}

// ==================================================================
// 5. 解码：正弦相移（N 步最小二乘）
// ==================================================================
// phi = atan2( sum I_n*sin(2*pi*n/N), sum I_n*cos(2*pi*n/N) )，映射到 [0, 2pi)
static cv::Mat decodeWrappedPhase(const std::vector<cv::Mat>& ps, int steps, cv::Mat& modulation)
{
    CV_Assert(static_cast<int>(ps.size()) >= steps);

    cv::Mat num = cv::Mat::zeros(ps[0].size(), CV_32F);
    cv::Mat den = cv::Mat::zeros(ps[0].size(), CV_32F);

    for (int n = 0; n < steps; ++n)
    {
        const double d = 2.0 * kPi * n / steps;
        cv::Mat f;
        ps[n].convertTo(f, CV_32F);
        num += f * std::sin(d);
        den += f * std::cos(d);
    }

    cv::Mat phi(num.size(), CV_32F);
    for (int v = 0; v < phi.rows; ++v)
    {
        const float* pn = num.ptr<float>(v);
        const float* pd = den.ptr<float>(v);
        float* pp = phi.ptr<float>(v);
        for (int u = 0; u < phi.cols; ++u)
        {
            double p = std::atan2(static_cast<double>(pn[u]), static_cast<double>(pd[u]));
            if (p < 0) p += 2.0 * kPi;
            pp[u] = static_cast<float>(p);
        }
    }

    // 调制度 B ≈ 2/N * sqrt(num^2 + den^2)，用于剔除低信噪比像素
    cv::magnitude(num, den, modulation);
    modulation *= (2.0 / steps);
    return phi;
}

// ==================================================================
// 6. 绝对相位 / 绝对投影坐标（格雷码定级次 + 相位主值细化）
// ==================================================================
static cv::Mat decodeAbsoluteX(const cv::Mat& index, const cv::Mat& phi, const cv::Mat& mod,
                               const AppConfig& cfg, cv::Mat& valid, int* inconsistent)
{
    const double T = cfg.period();
    const double s = cfg.stripeWidth();
    const int n_periods = 1 << (cfg.gray_bits - 1);

    double mod_max = 0.0;
    cv::minMaxLoc(mod, nullptr, &mod_max);
    const double mod_thr = 0.10 * mod_max;

    cv::Mat x(index.size(), CV_32F, cv::Scalar(0));
    valid = cv::Mat::zeros(index.size(), CV_8U);
    int bad = 0;

    for (int v = 0; v < x.rows; ++v)
    {
        const int* pi = index.ptr<int>(v);
        const float* pp = phi.ptr<float>(v);
        const float* pm = mod.ptr<float>(v);
        float* px = x.ptr<float>(v);
        uchar* pv = valid.ptr<uchar>(v);

        for (int u = 0; u < x.cols; ++u)
        {
            int k = pi[u] / cfg.stripes_per_period;   // 相位级次
            if (k < 0 || k >= n_periods) k = std::max(0, std::min(n_periods - 1, k));

            const double w = pp[u] / (2.0 * kPi);     // 周期内小数部分 [0,1)
            const double xf = (k + w) * T;
            px[u] = static_cast<float>(xf);

            // 一致性检查：相位细化结果相对粗定位（条纹中心）偏差不应超过半个条纹宽，
            // 超出则说明该处格雷码/相位失配（多出现在条纹跳变边界），判为无效点
            const double coarse = (pi[u] + 0.5) * s;
            const bool consistent = std::fabs(xf - coarse) < 0.8 * s;

            if (consistent && pm[u] > mod_thr)
                pv[u] = 255;
            else if (pm[u] > mod_thr && !consistent)
                ++bad;
        }
    }
    if (inconsistent) *inconsistent = bad;
    return x;
}

// ==================================================================
// 7. 精度评价
// ==================================================================
struct EvalStats
{
    int n = 0;
    double mean = 0, rmse = 0, p95 = 0, p99 = 0, maximum = 0;
    double rmse_trim = 0;                // 剔除粗差（>3px）后的 RMSE
    double ratio_1px = 0, ratio_3px = 0; // 误差 >1px / >3px 的占比（%）
};

static EvalStats evaluate(const cv::Mat& est, const cv::Mat& gt, const cv::Mat& valid, const cv::Rect& roi)
{
    std::vector<float> errs;
    errs.reserve(static_cast<size_t>(roi.area()));

    for (int v = roi.y; v < roi.y + roi.height; ++v)
    {
        const float* pe = est.ptr<float>(v);
        const float* pg = gt.ptr<float>(v);
        const uchar* pv = valid.ptr<uchar>(v);
        for (int u = roi.x; u < roi.x + roi.width; ++u)
        {
            if (!pv[u]) continue; // 只统计有效像素
            errs.push_back(static_cast<float>(std::fabs(static_cast<double>(pe[u]) - static_cast<double>(pg[u]))));
        }
    }

    EvalStats s;
    s.n = static_cast<int>(errs.size());
    if (s.n == 0) return s;

    std::sort(errs.begin(), errs.end());
    const size_t last = errs.size() - 1;

    double sum = 0, sum2 = 0, sum_trim = 0, sum2_trim = 0;
    int over1 = 0, over3 = 0, n_trim = 0;
    for (float e : errs)
    {
        sum += e;
        sum2 += static_cast<double>(e) * e;
        if (e > 1.0f) ++over1;
        if (e > 3.0f) ++over3;
        else { sum_trim += e; sum2_trim += static_cast<double>(e) * e; ++n_trim; }
    }

    s.mean = sum / s.n;
    s.rmse = std::sqrt(sum2 / s.n);
    s.maximum = errs[last];
    s.p95 = errs[static_cast<size_t>(std::llround(0.95 * last))];
    s.p99 = errs[static_cast<size_t>(std::llround(0.99 * last))];
    s.ratio_1px = 100.0 * over1 / s.n;
    s.ratio_3px = 100.0 * over3 / s.n;
    s.rmse_trim = (n_trim > 0) ? std::sqrt(sum2_trim / n_trim) : 0.0;
    return s;
}

// ==================================================================
// 8. 可视化 / 落盘工具
// ==================================================================
static cv::Mat normalizeTo8U(const cv::Mat& src)
{
    cv::Mat out;
    double lo = 0, hi = 0;
    cv::minMaxLoc(src, &lo, &hi);
    if (hi - lo < 1e-9) return cv::Mat(src.size(), CV_8U, cv::Scalar(0));
    src.convertTo(out, CV_8U, 255.0 / (hi - lo), -lo * 255.0 / (hi - lo));
    return out;
}

static cv::Mat colorize(const cv::Mat& src8u)
{
    cv::Mat c;
    cv::applyColorMap(src8u, c, cv::COLORMAP_JET);
    return c;
}

static bool loadSeries(const std::string& dir, const std::string& prefix,
                       int expect, std::vector<cv::Mat>& out, bool quiet = false)
{
    out.clear();
    const char* exts[] = { ".bmp", ".png", ".tif", ".tiff", ".jpg" };
    for (int i = 0; i < expect; ++i)
    {
        cv::Mat m;
        char name[512];
        for (const char* e : exts)
        {
            std::snprintf(name, sizeof(name), "%s/%s_%02d%s", dir.c_str(), prefix.c_str(), i, e);
            if (!fs::exists(name)) continue;
            m = cv::imread(name, cv::IMREAD_GRAYSCALE);
            if (!m.empty()) break;
        }
        if (m.empty())
        {
            if (!quiet)
                std::cout << "[警告] 缺少文件：" << dir << "/" << prefix << "_"
                          << std::setw(2) << std::setfill('0') << i << ".(bmp|png|tif)" << std::endl;
            out.clear();
            return false;
        }
        out.push_back(m);
    }
    return true;
}

static void printUsage()
{
    std::cout <<
        "用法: str_light_gray_ps [选项]\n"
        "  --proj WxH        投影仪分辨率，默认 1280x800\n"
        "  --bits N          格雷码位数，默认 8\n"
        "  --steps N         正弦相移步数，默认 4\n"
        "  --out DIR         投影图案输出目录，默认 patterns\n"
        "  --in  DIR         实拍图目录（gray_00.bmp / ps_00.bmp ...），给了就不再仿真\n"
        "  --thr MODE        格雷码全局阈值：otsu(默认) | fixed | inverse\n"
        "  --fixed-thr V     --thr fixed 时使用的全局阈值，默认 127\n"
        "  --help            显示本帮助\n";
}

// ==================================================================
// 9. 主流程
// ==================================================================
int main(int argc, char** argv)
{
    AppConfig cfg;

    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };

        if (a == "--proj")
        {
            const std::string v = next();
            const size_t pos = v.find('x');
            if (pos != std::string::npos)
            {
                int w = std::atoi(v.substr(0, pos).c_str());
                int h = std::atoi(v.substr(pos + 1).c_str());
                if (w > 0 && h > 0) { cfg.proj_w = w; cfg.proj_h = h; }
            }
        }
        else if (a == "--bits") cfg.gray_bits = std::atoi(next().c_str());
        else if (a == "--steps") cfg.phase_steps = std::atoi(next().c_str());
        else if (a == "--out") cfg.out_dir = next();
        else if (a == "--in") cfg.in_dir = next();
        else if (a == "--fixed-thr") cfg.fixed_thr = std::atof(next().c_str());
        else if (a == "--thr")
        {
            const std::string m = next();
            cfg.thr_mode = (m == "fixed") ? 1 : ((m == "inverse") ? 2 : 0);
        }
        else if (a == "--help" || a == "-h") { printUsage(); return 0; }
        else std::cout << "[提示] 忽略未知参数：" << a << std::endl;
    }

    if (cfg.gray_bits < 1 || cfg.gray_bits > 12) { std::cerr << "gray_bits 需在 1~12 之间" << std::endl; return -1; }
    if (cfg.phase_steps < 3) { std::cerr << "phase_steps 需 >= 3" << std::endl; return -1; }

    const char* thr_name = (cfg.thr_mode == 1) ? "全局固定阈值"
                          : (cfg.thr_mode == 2) ? "全局阈值(正反图归一化)" : "全局 Otsu 阈值";

    std::cout << "======== 格雷码 + 正弦相移 结构光 ========" << std::endl;
    std::cout << "投影仪分辨率 : " << cfg.proj_w << " x " << cfg.proj_h << std::endl;
    std::cout << "格雷码位数   : " << cfg.gray_bits << "  (条纹数 " << cfg.codeCount()
              << ", 条纹宽 " << cfg.stripeWidth() << " px)" << std::endl;
    std::cout << "相移步数     : " << cfg.phase_steps << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "正弦周期     : " << cfg.period() << " px  (全场 "
              << static_cast<int>(std::lround(cfg.proj_w / cfg.period())) << " 个周期)" << std::endl;
    std::cout << std::defaultfloat;
    std::cout << "格雷码二值化 : " << thr_name << std::endl;
    std::cout << "==========================================" << std::endl;

    // ---------------- 4.1 实拍图 或 仿真 ----------------
    std::vector<cv::Mat> gray_imgs, inv_imgs, ps_imgs;
    std::vector<cv::Mat> gray_pats, ps_pats; // 投影端图案（仿真时同时作为“相机看到的理想图”来源）
    bool simulated = cfg.in_dir.empty();
    cv::Mat gt_x;

    if (simulated)
    {
        std::cout << "\n[1/4] 生成投影图案 ..." << std::endl;
        gray_pats = generateGrayPatterns(cfg);
        ps_pats = generatePhasePatterns(cfg);
        std::vector<cv::Mat> inv_pats = makeInversePatterns(gray_pats);

        saveSeries(cfg.out_dir, "gray", gray_pats, ".bmp");
        saveSeries(cfg.out_dir, "gray_inv", inv_pats, ".bmp");
        saveSeries(cfg.out_dir, "ps", ps_pats, ".bmp");
        std::cout << "      已输出 " << gray_pats.size() << " 张格雷码 + "
                  << inv_pats.size() << " 张反相 + "
                  << ps_pats.size() << " 张正弦相移  ->  " << cfg.out_dir << "/" << std::endl;

        std::cout << "\n[2/4] 仿真拍摄（重采样 + 离焦 + 渐晕 + 噪声）..." << std::endl;
        for (const auto& p : gray_pats) gray_imgs.push_back(CaptureSim::imaging(CaptureSim::sample(p, cfg), cfg));
        for (const auto& p : inv_pats) inv_imgs.push_back(CaptureSim::imaging(CaptureSim::sample(p, cfg), cfg));
        for (const auto& p : ps_pats) ps_imgs.push_back(CaptureSim::imaging(CaptureSim::sample(p, cfg), cfg));

        saveSeries(cfg.res_dir, "cam_gray", gray_imgs, ".png");
        saveSeries(cfg.res_dir, "cam_ps", ps_imgs, ".png");

        // 真值：相机每列对应的投影仪列坐标
        gt_x = cv::Mat(cfg.cam_h, cfg.cam_w, CV_32F);
        for (int v = 0; v < cfg.cam_h; ++v)
        {
            float* p = gt_x.ptr<float>(v);
            for (int u = 0; u < cfg.cam_w; ++u) p[u] = static_cast<float>(CaptureSim::mapX(u + 0.5, cfg));
        }
    }
    else
    {
        std::cout << "\n[1/4] 载入实拍图：" << cfg.in_dir << std::endl;
        if (!loadSeries(cfg.in_dir, "gray", cfg.gray_bits, gray_imgs))
        {
            std::cerr << "格雷码图载入失败，请检查目录与文件命名（gray_00.bmp ...）" << std::endl;
            return -1;
        }
        if (!loadSeries(cfg.in_dir, "ps", cfg.phase_steps, ps_imgs))
        {
            std::cerr << "相移图载入失败，请检查目录与文件命名（ps_00.bmp ...）" << std::endl;
            return -1;
        }
        cfg.cam_w = gray_imgs[0].cols;
        cfg.cam_h = gray_imgs[0].rows;
        for (auto& m : ps_imgs)
            if (m.size() != gray_imgs[0].size()) { std::cerr << "格雷码图与相移图尺寸不一致" << std::endl; return -1; }

        // 若目录里有反相图则一并载入（可选，缺失则退回单图阈值）
        loadSeries(cfg.in_dir, "gray_inv", cfg.gray_bits, inv_imgs, true);
        std::cout << "      相机分辨率：" << cfg.cam_w << " x " << cfg.cam_h
                  << "，反相图：" << (inv_imgs.empty() ? "无" : "有") << std::endl;
    }

    // 归一化阈值模式依赖反相图，没有就自动退回 Otsu
    if (cfg.thr_mode == 2 && static_cast<int>(inv_imgs.size()) < cfg.gray_bits)
    {
        std::cout << "[提示] 未提供反相图，--thr inverse 无法使用，改用全局 Otsu 阈值" << std::endl;
        cfg.thr_mode = 0;
        thr_name = "全局 Otsu 阈值";
    }

    // ---------------- 4.2 格雷码解码 ----------------
    std::cout << "\n[3/4] 解码 ..." << std::endl;
    GrayResult gray = decodeGrayCode(gray_imgs, inv_imgs, cfg);
    medianIndex3(gray.index); // 去掉条纹边界处的单像素误判

    std::cout << "      " << thr_name << "（逐图）：";
    for (size_t i = 0; i < gray.thresholds.size(); ++i)
        std::cout << std::fixed << std::setprecision(1) << gray.thresholds[i]
                  << (i + 1 == gray.thresholds.size() ? "" : " / ");
    std::cout << std::defaultfloat << std::endl;

    // ---------------- 4.3 相移解码 + 格雷码定级次 ----------------
    cv::Mat modulation;
    cv::Mat phi = decodeWrappedPhase(ps_imgs, cfg.phase_steps, modulation);
    cv::Mat valid;
    int incons = 0;
    cv::Mat abs_x = decodeAbsoluteX(gray.index, phi, modulation, cfg, valid, &incons);

    const double valid_ratio = 100.0 * cv::countNonZero(valid) / static_cast<double>(valid.total());
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "      绝对坐标 x = (级次k + 主值/2pi) * 周期 " << cfg.period() << " px" << std::endl;
    std::cout << "      有效像素 " << valid_ratio << " %"
              << "，格雷码/相位不一致被剔除 " << incons << " 点" << std::endl;
    std::cout << std::defaultfloat;

    // ---------------- 4.4 输出与评价 ----------------
    fs::create_directories(cfg.res_dir);
    cv::imwrite(cfg.res_dir + "/gray_index.png", normalizeTo8U(gray.index));
    cv::imwrite(cfg.res_dir + "/wrapped_phase.png", normalizeTo8U(phi));
    cv::imwrite(cfg.res_dir + "/absolute_x.png", colorize(normalizeTo8U(abs_x)));
    cv::imwrite(cfg.res_dir + "/valid_mask.png", valid);
    cv::imwrite(cfg.res_dir + "/decoded_x.tiff", abs_x); // 32F TIFF，保留浮点精度便于后续标定

    std::cout << "\n[4/4] 精度评价 ..." << std::endl;
    if (simulated)
    {
        cv::Rect roi(20, 20, cfg.cam_w - 40, cfg.cam_h - 40);
        EvalStats st = evaluate(abs_x, gt_x, valid, roi);

        cv::Mat err = cv::Mat::zeros(abs_x.size(), CV_32F);
        for (int v = 0; v < err.rows; ++v)
        {
            const float* pe = abs_x.ptr<float>(v);
            const float* pg = gt_x.ptr<float>(v);
            float* p = err.ptr<float>(v);
            for (int u = 0; u < err.cols; ++u) p[u] = std::fabs(pe[u] - pg[u]);
        }
        cv::Mat err_clip;
        cv::threshold(err, err_clip, 5.0, 5.0, cv::THRESH_TRUNC); // 误差截到 5px 便于观察
        cv::imwrite(cfg.res_dir + "/error_map.png", colorize(normalizeTo8U(err_clip)));

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "  有效像素 N=" << st.n
                  << "  mean=" << st.mean << " px  RMSE=" << st.rmse
                  << " px  P95=" << st.p95 << " px  P99=" << st.p99
                  << "  max=" << st.maximum << " px" << std::endl;
        std::cout << "  粗差占比 >1px=" << std::setprecision(2) << st.ratio_1px
                  << " %  >3px=" << st.ratio_3px
                  << " %  剔除粗差后 RMSE=" << std::setprecision(3) << st.rmse_trim << " px" << std::endl;
        std::cout.unsetf(std::ios::fixed);
    }
    else
    {
        std::cout << "  实拍模式无真值，跳过定量评价；已输出 absolute_x.png / wrapped_phase.png"
                  << std::endl;
    }

    std::cout << "\n输出目录：" << std::endl;
    if (simulated) std::cout << "  投影图案 -> " << cfg.out_dir << "/" << std::endl;
    std::cout << "  解码结果 -> " << cfg.res_dir << "/  (gray_index / wrapped_phase / absolute_x / valid_mask / error_map)" << std::endl;
    std::cout << "完成。" << std::endl;
    return 0;
}

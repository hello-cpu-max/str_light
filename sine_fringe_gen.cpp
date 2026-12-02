/**
 * sine_fringe_gen.cpp
 * ------------------------------------------------------------------
 * 正弦相移条纹生成器：可自由指定正弦周期（像素），输出 N 步相移投影图
 *
 * 图案公式：I_n(x) = bias + amp * cos(2*pi*x/T - 2*pi*n/N)
 *   T  = 正弦周期（像素）
 *   N  = 相移步数（3/4/5... 常用 4 步）
 *
 * 两种指定周期的方式（--periods 优先）：
 *   --period 40          直接给周期像素数（可以是小数）
 *   --periods 32         给全场周期数，自动算 T = 投影宽度 / 32
 *                        这种方式首尾相位严格闭合，推荐使用
 *
 * 依赖：仅 OpenCV 4.x
 *
 * 用法示例：
 *   sine_fringe_gen --proj 912x1140 --period 40 --steps 4 --out sine
 *   sine_fringe_gen --proj 1920x1080 --periods 48 --steps 4 --out sine1920
 *   sine_fringe_gen --proj 1920x1080 --period 37.5 --steps 3 --axis y --out sineY
 *   sine_fringe_gen --proj 1920x1080 --periods 48 --gamma 0.45   # 预补偿投影仪 gamma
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

struct Config
{
    int proj_w = 1920;
    int proj_h = 1080;
    double period = 40.0;   // 周期（像素），0 表示未指定
    double periods = 0.0;  // 全场周期数，>0 时优先
    int steps = 4;
    bool along_x = true;   // true=竖条纹（沿 x 变化） false=横条纹
    double amp = 127.5;
    double bias = 127.5;
    double phase0 = 0.0;   // 首步相位偏移（弧度）
    double gamma = 1.0;    // 输出前的 gamma 预补偿，1.0=不处理
    std::string out_dir = "sine";
    std::string name = "sine";
    std::string ext = ".bmp";
};

static void printUsage()
{
    std::cout <<
        "用法: sine_fringe_gen [选项]\n"
        "  --proj WxH        投影分辨率，默认 1920x1080\n"
        "  --period T        正弦周期（像素），可为小数，如 40 或 37.5\n"
        "  --periods N       全场周期数（优先于 --period，首尾相位闭合）\n"
        "  --steps N         相移步数，默认 4\n"
        "  --axis x|y        条纹方向，x=竖条纹(默认)，y=横条纹\n"
        "  --amp A           正弦振幅，默认 127.5\n"
        "  --bias B          直流偏置，默认 127.5\n"
        "  --phase0 P        首步相位（弧度），默认 0\n"
        "  --gamma G         gamma 预补偿指数，默认 1.0\n"
        "  --out DIR         输出目录，默认 sine\n"
        "  --name NAME       文件名前缀，默认 sine\n"
        "  --ext .bmp|.png   输出格式，默认 .bmp\n";
}

int main(int argc, char** argv)
{
    Config cfg;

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
                const int w = std::atoi(v.substr(0, pos).c_str());
                const int h = std::atoi(v.substr(pos + 1).c_str());
                if (w > 0 && h > 0) { cfg.proj_w = w; cfg.proj_h = h; }
            }
        }
        else if (a == "--period") cfg.period = std::atof(next().c_str());
        else if (a == "--periods") cfg.periods = std::atof(next().c_str());
        else if (a == "--steps") cfg.steps = std::atoi(next().c_str());
        else if (a == "--axis") cfg.along_x = (next() != "y");
        else if (a == "--amp") cfg.amp = std::atof(next().c_str());
        else if (a == "--bias") cfg.bias = std::atof(next().c_str());
        else if (a == "--phase0") cfg.phase0 = std::atof(next().c_str());
        else if (a == "--gamma") cfg.gamma = std::atof(next().c_str());
        else if (a == "--out") cfg.out_dir = next();
        else if (a == "--name") cfg.name = next();
        else if (a == "--ext") cfg.ext = next();
        else if (a == "--help" || a == "-h") { printUsage(); return 0; }
        else std::cout << "[提示] 忽略未知参数：" << a << std::endl;
    }

    if (cfg.steps < 3) { std::cerr << "相移步数需 >= 3（3 步可用，4 步最常用）" << std::endl; return -1; }
    if (cfg.gamma <= 0) { std::cerr << "gamma 需 > 0" << std::endl; return -1; }

    // ---------------- 确定周期 ----------------
    const int span = cfg.along_x ? cfg.proj_w : cfg.proj_h;   // 条纹变化方向的长度
    if (cfg.periods > 0)
    {
        cfg.period = span / cfg.periods;
    }
    if (cfg.period <= 0)
    {
        std::cerr << "请用 --period 或 --periods 指定正弦周期" << std::endl;
        return -1;
    }

    const double n_periods = span / cfg.period;
    std::cout << "==== 正弦相移条纹生成 ====" << std::endl;
    std::cout << "投影分辨率 : " << cfg.proj_w << " x " << cfg.proj_h << std::endl;
    std::cout << "条纹方向   : " << (cfg.along_x ? "竖向条纹（沿 x 变化）" : "横向条纹（沿 y 变化）") << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "正弦周期   : " << cfg.period << " px   全场 " << n_periods << " 个周期" << std::endl;
    std::cout << "相移步数   : " << cfg.steps << "   相位步长 " << (360.0 / cfg.steps) << " 度" << std::endl;
    std::cout << "灰度范围   : " << (cfg.bias - cfg.amp) << " ~ " << (cfg.bias + cfg.amp) << std::endl;
    std::cout << std::defaultfloat;

    // 相位闭合性检查：首尾是否连续，直接影响边缘解码
    const double frac = n_periods - std::floor(n_periods);
    if (frac > 1e-6)
    {
        std::cout << "[提示] 全场不是整数个周期（" << std::floor(n_periods) << " + "
                  << std::setprecision(4) << frac << "），图案左右边缘相位不连续。" << std::endl
                  << "       建议改用 --periods " << static_cast<int>(std::lround(n_periods))
                  << " 让周期自动取 " << std::setprecision(3) << (span / std::lround(n_periods))
                  << " px，保证首尾闭合。" << std::endl;
        std::cout << std::defaultfloat;
    }
    else
    {
        std::cout << "相位闭合   : 是（整数个周期，首尾连续）" << std::endl;
    }

    // ---------------- 生成 ----------------
    fs::create_directories(cfg.out_dir);

    const double gamma_inv = 1.0 / cfg.gamma;
    for (int n = 0; n < cfg.steps; ++n)
    {
        const double delta = 2.0 * kPi * n / cfg.steps + cfg.phase0;
        cv::Mat pat(cfg.proj_h, cfg.proj_w, CV_8UC1, cv::Scalar(0));

        for (int y = 0; y < cfg.proj_h; ++y)
        {
            uchar* row = pat.ptr<uchar>(y);
            for (int x = 0; x < cfg.proj_w; ++x)
            {
                const int pos = cfg.along_x ? x : y;
                double v = cfg.bias + cfg.amp * std::cos(2.0 * kPi * pos / cfg.period - delta);
                v = std::max(0.0, std::min(255.0, v));
                if (cfg.gamma != 1.0) v = 255.0 * std::pow(v / 255.0, gamma_inv); // gamma 预补偿
                row[x] = static_cast<uchar>(std::lround(v));
            }
        }

        char fileName[512];
        std::snprintf(fileName, sizeof(fileName), "%s/%s_%02d%s", cfg.out_dir.c_str(),
                      cfg.name.c_str(), n, cfg.ext.c_str());
        if (!cv::imwrite(fileName, pat)) { std::cerr << "写入失败：" << fileName << std::endl; return -1; }
        std::cout << "已保存：" << fileName << std::endl;
    }

    std::cout << "\n共 " << cfg.steps << " 张，已输出到 " << cfg.out_dir << "/" << std::endl;
    std::cout << "提示：投影时请用 1:1 像素映射（不做缩放），否则实际周期会被缩放。" << std::endl;
    return 0;
}

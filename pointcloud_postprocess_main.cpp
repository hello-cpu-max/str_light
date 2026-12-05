#include "pointcloud_postprocess.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using pointcloud_postprocess::SampleMode;
using pointcloud_postprocess::TableFilterParams;
using pointcloud_postprocess::TableFilterResult;

namespace
{

void printUsage(const char* program)
{
    std::cout
        << "用法：\n"
        << "  " << program << " <input.ply> [output_prefix] [选项]\n\n"
        << "示例（低高度采样，当前 recon.ply 默认 -Z 指向薄片）：\n"
        << "  " << program << " recon.ply recon_post --mode low --low-ratio 0.25 "
           "--keep-min 150 --keep-max 350\n\n"
        << "示例（粗包围盒只取实际台面深度区域，避开薄片）：\n"
        << "  " << program << " recon.ply recon_post --mode box "
           "--box-min -280 -265 880 --box-max 315 140 910 "
           "--keep-min 150 --keep-max 350\n\n"
        << "选项：\n"
        << "  --mode low|box          台面候选点选取方式，默认 low\n"
        << "  --up-axis x|y|z         参考平面高度轴，默认 z\n"
        << "  --up-sign 1|-1          薄片所在方向沿坐标轴正向/负向，默认 -1\n"
        << "  --low-ratio R           低高度点比例，默认 0.25\n"
        << "  --box-min X Y Z         台面粗包围盒最小角（box 模式必填）\n"
        << "  --box-max X Y Z         台面粗包围盒最大角（box 模式必填）\n"
        << "  --exclude-min X Y Z     薄片排除盒最小角，需配合 exclude-max\n"
        << "  --exclude-max X Y Z     薄片排除盒最大角，需配合 exclude-min\n"
        << "  --ransac-dist D         平面内点距离阈值，默认 1.0 mm\n"
        << "  --keep-min D            保留点到台面的最小有符号距离，默认 150 mm\n"
        << "  --keep-max D            保留点到台面的最大有符号距离，默认 350 mm\n"
        << "  --no-near-platform      关闭近处平台深度层分离（默认开启）\n"
        << "  --near-platform-cutoff Z 手动设置近平台/薄片 Z 分界，默认自动检测\n"
        << "  --near-platform-min-gap D 自动检测所需最小深度间隔，默认 20 mm\n"
        << "  --near-platform-bin-size D 深度直方图 bin 宽度，默认 1 mm\n"
        << "  --no-small-cluster-filter 关闭小连通域剔除（默认开启）\n"
        << "  --cluster-voxel-size D  连通域体素边长，默认 2.0 mm\n"
        << "  --cluster-min-points N  保留连通域的最少点数，默认 100\n"
        << "  --no-sparse-filter      关闭低密度点过滤（默认开启）\n"
        << "  --min-sparse-neighbors N 保留点的最小局部邻域点数，默认 20\n"
        << "  --iterations N          RANSAC 迭代次数，默认 800\n"
        << "  --max-samples N         参与 RANSAC 的最大采样点数，默认 50000\n"
        << "  --max-angle DEG         台面法向与高度轴最大夹角，默认 20\n"
        << "  --min-inliers N         最少平面内点数，默认 100\n"
        << "  --seed N                随机种子，默认 42\n"
        << "  --help                  显示帮助\n\n"
        << "输出：<prefix>_target.ply、<prefix>_removed.ply、\n"
        << "      <prefix>_table_inliers.ply、<prefix>_near_platform.ply、\n"
        << "      <prefix>_outliers.ply、<prefix>_report.yaml\n";
}

double parseDouble(const std::string& text, const std::string& option)
{
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size()) throw std::invalid_argument(option + " 需要数值参数");
    return value;
}

int parseInt(const std::string& text, const std::string& option)
{
    std::size_t consumed = 0;
    const int value = std::stoi(text, &consumed);
    if (consumed != text.size()) throw std::invalid_argument(option + " 需要整数参数");
    return value;
}

cv::Point3d parsePoint(const std::vector<std::string>& args,
                       std::size_t& index,
                       const std::string& option)
{
    if (index + 3 >= args.size()) throw std::invalid_argument(option + " 需要 X Y Z 三个数值");
    const double x = parseDouble(args[++index], option);
    const double y = parseDouble(args[++index], option);
    const double z = parseDouble(args[++index], option);
    return cv::Point3d(x, y, z);
}

int axisFromString(const std::string& axis)
{
    if (axis == "x" || axis == "X") return 0;
    if (axis == "y" || axis == "Y") return 1;
    if (axis == "z" || axis == "Z") return 2;
    throw std::invalid_argument("--up-axis 只能是 x、y 或 z");
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc < 2)
        {
            printUsage(argv[0]);
            return 1;
        }

        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
        for (const std::string& arg : args)
        {
            if (arg == "--help" || arg == "-h")
            {
                printUsage(argv[0]);
                return 0;
            }
        }

        const std::string input_path = args[0];
        std::string output_prefix;
        std::size_t index = 1;
        if (args.size() > 1 && args[1].rfind("--", 0) != 0)
        {
            output_prefix = args[1];
            index = 2;
        }
        else
        {
            const fs::path input(input_path);
            output_prefix = (input.parent_path() / (input.stem().string() + "_post")).string();
        }

        TableFilterParams params;
        bool has_box_min = false, has_box_max = false;
        bool has_exclude_min = false, has_exclude_max = false;

        for (; index < args.size(); ++index)
        {
            const std::string option = args[index];
            auto requireValue = [&]() -> const std::string& {
                if (index + 1 >= args.size())
                    throw std::invalid_argument(option + " 缺少参数");
                return args[++index];
            };

            if (option == "--mode")
            {
                const std::string mode = requireValue();
                if (mode == "low") params.sample_mode = SampleMode::LowHeight;
                else if (mode == "box") params.sample_mode = SampleMode::BoundingBox;
                else throw std::invalid_argument("--mode 只能是 low 或 box");
            }
            else if (option == "--up-axis") params.up_axis = axisFromString(requireValue());
            else if (option == "--up-sign") params.up_sign = parseDouble(requireValue(), option);
            else if (option == "--low-ratio") params.low_height_ratio = parseDouble(requireValue(), option);
            else if (option == "--ransac-dist") params.ransac_distance = parseDouble(requireValue(), option);
            else if (option == "--keep-min") params.keep_min_distance = parseDouble(requireValue(), option);
            else if (option == "--keep-max") params.keep_max_distance = parseDouble(requireValue(), option);
            else if (option == "--no-near-platform") params.remove_near_platform = false;
            else if (option == "--near-platform-cutoff") params.near_platform_depth_cutoff = parseDouble(requireValue(), option);
            else if (option == "--near-platform-min-gap") params.near_platform_min_gap = parseDouble(requireValue(), option);
            else if (option == "--near-platform-bin-size") params.near_platform_bin_size = parseDouble(requireValue(), option);
            else if (option == "--no-small-cluster-filter") params.remove_small_clusters = false;
            else if (option == "--cluster-voxel-size") params.cluster_voxel_size = parseDouble(requireValue(), option);
            else if (option == "--cluster-min-points") params.min_cluster_points = static_cast<std::size_t>(parseInt(requireValue(), option));
            else if (option == "--no-sparse-filter") params.remove_sparse_points = false;
            else if (option == "--min-sparse-neighbors") params.min_sparse_neighbors = static_cast<std::size_t>(parseInt(requireValue(), option));
            else if (option == "--iterations") params.ransac_iterations = parseInt(requireValue(), option);
            else if (option == "--max-samples") params.max_ransac_points = static_cast<std::size_t>(parseInt(requireValue(), option));
            else if (option == "--max-angle") params.max_normal_angle_deg = parseDouble(requireValue(), option);
            else if (option == "--min-inliers") params.min_plane_inliers = parseInt(requireValue(), option);
            else if (option == "--seed") params.random_seed = static_cast<std::uint32_t>(parseInt(requireValue(), option));
            else if (option == "--box-min")
            {
                params.box_min = parsePoint(args, index, option);
                has_box_min = true;
            }
            else if (option == "--box-max")
            {
                params.box_max = parsePoint(args, index, option);
                has_box_max = true;
            }
            else if (option == "--exclude-min")
            {
                params.exclude_min = parsePoint(args, index, option);
                has_exclude_min = true;
            }
            else if (option == "--exclude-max")
            {
                params.exclude_max = parsePoint(args, index, option);
                has_exclude_max = true;
            }
            else
            {
                throw std::invalid_argument("未知选项：" + option);
            }
        }

        if (has_box_min != has_box_max)
            throw std::invalid_argument("--box-min 与 --box-max 必须同时提供");
        if (has_exclude_min != has_exclude_max)
            throw std::invalid_argument("--exclude-min 与 --exclude-max 必须同时提供");
        params.use_exclude_box = has_exclude_min && has_exclude_max;

        std::vector<cv::Point3f> points;
        std::string error;
        if (!pointcloud_postprocess::loadAsciiPly(input_path, points, error))
        {
            std::cerr << error << std::endl;
            return 2;
        }
        std::cout << "输入点云：" << input_path << "\n点数：" << points.size() << std::endl;

        TableFilterResult result;
        if (!pointcloud_postprocess::filterTableAndBackground(points, params, result, error))
        {
            std::cerr << "点云后处理失败：" << error << std::endl;
            return 3;
        }

        const fs::path prefix(output_prefix);
        if (!prefix.parent_path().empty()) fs::create_directories(prefix.parent_path());
        const std::string target_path = output_prefix + "_target.ply";
        const std::string removed_path = output_prefix + "_removed.ply";
        const std::string table_path = output_prefix + "_table_inliers.ply";
        const std::string near_platform_path = output_prefix + "_near_platform.ply";
        const std::string outlier_path = output_prefix + "_outliers.ply";
        const std::string report_path = output_prefix + "_report.yaml";

        if (!pointcloud_postprocess::saveAsciiPly(target_path, result.target_points, error) ||
            !pointcloud_postprocess::saveAsciiPly(removed_path, result.removed_points, error) ||
            !pointcloud_postprocess::saveAsciiPly(table_path, result.table_inliers, error) ||
            !pointcloud_postprocess::saveAsciiPly(near_platform_path, result.near_platform_points, error) ||
            !pointcloud_postprocess::saveAsciiPly(outlier_path, result.outlier_points, error) ||
            !pointcloud_postprocess::saveFilterReport(report_path, params, result, points.size(), error))
        {
            std::cerr << error << std::endl;
            return 4;
        }

        std::cout << std::fixed;
        std::cout.precision(6);
        std::cout << "\n台面拟合完成：\n"
                  << "  候选点：" << result.candidate_count
                  << "，RANSAC 采样点：" << result.ransac_sample_count << "\n"
                  << "  平面内点：" << result.table_inliers.size()
                  << "，RMSE：" << result.plane_rmse << "\n"
                  << "  法向：[" << result.plane_normal[0] << ", "
                  << result.plane_normal[1] << ", " << result.plane_normal[2] << "]\n"
                  << "  平面方程：n·p + d = 0，d = " << result.plane_offset << "\n";
        if (params.remove_near_platform)
        {
            std::cout << "  近处平台/薄片 Z 分界："
                      << result.near_platform_depth_cutoff << "\n"
                      << "  剔除近处平台：" << result.near_platform_points.size() << "\n";
        }
        if (params.remove_small_clusters)
        {
            std::cout << "  连通域数量：" << result.cluster_count
                      << "，最大连通域：" << result.largest_cluster_points << " 点\n"
                      << "  剔除小连通域：" << result.cluster_outlier_points << " 点\n"
                      << "  剔除低密度点：" << result.sparse_outlier_points << " 点\n"
                      << "  离群点合计：" << result.outlier_points.size() << "\n";
        }
        std::cout << "  保留目标点：" << result.target_points.size()
                  << "（" << 100.0 * result.target_points.size() / points.size() << "%）\n"
                  << "  剔除非目标点：" << result.removed_points.size() << "\n\n"
                  << "目标点云：" << target_path << "\n"
                  << "剔除点云：" << removed_path << "\n"
                  << "台面内点：" << table_path << "\n"
                  << "近处平台：" << near_platform_path << "\n"
                  << "离群点：" << outlier_path << "\n"
                  << "参数报告：" << report_path << std::endl;
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "参数或运行错误：" << exception.what() << "\n\n";
        printUsage(argv[0]);
        return 1;
    }
}

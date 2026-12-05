#pragma once

#include <opencv2/core.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace pointcloud_postprocess
{

enum class SampleMode
{
    LowHeight,   // 取低高度区域拟合台面
    BoundingBox  // 取粗包围盒内的台面点拟合，可排除薄片区域
};

struct TableFilterParams
{
    SampleMode sample_mode = SampleMode::LowHeight;

    // 当前 recon.ply 的参考平面法向接近 -Z，薄片位于平面正距离一侧。
    int up_axis = 2;          // 0=X, 1=Y, 2=Z
    double up_sign = -1.0;    // 只能是 +1 或 -1

    // LowHeight 模式：按高度从小到大取前 25% 的点。
    double low_height_ratio = 0.25;

    // BoundingBox 模式：盒内点参与拟合；排除盒通常覆盖薄片主体。
    cv::Point3d box_min = cv::Point3d(
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity());
    cv::Point3d box_max = cv::Point3d(
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity());
    bool use_exclude_box = false;
    cv::Point3d exclude_min;
    cv::Point3d exclude_max;

    // RANSAC 与平面精化。距离单位与点云一致（当前工程为 mm）。
    double ransac_distance = 1.0;
    int ransac_iterations = 800;
    std::size_t max_ransac_points = 50000;
    double max_normal_angle_deg = 20.0;
    int min_plane_inliers = 100;
    int refinement_iterations = 3;
    std::uint32_t random_seed = 42;

    // 平面法向指向薄片所在一侧，只保留该距离区间内的点。
    // 当前数据中参考平面噪声主要在 0~10 mm，薄片主体约在 200~300 mm。
    double keep_min_distance = 150.0;
    double keep_max_distance = 350.0;

    // 可选的第二步：当前平台比薄片更靠近相机（Z 更小）。
    // 自动寻找深度直方图中近处平台与薄片之间的空白间隔，并剔除近处点群。
    // 适用前提：相机 Z 为深度方向、平台是目标前方最近的显著深度层，
    // 且二者在 Z 方向有足够间隔；不满足时应改用手动 cutoff 或目标 ROI。
    bool remove_near_platform = true;
    double near_platform_depth_cutoff = std::numeric_limits<double>::quiet_NaN();
    double near_platform_bin_size = 1.0;
    double near_platform_min_gap = 20.0;
    double near_platform_min_bin_ratio = 0.0005;

    // 可选的第三步：剔除与主体空间断开的小点云碎片。
    // 不按到平面的距离判断，避免误删薄片边缘、凸耳和孔洞附近的有效点。
    bool remove_small_clusters = true;
    double cluster_voxel_size = 2.0;
    std::size_t min_cluster_points = 100;

    // 同一体素邻域内的低密度点过滤。正常薄片表面邻域通常有数百点，
    // 阈值 20 只针对极稀疏的残留点，远低于轮廓边缘的正常密度。
    bool remove_sparse_points = true;
    std::size_t min_sparse_neighbors = 20;
};

struct TableFilterResult
{
    // 平面方程：normal.dot(point) + offset = 0，normal 为单位向量并指向上方。
    cv::Vec3d plane_normal = cv::Vec3d(0.0, 0.0, 0.0);
    double plane_offset = 0.0;

    std::vector<cv::Point3f> target_points;
    std::vector<cv::Point3f> removed_points;
    std::vector<cv::Point3f> table_inliers;
    std::vector<cv::Point3f> near_platform_points;
    std::vector<cv::Point3f> outlier_points;

    std::size_t candidate_count = 0;
    std::size_t ransac_sample_count = 0;
    std::size_t cluster_count = 0;
    std::size_t largest_cluster_points = 0;
    std::size_t cluster_outlier_points = 0;
    std::size_t sparse_outlier_points = 0;
    double plane_rmse = 0.0;
    double near_platform_depth_cutoff = std::numeric_limits<double>::quiet_NaN();
};

bool loadAsciiPly(const std::string& path,
                  std::vector<cv::Point3f>& points,
                  std::string& error);

bool saveAsciiPly(const std::string& path,
                  const std::vector<cv::Point3f>& points,
                  std::string& error);

bool filterTableAndBackground(const std::vector<cv::Point3f>& points,
                              const TableFilterParams& params,
                              TableFilterResult& result,
                              std::string& error);

bool saveFilterReport(const std::string& path,
                      const TableFilterParams& params,
                      const TableFilterResult& result,
                      std::size_t input_count,
                      std::string& error);

} // namespace pointcloud_postprocess

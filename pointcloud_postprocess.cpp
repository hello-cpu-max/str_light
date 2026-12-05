#include "pointcloud_postprocess.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_map>

namespace pointcloud_postprocess
{
namespace
{

double coordinate(const cv::Point3f& p, int axis)
{
    return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
}

cv::Vec3d toVec(const cv::Point3f& p)
{
    return cv::Vec3d(p.x, p.y, p.z);
}

bool isFinite(double value)
{
    return std::isfinite(value) != 0;
}

bool validBox(const cv::Point3d& box_min, const cv::Point3d& box_max)
{
    return isFinite(box_min.x) && isFinite(box_min.y) && isFinite(box_min.z) &&
           isFinite(box_max.x) && isFinite(box_max.y) && isFinite(box_max.z) &&
           box_max.x > box_min.x && box_max.y > box_min.y && box_max.z > box_min.z;
}

bool insideBox(const cv::Point3f& p,
               const cv::Point3d& box_min,
               const cv::Point3d& box_max)
{
    return p.x >= box_min.x && p.x <= box_max.x &&
           p.y >= box_min.y && p.y <= box_max.y &&
           p.z >= box_min.z && p.z <= box_max.z;
}

double signedDistance(const cv::Vec3d& normal, double offset, const cv::Point3f& p)
{
    return normal.dot(toVec(p)) + offset;
}

void orientPlane(cv::Vec3d& normal, double& offset, const cv::Vec3d& up)
{
    if (normal.dot(up) < 0.0)
    {
        normal = -normal;
        offset = -offset;
    }
}

bool fitPlanePca(const std::vector<cv::Point3f>& points,
                 const std::vector<int>& indices,
                 const cv::Vec3d& up,
                 cv::Vec3d& normal,
                 double& offset)
{
    if (indices.size() < 3) return false;

    cv::Vec3d centroid(0.0, 0.0, 0.0);
    for (int index : indices) centroid += toVec(points[index]);
    centroid *= 1.0 / static_cast<double>(indices.size());

    cv::Mat covariance = cv::Mat::zeros(3, 3, CV_64F);
    for (int index : indices)
    {
        const cv::Vec3d q = toVec(points[index]) - centroid;
        for (int row = 0; row < 3; ++row)
        {
            for (int col = 0; col < 3; ++col)
            {
                covariance.at<double>(row, col) += q[row] * q[col];
            }
        }
    }

    cv::Mat eigenvalues, eigenvectors;
    if (!cv::eigen(covariance, eigenvalues, eigenvectors)) return false;

    // cv::eigen 按特征值降序排列，最小特征值对应平面法向。
    normal = cv::Vec3d(eigenvectors.at<double>(2, 0),
                       eigenvectors.at<double>(2, 1),
                       eigenvectors.at<double>(2, 2));
    const double length = cv::norm(normal);
    if (length < 1e-12) return false;
    normal /= length;
    offset = -normal.dot(centroid);
    orientPlane(normal, offset, up);
    return true;
}

std::vector<int> collectInliers(const std::vector<cv::Point3f>& points,
                                const std::vector<int>& candidates,
                                const cv::Vec3d& normal,
                                double offset,
                                double threshold)
{
    std::vector<int> inliers;
    inliers.reserve(candidates.size());
    for (int index : candidates)
    {
        if (std::abs(signedDistance(normal, offset, points[index])) <= threshold)
        {
            inliers.push_back(index);
        }
    }
    return inliers;
}

struct DepthGroup
{
    int first_bin = 0;
    int last_bin = 0;
    std::size_t count = 0;
};

bool findNearPlatformCutoff(const std::vector<cv::Point3f>& points,
                            const TableFilterParams& params,
                            double& cutoff,
                            std::string& error)
{
    std::map<int, std::size_t> histogram;
    for (const cv::Point3f& p : points)
    {
        const int bin = static_cast<int>(std::floor(p.z / params.near_platform_bin_size));
        ++histogram[bin];
    }

    const std::size_t min_bin_count = std::max<std::size_t>(
        20, static_cast<std::size_t>(std::ceil(
            points.size() * params.near_platform_min_bin_ratio)));
    const std::size_t min_group_count = std::max<std::size_t>(
        100, static_cast<std::size_t>(std::ceil(points.size() * 0.01)));

    std::vector<DepthGroup> groups;
    DepthGroup current;
    bool has_current = false;
    for (const auto& entry : histogram)
    {
        if (entry.second < min_bin_count) continue;
        if (!has_current || entry.first > current.last_bin + 1)
        {
            if (has_current && current.count >= min_group_count) groups.push_back(current);
            current = DepthGroup{entry.first, entry.first, entry.second};
            has_current = true;
        }
        else
        {
            current.last_bin = entry.first;
            current.count += entry.second;
        }
    }
    if (has_current && current.count >= min_group_count) groups.push_back(current);

    if (groups.size() < 2)
    {
        error = "未检测到近处平台与薄片两个分离的深度点群。"
                "可用 --near-platform-cutoff 手动指定平台/薄片分界，"
                "或用 --no-near-platform 关闭此步骤。";
        return false;
    }

    // 相机坐标系中 Z 越小越靠近相机。只剔除最近的一个有效深度点群，
    // 其后所有点群继续保留，避免误删薄片的多个分离区域。
    const double near_end = (groups[0].last_bin + 1) * params.near_platform_bin_size;
    const double target_begin = groups[1].first_bin * params.near_platform_bin_size;
    const double gap = target_begin - near_end;
    if (gap < params.near_platform_min_gap)
    {
        error = "近处平台与薄片的深度间隔只有 " + std::to_string(gap) +
                "，小于设定最小间隔。请手动指定 --near-platform-cutoff。";
        return false;
    }
    cutoff = 0.5 * (near_end + target_begin);
    return true;
}

struct VoxelKey
{
    int x = 0;
    int y = 0;
    int z = 0;

    bool operator==(const VoxelKey& other) const
    {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelKeyHash
{
    std::size_t operator()(const VoxelKey& key) const
    {
        std::size_t seed = static_cast<std::size_t>(key.x) * 73856093u;
        seed ^= static_cast<std::size_t>(key.y) * 19349663u;
        seed ^= static_cast<std::size_t>(key.z) * 83492791u;
        return seed;
    }
};

class DisjointSet
{
public:
    explicit DisjointSet(std::size_t count) : parent_(count), size_(count, 1)
    {
        std::iota(parent_.begin(), parent_.end(), 0);
    }

    int find(int index)
    {
        while (parent_[index] != index)
        {
            parent_[index] = parent_[parent_[index]];
            index = parent_[index];
        }
        return index;
    }

    void unite(int a, int b)
    {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (size_[a] < size_[b]) std::swap(a, b);
        parent_[b] = a;
        size_[a] += size_[b];
    }

private:
    std::vector<int> parent_;
    std::vector<int> size_;
};

bool filterSmallClusters(const std::vector<cv::Point3f>& points,
                         const TableFilterParams& params,
                         std::vector<cv::Point3f>& kept,
                         std::vector<cv::Point3f>& outliers,
                         std::size_t& cluster_count,
                         std::size_t& largest_cluster_points,
                         std::size_t& cluster_outlier_points,
                         std::size_t& sparse_outlier_points,
                         std::string& error)
{
    if (points.empty())
    {
        error = "连通域过滤输入为空。";
        return false;
    }

    std::unordered_map<VoxelKey, int, VoxelKeyHash> voxel_indices;
    voxel_indices.reserve(points.size());
    std::vector<VoxelKey> voxels;
    std::vector<int> point_voxels(points.size());

    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const cv::Point3f& p = points[i];
        const VoxelKey key{
            static_cast<int>(std::floor(p.x / params.cluster_voxel_size)),
            static_cast<int>(std::floor(p.y / params.cluster_voxel_size)),
            static_cast<int>(std::floor(p.z / params.cluster_voxel_size))};
        auto inserted = voxel_indices.emplace(key, static_cast<int>(voxels.size()));
        if (inserted.second) voxels.push_back(key);
        point_voxels[i] = inserted.first->second;
    }

    DisjointSet sets(voxels.size());
    for (std::size_t i = 0; i < voxels.size(); ++i)
    {
        const VoxelKey& key = voxels[i];
        for (int dx = -1; dx <= 1; ++dx)
        {
            for (int dy = -1; dy <= 1; ++dy)
            {
                for (int dz = -1; dz <= 1; ++dz)
                {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    const VoxelKey neighbor{key.x + dx, key.y + dy, key.z + dz};
                    const auto found = voxel_indices.find(neighbor);
                    if (found != voxel_indices.end())
                    {
                        sets.unite(static_cast<int>(i), found->second);
                    }
                }
            }
        }
    }

    std::vector<std::size_t> component_sizes(voxels.size(), 0);
    std::vector<std::size_t> voxel_point_counts(voxels.size(), 0);
    for (int voxel_index : point_voxels)
    {
        ++component_sizes[sets.find(voxel_index)];
        ++voxel_point_counts[voxel_index];
    }

    cluster_count = 0;
    largest_cluster_points = 0;
    for (std::size_t size : component_sizes)
    {
        if (size == 0) continue;
        ++cluster_count;
        largest_cluster_points = std::max(largest_cluster_points, size);
    }

    std::vector<std::size_t> local_density(voxels.size(), 0);
    if (params.remove_sparse_points)
    {
        for (std::size_t i = 0; i < voxels.size(); ++i)
        {
            const VoxelKey& key = voxels[i];
            std::size_t count = 0;
            for (int dx = -1; dx <= 1; ++dx)
            {
                for (int dy = -1; dy <= 1; ++dy)
                {
                    for (int dz = -1; dz <= 1; ++dz)
                    {
                        const VoxelKey neighbor{key.x + dx, key.y + dy, key.z + dz};
                        const auto found = voxel_indices.find(neighbor);
                        if (found != voxel_indices.end())
                            count += voxel_point_counts[found->second];
                    }
                }
            }
            local_density[i] = count;
        }
    }

    kept.clear();
    outliers.clear();
    kept.reserve(points.size());
    cluster_outlier_points = 0;
    sparse_outlier_points = 0;
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const int voxel_index = point_voxels[i];
        const std::size_t component_size =
            component_sizes[sets.find(voxel_index)];
        if (component_size < params.min_cluster_points)
        {
            outliers.push_back(points[i]);
            ++cluster_outlier_points;
        }
        else if (params.remove_sparse_points &&
                 local_density[voxel_index] < params.min_sparse_neighbors)
        {
            outliers.push_back(points[i]);
            ++sparse_outlier_points;
        }
        else
        {
            kept.push_back(points[i]);
        }
    }

    if (kept.empty())
    {
        error = "连通域/密度过滤后没有剩余点，请降低 min_cluster_points "
                "或 min_sparse_neighbors。";
        return false;
    }
    return true;
}

bool validateParams(const TableFilterParams& params, std::string& error)
{
    if (params.up_axis < 0 || params.up_axis > 2)
    {
        error = "up_axis 必须为 0(X)、1(Y) 或 2(Z)。";
        return false;
    }
    if (std::abs(params.up_sign) != 1.0)
    {
        error = "up_sign 必须为 +1 或 -1。";
        return false;
    }
    if (!(params.low_height_ratio > 0.0 && params.low_height_ratio <= 1.0))
    {
        error = "low_height_ratio 必须在 (0, 1] 内。";
        return false;
    }
    if (!(params.ransac_distance > 0.0) || params.ransac_iterations <= 0 ||
        params.max_ransac_points < 3 || params.min_plane_inliers < 3 ||
        params.refinement_iterations < 0)
    {
        error = "RANSAC 距离、迭代次数、采样数或平面内点数参数无效。";
        return false;
    }
    if (!(params.max_normal_angle_deg > 0.0 && params.max_normal_angle_deg <= 90.0))
    {
        error = "max_normal_angle_deg 必须在 (0, 90] 内。";
        return false;
    }
    if (!(params.keep_max_distance >= params.keep_min_distance))
    {
        error = "keep_max_distance 必须大于或等于 keep_min_distance。";
        return false;
    }
    if (params.remove_near_platform &&
        (!(params.near_platform_bin_size > 0.0) ||
         !(params.near_platform_min_gap >= 0.0) ||
         !(params.near_platform_min_bin_ratio > 0.0 &&
           params.near_platform_min_bin_ratio < 1.0)))
    {
        error = "近处平台深度分离的 bin_size、min_gap 或 min_bin_ratio 参数无效。";
        return false;
    }
    if (params.remove_small_clusters &&
        (!(params.cluster_voxel_size > 0.0) || params.min_cluster_points == 0))
    {
        error = "cluster_voxel_size 必须大于 0，min_cluster_points 必须大于 0。";
        return false;
    }
    if (params.remove_small_clusters && params.remove_sparse_points &&
        params.min_sparse_neighbors == 0)
    {
        error = "min_sparse_neighbors 必须大于 0。";
        return false;
    }
    if (params.sample_mode == SampleMode::BoundingBox &&
        !validBox(params.box_min, params.box_max))
    {
        error = "BoundingBox 模式需要有效的 box_min 和 box_max。";
        return false;
    }
    if (params.use_exclude_box && !validBox(params.exclude_min, params.exclude_max))
    {
        error = "exclude_min/exclude_max 不是有效包围盒。";
        return false;
    }
    return true;
}

} // namespace

bool loadAsciiPly(const std::string& path,
                  std::vector<cv::Point3f>& points,
                  std::string& error)
{
    std::ifstream input(path);
    if (!input.is_open())
    {
        error = "无法打开点云文件：" + path;
        return false;
    }

    std::string line;
    if (!std::getline(input, line) || line.find("ply") != 0)
    {
        error = "不是有效的 PLY 文件：" + path;
        return false;
    }

    std::size_t vertex_count = 0;
    std::vector<std::string> vertex_properties;
    bool in_vertex_element = false;
    bool ascii_format = false;
    bool header_finished = false;

    while (std::getline(input, line))
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream tokens(line);
        std::string keyword;
        tokens >> keyword;
        if (keyword == "format")
        {
            std::string format;
            tokens >> format;
            ascii_format = (format == "ascii");
        }
        else if (keyword == "element")
        {
            std::string element_name;
            tokens >> element_name;
            in_vertex_element = (element_name == "vertex");
            if (in_vertex_element) tokens >> vertex_count;
        }
        else if (keyword == "property" && in_vertex_element)
        {
            std::string data_type, property_name;
            tokens >> data_type >> property_name;
            if (!property_name.empty()) vertex_properties.push_back(property_name);
        }
        else if (keyword == "end_header")
        {
            header_finished = true;
            break;
        }
    }

    if (!header_finished || !ascii_format || vertex_count == 0)
    {
        error = "目前仅支持非空 ASCII PLY；二进制 PLY 请先转换为 ASCII。";
        return false;
    }

    const auto x_it = std::find(vertex_properties.begin(), vertex_properties.end(), "x");
    const auto y_it = std::find(vertex_properties.begin(), vertex_properties.end(), "y");
    const auto z_it = std::find(vertex_properties.begin(), vertex_properties.end(), "z");
    if (x_it == vertex_properties.end() || y_it == vertex_properties.end() ||
        z_it == vertex_properties.end())
    {
        error = "PLY 顶点缺少 x/y/z 属性。";
        return false;
    }
    const std::size_t x_index = static_cast<std::size_t>(x_it - vertex_properties.begin());
    const std::size_t y_index = static_cast<std::size_t>(y_it - vertex_properties.begin());
    const std::size_t z_index = static_cast<std::size_t>(z_it - vertex_properties.begin());

    points.clear();
    points.reserve(vertex_count);
    for (std::size_t row = 0; row < vertex_count; ++row)
    {
        if (!std::getline(input, line))
        {
            error = "PLY 顶点数据不足，文件可能已损坏。";
            points.clear();
            return false;
        }
        std::istringstream values(line);
        cv::Point3d p(0.0, 0.0, 0.0);
        for (std::size_t col = 0; col < vertex_properties.size(); ++col)
        {
            double value = 0.0;
            if (!(values >> value))
            {
                error = "PLY 第 " + std::to_string(row + 1) + " 个顶点解析失败。";
                points.clear();
                return false;
            }
            if (col == x_index) p.x = value;
            if (col == y_index) p.y = value;
            if (col == z_index) p.z = value;
        }
        if (!isFinite(p.x) || !isFinite(p.y) || !isFinite(p.z))
        {
            error = "PLY 第 " + std::to_string(row + 1) + " 个顶点包含 NaN/Inf。";
            points.clear();
            return false;
        }
        points.emplace_back(static_cast<float>(p.x),
                            static_cast<float>(p.y),
                            static_cast<float>(p.z));
    }
    return true;
}

bool saveAsciiPly(const std::string& path,
                  const std::vector<cv::Point3f>& points,
                  std::string& error)
{
    std::ofstream output(path);
    if (!output.is_open())
    {
        error = "无法写入点云文件：" + path;
        return false;
    }
    output << "ply\n"
           << "format ascii 1.0\n"
           << "element vertex " << points.size() << "\n"
           << "property float x\n"
           << "property float y\n"
           << "property float z\n"
           << "end_header\n"
           << std::setprecision(9);
    for (const cv::Point3f& p : points)
    {
        output << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
    if (!output.good())
    {
        error = "写入点云时发生 I/O 错误：" + path;
        return false;
    }
    return true;
}

bool filterTableAndBackground(const std::vector<cv::Point3f>& points,
                              const TableFilterParams& params,
                              TableFilterResult& result,
                              std::string& error)
{
    result = TableFilterResult();
    if (points.size() < 3)
    {
        error = "输入点云少于 3 个点。";
        return false;
    }
    if (!validateParams(params, error)) return false;

    cv::Vec3d up(0.0, 0.0, 0.0);
    up[params.up_axis] = params.up_sign;
    const double min_normal_alignment =
        std::cos(params.max_normal_angle_deg * CV_PI / 180.0);

    std::vector<int> candidates;
    candidates.reserve(points.size());
    if (params.sample_mode == SampleMode::LowHeight)
    {
        std::vector<double> heights;
        heights.reserve(points.size());
        for (const cv::Point3f& p : points)
        {
            heights.push_back(params.up_sign * coordinate(p, params.up_axis));
        }
        std::size_t low_count = static_cast<std::size_t>(
            std::ceil(params.low_height_ratio * static_cast<double>(points.size())));
        low_count = std::max<std::size_t>(3, std::min(low_count, points.size()));
        std::nth_element(heights.begin(), heights.begin() + low_count - 1, heights.end());
        const double height_threshold = heights[low_count - 1];
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            const double height = params.up_sign * coordinate(points[i], params.up_axis);
            if (height <= height_threshold) candidates.push_back(static_cast<int>(i));
        }
    }
    else
    {
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            const cv::Point3f& p = points[i];
            if (!insideBox(p, params.box_min, params.box_max)) continue;
            if (params.use_exclude_box &&
                insideBox(p, params.exclude_min, params.exclude_max)) continue;
            candidates.push_back(static_cast<int>(i));
        }
    }

    result.candidate_count = candidates.size();
    if (candidates.size() < static_cast<std::size_t>(params.min_plane_inliers))
    {
        error = "台面候选点只有 " + std::to_string(candidates.size()) +
                " 个，少于 min_plane_inliers。请扩大低高度比例或调整包围盒。";
        return false;
    }

    std::mt19937 random_engine(params.random_seed);
    std::vector<int> samples = candidates;
    std::shuffle(samples.begin(), samples.end(), random_engine);
    if (samples.size() > params.max_ransac_points)
    {
        samples.resize(params.max_ransac_points);
    }
    result.ransac_sample_count = samples.size();

    std::size_t best_inlier_count = 0;
    cv::Vec3d best_normal(0.0, 0.0, 0.0);
    double best_offset = 0.0;

    for (int iteration = 0; iteration < params.ransac_iterations; ++iteration)
    {
        const int ia = samples[random_engine() % samples.size()];
        int ib = samples[random_engine() % samples.size()];
        int ic = samples[random_engine() % samples.size()];
        if (ia == ib || ia == ic || ib == ic) continue;

        const cv::Vec3d a = toVec(points[ia]);
        const cv::Vec3d ab = toVec(points[ib]) - a;
        const cv::Vec3d ac = toVec(points[ic]) - a;
        cv::Vec3d normal = ab.cross(ac);
        const double length = cv::norm(normal);
        if (length < 1e-10) continue;
        normal /= length;

        double offset = -normal.dot(a);
        orientPlane(normal, offset, up);
        if (normal.dot(up) < min_normal_alignment) continue;

        std::size_t inlier_count = 0;
        for (int index : samples)
        {
            if (std::abs(signedDistance(normal, offset, points[index])) <=
                params.ransac_distance)
            {
                ++inlier_count;
            }
        }
        if (inlier_count > best_inlier_count)
        {
            best_inlier_count = inlier_count;
            best_normal = normal;
            best_offset = offset;
        }
        if (best_inlier_count >= static_cast<std::size_t>(0.98 * samples.size())) break;
    }

    if (best_inlier_count < 3)
    {
        error = "RANSAC 未找到台面。请检查坐标轴方向、候选区域和法向夹角限制。";
        return false;
    }

    cv::Vec3d plane_normal = best_normal;
    double plane_offset = best_offset;
    std::vector<int> inliers;
    for (int refinement = 0; refinement < params.refinement_iterations; ++refinement)
    {
        inliers = collectInliers(points, candidates, plane_normal, plane_offset,
                                 params.ransac_distance);
        if (inliers.size() < 3) break;
        cv::Vec3d refined_normal;
        double refined_offset = 0.0;
        if (!fitPlanePca(points, inliers, up, refined_normal, refined_offset)) break;
        if (refined_normal.dot(up) < min_normal_alignment) break;
        plane_normal = refined_normal;
        plane_offset = refined_offset;
    }

    inliers = collectInliers(points, candidates, plane_normal, plane_offset,
                             params.ransac_distance);
    if (inliers.size() < static_cast<std::size_t>(params.min_plane_inliers))
    {
        error = "拟合平面的内点只有 " + std::to_string(inliers.size()) +
                " 个，结果不可靠。请增大 RANSAC 距离或调整候选区域。";
        return false;
    }

    double squared_error_sum = 0.0;
    result.table_inliers.reserve(inliers.size());
    for (int index : inliers)
    {
        const double distance = signedDistance(plane_normal, plane_offset, points[index]);
        squared_error_sum += distance * distance;
        result.table_inliers.push_back(points[index]);
    }
    result.plane_normal = plane_normal;
    result.plane_offset = plane_offset;
    result.plane_rmse = std::sqrt(squared_error_sum / inliers.size());

    result.target_points.reserve(points.size());
    result.removed_points.reserve(points.size());
    for (const cv::Point3f& p : points)
    {
        const double distance = signedDistance(plane_normal, plane_offset, p);
        if (distance >= params.keep_min_distance &&
            distance <= params.keep_max_distance)
        {
            result.target_points.push_back(p);
        }
        else
        {
            result.removed_points.push_back(p);
        }
    }

    if (result.target_points.empty())
    {
        error = "距离筛选后没有剩余点。请检查平面方向以及 keep_min/keep_max；"
                "若薄片与参考面完全重合，仅靠平面距离无法区分二者。";
        return false;
    }

    if (params.remove_near_platform)
    {
        double cutoff = params.near_platform_depth_cutoff;
        if (std::isnan(cutoff) &&
            !findNearPlatformCutoff(result.target_points, params, cutoff, error))
        {
            return false;
        }
        result.near_platform_depth_cutoff = cutoff;

        std::vector<cv::Point3f> metal_points;
        metal_points.reserve(result.target_points.size());
        for (const cv::Point3f& p : result.target_points)
        {
            if (p.z <= cutoff) result.near_platform_points.push_back(p);
            else metal_points.push_back(p);
        }
        if (result.near_platform_points.empty() || metal_points.empty())
        {
            error = "近处平台分割阈值 " + std::to_string(cutoff) +
                    " 使平台或薄片一侧为空，请调整 --near-platform-cutoff。";
            return false;
        }
        result.target_points.swap(metal_points);
        result.removed_points.insert(result.removed_points.end(),
                                     result.near_platform_points.begin(),
                                     result.near_platform_points.end());
    }

    if (params.remove_small_clusters)
    {
        std::vector<cv::Point3f> kept;
        std::vector<cv::Point3f> outliers;
        if (!filterSmallClusters(result.target_points, params, kept, outliers,
                                 result.cluster_count, result.largest_cluster_points,
                                 result.cluster_outlier_points,
                                 result.sparse_outlier_points,
                                 error))
        {
            return false;
        }
        result.target_points.swap(kept);
        result.outlier_points.swap(outliers);
        result.removed_points.insert(result.removed_points.end(),
                                     result.outlier_points.begin(),
                                     result.outlier_points.end());
    }
    return true;
}

bool saveFilterReport(const std::string& path,
                      const TableFilterParams& params,
                      const TableFilterResult& result,
                      std::size_t input_count,
                      std::string& error)
{
    std::ofstream output(path);
    if (!output.is_open())
    {
        error = "无法写入处理报告：" + path;
        return false;
    }
    output << std::setprecision(12)
           << "sample_mode: "
           << (params.sample_mode == SampleMode::LowHeight ? "low" : "box") << "\n"
           << "up_axis: " << params.up_axis << "\n"
           << "up_sign: " << params.up_sign << "\n"
           << "low_height_ratio: " << params.low_height_ratio << "\n"
           << "ransac_distance: " << params.ransac_distance << "\n"
           << "keep_min_distance: " << params.keep_min_distance << "\n"
           << "keep_max_distance: " << params.keep_max_distance << "\n"
           << "input_points: " << input_count << "\n"
           << "candidate_points: " << result.candidate_count << "\n"
           << "ransac_sample_points: " << result.ransac_sample_count << "\n"
           << "table_inliers: " << result.table_inliers.size() << "\n"
           << "target_points: " << result.target_points.size() << "\n"
           << "near_platform_points: " << result.near_platform_points.size() << "\n"
           << "outlier_points: " << result.outlier_points.size() << "\n"
           << "removed_points: " << result.removed_points.size() << "\n"
           << "remove_near_platform: " << (params.remove_near_platform ? 1 : 0) << "\n"
           << "remove_small_clusters: " << (params.remove_small_clusters ? 1 : 0) << "\n";
    if (params.remove_near_platform)
    {
        output << "near_platform_depth_cutoff: " << result.near_platform_depth_cutoff << "\n"
               << "near_platform_min_gap: " << params.near_platform_min_gap << "\n";
    }
    if (params.remove_small_clusters)
    {
        output << "cluster_voxel_size: " << params.cluster_voxel_size << "\n"
               << "min_cluster_points: " << params.min_cluster_points << "\n"
               << "remove_sparse_points: " << (params.remove_sparse_points ? 1 : 0) << "\n"
               << "min_sparse_neighbors: " << params.min_sparse_neighbors << "\n"
               << "cluster_count: " << result.cluster_count << "\n"
               << "largest_cluster_points: " << result.largest_cluster_points << "\n"
               << "cluster_outlier_points: " << result.cluster_outlier_points << "\n"
               << "sparse_outlier_points: " << result.sparse_outlier_points << "\n";
    }
    output << "target_ratio: "
           << static_cast<double>(result.target_points.size()) / input_count << "\n"
           << "plane_rmse: " << result.plane_rmse << "\n"
           << "plane_normal: [" << result.plane_normal[0] << ", "
           << result.plane_normal[1] << ", " << result.plane_normal[2] << "]\n"
           << "plane_offset: " << result.plane_offset << "\n";
    if (params.sample_mode == SampleMode::BoundingBox)
    {
        output << "box_min: [" << params.box_min.x << ", " << params.box_min.y
               << ", " << params.box_min.z << "]\n"
               << "box_max: [" << params.box_max.x << ", " << params.box_max.y
               << ", " << params.box_max.z << "]\n"
               << "use_exclude_box: " << (params.use_exclude_box ? 1 : 0) << "\n";
        if (params.use_exclude_box)
        {
            output << "exclude_min: [" << params.exclude_min.x << ", "
                   << params.exclude_min.y << ", " << params.exclude_min.z << "]\n"
                   << "exclude_max: [" << params.exclude_max.x << ", "
                   << params.exclude_max.y << ", " << params.exclude_max.z << "]\n";
        }
    }
    return true;
}

} // namespace pointcloud_postprocess

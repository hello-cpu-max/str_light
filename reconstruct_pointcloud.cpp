/**
 * reconstruct_pointcloud.cpp
 * ------------------------------------------------------------------
 * 结构光三维重建（仅竖直格雷码 + 射线-平面相交法）
 *
 * 背景：
 *   投影仪分辨率为 912(宽) x 1140(高)，10bit 格雷码一个周期只有 1024 个
 *   码字，无法覆盖 1140 行，因此【水平格雷码（编码投影仪行 v）】解码必然
 *   出错。本版本完全弃用水平格雷码，只使用竖直格雷码（编码投影仪列 u，
 *   912 列 < 1024 码字，唯一无歧义）。
 *
 * 方法：
 *   1) 标定：
 *      - 相机内参：棋盘格 calibrateCamera（不变）。
 *      - 投影仪标定（射线-平面标定法）：
 *        棋盘角点的三维坐标由相机外参直接计算得到（无需 v 方向解码），
 *        每个角点通过竖直格雷码解码出投影仪列 u 观测；
 *        用 Levenberg-Marquardt 优化 [fx_p, cx_p, R, Tx, Tz]，
 *        最小化 u 的重投影误差。
 *        注：沿条纹方向的平移 Ty 在单方向条纹下不可观测，固定为 0；
 *            射线-平面重建本身也不使用 Ty，因此没有影响。
 *   2) 重建：
 *      相机像素 -> 去畸变 -> 相机坐标系射线 X = t*d；
 *      解码出的投影仪列 u -> 归一化 un=(u-cx_p)/fx_p ->
 *      投影仪坐标系中过光心的列平面 n_p=(1,0,-un)；
 *      射线与平面求交得三维点（无需三角化、无需投影仪 v 坐标）。
 *
 * 数据组织（不再读取 gray_lev* 目录）：
 *   标定：calib_img/            棋盘格图（12张）
 *         gray_vert/            竖直格雷码原图   每组 BIT_NUM 张，共12组
 *         gray_vert_inv/        竖直格雷码反相图 每组 BIT_NUM 张，共12组
 *   重建：recon_data/gray_vert/     竖直格雷码原图   BIT_NUM 张
 *         recon_data/gray_vert_inv/ 竖直格雷码反相图 BIT_NUM 张
 * ------------------------------------------------------------------
 */
#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <filesystem>
#include <string>
#include <fstream>
#include <map>
#include <algorithm>
#include "gray.h"

namespace fs = std::filesystem;
using namespace std;

// ===================== 公共工具函数 =====================

// 【鲁棒采样】在角点邻域窗口内取有效解码值的中位数。
// 原因：棋盘黑格处条纹反射弱，正反图差值判为无效(-1)；角点恰在黑白格交界，
//       若用双线性插值，邻域里的 -1 会把 u 拉低几百个码字（单点尖峰误差）。
//       中位数对 -1 和条纹边界跳变都鲁棒；u 在窗口内变化 < 几个码字，不损失精度。
static float robustDecodeU(const cv::Mat& idx_map, float x, float y, int radius = 3)
{
    std::vector<float> vals;
    vals.reserve((2 * radius + 1) * (2 * radius + 1));
    const int xi = (int)std::lround(x), yi = (int)std::lround(y);
    for (int dy = -radius; dy <= radius; dy++)
    {
        for (int dx = -radius; dx <= radius; dx++)
        {
            const int xx = xi + dx, yy = yi + dy;
            if (xx < 0 || xx >= idx_map.cols || yy < 0 || yy >= idx_map.rows) continue;
            const float v = idx_map.at<float>(yy, xx);
            if (v >= 0.0f) vals.push_back(v);
        }
    }
    if ((int)vals.size() < 10) return -1.0f;   // 有效样本太少，判无效
    std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
    return vals[vals.size() / 2];
}

void savePointCloudPLY(const string& ply_path, const vector<cv::Point3f>& points)
{
    ofstream f(ply_path);
    if (!f.is_open())
    {
        cerr << "无法写入PLY文件：" << ply_path << endl;
        return;
    }
    f << "ply\n";
    f << "format ascii 1.0\n";
    f << "element vertex " << points.size() << "\n";
    f << "property float x\n";
    f << "property float y\n";
    f << "property float z\n";
    f << "end_header\n";
    for (auto& p : points)
    {
        f << p.x << " " << p.y << " " << p.z << "\n";
    }
    f.close();
    cout << "点云保存成功，点数：" << points.size() << " -> " << ply_path << "\n";
}

// ===================== 投影仪射线-平面标定（LM 优化） =====================
//
// 观测模型：Xp = R * Xc + T（相机坐标系 -> 投影仪坐标系）
//           归一化坐标 xn = Xp_x/Xp_z, yn = Xp_y/Xp_z（标定样本两者都已知）
//           镜头畸变（OpenCV 4 参数模型，k3 在标定点范围内退化、外推不稳，故不用）：
//             r2 = xn^2 + yn^2
//             g  = 1 + k1*r2 + k2*r2^2
//             xd = xn*g + 2*p1*xn*yn + p2*(r2 + 2*xn^2)
//           u_pred = fx_p * xd + cx_p
// 参数 param(11x1) = [fx_p, cx_p, rx, ry, rz, Tx, Tz, k1, k2, p1, p2]
// （Ty 在单方向条纹下不可观测，固定为 0；
//   畸变只影响 xd，而 xd 是可观测的，因此畸变系数全部可标定）

// 计算给定参数下的重投影残差（像素）
static void rayPlaneResiduals(const cv::Mat& param,
                              const std::vector<cv::Point3d>& pts,
                              const std::vector<double>& u_obs,
                              std::vector<double>& residuals)
{
    const double* p = param.ptr<double>();
    const double fx = p[0], cx = p[1];
    const double tx = p[5], tz = p[6];
    const double k1 = p[7], k2 = p[8], p1 = p[9], p2 = p[10];
    cv::Mat R;
    cv::Rodrigues(cv::Mat(param, cv::Range(2, 5), cv::Range(0, 1)), R);
    const double r11 = R.at<double>(0,0), r12 = R.at<double>(0,1), r13 = R.at<double>(0,2);
    const double r21 = R.at<double>(1,0), r22 = R.at<double>(1,1), r23 = R.at<double>(1,2);
    const double r31 = R.at<double>(2,0), r32 = R.at<double>(2,1), r33 = R.at<double>(2,2);
    residuals.resize(pts.size());
    for (size_t i = 0; i < pts.size(); i++)
    {
        const double X = pts[i].x, Y = pts[i].y, Z = pts[i].z;
        const double px = r11*X + r12*Y + r13*Z + tx;   // Xp_x
        const double py = r21*X + r22*Y + r23*Z;        // Xp_y（Ty=0）
        const double pz = r31*X + r32*Y + r33*Z + tz;   // Xp_z
        const double xn = px / pz, yn = py / pz;
        const double r2 = xn*xn + yn*yn;
        const double g = 1.0 + k1*r2 + k2*r2*r2;
        const double xd = xn*g + 2.0*p1*xn*yn + p2*(r2 + 2.0*xn*xn);
        residuals[i] = fx * xd + cx - u_obs[i];
    }
}

static double residualSumSq(const std::vector<double>& r)
{
    double s = 0.0;
    for (double e : r) s += e * e;
    return s;
}

// 自带的阻尼高斯-牛顿（Levenberg-Marquardt）优化器，数值雅可比
static bool lmOptimize(const std::vector<cv::Point3d>& pts,
                       const std::vector<double>& u_obs,
                       cv::Mat& param,          // 输入初值，输出最优值
                       int max_iter,
                       double& rms_out)
{
    const int N = (int)pts.size();
    const int P = param.rows;

    std::vector<double> r;
    rayPlaneResiduals(param, pts, u_obs, r);
    double cost = residualSumSq(r);
    double lambda = 1e-3;

    for (int it = 0; it < max_iter; it++)
    {
        // 数值雅可比（前向差分）
        cv::Mat J(N, P, CV_64F);
        for (int j = 0; j < P; j++)
        {
            cv::Mat p2 = param.clone();
            const double h = std::max(1e-6, fabs(param.at<double>(j)) * 1e-6);
            p2.at<double>(j) += h;
            std::vector<double> r2;
            rayPlaneResiduals(p2, pts, u_obs, r2);
            for (int i = 0; i < N; i++)
                J.at<double>(i, j) = (r2[i] - r[i]) / h;
        }

        cv::Mat rm(N, 1, CV_64F);
        for (int i = 0; i < N; i++) rm.at<double>(i) = r[i];

        cv::Mat H = J.t() * J;
        cv::Mat g = J.t() * rm;

        bool accepted = false;
        double delta_norm = 0.0;
        for (int inner = 0; inner < 20; inner++)
        {
            cv::Mat Hl = H.clone();
            for (int j = 0; j < P; j++)
                Hl.at<double>(j, j) += lambda * std::max(H.at<double>(j, j), 1e-12);

            cv::Mat delta;
            if (!cv::solve(Hl, -g, delta, cv::DECOMP_SVD))
            {
                lambda *= 5.0;
                continue;
            }

            cv::Mat pnew = param + delta;
            std::vector<double> rnew;
            rayPlaneResiduals(pnew, pts, u_obs, rnew);
            const double cost_new = residualSumSq(rnew);

            if (cost_new < cost)
            {
                delta_norm = cv::norm(delta);
                param = pnew;
                r = rnew;
                cost = cost_new;
                lambda = std::max(lambda / 3.0, 1e-10);
                accepted = true;
                break;
            }
            lambda *= 5.0;
            if (lambda > 1e12) break;
        }

        if (!accepted) break;   // 无法再下降，认为已收敛
        const double param_norm = cv::norm(param);
        if (delta_norm < 1e-10 * (param_norm + 1e-10)) break;   // 收敛
    }

    rms_out = std::sqrt(cost / N);
    return true;
}

// 多初值 LM 标定投影仪（fx_p, cx_p, R, Tx, Tz + 畸变 k1,k2,p1,p2,k3）
static bool calibrateProjectorRayPlane(const std::vector<cv::Point3d>& pts,
                                       const std::vector<double>& u_obs,
                                       cv::Size proj_img_size,
                                       cv::Mat& R_out, cv::Mat& T_out,
                                       double& fx_out, double& cx_out,
                                       cv::Mat& Dp_out,        // 1x5: [k1,k2,p1,p2,k3]
                                       double& rms_out)
{
    const double cx0 = (proj_img_size.width - 1) * 0.5;
    const double fx_cands[] = {800.0, 1200.0, 1800.0, 2600.0, 3800.0};

    double best_rms = 1e18;
    cv::Mat best_param;

    for (double fx0 : fx_cands)
    {
        // 线性初始化 T（令 R = I）：(Xx+Tx) - un*(Xz+Tz) = 0，un=(u-cx0)/fx0
        cv::Mat A((int)pts.size(), 2, CV_64F);
        cv::Mat b((int)pts.size(), 1, CV_64F);
        for (size_t i = 0; i < pts.size(); i++)
        {
            const double un = (u_obs[i] - cx0) / fx0;
            A.at<double>((int)i, 0) = 1.0;
            A.at<double>((int)i, 1) = -un;
            b.at<double>((int)i) = -(pts[i].x - un * pts[i].z);
        }
        cv::Mat T0;
        cv::solve(A, b, T0, cv::DECOMP_SVD);

        cv::Mat param = (cv::Mat_<double>(11,1) <<
            fx0, cx0, 0.0, 0.0, 0.0, T0.at<double>(0), T0.at<double>(1),
            0.0, 0.0, 0.0, 0.0);   // 畸变初值为 0

        double rms = 0.0;
        lmOptimize(pts, u_obs, param, 300, rms);

        cout << "  初值 fx0=" << fx0 << " -> LM 收敛 RMS = " << rms << " px\n";
        if (rms < best_rms)
        {
            best_rms = rms;
            param.copyTo(best_param);
        }
    }

    if (best_param.empty())
    {
        cerr << "【投影仪标定】LM 优化失败！\n";
        return false;
    }

    fx_out = best_param.at<double>(0);
    cx_out = best_param.at<double>(1);
    cv::Rodrigues(best_param(cv::Range(2,5), cv::Range(0,1)), R_out);
    T_out = (cv::Mat_<double>(3,1) <<
        best_param.at<double>(5), 0.0, best_param.at<double>(6));  // Ty 固定为 0
    Dp_out = (cv::Mat_<double>(1,5) <<
        best_param.at<double>(7),  best_param.at<double>(8),
        best_param.at<double>(9),  best_param.at<double>(10),
        0.0);   // k3 不用，写 0 保持 [k1,k2,p1,p2,k3] 格式
    rms_out = best_rms;
    return true;
}

// ===================== 【标定：相机 + 投影仪（仅竖直格雷码，射线-平面法）】 =====================
bool runCalibration(
    const string& calib_cam_dir,
    const string& gray_vert_dir,
    const string& gray_vert_inv_dir,
    const string& save_yaml_path,
    cv::Size board_size,
    float square_size,
    int BIT_NUM,
    bool USE_INV_PATTERN,
    int GLOBAL_THRESHOLD,
    cv::Size cam_img_size,
    cv::Size proj_img_size
)
{
    // 1. 棋盘格世界点（固定）
    vector<cv::Point3f> board_obj;
    for (int y = 0; y < board_size.height; y++)
    {
        for (int x = 0; x < board_size.width; x++)
        {
            board_obj.emplace_back(x * square_size, y * square_size, 0.0f);
        }
    }

    // ========== 相机内参标定 ==========
    vector<vector<cv::Point3f>> cam_obj_points;
    vector<vector<cv::Point2f>> cam_img_points;
    vector<fs::path> cam_img_paths;
    vector<fs::path> cam_valid_paths;
    vector<int> cam_valid_frame_idx;   // 每个有效标定图在排序后文件列表中的序号

    for (auto& entry : fs::directory_iterator(calib_cam_dir))
    {
        if (!entry.is_regular_file()) continue;
        cam_img_paths.push_back(entry.path());
    }
    sort(cam_img_paths.begin(), cam_img_paths.end());

    for (int fi = 0; fi < (int)cam_img_paths.size(); fi++)
    {
        cv::Mat img = cv::imread(cam_img_paths[fi].string());
        if (img.empty()) continue;
        cv::Mat gray;
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
        vector<cv::Point2f> corners;
        bool ok = cv::findChessboardCorners(gray, board_size, corners,
            cv::CALIB_CB_ADAPTIVE_THRESH + cv::CALIB_CB_NORMALIZE_IMAGE + cv::CALIB_CB_FAST_CHECK);
        if (!ok)
        {
            cout << cam_img_paths[fi].filename() << " 角点检测失败，跳过\n";
            continue;
        }
        cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
            cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 0.001));
        cam_obj_points.push_back(board_obj);
        cam_img_points.push_back(corners);
        cam_valid_paths.push_back(cam_img_paths[fi]);
        cam_valid_frame_idx.push_back(fi);
    }
    if (cam_obj_points.empty())
    {
        cerr << "【相机标定】没有有效标定图！\n";
        return false;
    }
    cv::Mat Kc, Dc;
    vector<cv::Mat> rvecs_c, tvecs_c;
    double cam_rms = cv::calibrateCamera(cam_obj_points, cam_img_points, cam_img_size, Kc, Dc, rvecs_c, tvecs_c);

    // ========== 相机标定后重投影误差计算与可视化 ==========
    cout << "\n===== 相机重投影误差分析 =====\n";

    double total_error = 0.0;
    double total_error_sq = 0.0;
    int total_points = 0;

    string reproj_dir = "D:/fpp_project/str_light_gray/reprojection";
    fs::create_directories(reproj_dir);

    for (int i = 0; i < (int)cam_obj_points.size(); i++)
    {
        vector<cv::Point2f> reprojected_points;
        cv::projectPoints(cam_obj_points[i], rvecs_c[i], tvecs_c[i], Kc, Dc, reprojected_points);

        double error = 0.0;
        double error_sq = 0.0;
        for (int j = 0; j < (int)cam_img_points[i].size(); j++)
        {
            double dx = cam_img_points[i][j].x - reprojected_points[j].x;
            double dy = cam_img_points[i][j].y - reprojected_points[j].y;
            double e = sqrt(dx * dx + dy * dy);
            error += e;
            error_sq += e * e;
        }
        double mean_error = error / cam_img_points[i].size();

        total_error += error;
        total_error_sq += error_sq;
        total_points += (int)cam_img_points[i].size();

        cout << "第 " << i + 1 << " 张标定图片：平均重投影误差 = "
             << mean_error << " pixel" << endl;

        cv::Mat img = cv::imread(cam_valid_paths[i].string());
        if (img.empty()) continue;
        for (int j = 0; j < (int)cam_img_points[i].size(); j++)
        {
            cv::circle(img, cam_img_points[i][j], 4, cv::Scalar(0, 255, 0), -1);
            cv::circle(img, reprojected_points[j], 3, cv::Scalar(0, 0, 255), -1);
            cv::line(img, cam_img_points[i][j], reprojected_points[j], cv::Scalar(255, 0, 0), 1);
        }
        string save_path = reproj_dir + "/reproj_" + to_string(i + 1) + ".jpg";
        cv::imwrite(save_path, img);
    }

    double mean_reproj_error = total_error / total_points;
    double rms_reproj_error = sqrt(total_error_sq / total_points);

    cout << "\n相机标定RMS（calibrateCamera）：" << cam_rms << " pixel" << endl;
    cout << "整体平均重投影误差：" << mean_reproj_error << " pixel" << endl;
    cout << "整体重投影RMS误差：" << rms_reproj_error << " pixel" << endl;
    cout << "重投影可视化图片保存至：" << reproj_dir << endl;

    cout << "\n===== 相机标定结果 =====\n";
    cout << "相机RMS：" << cam_rms << endl;
    cout << "Kc:\n" << Kc << endl;
    cout << "Dc:\n" << Dc << endl;

    // ========== 加载竖直格雷码图像（只使用 gray_vert，不再读取 gray_lev） ==========
    vector<cv::Mat> imgs_vert, imgs_vert_inv;
    if (!loadImagesFromDir(gray_vert_dir, imgs_vert)
        || !loadImagesFromDir(gray_vert_inv_dir, imgs_vert_inv))
    {
        cerr << "竖直格雷码图像加载失败！检查路径\n";
        return false;
    }
    int H_calib = imgs_vert[0].rows;
    int W_calib = imgs_vert[0].cols;

    if (T10.empty()) gen_gray_10bit();  // 解码查表依赖 T10
    auto gray_table = build_enhanced_gray_table();
    auto gray2idx = build_gray2idx(gray_table);

    // 棋盘姿态（按全局文件序号） -> 相机标定结果中的姿态索引
    std::map<int, int> frame2pose;
    for (int i = 0; i < (int)cam_valid_frame_idx.size(); i++)
        frame2pose[cam_valid_frame_idx[i]] = i;

    int frame_cnt = (int)imgs_vert.size() / BIT_NUM;
    if (frame_cnt != (int)cam_img_paths.size())
    {
        cerr << "警告：竖直格雷码组数 和 棋盘标定图数量不一致！"
             << frame_cnt << " vs " << cam_img_paths.size() << "\n";
    }

    // ========== 逐姿态解码竖直格雷码，收集 (三维角点, 投影仪列u) 样本 ==========
    vector<cv::Point3d> calib_pts;   // 相机坐标系下的三维角点
    vector<double> calib_u;          // 解码得到的投影仪列坐标
    vector<int> calib_pose;          // 样本所属姿态编号

    for (int f = 0; f < frame_cnt; f++)
    {
        auto it = frame2pose.find(f);
        if (it == frame2pose.end())
        {
            cout << "第" << f << "组竖直格雷码：无对应有效棋盘姿态，跳过\n";
            continue;
        }
        const int pose = it->second;

        vector<cv::Mat> vert_f, vert_inv_f;
        for (int b = 0; b < BIT_NUM; b++)
        {
            vert_f.push_back(imgs_vert[f * BIT_NUM + b]);
            vert_inv_f.push_back(imgs_vert_inv[f * BIT_NUM + b]);
        }
        cv::Mat idx_vert = decodeGrayCode(vert_f, vert_inv_f, gray2idx,
            BIT_NUM, USE_INV_PATTERN, GLOBAL_THRESHOLD, H_calib, W_calib);

        // 当前姿态下棋盘的三维角点（相机坐标系）：Xc = R*Xw + t
        cv::Mat Rf;
        cv::Rodrigues(rvecs_c[pose], Rf);
        cv::Mat tf = tvecs_c[pose];

        int valid_cnt = 0, invalid_cnt = 0;
        for (int j = 0; j < (int)cam_img_points[pose].size(); j++)
        {
            const cv::Point2f& pc = cam_img_points[pose][j];
            // 用邻域中位数采样，避免棋盘黑格处无效值(-1)污染双线性插值
            float u_proj = robustDecodeU(idx_vert, pc.x, pc.y, 3);
            if (u_proj < 0)
            {
                invalid_cnt++;
                continue;
            }
            cv::Mat Xw = (cv::Mat_<double>(3,1) <<
                board_obj[j].x, board_obj[j].y, board_obj[j].z);
            cv::Mat Xc = Rf * Xw + tf;
            calib_pts.emplace_back(
                Xc.at<double>(0), Xc.at<double>(1), Xc.at<double>(2));
            calib_u.push_back((double)u_proj);
            calib_pose.push_back(pose);
            valid_cnt++;
        }
        cout << "第" << f << "组竖直格雷码：有效角点 " << valid_cnt
             << "，解码无效 " << invalid_cnt << "\n";
    }

    if (calib_pts.size() < 50)
    {
        cerr << "【投影仪标定】有效样本太少（" << calib_pts.size() << "），无法标定！\n";
        return false;
    }
    cout << "\n投影仪射线-平面标定样本总数：" << calib_pts.size() << endl;

    // ========== LM 优化投影仪参数（fx_p, cx_p, R, Tx, Tz + 畸变） ==========
    cv::Mat R, T, Dp;
    double fx_p = 0.0, cx_p = 0.0, proj_rms = 0.0;
    if (!calibrateProjectorRayPlane(calib_pts, calib_u, proj_img_size,
                                    R, T, fx_p, cx_p, Dp, proj_rms))
    {
        return false;
    }

    cout << "\n===== 投影仪标定结果（射线-平面法，仅竖直格雷码） =====\n";
    cout << "fx_p = " << fx_p << endl;
    cout << "cx_p = " << cx_p << endl;
    cout << "Dp [k1,k2,p1,p2,k3] = " << Dp << endl;
    cout << "（fy_p / cy_p / Ty 在单方向条纹下不可观测，重建不需要）" << endl;
    cout << "u 方向重投影 RMS：" << proj_rms << " pixel" << endl;
    cout << "旋转矩阵 R：\n" << R << endl;
    cout << "平移向量 T（Ty 固定为 0）：\n" << T << endl;

    // 分姿态统计重投影误差（用 LM 最优参数重算残差）
    {
        vector<double> res;
        cv::Mat rvec_best;
        cv::Rodrigues(R, rvec_best);
        cv::Mat param_best = (cv::Mat_<double>(11,1) <<
            fx_p, cx_p,
            rvec_best.at<double>(0), rvec_best.at<double>(1), rvec_best.at<double>(2),
            T.at<double>(0), T.at<double>(2),
            Dp.at<double>(0), Dp.at<double>(1), Dp.at<double>(2), Dp.at<double>(3));
        rayPlaneResiduals(param_best, calib_pts, calib_u, res);

        int n_pose = (int)cam_obj_points.size();
        vector<double> sum_sq(n_pose, 0.0);
        vector<int> cnt(n_pose, 0);
        for (size_t i = 0; i < res.size(); i++)
        {
            sum_sq[calib_pose[i]] += res[i] * res[i];
            cnt[calib_pose[i]]++;
        }
        cout << "\n----- 各姿态 u 方向重投影 RMS -----\n";
        for (int i = 0; i < n_pose; i++)
        {
            if (cnt[i] > 0)
                cout << "姿态 " << i + 1 << "：RMS = "
                     << sqrt(sum_sq[i] / cnt[i]) << " px（" << cnt[i] << " 点）\n";
        }
    }

    // ========== 写入yaml ==========
    cv::FileStorage fs(save_yaml_path, cv::FileStorage::WRITE);
    fs << "method" << "ray_plane_vertical_gray_only";
    fs << "camera_matrix" << Kc;
    fs << "dist_coeffs" << Dc;
    fs << "proj_fx" << fx_p;
    fs << "proj_cx" << cx_p;
    fs << "proj_dist_coeffs" << Dp;
    fs << "R" << R;
    fs << "T" << T;
    fs << "cam_image_size" << cam_img_size;
    fs << "proj_image_size" << proj_img_size;
    fs << "cam_rms" << cam_rms;
    fs << "proj_rms" << proj_rms;
    fs.release();
    cout << "\n标定参数保存至：" << save_yaml_path << endl;
    return true;
}

// ===================== 【重建：射线-平面相交，仅竖直格雷码，输出PLY点云】 =====================
bool runRecon(
    const string& yaml_path,
    const string& gray_vert_dir_re,
    const string& gray_vert_inv_dir_re,
    const string& ply_out,
    int BIT_NUM,
    bool USE_INV_PATTERN,
    int GLOBAL_THRESHOLD,
    float min_z,
    float max_z
)
{
    // 1. 读取标定yaml
    cv::FileStorage fs(yaml_path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        cerr << "无法打开标定yaml！" << yaml_path << endl;
        return false;
    }
    cv::Mat Kc, Dc, R, T, Dp;
    double fx_p = 0.0, cx_p = 0.0;
    int proj_w = 912;   // 投影仪宽度，用于剔除越界解码码字
    fs["camera_matrix"] >> Kc;
    fs["dist_coeffs"] >> Dc;
    fs["proj_fx"] >> fx_p;
    fs["proj_cx"] >> cx_p;
    fs["proj_dist_coeffs"] >> Dp;   // 可为空（旧yaml无畸变时按0处理）
    fs["R"] >> R;
    fs["T"] >> T;
    if (!fs["proj_image_size"].empty())
    {
        cv::Size s;
        fs["proj_image_size"] >> s;
        if (s.width > 0) proj_w = s.width;
    }
    fs.release();
    if (Kc.empty() || R.empty() || T.empty() || fx_p <= 0.0)
    {
        cerr << "标定yaml缺少 ray_plane 参数（proj_fx/proj_cx/R/T），请重新标定！\n";
        return false;
    }
    double k1 = 0, k2 = 0, p1 = 0, p2 = 0;
    if (!Dp.empty() && Dp.total() >= 4)
    {
        k1 = Dp.at<double>(0); k2 = Dp.at<double>(1);
        p1 = Dp.at<double>(2); p2 = Dp.at<double>(3);
    }
    cout << "标定参数加载完成（射线-平面法）\n";
    cout << "fx_p = " << fx_p << ", cx_p = " << cx_p
         << ", Dp [k1,k2,p1,p2] = [" << k1 << ", " << k2 << ", " << p1 << ", " << p2 << "]\n";

    // 2. 加载重建竖直格雷码（不再读取 gray_lev*）
    vector<cv::Mat> vert, vert_inv;
    if (!loadImagesFromDir(gray_vert_dir_re, vert)
        || !loadImagesFromDir(gray_vert_inv_dir_re, vert_inv))
    {
        cerr << "重建竖直格雷码图像加载失败\n";
        return false;
    }
    int H_recon = vert[0].rows;
    int W_recon = vert[0].cols;

    if (T10.empty()) gen_gray_10bit();  // 解码查表依赖 T10
    auto gray_table = build_enhanced_gray_table();
    auto gray2idx = build_gray2idx(gray_table);

    // 3. 解码竖直索引图（每个相机像素 -> 投影仪列 u）
    cv::Mat idx_vert = decodeGrayCode(vert, vert_inv, gray2idx,
        BIT_NUM, USE_INV_PATTERN, GLOBAL_THRESHOLD, H_recon, W_recon);

    // 4. 预计算：所有相机像素去畸变后的归一化射线方向 d = (xn, yn, 1)
    vector<cv::Point2f> all_pix((size_t)W_recon * H_recon);
    for (int y = 0; y < H_recon; y++)
        for (int x = 0; x < W_recon; x++)
            all_pix[(size_t)y * W_recon + x] = cv::Point2f((float)x, (float)y);
    vector<cv::Point2f> norm_pix;
    cv::undistortPoints(all_pix, norm_pix, Kc, Dc);   // 无R/P时输出归一化坐标

    // 5. 射线-平面相交（含投影仪畸变迭代反演）
    //    相机射线：X = t * d（相机坐标系）
    //    解码列 u -> 畸变归一化坐标 xd = (u-cx_p)/fx_p；
    //    由畸变模型反解无畸变 xn（yn 未知，用当前重建点迭代逼近）：
    //      xd = xn*g(r2) + 2*p1*xn*yn + p2*(r2 + 2*xn^2)，g = 1+k1*r2+k2*r2^2
    //    投影仪列平面（投影仪坐标系）：n_p = (1, 0, -xn)，n_p·Xp = 0
    //    Xp = R*X + T  =>  t = (xn*Tz - Tx) / (Rd_x - xn*Rd_z)
    //    求得交点后再算 yn = Xp_y/Xp_z，迭代 3 次收敛
    const cv::Matx33d Rm(R);
    const double Tx = T.at<double>(0);
    const double Tz = T.at<double>(2);

    // 牛顿迭代：给定 (xd, yn) 反解 xn
    auto invertDistortX = [&](double xd, double yn, double& xn) -> bool
    {
        xn = xd;   // 初值
        for (int it = 0; it < 20; it++)
        {
            const double r2 = xn*xn + yn*yn;
            const double g = 1.0 + k1*r2 + k2*r2*r2;
            const double f = xn*g + 2.0*p1*xn*yn + p2*(r2 + 2.0*xn*xn) - xd;
            if (fabs(f) < 1e-12) return true;
            const double dg = 2.0*xn*(k1 + 2.0*k2*r2);
            const double df = g + xn*dg + 2.0*p1*yn + 6.0*p2*xn;
            if (fabs(df) < 1e-15) return false;
            const double step = f / df;
            xn -= step;
            if (fabs(step) < 1e-12) return true;
        }
        return true;
    };

    vector<cv::Point3f> pointcloud;
    pointcloud.reserve((size_t)W_recon * H_recon / 4);

    for (int y = 0; y < H_recon; y++)
    {
        for (int x = 0; x < W_recon; x++)
        {
            const float u_proj = idx_vert.at<float>(y, x);
            // 剔除无效点(-1)与越界码字：10bit 表有 1024 个码字，
            // 但图案只用了前 proj_w 列，条纹边界误判会解出 912~1023 的非法值
            if (u_proj < 0.0f || u_proj >= (float)proj_w)
                continue;
            const double xd = ((double)u_proj - cx_p) / fx_p;

            const cv::Point2f& npix = norm_pix[(size_t)y * W_recon + x];
            const cv::Vec3d d(npix.x, npix.y, 1.0);
            const cv::Vec3d Rd = Rm * d;

            // 畸变反演：yn 初值 0，交点求得后用真实 yn 再迭代
            double xn = 0.0, yn = 0.0;
            double t = -1.0;
            bool ok = true;
            for (int iter = 0; iter < 3; iter++)
            {
                if (!invertDistortX(xd, yn, xn)) { ok = false; break; }
                const double denom = Rd[0] - xn * Rd[2];
                if (fabs(denom) < 1e-12) { ok = false; break; }
                t = (xn * Tz - Tx) / denom;
                if (t <= 0.0) { ok = false; break; }
                // 用当前交点更新 yn = Xp_y / Xp_z
                const cv::Vec3d Xc = t * d;
                const cv::Vec3d Xp = Rm * Xc + cv::Vec3d(Tx, T.at<double>(1), Tz);
                if (fabs(Xp[2]) < 1e-12) { ok = false; break; }
                yn = Xp[1] / Xp[2];
            }
            if (!ok || t <= 0.0)
                continue;

            const cv::Point3f pw((float)(t * d[0]),
                                 (float)(t * d[1]),
                                 (float)(t * d[2]));
            if (pw.z > min_z && pw.z < max_z)
            {
                pointcloud.push_back(pw);
            }
        }
    }

    cout << "有效重建点数量：" << pointcloud.size() << "\n";
    savePointCloudPLY(ply_out, pointcloud);
    return true;
}

// ===================== 主函数：在这里选择执行标定 / 重建 =====================
int main()
{
    // ========== 【全局共用参数】标定和重建必须一致 ==========
    const int BIT_NUM = 10;
    const bool USE_INV_PATTERN = true;
    const int GLOBAL_THRESHOLD = 60;
    cv::Size board_size(11, 8);
    float square_size = 20.0f;
    cv::Size cam_img_size(2448, 2048);
    cv::Size proj_img_size(912, 1140);

    // 生成增强格雷码转移序列 T10（build_enhanced_gray_table 解码查表依赖它）
    if (T10.empty()) gen_gray_10bit();

    // ========== 【标定路径】只用竖直格雷码 ==========
    string calib_cam_dir     = "D:/fpp_project/str_light_gray/calib_img";
    string gray_vert_dir     = "D:/fpp_project/str_light_gray/gray_vert";
    string gray_vert_inv_dir = "D:/fpp_project/str_light_gray/gray_vert_inv";
    string save_yaml_path    = "D:/fpp_project/str_light_gray/calib_result.yaml";

    // ========== 【重建路径】只用竖直格雷码 ==========
    string gray_vert_dir_re   = "D:/fpp_project/str_light_gray/recon_data/gray_vert";
    string gray_vert_inv_dir_re="D:/fpp_project/str_light_gray/recon_data/gray_vert_inv";
    string ply_out            = "D:/fpp_project/str_light_gray/recon.ply";
    float min_z = 10.0f;
    float max_z = 1500.0f;

    // ========== 开关：二选一/同时运行 ==========
    const bool RUN_CALIB = true;
    const bool RUN_RECON = true;

    if(RUN_CALIB)
    {
        bool ok = runCalibration(
            calib_cam_dir, gray_vert_dir, gray_vert_inv_dir,
            save_yaml_path,
            board_size, square_size, BIT_NUM, USE_INV_PATTERN, GLOBAL_THRESHOLD,
            cam_img_size, proj_img_size
        );
        if(!ok)
        {
            cerr << "标定失败，终止！" << endl;
            return -1;
        }
    }

    if(RUN_RECON)
    {
        bool ok = runRecon(
            save_yaml_path,
            gray_vert_dir_re, gray_vert_inv_dir_re,
            ply_out,
            BIT_NUM, USE_INV_PATTERN, GLOBAL_THRESHOLD,
            min_z, max_z
        );
        if(!ok)
        {
            cerr << "重建失败！" << endl;
            return -1;
        }
    }

    return 0;
}

#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <filesystem>
#include <string>
#include "gray.h"

namespace fs = std::filesystem;
using namespace std;
 
// 【双线性插值读取索引图亚像素值】
float getSubPixValue(const cv::Mat& img, float x, float y)
{
    int x0 = static_cast<int>(floor(x));
    int y0 = static_cast<int>(floor(y));
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    if (x0 < 0 || x1 >= img.cols || y0 < 0 || y1 >= img.rows)
        return -1.0f;
    float a = x - x0;
    float b = y - y0;
    float v00 = img.at<float>(y0, x0);
    float v01 = img.at<float>(y0, x1);
    float v10 = img.at<float>(y1, x0);
    float v11 = img.at<float>(y1, x1);
    return (1 - a) * (1 - b) * v00 + a * (1 - b) * v01 + (1 - a) * b * v10 + a * b * v11;
}

// 格雷码解码函数
cv::Mat decodeGrayCode(const std::vector<cv::Mat>& imgs,
                       const std::vector<cv::Mat>& imgs_inv,
                       const std::vector<int>& gray2idx,
                       int BIT_NUM,
                       bool USE_INV_PATTERN,
                       int GLOBAL_THRESHOLD,
                       int H, int W)
{
    cv::Mat idx_map(H, W, CV_32F, cv::Scalar(-1));
    const int TH_HIGH = 8;
    const int TH_LOW  = -8;
    for (int y = 0; y < H; y++)
    {
        for (int x = 0; x < W; x++)
        {
            uint16_t gray_val = 0;
            bool valid = true;
            for (int b = 0; b < BIT_NUM; b++)
            {
                uint8_t pix = imgs[b].at<uint8_t>(y, x);
                bool bit;
                if (USE_INV_PATTERN)
                {
                    uint8_t pix_inv = imgs_inv[b].at<uint8_t>(y, x);
                    int diff = pix - pix_inv;
                    if (diff > 0)
                        bit = true;
                    else if (diff < 0)
                        bit = false;
                    else
                    {
                        valid = false;
                        break;
                    }
                }
                else
                {
                    bit = (pix > GLOBAL_THRESHOLD);
                }
                if (bit)
                    gray_val |= (1 << b);
            }
            int code_idx = -1;
            if (valid)
            {
                if (gray_val < static_cast<uint16_t>(gray2idx.size()))
                {
                    code_idx = gray2idx[gray_val];
                }
            }
            idx_map.at<float>(y, x) = static_cast<float>(code_idx);
        }
    }
    return idx_map;
}

// 计算重投影RMSE
double calcReprojectionError(
    const vector<vector<cv::Point3f>>& objPoints,
    const vector<vector<cv::Point2f>>& imgPoints,
    const vector<cv::Mat>& rvecs,
    const vector<cv::Mat>& tvecs,
    const cv::Mat& K, const cv::Mat& D)
{
    double totalErr = 0.0;
    int totalPt = 0;
    for (int i = 0; i < objPoints.size(); i++)
    {
        vector<cv::Point2f> projPts;
        cv::projectPoints(objPoints[i], rvecs[i], tvecs[i], K, D, projPts);
        double err = cv::norm(imgPoints[i], projPts, cv::NORM_L2SQR);
        totalErr += err;
        totalPt += (int)projPts.size();
    }
    double rmse = sqrt(totalErr / totalPt);
    return rmse;
}

// 读取文件夹下所有图片，按文件名排序
bool loadImagesFromDir(const string& dir, vector<cv::Mat>& out_imgs)
{
    out_imgs.clear();
    vector<fs::path> paths;
    for (auto& entry : fs::directory_iterator(dir))
    {
        if (entry.is_regular_file())
            paths.push_back(entry.path());
    }
    sort(paths.begin(), paths.end());
    for (auto& p : paths)
    {
        cv::Mat img = cv::imread(p.string(), cv::IMREAD_GRAYSCALE);
        if (img.empty())
        {
            cerr << "图片读取失败：" << p << endl;
            continue;
        }
        out_imgs.push_back(img);
    }
    if (out_imgs.empty())
        return false;
    cout << dir << " 加载图片数量：" << out_imgs.size() << endl;
    return true;
}


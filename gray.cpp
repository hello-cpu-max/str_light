#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

// 二进制转格雷码公式
int bin2gray(int binary_val)
{
    return binary_val ^ (binary_val >> 1);
}

int main()
{
    // ========== 你可以自己修改这些参数 ==========
    const int img_w = 1280;    // 图案宽度，和投影仪分辨率匹配
    const int img_h = 800;    // 图案高度
    const int bit_count = 10;  // 格雷码位数，10位可以表示 0~1023，足够1920宽
    // ===========================================

    std::cout << "开始生成格雷码图案..." << std::endl;

    // 循环每一位，生成一张格雷码图
    for (int bit_idx = 0; bit_idx < bit_count; bit_idx++)
    {
        cv::Mat pattern(img_h, img_w, CV_8UC1, cv::Scalar(0));

        for (int y = 0; y < img_h; y++)
        {
            for (int x = 0; x < img_w; x++)
            {
                int gray_code = bin2gray(x);
                // 取出当前这一位的值
                int bit = (gray_code >> bit_idx) & 1;
                // 1=白(255)，0=黑(0)
                pattern.at<uchar>(y, x) = bit ? 255 : 0;
            }
        }

        std::string save_name = "gray_" + std::to_string(bit_idx) + ".png";
        cv::imwrite(save_name, pattern);
        std::cout << "已保存：" << save_name << std::endl;
    }

    std::cout << "全部格雷码图案生成完成！" << std::endl;
    return 0;
}

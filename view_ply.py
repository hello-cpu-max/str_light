
from pathlib import Path
import argparse
import open3d as o3d


def main():
    parser = argparse.ArgumentParser(
        description="使用 Open3D 打开并持续显示 PLY 点云，直到关闭可视化窗口。"
    )
    parser.add_argument(
        "ply_file",
        nargs="?",
        default="recon.ply",
        help="PLY 点云文件路径；默认读取脚本同目录下的 output.ply",
    )
    args = parser.parse_args()

    ply_path = Path(args.ply_file)
    if not ply_path.is_absolute():
        # 相对路径优先相对于当前脚本所在目录解析，避免受终端工作目录影响。
        ply_path = Path(__file__).resolve().parent / ply_path

    if not ply_path.is_file():
        raise FileNotFoundError(
            f"找不到点云文件：{ply_path}\n"
            "请把 output.ply 放在本脚本同一目录，或运行时传入 PLY 文件的完整路径。"
        )

    point_cloud = o3d.io.read_point_cloud(str(ply_path))

    if point_cloud.is_empty():
        raise RuntimeError(
            f"点云为空或文件无法正确读取：{ply_path}\n"
            "请检查 PLY 文件内容及其格式。"
        )

    print(f"已加载点云：{ply_path}")
    print(f"点数：{len(point_cloud.points)}")

    # 显示坐标系，便于观察点云的空间方向和尺度。
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.1, origin=[0.0, 0.0, 0.0]
    )

    # 窗口会一直保持，直到用户手动关闭。
    o3d.visualization.draw_geometries(
        [point_cloud, coordinate_frame],
        window_name="PLY Point Cloud Viewer",
        width=1280,
        height=800,
        point_show_normal=False,
    )


if __name__ == "__main__":
    main()

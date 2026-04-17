import cv2
import numpy as np

# ====================== 【配置区】已按你的图片校准 ======================
IMAGE_PATH = "test5.jpg"  # 你的网格纸图片文件名
# 网格纸四角坐标（顺序：1左上 → 2右上 → 3右下 → 4左下，与标注完全对应）
POINTS = [
    (410, 170),   # 点1：左上（网格纸最顶部的角，完全贴住纸边缘）
    (890, 340),   # 点2：右上（网格纸最右侧的上角，贴住纸边缘）
    (920, 840),   # 点3：右下（网格纸最下方的右角，贴住纸边缘）
    (180, 710)    # 点4：左下（网格纸最下方的左角，贴住纸边缘）
]
OUTPUT_PATH = "corrected_grid_paper.jpg"  # 矫正后图片保存名
DEBUG_PATH = "debug_points.jpg"           # 点位置调试图保存名
# 目标尺寸（竖版，适配网格纸比例 3:4）
TARGET_WIDTH = 600
TARGET_HEIGHT = 800
# ==================================================================

def draw_debug_points(img_path, points, output_path):
    """把四个点画在原图上，方便确认位置"""
    img = cv2.imread(img_path)
    # 按顺序画点和线
    for i, (x, y) in enumerate(points):
        # 画红点标记
        cv2.circle(img, (x, y), 10, (0, 0, 255), -1)
        # 画点的序号
        cv2.putText(img, str(i+1), (x+15, y+15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        # 连接相邻点
        if i > 0:
            cv2.line(img, points[i-1], points[i], (0, 255, 0), 2)
    # 连接最后一个点和第一个点，形成闭环
    cv2.line(img, points[-1], points[0], (0, 255, 0), 2)
    cv2.imwrite(output_path, img)
    print(f"🔍 已生成调试图：{output_path}，请确认4个点正好框住网格纸！")

def perspective_correction(img_path, points, output_path, w, h):
    """透视矫正主函数"""
    # 读取图片并检查
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ 错误：找不到图片 {img_path}，请检查文件名/路径！")
        return False
    
    # 打印图片实际分辨率
    img_h, img_w = img.shape[:2]
    print(f"📸 图片实际分辨率：宽={img_w}，高={img_h}")
    
    # 校验坐标数量
    if len(points) != 4:
        print("❌ 错误：必须提供4个角点坐标！")
        return False
    
    # 校验坐标是否在图片范围内
    for idx, (x, y) in enumerate(points):
        if not (0 <= x < img_w and 0 <= y < img_h):
            print(f"❌ 第{idx+1}个坐标({x},{y})超出图片范围！")
            return False
    
    # 转换坐标格式（和目标点顺序严格对应）
    src_pts = np.float32(points)
    dst_pts = np.float32([
        [0, 0],          # 左上（对应src第1个点）
        [w - 1, 0],      # 右上（对应src第2个点）
        [w - 1, h - 1],  # 右下（对应src第3个点）
        [0, h - 1]       # 左下（对应src第4个点）
    ])

    # 计算透视变换矩阵并矫正
    try:
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        corrected_img = cv2.warpPerspective(
            img, matrix, (w, h),
            flags=cv2.INTER_CUBIC,  # 三次插值，文字/网格线更清晰
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255,255,255)  # 白色填充边缘，避免黑边
        )
    except Exception as e:
        print(f"❌ 矫正失败：{str(e)}")
        print("   请检查坐标顺序是否为「左上→右上→右下→左下」！")
        return False

    # 保存结果
    cv2.imwrite(output_path, corrected_img)
    print(f"✅ 矫正完成！已保存为 {output_path}")
    print("矫正后的图片已保存在当前文件夹，可复制到Windows查看。")
    return True

if __name__ == "__main__":
    # 第一步：生成调试图，确认点的位置
    draw_debug_points(IMAGE_PATH, POINTS, DEBUG_PATH)
    # 第二步：运行矫正
    perspective_correction(IMAGE_PATH, POINTS, OUTPUT_PATH, TARGET_WIDTH, TARGET_HEIGHT)
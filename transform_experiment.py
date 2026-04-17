import cv2
import numpy as np
import matplotlib.pyplot as plt

# 生成包含矩形、圆、平行线、垂直线的测试图
def create_test_image():
    # 创建500x500白色背景
    img = np.ones((500, 500, 3), dtype=np.uint8) * 255

    # 1. 画矩形
    cv2.rectangle(img, (100, 100), (300, 300), (0, 0, 255), 2)
    # 2. 画圆
    cv2.circle(img, (400, 400), 50, (0, 255, 0), 2)
    # 3. 画水平平行线
    cv2.line(img, (50, 150), (450, 150), (255, 0, 0), 2)
    cv2.line(img, (50, 200), (450, 200), (255, 0, 0), 2)
    # 4. 画垂直平行线
    cv2.line(img, (150, 50), (150, 450), (0, 255, 255), 2)
    cv2.line(img, (200, 50), (200, 450), (0, 255, 255), 2)
    # 5. 画两条垂直线（测试垂直性）
    cv2.line(img, (350, 100), (350, 300), (128, 0, 128), 2)
    cv2.line(img, (350, 100), (450, 100), (128, 0, 128), 2)

    return img

# 生成并保存测试图
test_img = create_test_image()
cv2.imwrite("test_image.png", test_img)

# 显示原图（如果WSL无法显示，直接跳过，保存文件后在Windows里看）
plt.figure(figsize=(6,6))
plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
plt.title("Original Test Image")
plt.axis('off')
plt.show()
# 相似变换
def similarity_transform(img, angle_deg=30, scale=0.8, tx=50, ty=30):
    h, w = img.shape[:2]
    theta = np.radians(angle_deg)
    # 构造相似变换矩阵
    mat = np.array([
        [scale * np.cos(theta), -scale * np.sin(theta), tx],
        [scale * np.sin(theta),  scale * np.cos(theta), ty]
    ], dtype=np.float32)
    return cv2.warpAffine(img, mat, (w, h))

# 执行变换并保存
sim_img = similarity_transform(test_img)
cv2.imwrite("similar_transform.png", sim_img)

# 显示对比
plt.figure(figsize=(12,6))
plt.subplot(121)
plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
plt.title("Original")
plt.axis('off')
plt.subplot(122)
plt.imshow(cv2.cvtColor(sim_img, cv2.COLOR_BGR2RGB))
plt.title("Similarity Transform")
plt.axis('off')
plt.show()
# 仿射变换
def affine_transform(img):
    h, w = img.shape[:2]
    # 原图的三个点
    pts1 = np.float32([[50, 50], [200, 50], [50, 200]])
    # 变换后的三个点
    pts2 = np.float32([[10, 100], [200, 50], [100, 250]])
    # 计算仿射矩阵
    mat = cv2.getAffineTransform(pts1, pts2)
    return cv2.warpAffine(img, mat, (w, h))

# 执行变换并保存
aff_img = affine_transform(test_img)
cv2.imwrite("affine_transform.png", aff_img)

# 显示对比
plt.figure(figsize=(12,6))
plt.subplot(121)
plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
plt.title("Original")
plt.axis('off')
plt.subplot(122)
plt.imshow(cv2.cvtColor(aff_img, cv2.COLOR_BGR2RGB))
plt.title("Affine Transform")
plt.axis('off')
plt.show()
# 透视变换
def perspective_transform(img):
    h, w = img.shape[:2]
    # 原图的四个角点
    pts1 = np.float32([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1]])
    # 变换后的四个点（模拟透视畸变）
    pts2 = np.float32([[50, 50], [w-50, 100], [0, h-100], [w-1, h-50]])
    # 计算透视矩阵
    mat = cv2.getPerspectiveTransform(pts1, pts2)
    return cv2.warpPerspective(img, mat, (w, h))

# 执行变换并保存
pers_img = perspective_transform(test_img)
cv2.imwrite("perspective_transform.png", pers_img)

# 显示对比
plt.figure(figsize=(12,6))
plt.subplot(121)
plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
plt.title("Original")
plt.axis('off')
plt.subplot(122)
plt.imshow(cv2.cvtColor(pers_img, cv2.COLOR_BGR2RGB))
plt.title("Perspective Transform")
plt.axis('off')
plt.show()
# 鼠标点击选取A4纸四个角点（顺序：左上→右上→左下→右下）
def click_corners(image):
    points = []
    def callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow("Click 4 corners (TL→TR→BL→BR)", image)
    cv2.namedWindow("Click 4 corners (TL→TR→BL→BR)")
    cv2.setMouseCallback("Click 4 corners (TL→TR→BL→BR)", callback)
    cv2.imshow("Click 4 corners (TL→TR→BL→BR)", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return np.float32(points)

# 透视校正
def correct_paper(image_path, target_w=600, target_h=800):
    img = cv2.imread(image_path)
    # 点击选点
    pts_src = click_corners(img.copy())
    # 目标A4纸的四个角点（正视图）
    pts_dst = np.float32([
        [0, 0], [target_w-1, 0],
        [0, target_h-1], [target_w-1, target_h-1]
    ])
    # 计算变换矩阵并校正
    mat = cv2.getPerspectiveTransform(pts_src, pts_dst)
    corrected = cv2.warpPerspective(img, mat, (target_w, target_h))
    return img, corrected

# 执行校正（取消下面的注释，把路径改成你的照片）
# orig_paper, corr_paper = correct_paper("distorted_paper.jpg")
# cv2.imwrite("corrected_paper.jpg", corr_paper)

# 显示对比
# plt.figure(figsize=(12,6))
# plt.subplot(121)
# plt.imshow(cv2.cvtColor(orig_paper, cv2.COLOR_BGR2RGB))
# plt.title("Distorted Paper")
# plt.axis('off')
# plt.subplot(122)
# plt.imshow(cv2.cvtColor(corr_paper, cv2.COLOR_BGR2RGB))
# plt.title("Corrected Paper")
# plt.axis('off')
# plt.show()
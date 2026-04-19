import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

img = cv.imread('photo_1.jpg')
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# 4 najsilniejsze narożniki metodą Harrisa
corners = cv.goodFeaturesToTrack(
    gray,
    maxCorners=4,
    qualityLevel=0.01,
    minDistance=10,
    useHarrisDetector=True,
    k=0.04
)

corners = corners.astype(int)

for i in corners:
    x, y = i.ravel()
    cv.circle(img, (x, y), 10, 255, -1)

img_harris = img.copy()
for i in corners:
    x, y = i.ravel()
    cv.circle(img_harris, (x, y), 10, 255, -1)

plt.imshow(cv.cvtColor(img_harris, cv.COLOR_BGR2RGB))
plt.title("4 strongest Harris corners")
plt.show()

cv.imwrite("program1_harris.jpg", img_harris)

# SIFT
sift = cv.SIFT_create()
kp, des = sift.detectAndCompute(gray, None)

img_sift = cv.drawKeypoints(
    gray,
    kp,
    img.copy(),
    flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

cv.imshow("SIFT keypoints", img_sift)
cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("program1_sift.jpg", img_sift)
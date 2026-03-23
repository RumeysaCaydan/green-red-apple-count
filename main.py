# =========================
# 1) Libraries
# =========================
import cv2
import numpy as np
import matplotlib.pyplot as plt


# =========================
# 2) Main Function: Detect & Count Apples
# =========================
def count_apples(image_path, show=True):

    # --- 2.1 Read Image ---
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Picture didn't find: {image_path}")

    # --- 2.2 Convert Color Spaces ---
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- 2.3 Preprocessing (Noise Reduction) ---
    gray_blur = cv2.medianBlur(gray, 5)

    # --- 2.4 Detect Circles (Apples) using Hough Circle Transform ---
    circles = cv2.HoughCircles(
        gray_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=60,
        param1=100,
        param2=30,
        minRadius=40,
        maxRadius=80
    )

    # --- 2.5 Initialize Output and Counters ---
    output = rgb.copy()
    red_count = 0
    green_count = 0

    # --- 2.6 Classify Each Detected Apple (Red / Green) ---
    if circles is not None:
        circles = np.uint16(np.around(circles))

        for x, y, r in circles[0, :]:
            # Create a mask for the apple center area (to avoid edges and shadows)
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(mask, (x, y), int(r * 0.6), 255, -1)

            # Compute mean R and G values inside the mask
            mean_r = cv2.mean(rgb[:, :, 0], mask=mask)[0]
            mean_g = cv2.mean(rgb[:, :, 1], mask=mask)[0]

            # Decision rule: if (R - G) is large -> red, else -> green
            if (mean_r - mean_g) > 20:
                red_count += 1
                cv2.circle(output, (x, y), r, (255, 0, 0), 4)   # red circle
            else:
                green_count += 1
                cv2.circle(output, (x, y), r, (0, 255, 0), 4)   # green circle

    # --- 2.7 Write Counts on the Output Image (English) ---
    cv2.putText(output, f"Red apples: {red_count}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(output, f"Green apples: {green_count}", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # --- 2.8 Show Result (Optional) ---
    if show:
        plt.figure(figsize=(12, 6))
        plt.imshow(output)
        plt.axis("off")
        plt.show()

    return red_count, green_count, output


# =========================
# 3) main() - Run the Program
# =========================
def main():
    image_path = "input_data/input_data.png"

    red, green, output = count_apples(image_path, show=True)

    print("RESULT:")
    print("Red apples:", red)
    print("Green apples:", green)


# =========================
# 4) Entry Point
# =========================
if __name__ == "__main__":
    main()

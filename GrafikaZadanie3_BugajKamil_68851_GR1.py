import cv2
import numpy as np
from ultralytics import YOLO

def preprocess_image(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
    return denoised

def check_glass_status(crop):
    h, w, _ = crop.shape
    roi = crop[int(h * 0.15):int(h * 0.85), int(w * 0.20):int(w * 0.80)]
    if roi.size == 0:
        return "Nieznany"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    rh, rw, _ = hsv.shape
    top_band = hsv[:int(rh * 0.25), :]
    bottom_band = hsv[int(rh * 0.35):, :]

    sat_diff = abs(np.mean(bottom_band[:, :, 1]) - np.mean(top_band[:, :, 1]))
    val_diff = abs(np.mean(bottom_band[:, :, 2]) - np.mean(top_band[:, :, 2]))

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edge_density = (np.sum(edges > 0) / edges.size) * 100

    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    horiz_strength = np.mean(np.abs(sobel_y))

    print(f"[DEBUG] sat_diff={sat_diff:.1f}, val_diff={val_diff:.1f}, edges={edge_density:.1f}%, horiz={horiz_strength:.1f}")

    if sat_diff > 10 or val_diff > 12 or edge_density > 4.5 or horiz_strength > 18:
        return "PELNA"
    return "PUSTA"

def analyze_image(image_path, output_path="wynik.jpg"):
    model = YOLO("yolov8n.pt")
    img = cv2.imread(image_path)
    if img is None:
        print("Błąd: nie znaleziono pliku obrazu.")
        return

    processed_img = preprocess_image(img)
    # 39=bottle, 40=wine glass, 41=cup, 75=vase
    results = model(processed_img, classes=[39, 40, 41, 75], conf=0.15)

    found = False
    for r in results:
        for box in r.boxes:
            found = True
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_name = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            print(f"[WYKRYTO] {cls_name} (pewność: {conf:.2f})")

            crop = img[y1:y2, x1:x2]
            status = check_glass_status(crop)

            color = (0, 255, 0) if status == "PELNA" else (0, 0, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"Szklanka: {status}", (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if not found:
        print("[INFO] Nie wykryto żadnej szklanki na zdjęciu.")

    cv2.imwrite(output_path, img)
    print(f"Zapisano wynik do {output_path}")

if __name__ == "__main__":
    analyze_image("test.jpg")

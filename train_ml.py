from pathlib import Path
import json
import time

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
METRICS_PATH = MODEL_DIR / "metrics.json"
RANDOM_STATE = 42
# Tăng số này mỗi khi sửa hàm trích đặc trưng để cache cũ tự bị bỏ.
FEATURE_VERSION = 3
# Tham số LBP: 8 điểm lân cận trên vòng tròn bán kính 1 pixel.
LBP_P = 8
LBP_R = 1

# Siêu tham số của 3 mô hình. Được chọn theo accuracy trên tập VALID
# (không dùng tập test để chọn) – thử nghiệm làm khi dự án còn 1 loại quả (chuối).
HYPERPARAMS = {
    "knn_k": 5,
    "knn_weights": "distance",
    "knn_metric": "manhattan",
    "svm_kernel": "rbf",
    "svm_C": 10.0,
    "svm_gamma": 0.01,
    "rf_n_estimators": 100,
    "rf_max_features": "sqrt",
    "rf_max_depth": None,
}


def get_image_files(folder):
    files = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            # Chỉ dùng ảnh gốc ở lần thử nghiệm đầu tiên.
            if "aug" not in path.stem.lower():
                files.append(path)
    return sorted(files)


def padding_mask(image):
    """Tìm vùng đệm do xoay/dịch ảnh khi tăng cường dữ liệu (augmentation).

    Vùng đệm là mảng màu trung tính (đen/xám) PHẲNG TUYỆT ĐỐI nối với mép ảnh,
    nên dùng flood-fill với sai số rất nhỏ bắt đầu từ các điểm trên mép ảnh.
    Trả về mảng bool: True = pixel đệm (không phải nội dung ảnh thật).
    """
    h, w = image.shape[:2]
    flood = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(x, 0) for x in range(0, w, 8)] + [(x, h - 1) for x in range(0, w, 8)]
    seeds += [(0, y) for y in range(0, h, 8)] + [(w - 1, y) for y in range(0, h, 8)]
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    pad = np.zeros((h, w), np.uint8)

    for x, y in seeds:
        if flood[y + 1, x + 1]:
            continue
        pixel = image[y, x].astype(int)
        if pixel.max() - pixel.min() > 6:  # vùng đệm luôn là màu trung tính
            continue
        before = int(np.count_nonzero(flood))
        cv2.floodFill(image, flood, (x, y), 0, (2, 2, 2), (2, 2, 2), flags)
        if np.count_nonzero(flood) - before > 0.003 * h * w:
            pad = np.maximum(pad, flood[1:-1, 1:-1])
    return pad > 0


def image_region(image, pad=None):
    """Mặt nạ toàn bộ nội dung ảnh thật (bỏ vùng đệm) + contour + bounding box."""
    if pad is None:
        pad = padding_mask(image)
    valid = (~pad).astype(np.uint8) * 255
    if np.count_nonzero(valid) < 0.2 * valid.size:
        valid[:] = 255
    contours, _ = cv2.findContours(valid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    return valid, contour, cv2.boundingRect(contour)


def segment_fruit(image, pad=None):
    """Tách quả khỏi nền theo khoảng cách màu (Lab) tới màu nền.

    - Màu nền = trung vị các pixel ở viền ảnh (đã bỏ vùng đệm).
    - Pixel khác màu nền nhiều (ngưỡng Otsu) được xem là quả.
    - Lấy thành phần liên thông lớn nhất, lấp các lỗ nhỏ (đốm, vết thâm).
    Luôn trả về một vùng: nếu không tách được thì dùng toàn bộ ảnh thật.
    """
    h, w = image.shape[:2]
    blur = cv2.GaussianBlur(image, (5, 5), 0)

    if pad is None:
        pad = padding_mask(image)
    valid = (~pad).astype(np.uint8)
    # Bỏ luôn viền mờ (nội suy) quanh vùng đệm để không tạo "vòng" giả.
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
    if valid.sum() < 0.2 * h * w:
        valid[:] = 1

    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.zeros((h, w), bool)
    band = max(4, h // 25)
    border[:band, :] = border[-band:, :] = True
    border[:, :band] = border[:, -band:] = True
    background_pixels = lab[border & (valid > 0)]
    if len(background_pixels) < 50:
        background_pixels = lab[valid > 0]
    background = np.median(background_pixels, axis=0)

    # Khoảng cách màu tới nền, giảm trọng số độ sáng (L) để bớt ảnh hưởng bóng đổ.
    distance = np.sqrt(
        0.5 * (lab[..., 0] - background[0]) ** 2
        + (lab[..., 1] - background[1]) ** 2
        + (lab[..., 2] - background[2]) ** 2
    )
    distance = cv2.normalize(distance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    threshold, _ = cv2.threshold(
        distance[valid > 0].reshape(-1, 1), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    foreground = ((distance > threshold) & (valid > 0)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel, iterations=2)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    mask = None
    if count > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[best, cv2.CC_STAT_AREA] >= 0.03 * valid.sum():
            mask = (labels == best).astype(np.uint8) * 255
    if mask is None:
        mask = valid * 255

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    filled = np.zeros((h, w), np.uint8)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    holes = cv2.subtract(filled, mask)
    hole_count, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(holes)
    for i in range(1, hole_count):
        if hole_stats[i, cv2.CC_STAT_AREA] < 0.15 * np.count_nonzero(filled):
            mask[hole_labels == i] = 255

    return mask, contour, cv2.boundingRect(contour)


def color_features(image, mask):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    features = []

    for channel, bins, limits in [
        (0, 16, [0, 180]),
        (1, 8, [0, 256]),
        (2, 8, [0, 256]),
    ]:
        hist = cv2.calcHist([hsv], [channel], mask, [bins], limits)
        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist)

    pixels = hsv[mask > 0]
    if len(pixels) == 0:
        pixels = hsv.reshape(-1, 3)
    features.extend(np.mean(pixels, axis=0))
    features.extend(np.std(pixels, axis=0))
    return features


def texture_features(image, mask, box):
    x, y, width, height = box
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_crop = gray[y:y + height, x:x + width]
    mask_crop = mask[y:y + height, x:x + width]

    gray_crop = cv2.resize(gray_crop, (128, 128))
    mask_crop = cv2.resize(mask_crop, (128, 128), interpolation=cv2.INTER_NEAREST)
    lbp = local_binary_pattern(gray_crop, P=LBP_P, R=LBP_R, method="uniform")
    values = lbp[mask_crop > 0]

    # LBP "uniform" với P điểm lân cận cho đúng P + 2 giá trị: 0, 1, ..., P + 1
    # (P = 8 -> 10 giá trị). Trước đây dùng 11 ô nên ô cuối luôn bằng 0.
    hist, _ = np.histogram(values, bins=np.arange(0, LBP_P + 3))
    hist = hist.astype("float32")
    hist /= (hist.sum() + 1e-7)
    return hist.tolist()


def shape_features(image, contour, box):
    x, y, width, height = box
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    image_area = float(image.shape[0] * image.shape[1])

    area_ratio = area / image_area
    aspect_ratio = width / float(height) if height else 0.0
    circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter else 0.0
    extent = area / float(width * height) if width * height else 0.0

    return [area_ratio, aspect_ratio, circularity, extent]


def extract_features_from_image(image):
    """Vector 52 đặc trưng: 38 màu + 4 hình dạng + 10 kết cấu (LBP).

    - Màu & kết cấu: tính trên TOÀN BỘ ảnh thật (chỉ bỏ vùng đệm augmentation).
      Thực nghiệm so sánh các cách tách (làm trên chuối): chính xác hơn hẳn cách tách cũ,
      ngang các phương án tách mới, mà không bao giờ mất phần thâm đen của chuối
      hỏng khi tách quả khoanh thiếu (màu thâm gần với nền tối).
    - Hình dạng: tính trên mặt nạ tách quả của segment_fruit().
    """
    pad = padding_mask(image)  # tính một lần, dùng cho cả hai bước
    region_mask, _, region_box = image_region(image, pad)
    _, fruit_contour, fruit_box = segment_fruit(image, pad)

    return (
        color_features(image, region_mask)
        + shape_features(image, fruit_contour, fruit_box)
        + texture_features(image, region_mask, region_box)
    )


def extract_features(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")
    return extract_features_from_image(image)


def _safe_extract(image_path):
    """Trích đặc trưng; trả về None nếu ảnh lỗi để chạy song song không bị dừng."""
    try:
        return extract_features(image_path)
    except ValueError:
        return None


def _list_class_folders(folder):
    return sorted(
        sub for sub in folder.iterdir()
        if sub.is_dir() and not sub.name.startswith(".")
    )


def collect_labeled_files(root):
    """Liệt kê (đường dẫn ảnh, nhãn) trong root.

    Hỗ trợ 2 kiểu thư mục:
    - root/<loại quả>/<chất lượng>/*.jpg  -> nhãn "<loại quả>_<chất lượng>" (vd. banana_ripe)
    - root/<lớp>/*.jpg                     -> nhãn "<lớp>" (kiểu cũ, 1 loại quả)
    """
    paths, labels = [], []
    for folder in _list_class_folders(root):
        sub_folders = _list_class_folders(folder)
        if sub_folders:
            for sub in sub_folders:
                files = get_image_files(sub)
                paths.extend(files)
                labels.extend([f"{folder.name}_{sub.name}"] * len(files))
        else:
            files = get_image_files(folder)
            paths.extend(files)
            labels.extend([folder.name] * len(files))
    return paths, labels


def task_accuracies(y_true, y_pred):
    """Tách nhãn ghép thành 2 nhiệm vụ: nhận dạng LOẠI QUẢ và đánh giá CHẤT LƯỢNG."""
    from fruit_info import split_label
    true_parts = [split_label(v) for v in y_true]
    pred_parts = [split_label(v) for v in y_pred]
    fruit_acc = float(np.mean([t[0] == p[0] for t, p in zip(true_parts, pred_parts)]))
    quality_acc = float(np.mean([t[1] == p[1] for t, p in zip(true_parts, pred_parts)]))
    return fruit_acc, quality_acc


def has_split_layout():
    """True nếu dataset có dạng dataset/train|valid|test/<lớp>/..."""
    return (DATA_DIR / "train").is_dir() and (DATA_DIR / "test").is_dir()


def load_folder_features(root, cache_name=None, verbose=True):
    """Đọc ảnh trong root/<lớp>/..., trả về (X, y).

    Đặc trưng được trích song song và lưu cache tại models/features_<cache_name>.npz.
    Cache tự bị bỏ qua nếu danh sách ảnh hoặc phiên bản đặc trưng thay đổi.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {root}")

    paths, path_labels = collect_labeled_files(root)
    if len(set(path_labels)) < 2:
        raise ValueError(
            f"{root} cần có ít nhất 2 lớp: <lớp>/ hoặc <loại quả>/<chất lượng>/."
        )

    path_keys = np.asarray(
        [str(p.relative_to(DATA_DIR)) if p.is_relative_to(DATA_DIR) else str(p)
         for p in paths]
    )
    cache_path = MODEL_DIR / f"features_{cache_name}.npz" if cache_name else None

    if cache_path is not None and cache_path.exists():
        cache = np.load(cache_path, allow_pickle=False)
        if (
            int(cache["version"]) == FEATURE_VERSION
            and np.array_equal(cache["paths"], path_keys)
        ):
            ok = cache["ok"]
            X, y = cache["X"], cache["y"]
            if verbose:
                print(
                    f"[{root.name}] Dùng cache đặc trưng: {len(y)} ảnh hợp lệ, "
                    f"bỏ qua {int((~ok).sum())} ảnh."
                )
            return X, y

    if verbose:
        print(f"[{root.name}] Đang trích đặc trưng {len(paths)} ảnh (song song)...")
    start = time.perf_counter()
    results = Parallel(n_jobs=-1, batch_size=32)(
        delayed(_safe_extract)(p) for p in paths
    )
    ok = np.asarray([r is not None for r in results], dtype=bool)
    X = np.asarray([r for r in results if r is not None], dtype=np.float32)
    y = np.asarray([lab for lab, r in zip(path_labels, results) if r is not None])

    if verbose:
        print(
            f"[{root.name}] Xong sau {time.perf_counter() - start:.1f} giây. "
            f"Bỏ qua {int((~ok).sum())} ảnh không đọc được."
        )
        for name, count in zip(*np.unique(y, return_counts=True)):
            print(f"    {name}: {count}")

    if len(set(y.tolist())) < 2:
        raise ValueError(f"{root} không đủ ít nhất 2 lớp có ảnh hợp lệ.")

    if cache_path is not None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path, X=X, y=y, ok=ok, paths=path_keys,
            version=np.int32(FEATURE_VERSION),
        )
    return X, y


def load_split_features(split_name, verbose=True):
    """Đọc đặc trưng của dataset/<split_name> (train, valid hoặc test)."""
    return load_folder_features(DATA_DIR / split_name, split_name, verbose)


def load_data_splits():
    """Trả về (X_train, y_train, X_valid, y_valid, X_test, y_test).

    - Nếu dataset đã chia sẵn train/valid/test: dùng đúng các tập đó
      (không trộn lẫn, tránh rò rỉ dữ liệu sang valid/test).
    - Nếu dataset chỉ có dataset/<lớp>/: tự chia 80/20, không có valid.
    """
    if has_split_layout():
        X_train, y_train = load_split_features("train")
        X_test, y_test = load_split_features("test")
        if (DATA_DIR / "valid").is_dir():
            X_valid, y_valid = load_split_features("valid")
        else:
            X_valid, y_valid = None, None
        return X_train, y_train, X_valid, y_valid, X_test, y_test

    X, y = load_folder_features(DATA_DIR, "all")
    if np.unique(y, return_counts=True)[1].min() < 2:
        raise ValueError("Mỗi lớp cần ít nhất 2 ảnh để chia train/test.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    return X_train, y_train, None, None, X_test, y_test


def build_models(min_class_count=None):
    """Tạo 3 mô hình với siêu tham số đã chọn (xem HYPERPARAMS và báo cáo)."""
    k = HYPERPARAMS["knn_k"]
    if min_class_count is not None:
        k = min(k, min_class_count)
    return {
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=k,
                weights=HYPERPARAMS["knn_weights"],
                metric=HYPERPARAMS["knn_metric"],
            ),
        ),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                kernel=HYPERPARAMS["svm_kernel"],
                C=HYPERPARAMS["svm_C"],
                gamma=HYPERPARAMS["svm_gamma"],
                class_weight="balanced",
            ),
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=HYPERPARAMS["rf_n_estimators"],
            max_features=HYPERPARAMS["rf_max_features"],
            max_depth=HYPERPARAMS["rf_max_depth"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_model(model, X, y, class_names, split_name):
    start = time.perf_counter()
    predictions = model.predict(X)
    average_time = (time.perf_counter() - start) / len(X)
    accuracy = accuracy_score(y, predictions)
    macro_f1 = f1_score(y, predictions, average="macro", zero_division=0)

    fruit_acc, quality_acc = task_accuracies(y, predictions)

    print(f"--- {split_name}: accuracy = {accuracy:.4f}, macro F1 = {macro_f1:.4f}")
    print(f"    Đúng LOẠI QUẢ: {fruit_acc:.4f} | Đúng CHẤT LƯỢNG: {quality_acc:.4f}")
    print(classification_report(y, predictions, zero_division=0))
    print(f"Confusion matrix (hàng = nhãn thật, cột = dự đoán), thứ tự {list(class_names)}:")
    cm = confusion_matrix(y, predictions, labels=class_names)
    print(cm)
    return accuracy, macro_f1, average_time, cm, fruit_acc, quality_acc


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_valid, y_valid, X_test, y_test = load_data_splits()
    class_names, counts = np.unique(y_train, return_counts=True)

    print("\nSố ảnh train hợp lệ theo lớp:")
    for name, count in zip(class_names, counts):
        print(f"{name}: {count}")

    models = build_models(min_class_count=int(counts.min()))

    results = []
    for model_name, model in models.items():
        print(f"\n===== {model_name} =====")
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start
        print(f"Thời gian huấn luyện: {train_time:.4f} giây")
        # Huấn luyện dùng mọi nhân CPU, nhưng khi dự đoán từng ảnh một (giao diện,
        # dây chuyền) thì 1 luồng nhanh hơn nhiều vì không tốn công khởi tạo luồng.
        if "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)

        row = {"model": model_name, "train_time_s": train_time}
        if X_valid is not None:
            valid_acc, valid_f1, *_ = evaluate_model(
                model, X_valid, y_valid, class_names, "VALID"
            )
            row.update({"valid_accuracy": valid_acc, "valid_macro_f1": valid_f1})

        test_acc, test_f1, average_time, cm, fruit_acc, quality_acc = evaluate_model(
            model, X_test, y_test, class_names, "TEST"
        )
        print(f"Thời gian dự đoán trung bình/ảnh: {average_time:.6f} giây")
        row.update({
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "test_fruit_accuracy": fruit_acc,
            "test_quality_accuracy": quality_acc,
            "predict_time_per_image_s": average_time,
            "test_confusion_matrix": cm.tolist(),
        })
        results.append(row)

        joblib.dump(model, MODEL_DIR / f"{model_name.lower()}.joblib")

    print("\n===== TỔNG HỢP (trên tập TEST) =====")
    print(
        f"{'Mô hình':<16}{'Valid acc':>11}{'Test acc':>11}{'Loại quả':>10}{'Chất lượng':>12}"
        f"{'Macro F1':>11}{'Train (s)':>12}{'Predict/ảnh (s)':>18}"
    )
    for row in results:
        valid_text = f"{row['valid_accuracy']:.4f}" if "valid_accuracy" in row else "-"
        print(
            f"{row['model']:<16}{valid_text:>11}{row['test_accuracy']:>11.4f}"
            f"{row['test_fruit_accuracy']:>10.4f}{row['test_quality_accuracy']:>12.4f}"
            f"{row['test_macro_f1']:>11.4f}{row['train_time_s']:>12.4f}"
            f"{row['predict_time_per_image_s']:>18.6f}"
        )

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            {
                "class_names": class_names.tolist(),
                "n_train": int(len(y_train)),
                "n_valid": int(len(y_valid)) if y_valid is not None else 0,
                "n_test": int(len(y_test)),
                "results": results,
            },
            file, ensure_ascii=False, indent=2,
        )

    print(f"\nĐã lưu mô hình trong: {MODEL_DIR}")
    print(f"Đã lưu bảng so sánh trong: {METRICS_PATH}")


if __name__ == "__main__":
    main()

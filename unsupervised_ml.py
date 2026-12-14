from pathlib import Path
import time
from collections import Counter

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from train_ml import load_split_features as shared_load_split_features


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "kmeans.joblib"
RANDOM_STATE = 42
# K = số lớp có trong dữ liệu train (vd. 3 loại quả x 3 mức chất lượng = 9).
# Được gán trong main() sau khi đọc dữ liệu.
N_CLUSTERS = None


def load_split_features(split_name, expected_classes=None):
    """Đọc đặc trưng ảnh từ train/valid/test; nhãn chỉ dùng để đánh giá.

    Dùng chung hàm (và cache) của train_ml.py để đặc trưng luôn đồng bộ.
    """
    print(f"\nĐang đọc tập {split_name}:")
    X, y = shared_load_split_features(split_name)
    current_classes = set(np.unique(y).tolist())

    if expected_classes is not None and not current_classes <= set(expected_classes):
        raise ValueError(
            f"Các lớp trong {split_name} không khớp với train. "
            f"Train={sorted(expected_classes)}, {split_name}={sorted(current_classes)}"
        )
    return X, y


def print_cluster_composition(y_true, cluster_ids, class_names, split_name):
    """In bảng phân bố nhãn thật trong từng cụm để diễn giải kết quả K-Means."""
    print(f"\nPhân bố nhãn thật trong các cụm - {split_name}:")
    header = "Cụm".ljust(10) + "".join(name.rjust(14) for name in class_names)
    print(header)

    for cluster_id in range(N_CLUSTERS):
        members = y_true[cluster_ids == cluster_id]
        counts = Counter(members.tolist())
        row = f"Cụm {cluster_id + 1}".ljust(10)
        row += "".join(str(counts.get(name, 0)).rjust(14) for name in class_names)
        print(row)


def evaluate_clustering(y_true, cluster_ids, X_scaled, split_name):
    """Đánh giá phân cụm bằng metric không phụ thuộc tên/ thứ tự cluster."""
    ari = adjusted_rand_score(y_true, cluster_ids)
    nmi = normalized_mutual_info_score(y_true, cluster_ids)

    print(f"\n===== K-MEANS - {split_name} =====")
    print(f"Adjusted Rand Index (ARI): {ari:.4f}")
    print(f"Normalized Mutual Information (NMI): {nmi:.4f}")

    unique_clusters = np.unique(cluster_ids)
    if len(unique_clusters) >= 2 and len(cluster_ids) > len(unique_clusters):
        sil = silhouette_score(X_scaled, cluster_ids)
        print(f"Silhouette Score: {sil:.4f}")
    else:
        sil = None
        print("Silhouette Score: không tính được vì số cụm không đủ.")

    print_cluster_composition(
        y_true, cluster_ids, sorted(np.unique(y_true).tolist()), split_name
    )
    return {"ARI": ari, "NMI": nmi, "Silhouette": sil}


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split_features("train")
    class_names = sorted(np.unique(y_train).tolist())
    global N_CLUSTERS
    N_CLUSTERS = len(class_names)
    print(f"K = số lớp trong train = {N_CLUSTERS}: {class_names}")

    X_valid, y_valid = load_split_features("valid", class_names)
    X_test, y_test = load_split_features("test", class_names)

    # Chuẩn hóa chỉ fit trên train để không rò rỉ thông tin từ valid/test.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)
    X_test_scaled = scaler.transform(X_test)

    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        init="k-means++",
        n_init=20,
        random_state=RANDOM_STATE,
    )

    start = time.perf_counter()
    train_clusters = kmeans.fit_predict(X_train_scaled)
    fit_time = time.perf_counter() - start

    valid_clusters = kmeans.predict(X_valid_scaled)
    test_clusters = kmeans.predict(X_test_scaled)

    print("\n========== K-MEANS: KẾT QUẢ HUẤN LUYỆN ==========")
    print(f"Số cụm K: {N_CLUSTERS}")
    print(f"Số ảnh train: {len(X_train)}")
    print(f"Thời gian fit K-Means: {fit_time:.4f} giây")
    print(f"Số ảnh trong mỗi cụm train: {Counter(train_clusters.tolist())}")

    # Ánh xạ đa số chỉ để giải thích cụm trên giao diện; không tham gia fit K-Means.
    cluster_to_label = {}
    print("\nNhãn chiếm đa số trong từng cụm train (chỉ để diễn giải):")
    for cluster_id in range(N_CLUSTERS):
        labels_in_cluster = y_train[train_clusters == cluster_id]
        if len(labels_in_cluster) == 0:
            cluster_to_label[cluster_id] = None
            print(f"Cụm {cluster_id + 1}: không có ảnh train")
        else:
            counts = Counter(labels_in_cluster.tolist())
            majority_label, majority_count = counts.most_common(1)[0]
            cluster_to_label[cluster_id] = majority_label
            print(
                f"Cụm {cluster_id + 1}: {majority_label} "
                f"({majority_count}/{len(labels_in_cluster)} ảnh)"
            )

    evaluate_clustering(y_valid, valid_clusters, X_valid_scaled, "VALID")
    evaluate_clustering(y_test, test_clusters, X_test_scaled, "TEST")

    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "cluster_to_label": cluster_to_label,
            "class_names": class_names,
        },
        MODEL_PATH,
    )

    print(f"\nĐã lưu mô hình K-Means trong: {MODEL_PATH}")
    print(
        "Lưu ý: K-Means không học nhãn ripe/rotten/unripe. "
        "ARI, NMI và Silhouette được dùng để đánh giá kết quả phân cụm."
    )


if __name__ == "__main__":
    main()

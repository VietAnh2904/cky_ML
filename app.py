from pathlib import Path
import json
import os
import tempfile
import time

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from collections import Counter

from train_ml import collect_labeled_files, extract_features, segment_fruit
from reinforcement_learning import predict_features_with_rl
from fruit_info import (
    FRUIT_INFO, display_label, fruit_name, handling_action, quality_name, split_label,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Phân loại chất lượng trái cây",
    page_icon="🍎",
    layout="wide",
)

st.title("HỆ THỐNG PHÂN LOẠI CHẤT LƯỢNG TRÁI CÂY")
st.write(
    "Nhận dạng loại quả và phân loại chất lượng (tốt / hư hỏng / chưa chín) từ hình ảnh "
    "bằng KNN, SVM, Random Forest; bổ sung lựa chọn mô hình bằng Reinforcement Learning "
    "và phân cụm K-Means."
)

MODEL_FILES = {
    "KNN": MODEL_DIR / "knn.joblib",
    "SVM": MODEL_DIR / "svm.joblib",
    "Random Forest": MODEL_DIR / "random_forest.joblib",
}
KMEANS_FILE = MODEL_DIR / "kmeans.joblib"
RL_FILE = MODEL_DIR / "rl_selector.joblib"
METRICS_FILE = MODEL_DIR / "metrics.json"

def show_fruit_card(label, how):
    """Kết luận cuối cùng + thông tin về loại quả và mức chất lượng."""
    fruit, quality = split_label(label)
    st.subheader("Kết luận và thông tin về quả")
    st.markdown(
        f"#### {fruit_name(fruit) if fruit else 'Quả'} – {quality_name(quality)}"
    )
    st.caption(how)
    info = FRUIT_INFO.get(fruit)
    if info is not None:
        st.markdown(
            f"- **Tên:** {info['vi']} ({info['en']}) – tên khoa học *{info['scientific']}*\n"
            f"- **Họ thực vật:** {info['family']}; **nguồn gốc:** {info['origin']}\n"
            f"- **Dinh dưỡng:** {info['nutrition']}\n"
            f"- **Đặc điểm chín:** {info['ripening']}\n"
            f"- **Dấu hiệu mức “{quality_name(quality)}”:** {info['signs'].get(quality, '—')}\n"
            f"- **Bảo quản:** {info['storage']}"
        )
    action = handling_action(fruit, quality)
    if action:
        (st.error if quality == "rotten" else st.warning if quality == "unripe" else st.success)(
            f"Xử lý trên dây chuyền: {action}"
        )


@st.cache_resource
def load_models():
    loaded = {}
    for name, path in MODEL_FILES.items():
        if path.exists():
            loaded[name] = joblib.load(path)
    return loaded


@st.cache_resource
def load_kmeans_bundle():
    if KMEANS_FILE.exists():
        return joblib.load(KMEANS_FILE)
    return None


@st.cache_resource
def load_rl_bundle():
    if RL_FILE.exists():
        return joblib.load(RL_FILE)
    return None


models = load_models()
kmeans_bundle = load_kmeans_bundle()
rl_bundle = load_rl_bundle()

if len(models) != 3:
    st.error(
        "Chưa tìm thấy đủ 3 mô hình KNN, SVM và Random Forest. "
        "Hãy chạy train_ml.py trước."
    )
    st.stop()

if METRICS_FILE.exists():
    with st.expander("So sánh 3 mô hình trên tập TEST (độ chính xác và tốc độ)", expanded=True):
        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        rows = []
        for row in metrics["results"]:
            rows.append({
                "Mô hình": row["model"].replace("_", " "),
                "Accuracy (valid)": row.get("valid_accuracy"),
                "Accuracy (test)": row["test_accuracy"],
                "Đúng loại quả (test)": row.get("test_fruit_accuracy"),
                "Đúng chất lượng (test)": row.get("test_quality_accuracy"),
                "Macro F1 (test)": row["test_macro_f1"],
                "Thời gian train (s)": row["train_time_s"],
                "Dự đoán / ảnh (ms)": row["predict_time_per_image_s"] * 1000,
            })
        if rl_bundle is not None and "test_accuracy" in rl_bundle:
            rows.append({
                "Mô hình": "RL Agent (chọn mô hình)",
                "Accuracy (test)": rl_bundle["test_accuracy"]["RL Agent"],
                "Đúng loại quả (test)": rl_bundle["test_accuracy"].get("RL Agent - loai qua"),
                "Đúng chất lượng (test)": rl_bundle["test_accuracy"].get("RL Agent - chat luong"),
            })
        # Dùng bảng markdown + matplotlib thay cho st.dataframe/st.bar_chart
        # vì hai hàm đó cần pyarrow (pyarrow mới yêu cầu NumPy >= 2).
        columns = list(rows[0].keys())
        lines = [
            "| " + " | ".join(columns) + " |",
            "|" + "---|" * len(columns),
        ]
        for row in rows:
            cells = [row["Mô hình"]] + [
                "-" if row.get(col) is None else f"{row[col]:.4f}"
                for col in columns[1:]
            ]
            lines.append("| " + " | ".join(cells) + " |")
        st.markdown("\n".join(lines))
        st.caption(
            f"Train: {metrics['n_train']} ảnh, valid: {metrics['n_valid']} ảnh, "
            f"test: {metrics['n_test']} ảnh. Thời gian dự đoán chưa gồm bước "
            "trích xuất đặc trưng."
        )

        names = [row["Mô hình"] for row in rows]
        accuracies = [row["Accuracy (test)"] for row in rows]
        timed = [row for row in rows if row.get("Dự đoán / ảnh (ms)") is not None]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.2))
        bars = ax1.bar(names, accuracies, color="#4C78A8")
        ax1.bar_label(bars, fmt="%.4f", fontsize=8)
        ax1.set_ylim(max(0.0, min(accuracies) - 0.05), 1.0)
        ax1.set_title("Accuracy trên tập test")
        ax1.tick_params(axis="x", labelsize=8)

        bars = ax2.bar(
            [row["Mô hình"] for row in timed],
            [row["Dự đoán / ảnh (ms)"] for row in timed],
            color="#F58518",
        )
        ax2.bar_label(bars, fmt="%.3f", fontsize=8)
        ax2.set_title("Thời gian dự đoán / ảnh (ms)")
        ax2.tick_params(axis="x", labelsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

TEST_DIR = BASE_DIR / "dataset" / "test"
query = st.query_params
source = st.radio(
    "Nguồn ảnh",
    ["Tải ảnh lên", "Chọn ảnh mẫu từ tập test"],
    index=1 if query.get("demo") else 0,
    horizontal=True,
)

image_bytes, image_name, true_label = None, None, None
if source == "Tải ảnh lên":
    uploaded_file = st.file_uploader(
        "Chọn ảnh một quả cần phân loại",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
    if uploaded_file is not None:
        image_bytes, image_name = uploaded_file.getvalue(), uploaded_file.name
elif TEST_DIR.exists():
    test_paths, test_labels = collect_labeled_files(TEST_DIR)
    files_by_label = {}
    for path, label in zip(test_paths, test_labels):
        files_by_label.setdefault(label, []).append(path)
    class_options = sorted(files_by_label)
    demo_class = query.get("demo")  # vd. ?demo=apple_rotten&i=3&auto=1
    sample_col1, sample_col2 = st.columns(2)
    with sample_col1:
        chosen_class = st.selectbox(
            "Loại quả – chất lượng thật của ảnh mẫu",
            class_options,
            index=class_options.index(demo_class) if demo_class in class_options else 0,
            format_func=display_label,
        )
    sample_files = files_by_label[chosen_class]
    with sample_col2:
        sample_index = st.number_input(
            f"Số thứ tự ảnh (1 – {len(sample_files)})",
            min_value=1, max_value=max(1, len(sample_files)),
            value=min(int(query.get("i", 1)), max(1, len(sample_files))),
        )
    if sample_files:
        sample_path = sample_files[int(sample_index) - 1]
        image_bytes, image_name = sample_path.read_bytes(), sample_path.name
        true_label = chosen_class
else:
    st.warning("Không tìm thấy thư mục dataset/test để lấy ảnh mẫu.")

if image_bytes is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Ảnh đầu vào")
        st.image(image_bytes, width="stretch")
        if true_label is not None:
            st.caption(f"Nhãn thật (để đối chiếu): {display_label(true_label)}")

        image_bgr = cv2.imdecode(
            np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR
        )
        if image_bgr is not None:
            fruit_mask, fruit_contour, _ = segment_fruit(image_bgr)
            overlay = image_bgr.copy()
            overlay[fruit_mask == 0] = (overlay[fruit_mask == 0] * 0.3).astype(np.uint8)
            cv2.drawContours(overlay, [fruit_contour], -1, (0, 0, 255), 3)
            st.image(
                cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                caption="Vùng quả được tách (dùng cho đặc trưng hình dạng)",
                width="stretch",
            )

    with col2:
        st.subheader("Kết quả phân loại")

        run_now = st.button("Phân loại ảnh", type="primary")
        # ?auto=1 trên URL: tự phân loại (tiện cho trình chiếu / chụp màn hình).
        if run_now or query.get("auto") == "1":
            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(image_name).suffix,
                ) as temp_file:
                    temp_file.write(image_bytes)
                    temp_path = temp_file.name

                start_feature = time.perf_counter()
                features = np.asarray(
                    extract_features(Path(temp_path)), dtype=np.float32
                )
                feature_time = time.perf_counter() - start_feature

                st.success("Đã xử lý ảnh thành công!")

                predictions = {}
                for name, model in models.items():
                    start_predict = time.perf_counter()
                    predictions[name] = (model.predict([features])[0], time.perf_counter() - start_predict)

                # Kết luận cuối: ưu tiên tác tử RL; nếu chưa có thì lấy đa số phiếu của 3 mô hình.
                if rl_bundle is not None:
                    final = predict_features_with_rl(features, list(models.values()), rl_bundle)
                    final_label = final["prediction"]
                    how = f"Theo tác tử RL (chọn tin mô hình {final['selected_model']})."
                else:
                    votes = Counter(str(p) for p, _ in predictions.values())
                    final_label = votes.most_common(1)[0][0]
                    how = "Theo đa số phiếu của 3 mô hình."
                show_fruit_card(final_label, how)
                st.divider()

                for name, (prediction, predict_time) in predictions.items():
                    st.markdown(f"### {name}")
                    st.write(f"Kết quả: **{display_label(prediction)}**")
                    st.write(f"Thời gian trích xuất đặc trưng: {feature_time:.6f} giây")
                    st.write(f"Thời gian dự đoán: {predict_time:.6f} giây")
                    st.write(
                        f"Tổng thời gian xử lý: "
                        f"**{feature_time + predict_time:.6f} giây**"
                    )
                    st.divider()

                st.subheader("Lựa chọn mô hình bằng Reinforcement Learning")
                if rl_bundle is None:
                    st.info(
                        "Chưa có agent RL. Chạy reinforcement_learning.py "
                        "để huấn luyện và lưu bộ lựa chọn mô hình."
                    )
                else:
                    start_rl = time.perf_counter()
                    rl_result = predict_features_with_rl(
                        features,
                        list(models.values()),
                        rl_bundle,
                    )
                    rl_time = time.perf_counter() - start_rl

                    st.write(
                        "Mô hình được agent lựa chọn: "
                        f"**{rl_result['selected_model']}**"
                    )
                    st.write(
                        "Kết quả do agent đưa ra: "
                        f"**{display_label(rl_result['prediction'])}**"
                    )
                    st.write("Dự đoán ban đầu của ba mô hình:")
                    for model_name, prediction in rl_result["all_model_predictions"].items():
                        st.write(f"- {model_name}: {display_label(prediction)}")
                    st.write(f"Thời gian agent xử lý: **{rl_time:.6f} giây**")
                    st.caption(
                        "Agent không huấn luyện lại KNN, SVM hoặc Random Forest. "
                        "Agent dùng phản hồi trên tập valid để học cách chọn một "
                        "trong ba mô hình dựa trên bộ dự đoán của chúng."
                    )

                st.divider()
                st.subheader("Phân cụm không giám sát bằng K-Means")
                if kmeans_bundle is None:
                    st.info(
                        "Chưa có mô hình K-Means. Chạy unsupervised_ml.py "
                        "để huấn luyện và lưu mô hình phân cụm."
                    )
                else:
                    scaler = kmeans_bundle["scaler"]
                    kmeans = kmeans_bundle["kmeans"]
                    cluster_to_label = kmeans_bundle["cluster_to_label"]

                    # KMeans yêu cầu cùng kiểu dữ liệu (float32/float64) với lúc fit.
                    scaled_features = scaler.transform([features]).astype(
                        kmeans.cluster_centers_.dtype
                    )
                    start_cluster = time.perf_counter()
                    cluster_id = int(kmeans.predict(scaled_features)[0])
                    cluster_time = time.perf_counter() - start_cluster

                    st.write(f"Ảnh được xếp vào: **Cụm {cluster_id + 1}**")
                    dominant_label = cluster_to_label.get(cluster_id)
                    if dominant_label is not None:
                        st.write(
                            "Nhãn chiếm đa số của cụm này trong tập train: "
                            f"**{display_label(dominant_label)}**"
                        )
                    st.caption(
                        "Lưu ý: K-Means chỉ tìm cụm dựa trên độ tương đồng đặc trưng, "
                        "không tự học tên loại quả hay mức chín/hỏng. Nhãn chiếm đa số "
                        "chỉ là cách diễn giải cụm dựa trên dữ liệu train."
                    )
                    st.write(f"Thời gian dự đoán cụm: {cluster_time:.6f} giây")

            except Exception as error:
                st.error(f"Không thể xử lý ảnh: {error}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
else:
    st.info("Vui lòng tải ảnh một quả lên hoặc chọn ảnh mẫu để bắt đầu phân loại.")

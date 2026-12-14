"""Bo sung Reinforcement Learning (RL) cho project phan loai chat luong trai cay.

Y tuong:
- KNN, SVM, Random Forest da duoc huan luyen tu phan hoc co giam sat (train_ml.py,
  chi dung tap train).
- Moi anh dau vao duoc ca 3 model du doan.
- Trang thai (state) la bo 3 nhan du doan cua KNN, SVM, RF.
- Hanh dong (action) la chon mot trong 3 model.
- Phan thuong (reward): +1 neu model duoc chon du doan dung, -1 neu sai.
- Agent hoc bang one-step Q-learning / contextual bandit tren tap valid.
- Danh gia cuoi cung tren tap test, khong dung test de huan luyen agent.

Cau truc thu muc mac dinh:
project/
    train_ml.py
    reinforcement_learning.py
    dataset/
        train|valid|test/<loai qua>/<ripe|rotten|unripe>/*.jpg
        (nhan = "<loai qua>_<chat luong>", vd. strawberry_rotten)
    models/
        knn.joblib, svm.joblib, random_forest.joblib

Trich xuat dac trung duoc import truc tiep tu train_ml.py de dam bao
dung CHINH XAC pipeline da dung khi huan luyen 3 model.
"""

from pathlib import Path
import random
import sys

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from train_ml import extract_features, load_split_features, task_accuracies


# =========================
# 1. CAU HINH DU AN
# =========================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Danh sach lop KHONG co dinh: lay tu chinh cac model da hoc (model.classes_),
# vi du ["apple_ripe", ..., "banana_unripe"] khi co nhieu loai qua.
CLASS_NAMES = []
MODEL_NAMES = ["KNN", "SVM", "Random Forest"]
MODEL_FILES = [
    MODEL_DIR / "knn.joblib",
    MODEL_DIR / "svm.joblib",
    MODEL_DIR / "random_forest.joblib",
]

# Tham so Q-learning
EPISODES = 500
LEARNING_RATE = 0.10
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
MIN_STATE_VISITS = 3
RANDOM_SEED = 42


# =========================
# 2. DOC DAC TRUNG TU DATASET
# =========================
def load_split(split_name):
    """Doc dataset/<split>/<class> bang dung pipeline (va cache) cua train_ml.py."""
    print(f"\nDang doc tap {split_name}:")
    X, y = load_split_features(split_name)
    current_classes = set(np.unique(y).tolist())
    if not current_classes <= set(CLASS_NAMES):
        raise ValueError(
            f"Cac lop trong {split_name} khong khop. "
            f"Can: {sorted(CLASS_NAMES)}, hien co: {sorted(current_classes)}"
        )
    print(f"Tap {split_name}: {len(y)} anh hop le, {X.shape[1]} dac trung/anh.")
    return X, np.asarray(y, dtype=str)


# =========================
# 3. NAP 3 MODEL DA HUAN LUYEN
# =========================
def load_supervised_models():
    models = []
    for model_path in MODEL_FILES:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay model: {model_path}\n"
                "Hay chay train_ml.py truoc de tao knn.joblib, svm.joblib "
                "va random_forest.joblib trong thu muc models."
            )
        models.append(joblib.load(model_path))
    CLASS_NAMES[:] = [str(c) for c in models[0].classes_]
    return models


def predict_with_all_models(models, X):
    """Moi cot cua ma tran la du doan tuong ung cua mot model."""
    prediction_columns = []
    for model_name, model in zip(MODEL_NAMES, models):
        try:
            predictions = model.predict(X)
        except Exception as exc:
            raise RuntimeError(
                f"Model {model_name} khong the du doan voi vector "
                f"{X.shape[1]} chieu. Kha nang cao model duoc huan luyen voi "
                "ham extract_features() cu; hay chay lai train_ml.py. "
                f"Chi tiet loi: {exc}"
            ) from exc
        prediction_columns.append(np.asarray(predictions, dtype=str))

    return np.column_stack(prediction_columns)


# =========================
# 4. MA HOA STATE CHO AGENT RL
# =========================
def encode_state(prediction_row, class_names=None):
    """Ma hoa 3 nhan du doan thanh 1 so nguyen (state).

    Voi K lop: state = a*K*K + b*K + c (giong doi so he co so K), nam trong 0..K^3-1.
    Vi du K=3: (ripe, rotten, unripe) = (0, 1, 2) -> 0*9 + 1*3 + 2 = 5.
    """
    class_names = class_names or CLASS_NAMES
    k = len(class_names)
    class_to_index = {name: index for index, name in enumerate(class_names)}
    try:
        a, b, c = [class_to_index[str(label)] for label in prediction_row]
    except KeyError as exc:
        raise ValueError(
            f"Model tra ve nhan '{exc.args[0]}' khong nam trong {class_names}. "
            "Hay kiem tra ten class trong dataset va model."
        ) from exc
    return a * k * k + b * k + c


def encode_all_states(predictions, class_names=None):
    return np.asarray([encode_state(row, class_names) for row in predictions], dtype=np.int32)


# =========================
# 5. HUAN LUYEN AGENT BANG Q-LEARNING
# =========================
def train_q_learning(predictions, y_true):
    """Hoc bang reward tu nhan dung/sai tren tap valid.

    Day la bai toan ra quyet dinh doc lap theo tung anh, nen dung gamma=0:
    agent chi can toi uu phan thuong cua hanh dong tren state hien tai.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    number_of_states = len(CLASS_NAMES) ** 3  # moi model co K kha nang -> K^3 bo du doan
    number_of_actions = len(MODEL_NAMES)  # 3 model

    q_table = np.zeros((number_of_states, number_of_actions), dtype=np.float32)
    states = encode_all_states(predictions)
    # So anh VALID rieng biet thuoc moi state (khong dem lap lai theo episode).
    state_sample_counts = np.bincount(states, minlength=number_of_states).astype(np.int32)

    epsilon = EPSILON_START
    number_of_samples = len(y_true)
    episode_rewards = []

    for episode in range(EPISODES):
        order = rng.permutation(number_of_samples)
        total_reward = 0.0

        for sample_index in order:
            state = int(states[sample_index])

            # Epsilon-greedy: thinh thoang thu action ngau nhien de kham pha.
            if rng.random() < epsilon:
                action = int(rng.integers(number_of_actions))
            else:
                best_actions = np.flatnonzero(
                    np.isclose(q_table[state], np.max(q_table[state]))
                )
                action = int(rng.choice(best_actions))

            # Reward: +1 neu model duoc chon du doan dung, -1 neu du doan sai.
            reward = 1.0 if str(predictions[sample_index, action]) == str(y_true[sample_index]) else -1.0
            total_reward += reward

            # One-step Q update (gamma = 0 vi moi anh la mot quyet dinh doc lap).
            q_table[state, action] += LEARNING_RATE * (
                reward - q_table[state, action]
            )

        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        episode_rewards.append(total_reward / number_of_samples)

        if (episode + 1) % 100 == 0:
            print(
                f"Episode {episode + 1:>3}/{EPISODES} | "
                f"epsilon = {epsilon:.3f} | "
                f"reward TB = {episode_rewards[-1]:+.3f}"
            )

    # Neu state it gap, agent se dung model co accuracy cao nhat tren valid.
    valid_accuracies = [
        accuracy_score(y_true, predictions[:, model_index])
        for model_index in range(number_of_actions)
    ]
    fallback_action = int(np.argmax(valid_accuracies))

    print("\nAccuracy cua tung model tren valid (dung de hoc agent):")
    for name, score in zip(MODEL_NAMES, valid_accuracies):
        print(f"  {name:>14}: {score:.4f}")
    print(f"Model fallback khi state it du lieu: {MODEL_NAMES[fallback_action]}")

    return q_table, state_sample_counts, fallback_action, episode_rewards


def choose_action(q_table, state_sample_counts, fallback_action, state,
                  min_visits=MIN_STATE_VISITS):
    if state_sample_counts[state] < min_visits:
        return int(fallback_action)
    return int(np.argmax(q_table[state]))


def choose_actions(q_table, state_sample_counts, fallback_action, predictions, class_names=None):
    states = encode_all_states(predictions, class_names)
    return np.asarray(
        [choose_action(q_table, state_sample_counts, fallback_action, s) for s in states],
        dtype=np.int32,
    )


def predict_features_with_rl(feature_vector, models, rl_bundle):
    """Chon model bang RL tu vector dac trung da duoc trich xuat.

    models: list [KNN, SVM, Random Forest] theo dung thu tu MODEL_NAMES.
    """
    X = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
    predictions = predict_with_all_models(models, X)[0]
    state = encode_state(predictions, list(rl_bundle["class_names"]))

    action = choose_action(
        rl_bundle["q_table"],
        rl_bundle["state_sample_counts"],
        int(rl_bundle["fallback_action"]),
        state,
        int(rl_bundle.get("min_state_visits", MIN_STATE_VISITS)),
    )

    return {
        "prediction": str(predictions[action]),
        "selected_model": MODEL_NAMES[action],
        "all_model_predictions": {
            name: str(prediction)
            for name, prediction in zip(MODEL_NAMES, predictions)
        },
    }


def predict_one_with_rl(image_path, models, rl_bundle):
    """Trich xuat dac trung tu duong dan anh roi du doan bang agent RL."""
    features = extract_features(image_path)
    return predict_features_with_rl(features, models, rl_bundle)


# =========================
# 6. DANH GIA AGENT TREN TEST
# =========================
def evaluate_agent(y_true, model_predictions, agent_predictions):
    print("\n========== KET QUA TREN TAP TEST ==========")
    scores = {}
    for model_index, model_name in enumerate(MODEL_NAMES):
        score = accuracy_score(y_true, model_predictions[:, model_index])
        scores[model_name] = score
        print(f"Accuracy {model_name:>14}: {score:.4f}")

    rl_accuracy = accuracy_score(y_true, agent_predictions)
    scores["RL Agent"] = rl_accuracy
    print(f"Accuracy {'RL Agent':>14}: {rl_accuracy:.4f}")
    fruit_acc, quality_acc = task_accuracies(y_true, agent_predictions)
    scores["RL Agent - loai qua"] = fruit_acc
    scores["RL Agent - chat luong"] = quality_acc
    print(f"RL Agent: dung LOAI QUA {fruit_acc:.4f} | dung CHAT LUONG {quality_acc:.4f}")

    print("\nClassification report - RL Agent:")
    print(
        classification_report(
            y_true,
            agent_predictions,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    print(f"Confusion matrix - RL Agent (thu tu: {', '.join(CLASS_NAMES)}):")
    print(confusion_matrix(y_true, agent_predictions, labels=CLASS_NAMES))
    return scores


# =========================
# 7. CHUONG TRINH CHINH
# =========================
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("========== BO SUNG REINFORCEMENT LEARNING ==========")
    print("Dang nap cac model KNN, SVM, Random Forest...")
    models = load_supervised_models()

    print("\nDang doc tap valid de huan luyen agent...")
    X_valid, y_valid = load_split("valid")
    valid_predictions = predict_with_all_models(models, X_valid)

    q_table, state_sample_counts, fallback_action, episode_rewards = train_q_learning(
        valid_predictions, y_valid
    )

    print("\nDang doc tap test de danh gia agent...")
    X_test, y_test = load_split("test")
    test_predictions = predict_with_all_models(models, X_test)
    selected_actions = choose_actions(
        q_table, state_sample_counts, fallback_action, test_predictions
    )
    rl_predictions = np.asarray(
        [test_predictions[i, action] for i, action in enumerate(selected_actions)],
        dtype=str,
    )

    test_scores = evaluate_agent(y_test, test_predictions, rl_predictions)

    # Luu agent RL de co the su dung lai trong Streamlit.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    rl_model_path = MODEL_DIR / "rl_selector.joblib"
    rl_bundle = {
        "q_table": q_table,
        "state_sample_counts": state_sample_counts,
        "fallback_action": fallback_action,
        "min_state_visits": MIN_STATE_VISITS,
        "class_names": list(CLASS_NAMES),
        "model_names": MODEL_NAMES,
        "method": "One-step Q-learning / contextual bandit",
        "episode_rewards": episode_rewards,
        "test_accuracy": test_scores,
    }
    joblib.dump(rl_bundle, rl_model_path)
    print(f"\nDa luu agent RL tai: {rl_model_path}")

    print(
        "Luu y: tap valid da duoc dung de hoc agent; tap test chi dung "
        "de danh gia cuoi cung. Khong nen chinh tham so dua tren ket qua test."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nLOI: {error}")
        sys.exit(1)

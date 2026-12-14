"""Chuẩn bị bộ dữ liệu 3 loại quả: chuối + dâu tây + bơ.

Cấu trúc sau khi chạy:
    dataset/<split>/<loại quả>/<chất lượng>/*.jpg
    split      = train | valid | test
    loại quả   = banana | strawberry | avocado
    chất lượng = ripe (tốt, chín) | rotten (hư hỏng) | unripe (chưa chín)

Nguồn ảnh dâu tây và bơ (ảnh CHỤP THẬT, không phải ảnh tự tạo):
    Kamat và cộng sự (2025), "Comprehensive Dataset on Ripening Stages of Strawberries
    and Avocados From Unripe to Rotten", tạp chí Data in Brief (Elsevier), giấy phép CC BY 4.0.
    Ảnh gốc + nhãn YOLO đặt trong raw_data/strawberry_avocado/{images,labels}.

Nhãn YOLO: mỗi ảnh có 1 file .txt, mỗi dòng là 1 quả:  lớp  cx  cy  w  h
    (cx, cy) = tâm khung, (w, h) = rộng/cao khung, tất cả chia cho kích thước ảnh (0..1).
    Lớp: 0 dâu chưa chín, 1 dâu chín một phần, 2 dâu chín, 3 dâu hỏng,
         4 bơ chưa chín,  5 bơ chín một phần,  6 bơ chín,  7 bơ hỏng.

Nguồn ảnh chuối: bộ dữ liệu ban đầu của đề tài (xuất từ Roboflow, chia sẵn train/valid/test),
    bản đầy đủ giữ trong raw_data/banana_roboflow/<split>/<chất lượng>/.

Các bước:
 1. CÂN BẰNG CHUỐI. Bộ chuối gốc có ~3 150 quả, gấp 10–18 lần dâu/bơ, và trong train mỗi quả
    có 3 bản sao do Roboflow tăng cường (cùng phần tên trước ".rf.").
    - Mỗi quả chỉ lấy 1 ảnh (bỏ bản sao).
    - Lấy ngẫu nhiên (seed 42) BANANA_PER_CLASS quả mỗi mức: train 300, valid 60, test 60
      (giữ tỉ lệ ~70/15/15 như dâu và bơ). Giữ nguyên tập train/valid/test của Roboflow
      nên quả ở test không bao giờ có mặt ở train.
 2. Xoay ảnh theo EXIF (điện thoại lưu ảnh "nằm ngang" kèm cờ xoay; nhãn được vẽ trên ảnh
    ĐÃ xoay – đã kiểm tra bằng mắt), rồi cắt từng khung thành một ảnh 1 quả.
    Bỏ lớp 1 và 5 ("chín một phần") vì đề tài chỉ có 3 mức.
    Bỏ 24 khung lớp 0 thực chất là HOA dâu (không phải quả) – lọc bằng mắt, xem FLOWER_BOXES.
 3. Gom nhóm ảnh gần trùng: tác giả chụp cùng một quả nhiều lần (chụp liên tiếp) và
    còn thay nền màu cho cùng một ảnh. Nếu một bản nằm ở train, bản kia ở test thì điểm
    test bị "thổi phồng". Ta so phần giữa của các quả cắt (ảnh xám 16x16, cho phép lật/xoay);
    hai ảnh gốc giống nhau >= DUP_SIMILARITY được nối vào cùng một nhóm.
 4. Chia train/valid/test = 70/15/15 THEO NHÓM (cả nhóm luôn nằm chung một tập),
    phân tầng theo lớp, seed 42.
 5. Chỉ tập train: thêm 3 bản lật/xoay của mỗi ảnh cắt (lật ngang, lật dọc, xoay 180°).
    Đây là biến đổi hình học của ảnh thật, không sinh ảnh mới. valid/test giữ nguyên.

Chạy:  python prepare_dataset.py
"""
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
RAW_DIR = BASE_DIR / "raw_data" / "strawberry_avocado"
BANANA_RAW_DIR = BASE_DIR / "raw_data" / "banana_roboflow"
BANANA_PER_CLASS = {"train": 300, "valid": 60, "test": 60}

SPLITS = ["train", "valid", "test"]
QUALITIES = ["ripe", "rotten", "unripe"]
CLASS_MAP = {
    0: ("strawberry", "unripe"),
    2: ("strawberry", "ripe"),
    3: ("strawberry", "rotten"),
    4: ("avocado", "unripe"),
    6: ("avocado", "ripe"),
    7: ("avocado", "rotten"),
}  # lớp 1, 5 (chín một phần) bị bỏ
NEW_FRUITS = sorted({fruit for fruit, _ in CLASS_MAP.values()})
SPLIT_RATIO = (0.70, 0.15, 0.15)
MARGIN = 0.05          # nới khung thêm 5% mỗi phía để còn chút nền cho bước tách quả
MIN_SIDE = 40          # px trên ảnh gốc – khung nhỏ hơn thì quá ít chi tiết
OUT_LONG_SIDE = 416    # cạnh dài của ảnh lưu ra, cùng cỡ với ảnh chuối
SEED = 42
DUP_SIMILARITY = 0.90  # độ giống (cosine) của vân tay phần giữa quả để coi là "cùng một quả"

# Khung lớp 0 thực chất là hoa dâu (đã xem từng ảnh) – "<tên ảnh>_box<thứ tự khung>"
FLOWER_BOXES = {
    "IMG_896_box1", "IMG_896_box2", "IMG_898_box0", "IMG_899_box1", "IMG_902_box1",
    "IMG_904_box0", "IMG_910_box0", "IMG_911_box0", "IMG_911_box1", "IMG_912_box0",
    "IMG_912_box1", "IMG_913_box3", "IMG_916_box0", "IMG_919_box1", "IMG_921_box0",
    "IMG_1215_box0", "IMG_1223_box0", "IMG_1223_box1", "IMG_1225_box0", "IMG_1225_box1",
    "IMG_1233_box0", "IMG_1238_box0", "IMG_1241_box0", "IMG_1241_box1",
}


def build_banana():
    """Chép một phần cân bằng của ảnh chuối từ raw_data/banana_roboflow vào dataset."""
    rng = random.Random(SEED)
    print(f"{'Tập':<7}{'Chuối':<9}{'ảnh':>6}{'quả gốc':>9}{'lấy':>6}")
    for split in SPLITS:
        for quality in QUALITIES:
            source = BANANA_RAW_DIR / split / quality
            target = DATA_DIR / split / "banana" / quality
            shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True)
            files = sorted(source.glob("*.jpg"))
            one_per_fruit = {}
            for path in files:  # "<tên gốc>_jpg.rf.<mã>.jpg": các bản sao chung <tên gốc>
                one_per_fruit.setdefault(path.name.split(".rf.")[0], path)
            originals = sorted(one_per_fruit.values())
            chosen = rng.sample(originals, min(BANANA_PER_CLASS[split], len(originals)))
            for path in chosen:
                shutil.copy2(path, target / path.name)
            print(f"{split:<7}{quality:<9}{len(files):>6}{len(originals):>9}{len(chosen):>6}")


def read_boxes(label_path):
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        if cls in CLASS_MAP:
            boxes.append((cls, *map(float, parts[1:])))
    return boxes


def center_descriptor(crop):
    """Vân tay của quả: phần giữa (50%) của ảnh cắt, xám, 16x16, chuẩn hoá.
    Phần giữa gần như toàn là quả nên đổi nền không làm vân tay thay đổi."""
    w, h = crop.size
    small = crop.crop((w * 0.25, h * 0.25, w * 0.75, h * 0.75)).convert("L").resize((16, 16))
    v = np.asarray(small, np.float32).ravel()
    v -= v.mean()
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def group_near_duplicates(crops):
    """crops: list (tên ảnh gốc, lớp, ảnh cắt). Trả về {tên ảnh gốc: mã nhóm}."""
    names = sorted({name for name, _, _ in crops})
    parent = {n: n for n in names}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    base = np.stack([center_descriptor(c) for _, _, c in crops])
    variants = [np.stack([center_descriptor(t(c)) for t in (lambda x: x, *AUGMENTS.values())])
                for _, _, c in crops]
    for i, v in enumerate(variants):
        sims = (v @ base.T).max(axis=0)          # giống nhất trong 4 kiểu lật/xoay
        for j in np.nonzero(sims >= DUP_SIMILARITY)[0]:
            a, b = find(crops[i][0]), find(crops[j][0])
            if a != b:
                parent[a] = b
    return {n: find(n) for n in names}


def split_by_group(crops, groups):
    """Chia nhóm vào train/valid/test, trong từng lớp chính, sao cho số ẢNH CẮT gần 70/15/15."""
    members = {}
    for name, cls, _ in crops:
        members.setdefault(groups[name], []).append(cls)
    by_class = {}
    for gid, classes in sorted(members.items()):
        main_class = max(set(classes), key=lambda c: (classes.count(c), -c))
        by_class.setdefault(main_class, []).append(gid)
    rng = random.Random(SEED)
    assignment = {}
    for cls, gids in sorted(by_class.items()):
        rng.shuffle(gids)
        total = sum(len(members[g]) for g in gids)
        done = 0
        for gid in gids:
            share = done / total
            assignment[gid] = ("train" if share < SPLIT_RATIO[0] else
                               "valid" if share < SPLIT_RATIO[0] + SPLIT_RATIO[1] else "test")
            done += len(members[gid])
    return {name: assignment[gid] for name, gid in groups.items()}


def crop_box(image, cx, cy, w, h):
    W, H = image.size
    w, h = w * (1 + 2 * MARGIN), h * (1 + 2 * MARGIN)
    left, top = max(0, (cx - w / 2) * W), max(0, (cy - h / 2) * H)
    right, bottom = min(W, (cx + w / 2) * W), min(H, (cy + h / 2) * H)
    if min(right - left, bottom - top) < MIN_SIDE:
        return None
    crop = image.crop((round(left), round(top), round(right), round(bottom)))
    scale = OUT_LONG_SIDE / max(crop.size)
    if scale < 1:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                           Image.LANCZOS)
    return crop


AUGMENTS = {
    "flipH": lambda im: ImageOps.mirror(im),
    "flipV": lambda im: ImageOps.flip(im),
    "rot180": lambda im: im.rotate(180),
}


def build_new_fruits():
    for split in SPLITS:
        for fruit in NEW_FRUITS:
            shutil.rmtree(DATA_DIR / split / fruit, ignore_errors=True)

    # 1) Cắt tất cả khung (giữ trong bộ nhớ, ảnh cắt <= 416 px)
    crops = []           # (tên ảnh gốc, lớp YOLO, ảnh cắt, số thứ tự khung)
    skipped = flowers = 0
    for label_path in sorted((RAW_DIR / "labels").glob("*.txt")):
        image_path = RAW_DIR / "images" / (label_path.stem + ".jpg")
        if not image_path.exists():
            continue  # nhãn thừa không có ảnh
        boxes = read_boxes(label_path)
        if not boxes:
            continue
        name = label_path.stem
        with Image.open(image_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        for k, (cls, cx, cy, w, h) in enumerate(boxes):
            if f"{name}_box{k}" in FLOWER_BOXES:
                flowers += 1
                continue
            crop = crop_box(image, cx, cy, w, h)
            if crop is None:
                skipped += 1
                continue
            crops.append((name, cls, crop, k))

    # 2) Gom ảnh gần trùng thành nhóm, 3) chia theo nhóm
    groups = group_near_duplicates([(n, c, im) for n, c, im, _ in crops])
    assignment = split_by_group([(n, c, im) for n, c, im, _ in crops], groups)

    # 4) Lưu ra thư mục (train có thêm 3 bản lật/xoay)
    counts = {}
    for name, cls, crop, k in crops:
        split = assignment[name]
        fruit, quality = CLASS_MAP[cls]
        folder = DATA_DIR / split / fruit / quality
        folder.mkdir(parents=True, exist_ok=True)
        crop.save(folder / f"{name}_box{k}.jpg", quality=95)
        key = (split, fruit, quality)
        counts[key] = counts.get(key, 0) + 1
        if split == "train":
            for tag, transform in AUGMENTS.items():
                transform(crop).save(folder / f"{name}_box{k}_{tag}.jpg", quality=95)
            counts[key] += len(AUGMENTS)

    n_images = len(groups)
    n_groups = len(set(groups.values()))
    biggest = max(list(groups.values()).count(g) for g in set(groups.values()))
    print(f"Ảnh gốc dùng được: {n_images}  |  nhóm sau khi gom ảnh gần trùng: {n_groups} "
          f"(nhóm lớn nhất {biggest} ảnh)")
    print(f"Khung bỏ vì là hoa: {flowers}  |  bỏ vì quá nhỏ: {skipped}  |  quả giữ lại: {len(crops)}")
    print(f"\n{'Tập':<7}{'Quả':<12}{'Chất lượng':<11}{'Số ảnh':>7}")
    for (split, fruit, quality), n in sorted(counts.items()):
        print(f"{split:<7}{fruit:<12}{quality:<11}{n:>7}")


def write_sources():
    (DATA_DIR / "NGUON_DU_LIEU.md").write_text(
        "# Nguồn dữ liệu\n\n"
        "- **Chuối**: bộ dữ liệu ban đầu của đề tài (xuất từ Roboflow, đã chia sẵn train/valid/test, "
        "ảnh 416x416). Bản đầy đủ ở raw_data/banana_roboflow.\n"
        "  - Mỗi quả chỉ lấy 1 ảnh (train của Roboflow có 3 bản sao tăng cường cho mỗi quả).\n"
        "  - Cân bằng với dâu/bơ: lấy ngẫu nhiên 300 / 60 / 60 quả mỗi mức cho train / valid / test "
        "(seed 42), giữ nguyên cách chia của Roboflow.\n"
        "- **Dâu tây, bơ**: Kamat et al. (2025), *Comprehensive Dataset on Ripening Stages of "
        "Strawberries and Avocados From Unripe to Rotten*, Data in Brief (Elsevier), giấy phép "
        "CC BY 4.0. Ảnh chụp thật bằng điện thoại, có nhãn khung YOLO.\n"
        "  - Đã xoay ảnh theo EXIF rồi cắt từng khung (nới 5%) thành ảnh 1 quả, cạnh dài 416 px.\n"
        "  - Bỏ 2 lớp \"chín một phần\" (lớp 1 và 5) vì đề tài chỉ có 3 mức.\n"
        "  - Bỏ 24 khung lớp \"dâu chưa chín\" thực chất là hoa dâu (lọc bằng mắt).\n"
        "  - Gom các ảnh gần trùng (chụp liên tiếp, cùng quả bị thay nền) thành nhóm; chia "
        "70/15/15 theo NHÓM, phân tầng theo lớp, seed 42.\n"
        "  - Chỉ tập train có thêm 3 bản lật ngang / lật dọc / xoay 180° của mỗi ảnh cắt.\n"
        "  - Hạn chế: cùng một quả dâu được chụp lại qua nhiều ngày, nên ảnh của cùng một quả "
        "vẫn có thể có mặt ở cả train và test.\n",
        encoding="utf-8",
    )


def main():
    build_banana()
    build_new_fruits()
    write_sources()
    print("\nXong. Cấu trúc: dataset/<split>/<loại quả>/<chất lượng>/ – nhãn mô hình = <chất lượng>")


if __name__ == "__main__":
    main()

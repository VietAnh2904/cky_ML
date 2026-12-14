"""Thông tin về các loại quả và các mức chất lượng (dùng cho giao diện và báo cáo).

Nhãn trong mô hình có dạng "<loại quả>_<chất lượng>", ví dụ "banana_ripe".
Thư mục dữ liệu tương ứng: dataset/<split>/<loại quả>/<chất lượng>/.
"""

QUALITY_INFO = {
    "ripe": {
        "vi": "Tốt (chín)",
        "action": "Đạt chuẩn – đóng gói, đưa đi phân phối.",
    },
    "unripe": {
        "vi": "Chưa chín",
        "action": "Chưa đạt – chuyển sang khu ủ/bảo quản chờ chín.",
    },
    "rotten": {
        "vi": "Hư hỏng",
        "action": "Loại bỏ ngay – tránh nấm mốc lây sang quả khác.",
    },
}

# "climacteric" (hô hấp đột biến): quả vẫn tự chín tiếp sau khi hái nhờ khí ethylene.
FRUIT_INFO = {
    "banana": {
        "vi": "Chuối", "en": "Banana", "scientific": "Musa spp. (chuối tiêu: Musa acuminata)",
        "family": "Họ Chuối (Musaceae)", "origin": "Đông Nam Á",
        "nutrition": "Giàu kali, vitamin B6, vitamin C và chất xơ.",
        "ripening": "Chín tiếp sau thu hoạch (quả hô hấp đột biến) – chuối xanh để ở nhiệt độ phòng sẽ vàng dần.",
        "signs": {
            "unripe": "Vỏ xanh, quả cứng, ruột nhiều tinh bột, vị chát.",
            "ripe": "Vỏ vàng đều, có thể lấm tấm chấm nâu nhỏ; ruột mềm, ngọt.",
            "rotten": "Vỏ thâm đen thành mảng lớn, quả nhũn, chảy nước hoặc có mốc.",
        },
        "storage": "Để nơi thoáng mát; không cho chuối còn xanh vào tủ lạnh (vỏ bị thâm do lạnh).",
    },
    "strawberry": {
        "vi": "Dâu tây", "en": "Strawberry", "scientific": "Fragaria × ananassa",
        "family": "Họ Hoa hồng (Rosaceae)",
        "origin": "Giống lai tạo ở châu Âu (thế kỷ 18) từ hai loài dâu châu Mỹ",
        "nutrition": "Giàu vitamin C, mangan và anthocyanin (sắc tố đỏ chống oxy hóa).",
        "ripening": "KHÔNG chín tiếp sau khi hái (quả không hô hấp đột biến) – phải hái đúng lúc chín.",
        "signs": {
            "unripe": "Quả xanh hoặc trắng, cứng, chua.",
            "ripe": "Đỏ tươi đều tới cuống, bóng, thơm.",
            "rotten": "Mốc xám/trắng (nấm Botrytis), quả nhũn, chảy nước.",
        },
        "storage": "Bảo quản lạnh, dùng trong vài ngày; chỉ rửa ngay trước khi ăn.",
        # Dâu không chín tiếp sau khi hái nên không thể "ủ chờ chín" như chuối, bơ.
        "actions": {
            "unripe": "Chưa đạt – dâu KHÔNG chín tiếp sau khi hái: loại khỏi hàng bán tươi, "
                      "chuyển sang chế biến (mứt, siro) hoặc loại bỏ.",
        },
    },
    "avocado": {
        "vi": "Bơ", "en": "Avocado", "scientific": "Persea americana",
        "family": "Họ Long não (Lauraceae)", "origin": "Trung Mỹ – Mexico",
        "nutrition": "Giàu chất béo không bão hòa đơn, kali, vitamin E, K và chất xơ.",
        "ripening": "Chỉ chín sau khi hái (quả hô hấp đột biến); bơ Hass chuyển từ xanh sang tím đen khi chín.",
        "signs": {
            "unripe": "Vỏ xanh, quả rất cứng.",
            "ripe": "Bơ Hass: vỏ tím đen; bóp nhẹ thấy hơi mềm đều.",
            "rotten": "Vỏ nhăn, nhũn, có đốm/mốc, ruột thâm đen.",
        },
        "storage": "Để chín ở nhiệt độ phòng; đã chín thì cho vào tủ lạnh.",
    },
}


def split_label(label):
    """'banana_ripe' -> ('banana', 'ripe'). Nhãn cũ chỉ có chất lượng -> (None, 'ripe')."""
    label = str(label)
    if "_" in label:
        fruit, quality = label.rsplit("_", 1)
        return fruit, quality
    return None, label


def fruit_name(fruit):
    return FRUIT_INFO.get(fruit, {}).get("vi", str(fruit))


def quality_name(quality):
    return QUALITY_INFO.get(quality, {}).get("vi", str(quality))


def handling_action(fruit, quality):
    """Cách xử lý trên dây chuyền: ưu tiên lời khuyên riêng của loại quả (nếu có)."""
    specific = FRUIT_INFO.get(fruit, {}).get("actions", {}).get(quality)
    return specific or QUALITY_INFO.get(quality, {}).get("action")


def display_label(label):
    """'banana_ripe' -> 'Chuối – Tốt (chín)'."""
    fruit, quality = split_label(label)
    if fruit is None:
        return quality_name(quality)
    return f"{fruit_name(fruit)} – {quality_name(quality)}"

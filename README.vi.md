<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/hero-light.svg">
    <img src="assets/brand/hero-light.png" width="800" alt="deRhodes: khôi phục dấu tiếng Việt">
  </picture>
</h1>

[English](README.md) · **Tiếng Việt**

</div>

deRhodes khôi phục dấu cho văn bản tiếng Việt gõ không dấu: `toi yeu viet nam` thành `tôi yêu việt nam`. Thư viện viết hoàn toàn bằng Python, dùng mô hình n-gram, chạy trên CPU và chỉ phụ thuộc `marisa-trie`. Trên 3.000 câu kiểm tra chưa dùng khi xây dựng mô hình, deRhodes khôi phục đúng 97,44% số từ (khoảng tin cậy 95%: 97,26 đến 97,62).

Tên thư viện lấy cảm hứng từ Alexandre de Rhodes (Đắc Lộ), tác giả cuốn từ điển năm 1651 góp phần định hình chữ Quốc ngữ, dựa trên công trình của Francisco de Pina, Gaspar do Amaral và những người khác. Tên cũ của thư viện là `vndiacritics`.

## Cài đặt

Cần Python 3.11 trở lên và một bộ dữ liệu n-gram. Dữ liệu không được phát hành kèm, nên bạn cần tự tạo một lần:

```bash
git clone https://github.com/dmoreq/derhodes && cd derhodes
python -m venv .venv && source .venv/bin/activate
pip install -e .
./scripts/fetch_corpus.sh
```

Bước tạo dữ liệu tải khoảng 3 GB, cần tối đa 14 GB dung lượng tạm và mất từ 40 phút trở lên. Máy cần có sẵn `curl`, `unzip` và [`uv`](https://docs.astral.sh/uv/).

## Sử dụng

```python
from derhodes import Model

model = Model.load()

model.restore("toi yeu viet nam")  # 'tôi yêu việt nam'
model.restore("Hop dong so 02/HD/2025")  # 'Hợp đồng số 02/HD/2025'
model.restore("toi yeu viet nam", case="correct")  # 'Tôi yêu Việt Nam'
```

```bash
echo "co dau mac ao trang" | derhodes              # cô dâu mặc áo trắng
```

- Khoảng trắng, dấu câu, số và URL được giữ nguyên.
- `case="correct"` khôi phục thêm chữ hoa.
- **Không dùng cho văn bản đã có dấu.** deRhodes bỏ qua dấu có sẵn và chọn lại từ đầu, nên từ đang đúng có thể thành sai.

## Độ chính xác

| Loại văn bản | Số từ | Độ chính xác | Khuyến nghị |
|---|---:|---:|---|
| Pháp luật, hành chính | 24.757 | 98,67% | Dùng được; soát lại nơi một từ có thể đổi nghĩa |
| Bách khoa (Wikipedia) | 19.663 | 96,62% | Dùng được; kiểm tra tên riêng |
| Hội thoại (phụ đề phim) | 10.241 | 96,05% | Dùng được với câu đầy đủ; kiểm tra tin nhắn ngắn |
| Tin tức, truyện kể (UD-VTB) | 26.868 | 92,82% | Nên soát lại, nhất là tên người |

Ba dòng đầu đo trên tập `test`. Dòng cuối đo trên một nguồn không có trong dữ liệu huấn luyện, nhưng một phần nguồn này đã được dùng để chọn tham số. Trên bộ đánh giá công khai `nrl-ai/vn-diacritic-eval`, deRhodes đạt 93,96%.

Phương pháp đo và phần so sánh với các mô hình khác nằm trong [EVALUATION.md](docs/EVALUATION.md) (tiếng Anh).

## Hạn chế

- **Tên riêng** trùng với từ thông dụng dễ bị sai, ví dụ `Tom` thành `Tôm`. Giữ chữ hoa trong câu giúp nhận ra tên tốt hơn.
- **Câu quá ngắn** thiếu ngữ cảnh: `chao ban` thành `chào bán` thay vì `chào bạn`.
- **Bộ nhớ:** cần khoảng 1,2 GB, và khoảng 2,4 GB sau lần đầu dùng `case="correct"`.
- **Văn bản pháp lý, y tế, tài chính:** luôn đọc lại kết quả.

## Tài liệu

Tài liệu chi tiết bằng tiếng Anh: [hướng dẫn sử dụng](docs/USAGE.md), [phương pháp](docs/METHOD.md), [đánh giá](docs/EVALUATION.md), [nguồn dữ liệu](CORPORA.md).

## Giấy phép

Mã nguồn dùng [giấy phép MIT](LICENSE). Dữ liệu được tạo trên máy của bạn từ các nguồn bên thứ ba và không được phát hành lại. Một nguồn không nêu giấy phép, nên hãy đọc [CORPORA.md](CORPORA.md) trước khi chia sẻ dữ liệu đã tạo.

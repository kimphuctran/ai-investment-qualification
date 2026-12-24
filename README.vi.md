# Đầu tư AI và cam kết tài chính

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

**Kim Phuc Tran**

Trợ cấp công, vốn đối ứng tư nhân, quyền yêu cầu thẩm định lại và năng lực hữu hạn của tổ chức cùng quyết định đầu tư và mức dịch vụ đáp ứng điều kiện ra sao?

![Biên đầu tư](docs/assets/preview.jpg)

**Ứng dụng tương tác** · <https://kimphuctran.github.io/ai-investment-qualification/?lang=vi>

Mở `docs/index.html` trên máy. Đồ thị và các điều khiển hoạt động không cần máy chủ. Chọn tình huống đã lưu. Ví dụ về cam kết tài chính áp dụng công thức giải tích được nêu. Có thể tải các bảng nguồn dưới dạng CSV.

- So sánh ba dạng lợi suất tư nhân, bốn mức năng lực thẩm định và bảy mức tài trợ.
- Thay đổi thặng dư tham gia trong ví dụ giải chính xác với hai dự án. Xem cách phân bổ trợ cấp và mức dịch vụ đủ điều kiện.
- So sánh quỹ đạo phục hồi trong chín kỳ của ba hợp đồng, mỗi hợp đồng có tổng ngân sách riêng.
- Xem trọng số chuẩn hóa của 27 nước EU, tập trung vào Pháp, Đức và Bỉ.

## Cấu trúc kho

| Thư mục | Chức năng |
|---|---|
| `demo_tools/` | Chuẩn bị và kiểm tra dữ liệu cho giao diện |
| `docs/` | Ứng dụng, biểu đồ và dữ liệu tải xuống |
| `qualification_contracts/` | Mã tái lập, đầu vào cố định và kết quả |
| `qualification_contracts/contract_study/` | Biên tài trợ, danh mục và phục hồi |
| `qualification_contracts/source_data/` | Quan sát, trọng số và nguồn gốc |
| `qualification_contracts/incentives/` | Kiểm tra độc lập cơ chế khuyến khích |
| `qualification_contracts/qualification/` | Năng lực, phục hồi và quan hệ phụ thuộc |

## Tái lập

**2.0.0** · [`42f700041305bd524870d06131e3e1e480e416ff`](https://github.com/kimphuctran/ai-investment-qualification/tree/42f700041305bd524870d06131e3e1e480e416ff/qualification_contracts)

Từ thư mục gốc, kiểm tra tệp trước khi tính lại kết quả.

```bash
cd qualification_contracts
sha256sum --check SHA256SUMS.txt
```

Quay lại thư mục gốc để chạy quy trình tái lập.

```bash
cd qualification_contracts
python -m pip install -r requirements.txt
python contract_study/run_contract_study.py
python contract_study/portfolio_selection.py
python contract_study/recovery_paths.py
python verify_results.py
```

[Hướng dẫn tái lập](qualification_contracts/README.md) nêu các bước kiểm tra độc lập. Sau khi cài thư viện, có thể chạy ngoại tuyến với dữ liệu đầu vào cố định. Tính toán trên không gian trạng thái hữu hạn dùng quy hoạch tuyến tính và quy hoạch nguyên hỗn hợp. Sai số số học và thời gian chạy phụ thuộc nền tảng được ghi riêng.

## Diễn giải và nguồn dữ liệu

[Dữ liệu Eurostat](https://doi.org/10.2908/ISOC_EB_AI) là tỷ lệ doanh nghiệp có từ 10 đến 49 lao động sử dụng AI năm 2024 tại 27 quốc gia EU. Tỷ lệ này tạo trọng số phơi nhiễm cho mục tiêu dịch vụ công với các nhóm có quy mô bằng nhau. Chi phí, lợi suất, mất điều kiện, xác suất thẩm định thành công và năng lực là giả định mô hình. Tiền và thời gian dùng đơn vị mô hình. Các kịch bản chưa được hiệu chuẩn theo chương trình đầu tư quốc gia. [Nguồn dữ liệu](qualification_contracts/source_data/PROVENANCE.md).

Trích dẫn theo [`CITATION.cff`](CITATION.cff) và ghi rõ commit đã dùng. Dữ liệu tuân theo điều kiện tái sử dụng của nhà cung cấp. Phông Lato dùng giấy phép SIL Open Font License 1.1 tại `docs/assets/fonts/`.

Kim Phuc Tran · [0000-0002-6005-1497](https://orcid.org/0000-0002-6005-1497) · kim-phuc.tran@ensait.fr

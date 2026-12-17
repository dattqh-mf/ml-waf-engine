# ML-WAF Engine

WAF ứng dụng Machine Learning phát hiện tấn công Web (SQLi, XSS, Command Injection, Path Traversal, Brute Force).
Hai model trong một bundle: **payload** (TF-IDF char n-gram + Logistic Regression, đa lớp) và **bruteforce**
(Random Forest trên đặc trưng hành vi theo IP). Chuẩn hóa nằm trong pipeline sklearn → không lệch train/serve.

## Chạy trên Ubuntu VM (clone từ git)

Mình code trên Win11, nhưng train/thu dữ liệu trên Ubuntu `192.168.148.128`. `data/**` và `artifacts/models,reports`
không nằm trong git (tái tạo được) — clone xong chạy lại từ đầu:

```bash
git clone <repo> && cd ml-waf-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make all        # download + data + train + compare + test  (một lệnh, ~vài phút)
make serve      # dashboard: http://127.0.0.1:5000/dashboard
```

`make all` = tải dataset công khai (CSIC 2010, HttpParams, FWAF) → dựng train/val/test → train + tune ngưỡng
→ sinh so sánh trước/sau → chạy test.

## Vòng lặp thu dữ liệu thật rồi học lại

1. **Bật WAF trước web nạn nhân** (DVWA `:8080→:8081`, Juice Shop `:3000→:3001`): `bash deploy/run_lab.sh`.
   Mỗi request đi qua được ghi vào `data/01_raw/captured/*.jsonl`.
2. **Tấn công từ Kali** `192.168.148.129` (thư mục `../ml_attacker/`) — traffic mang IP kẻ tấn công thật.
   Duyệt web bình thường từ IP lành (`192.168.148.1`) để có nhãn `normal`.
3. **Học lại từ dữ liệu vừa thu + nguồn gốc:**
   ```bash
   ATTACKER=192.168.148.129 BENIGN=192.168.148.1 make retrain
   ```
   (gán nhãn theo *ai gửi / gửi đâu*, không theo verdict của WAF → không dạy model lỗi của chính nó).
4. Mở lại dashboard → tab **So sánh trước/sau** và **Tiến trình qua các lần huấn luyện** để thấy recall lên,
   FPR xuống sau mỗi lần retrain. Đây là bằng chứng "model học đúng hướng" cho hội đồng.

### Retrain thế nào để model GIỎI HƠN qua từng lần (không chỉ chạy lại)

Mỗi lần retrain chỉ cải thiện nếu **dữ liệu thu được dạy model thứ nó CHƯA biết**. Làm đúng thứ tự:

1. **Tấn công đa dạng, không lặp.** Dùng đủ `--types` kể cả `extra` (SSTI/NoSQLi/XXE…) và đổi payload/endpoint mỗi lần. Bắn lại y hệt 1000 lần không dạy thêm gì (cleaner khử trùng lặp hết).
2. **Có traffic normal thật kèm theo.** Duyệt web bình thường từ IP lành (`BENIGN`) song song khi tấn công. Model cần học ranh giới normal↔attack; thiếu normal → FPR tăng. (socket.io/polling lặp đã bị cap 5/dạng nên không làm loãng.)
3. **Gán nhãn chuẩn — đây là chỗ hay sai nhất:**
   - `ATTACKER` = **chỉ** IP Kali. `BENIGN` = IP máy duyệt thật. **Đừng bao giờ** để IP victim (`192.168.148.128`) vào `BENIGN`.
   - Trang nào không nằm trong map mặc định (vd Juice Shop) phải khai: `MAP="/rest/products/search=sqli"` → `ATTACKER=… BENIGN=… MAP="…" make retrain`.
   - Request không khớp ai/đâu sẽ bị **bỏ qua** (không đoán bừa) — đúng như mong muốn.
4. **Chạy `make retrain`** → nó gán nhãn → gộp dữ liệu mới + nguồn gốc → train lại → sinh so sánh.
5. **Kiểm model có thật sự giỏi hơn không** (3 chỗ, theo thứ tự ưu tiên):
   - Tab **Tiến trình**: Recall đi lên **và** FPR không tăng → tốt. FPR tăng = normal thu chưa đủ/nhiễu.
   - Tab **Đánh giá → Kết quả theo từng lớp**: lớp từng yếu (vd Command Injection) support tăng và recall tăng → đúng hướng.
   - Tab **Mô hình đã học gì**: dấu hiệu chuyển dần sang **cú pháp tấn công thật** thay vì token tạo-tác-dữ-liệu (`.exe`, mảnh đường dẫn) → model học bản chất, không học thuộc.
6. **Nếu một lần retrain làm xấu đi** (recall giảm hoặc FPR vọt): thường do nhãn sai (IP victim lọt vào benign, hoặc trang chưa map) hoặc normal quá ít. Sửa rồi retrain lại — `history.jsonl` giữ mọi lần nên so được.

> Nguyên tắc: **mỗi lần retrain nên thêm một họ tấn công mới hoặc một kiểu traffic thật mới.** Lặp lại cái cũ không tăng điểm.

## Dashboard (bằng chứng để thuyết trình)

- **Live** — traffic đi qua WAF realtime, verdict từng request.
- **Đánh giá** — precision/recall/FPR, confusion matrix, PR/ROC trên tập test chưa từng train.
- **So sánh trước/sau** — train 2 model trên *cùng* tập test: chỉ nguồn gốc vs. toàn bộ nguồn → delta + recall theo nguồn.
- **Tiến trình** — recall/FPR qua từng lần `make train` (đọc `artifacts/reports/history.jsonl`).
- **Mô hình đã học gì** — mỗi loại tấn công: học từ bao nhiêu mẫu + % nhận đúng + bảng dấu hiệu model tự rút ra (cho admin nhìn một lượt).
- **Thử payload** — dán một request, bấm *Phân tích*: model chấm điểm + giải thích **vì sao** xếp vào loại đó (đặc trưng nào đẩy về phía tấn công/normal).

## Lệnh lẻ

| Lệnh | Việc |
|------|------|
| `make data` | raw → interim → processed → train/val/test |
| `make train` | train + tune ngưỡng + đánh giá + export bundle |
| `make compare` | sinh `artifacts/reports/comparison.json` |
| `make retrain` | gán nhãn capture → data → train → compare |
| `make test` | pytest |

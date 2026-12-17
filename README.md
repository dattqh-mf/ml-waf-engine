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

## Dashboard (bằng chứng để thuyết trình)

- **Live** — traffic đi qua WAF realtime, verdict từng request.
- **Đánh giá** — precision/recall/FPR, confusion matrix, PR/ROC trên tập test chưa từng train.
- **So sánh trước/sau** — train 2 model trên *cùng* tập test: chỉ nguồn gốc vs. toàn bộ nguồn → delta + recall theo nguồn.
- **Tiến trình** — recall/FPR qua từng lần `make train` (đọc `artifacts/reports/history.jsonl`).
- **Model học gì** — đặc trưng (n-gram) có trọng số cao nhất mỗi lớp tấn công.
- **Thử** — dán một payload, xem model chấm điểm & giải thích.

## Lệnh lẻ

| Lệnh | Việc |
|------|------|
| `make data` | raw → interim → processed → train/val/test |
| `make train` | train + tune ngưỡng + đánh giá + export bundle |
| `make compare` | sinh `artifacts/reports/comparison.json` |
| `make retrain` | gán nhãn capture → data → train → compare |
| `make test` | pytest |

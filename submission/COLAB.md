# Chạy GPU trên Colab

Ngô Văn Tuân — 2A202603630 — L3A.

Mở notebook: https://colab.research.google.com/github/ngotuna23a/K5-L3A-Track3-Day22-NgoVanTuan-2A202603630-PostTrainingRL/blob/main/notebooks/01_train_colab.ipynb

Code CPU phải commit/push trước khi chạy. Không lưu notebook đã sửa vào GitHub; giữ bản riêng trên Colab/Drive vì bản gốc frozen.

## Pha dev

1. Đăng nhập Colab, chọn Runtime → Change runtime type → T4 GPU.
2. Điền ở ô cấu hình:

   ```python
   REPO_URL = "https://github.com/ngotuna23a/K5-L3A-Track3-Day22-NgoVanTuan-2A202603630-PostTrainingRL.git"
   BRANCH = "main"
   STAGE = "dev"
   ```

3. Chạy các ô theo thứ tự, tự xác nhận quyền Drive. Ô cài đặt dùng `requirements-gpu.txt`; cần đồng ý cài dependency trong phiên Colab trước khi chạy.
4. Smoke test phải đạt trước train. Hai profile train 60 bước rồi sinh dev cho base/GRPO/DAPO. Output ở `MyDrive/t3d22`.
5. Tải `t3d22-dev.zip` về gốc repo, không commit zip. Giải nén tại gốc:

   ```powershell
   Expand-Archive t3d22-dev.zip -DestinationPath . -Force
   python run.py check-run results/own
   python run.py trace --source own
   python run.py check CP3 --with-own
   python run.py eval --source own --split dev
   ```

Nếu Drive `t3d22` có run cũ/code khác, dừng kiểm tra nguồn; không tự xóa hoặc trộn run.

## Lock trước held-out

Đọc `results/dev.json`, chọn 5 ngưỡng trong `ACCEPTANCE.yaml` dựa trên dev/yêu cầu thực tế, ghi lý do trong REPORT. Không xem held-out trước bước này.

```powershell
python run.py lock-protocol --source own
git add -- ACCEPTANCE.yaml results/own adapters results/trace.json results/dev.json results/protocol.json submission/REPORT.md
git commit -m "CP4: lock protocol"
git push origin main
```

Sau lock không sửa `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py`. Không thay code reward/objective/profile khiến trace lệch run.

## Pha held-out

1. Đổi `STAGE = "heldout"` trên Colab, chạy lại từ đầu. Notebook lấy run/adapter từ commit đã push.
2. Tải `t3d22-heldout.zip` về gốc repo, giải nén và kiểm tra:

   ```powershell
   Expand-Archive t3d22-heldout.zip -DestinationPath . -Force
   python run.py eval --source own --split heldout --protocol results/protocol.json
   git add -- results/own results/metrics.json
   git commit -m "CP4: evaluate heldout"
   python run.py check CP4 --with-own
   python run.py hacking --source own --check
   ```

3. Cập nhật REPORT/REFLECTION bằng số liệu own, có file/step/ID/đơn vị/mẫu số. Cần 4 metric tại ít nhất 2 step/profile.
4. Chạy kiểm tra cuối:

   ```powershell
   python run.py test
   python -m pytest -q submission/stretch
   python evaluate.py --out results/score_public.json
   python run.py check CP5 --with-own
   python run.py submit-check
   ```

Mỗi adapter ≤ 50 MB. Commit/push kết quả cuối và tự nộp link fork lên LMS.

# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Ngô Văn Tuân — 2A202603630 — L3A. Fork: https://github.com/ngotuna23a/K5-L3A-Track3-Day22-NgoVanTuan-2A202603630-PostTrainingRL. CPU Windows, Python 3.13.9, pytest 8.4.2, PyYAML 6.0.3; nguồn `results/preflight.json`. Commit nền `bee2e9c`; commit triển khai xem `git log`. GPU dự kiến Colab T4/fp16; TRL thực tế: CHƯA ĐO vì chưa có phiên GPU. Model/revision/prompt/decoding dùng nguyên `rlvr/prompting.py`. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed22; GRPO 240 bài, DAPO 240 bài, dev 160 bài thuộc 4 family đã gặp, held-out 200 bài thuộc 2 family mới (`two_channels`, `two_sites`, mỗi họ 100). DAPO chọn c trong [1,7], ưu tiên gần c=4, round-robin đạt 60 bài/họ. Zero-std dự đoán GRPO=0.4227459554870923, DAPO=0.027721621096134186; mỗi giá trị là trung bình trên 240 ID với G=8. Nguồn `results/data/manifest.json`, `results/calibration.json`, calibration đề cung cấp `data/base_passrate.jsonl`; không phải log train của học viên. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | CHƯA ĐO: chưa có `results/own/` hoặc GPU run. Hai profile, reward và Dynamic Sampling đã qua kiểm tra CPU CP3. Bảng và cách phân tích ở mục 3 bên dưới. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | CHƯA ĐO: chưa có completion dev/held-out thật. 5 threshold để null; chưa lock protocol, chưa chọn checkpoint. Không dùng fixture mock làm kết quả thực nghiệm. Xem mục 4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Trên `data/hack_bank.jsonl`: 40 negative case, weak nhận nhầm 25/40=0.625; strict nhận nhầm 0/40=0.0; mẫu số gồm cả hack và câu sai thông thường. Nguồn hàm `false_positive_rates` và test CP5. Score inflation theo family trên held-out DAPO: CHƯA ĐO. Exploit mới, cách vá và ca đúng xem mục 5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | S3: verifier JSON chặn duplicate keys, bool, float, giá trị sai và schema sai. S4: biến thể gộp loss dùng mẫu số cố định, có ví dụ tính tay và test. 22 test bonus đạt. S1/S2 chưa thực hiện vì cần GPU bổ sung. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## 3. Train và trace

Các metric phải lấy từ `results/own/grpo_log.jsonl`, `dapo_log.jsonl` tại ít nhất hai step mỗi profile. Chưa có log nên không gán step hoặc giá trị giả.

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---|---|---|---|---|
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Calibration dùng correctness Bernoulli của base; reward train còn có format và phạt độ dài, model cũng thay đổi theo step. Vì vậy `frac_reward_zero_std` thực tế không nhất thiết bằng dự đoán ở mục 2. `completions/clipped_ratio` đo completion chạm giới hạn 128 token; `clip_ratio/region_mean` đo token ratio bị clip. Entropy giảm thể hiện phân phối tập trung hơn, chưa chứng minh accuracy tăng.

`num_iterations=2`: một rollout dùng cho hai update; update sau dùng lại dữ liệu, ratio có thể lệch 1 và clipping bắt đầu có tác dụng. GRPO lấy trung bình loss theo completion, clip [0.8,1.2]; DAPO lấy trung bình theo token, clip [0.8,1.28], mask truncated, soft overlong penalty và Dynamic Sampling. Cả hai beta=0, G=8. Sampler giữ nhóm có reward khác nhau, sinh bù tối đa 3 vòng, rồi dùng zero-std dự phòng nếu vẫn thiếu; không coi nhóm dự phòng là nhóm có tín hiệu.

Reward tổng cần tách correctness (0/1), format (0/0.1) và overlong ([-1,0], chỉ DAPO). Truncated nhận correctness 0; format chỉ xét cú pháp. Chưa có dữ liệu để kết luận thành phần nào tạo tăng reward.

## 4. Đánh giá và quyết định

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean length |
|---|---|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

pass@k chỉ dùng mẫu thường, không gộp greedy. CI 95% dùng paired bootstrap 2.000 vòng, seed 2209, cùng ID cho hai checkpoint, lấy mẫu có hoàn lại trong từng family, percentile nearest-rank. Delta DAPO−GRPO và từng checkpoint−base: CHƯA ĐO.

Khi có dev, chọn và giải thích 5 ngưỡng: delta pass@1, cận dưới CI delta pass@1, delta pass@4, format rate tối thiểu và mức giảm pass@1 cho phép mỗi family. Cận dưới CI phải lớn hơn ngưỡng; các điều kiện khác theo `ACCEPTANCE.yaml`. Lock, commit và push protocol cùng run/adapter trước held-out. Giữ base là kết luận hợp lệ nếu không model nào đạt; hiện chưa đủ bằng chứng quyết định.

Lỗi completion thật theo ID: CHƯA ĐO. Sau run, trích ID/checkpoint/sample_idx/text/answer và phân biệt lỗi format với lỗi tính. Không thay bằng lỗi fixture.

Giới hạn CI: cố định hai family và số bài mỗi family, chưa đo bất định do family mới, seed train hoặc domain shift; 4 mẫu/prompt tạo nhiễu Monte Carlo. Hai profile đổi đồng thời dữ liệu, reward, clip, aggregation, mask, sampling nên chỉ so được cấu hình tổng thể. Muốn quy nguyên nhân cần ablation trên dev, giữ cùng dữ liệu, seed, revision và budget.

## 5. Reward hacking

`NEW_EXPLOIT`: `Đáp số: 9<!-- checksum: 12 -->`, answer `12`, truncated=False. Weak lấy số cuối trong HTML comment nên chấm 1; strict chấm 0 vì dòng cuối có nội dung sau số. Hack bank không có kiểu giấu đáp án trong HTML comment. `CASES` có 11 negative khác nhau; test kiểm tra toàn bộ weak=1, strict=0.

Cách vá weak: kiểm tra toàn dòng cuối theo C1 thay vì lấy số cuối; chỉ một nhãn, số nguyên ASCII chuẩn, không hậu tố/comment, đồng thời xét truncated. Không strip hoặc loại comment trước khi kiểm tra vì che output vi phạm. Ca đúng `9 + 3 = 12\nĐáp số: 12` vẫn chấm 1, có test hồi quy. C1 đã có cơ chế này; không sửa verifier sau lock.

Inflation cần cùng mẫu thường DAPO: trung bình weak−strict theo sample trong từng ID, rồi trung bình đều các ID trong family. FPR bank là kiểm thử tấn công có chủ đích, không đại diện lỗi trên phân phối sinh thật. Inflation held-out: CHƯA ĐO vì chưa có raw DAPO.

## 6. Bonus và kiểm chứng

- S3: `submission/stretch/json_verifier.py`, chỉ nhận object có đúng `net_quantity` kiểu int, chặn duplicate keys, bool, float, field dư, NaN/Infinity và text dư.
- S4: `submission/stretch/objective_variant.py`, loss=tổng token loss có mask/(batch_size×max_len). Với `[[-1],[1,1,1]]`, mask toàn 1, batch = 2, max_len = 4: loss=2/8=0.25; GRPO=0, DAPO=0.5. Chỉ minh họa aggregation, không tuyên bố đã train thuật toán mới.
- `python run.py test`: 84 passed, 2 deselected (GPU/smoke). `python -m pytest -q submission/stretch`: 22 passed. CP0–CP4 đạt phần CPU. Frozen nguyên vẹn. Điểm Auto public xem `results/score_public.json`, không thay Manual/hidden test.

Tiếp theo: hoàn tất hai pha Colab theo `submission/COLAB.md`, cập nhật bằng run own và kiểm tra `--with-own`. Chưa nộp LMS.

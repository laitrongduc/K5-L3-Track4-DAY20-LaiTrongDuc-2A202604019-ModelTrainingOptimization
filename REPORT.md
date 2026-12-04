# Lai Trong Duc (2A202604019) · Lab N20

## 1. Bài toán và dữ liệu

Bài toán là phát hiện trang bị bảo hộ công trường (object detection, 12 lớp) sử dụng model `yolo26n.pt` (Ultralytics 8.4.226, pretrained COCO) trên bộ dữ liệu mặc định `construction-ppe` (nguồn Ultralytics, license CC BY 4.0, 1,000 ảnh công trường). Dữ liệu được chuẩn bị bằng `tools/prepare_data.py --source construction-ppe --name construction-ppe` theo tỷ lệ 60/20/20 thành 600 ảnh train, 200 ảnh val và 200 ảnh test (`seed=0`), không có ảnh trùng giữa các tập (dấu SHA-256 của từng tập được ghi trong `run.json`). Do nguồn `construction-ppe` không có metadata phân nhóm theo video hoặc buổi chụp nên dữ liệu được chia ngẫu nhiên theo từng ảnh.

Metric chính là `mAP50-95` trên tập `val`, metric phụ là `recall` trên `val` (theo dõi thêm `mAP50` và `precision`). Đối tượng sử dụng model là đội giám sát an toàn lao động (HSE) tại công trường; trong bối cảnh này, lỗi bỏ sót (False Negative — không phát hiện người thiếu mũ hoặc áo bảo hộ) đắt hơn báo nhầm (False Positive) vì có thể bỏ qua nguy cơ tai nạn lao động.

## 2. Baseline

Run `base_s0` dùng `yolo26n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `seed=0`, lịch `linear` (`warmup_epochs=3.0`, `lrf=0.01`, `weight_decay=0.0005`, `hsv_v=0.4`, `close_mosaic=10`). Optimizer và learning rate được đặt tường minh là `optimizer=AdamW` và `lr0=0.002` (không dùng `optimizer=auto` vì chế độ này bỏ qua `lr0`). Theo `runs/base_s0/results.csv`, `lr/pg0` thật sự khởi đầu warmup ở `0.000649` (epoch 1), đạt đỉnh `0.001852` (epoch 3) rồi giảm tuyến tính về `0.000086` (epoch 30).

Thí nghiệm chạy trên Google Colab Tesla T4 (`Python 3.13.16`, `torch 2.14.1+cu130`, `ultralytics 8.4.226`), mất `8.37` phút cho `base_s0`. Kết quả trên `val` (`runs/base_s0/eval_val.json`): `mAP50-95 = 0.5167`, `mAP50 = 0.7395`, `Precision = 0.8540`, `Recall = 0.6765` (12/12 lớp).

```bash
python tools/prepare_data.py --source construction-ppe --name construction-ppe
python tools/train.py --name base_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --reuse --preview
```

## 3. Chẩn đoán

![Đường cong huấn luyện base_s0](runs/base_s0/n20_curves.png)

Từ `runs/base_s0/n20_curves.png` và `runs/base_s0/results.csv`:
- Pipeline hoạt động ổn định và chưa thấy dấu hiệu overfit: `train/box_loss` giảm đều từ `1.7018` xuống `1.1688`, `train/cls_loss` từ `3.2310` xuống `0.6834`, đồng thời `val/box_loss` giảm từ `1.8472` xuống `1.1073` và `val/cls_loss` từ `4.5391` xuống `0.7335`. `val mAP50-95` tăng liên tục từ `0.0580` (epoch 1) lên `0.5163` (epoch 29) và `0.5162` (epoch 30).
- Model chưa hội tụ hoàn toàn ở cuối 30 epoch vì lịch `linear` hạ LR khá sớm (`lr/pg0` chỉ còn `0.000746` ở epoch 20 và `0.000086` ở epoch 30 trong khi `val/box_loss` vẫn đang giảm từ `1.1201` ở epoch 29 xuống `1.1073` ở epoch 30).
- Khoảng cách giữa `Precision = 0.8540` và `Recall = 0.6765` khá lớn (~0.18), cho thấy model vẫn bỏ sót nhiều đối tượng trên `val`.

Đối chiếu nhãn thật với dự đoán của `base_s0` trên cùng các ảnh `val` (nhãn thật ở trên, dự đoán ở dưới):

![Nhãn thật — val batch 0](figures/val_batch0_labels.jpg)
![Dự đoán base_s0 — val batch 0](figures/val_batch0_pred.jpg)
![Dự đoán base_s0 — val batch 1](figures/val_batch1_pred.jpg)

- Nguồn bỏ sót chính là các đối tượng nhỏ, ở xa hoặc ảnh chụp từ trên cao: ở cảnh kho hàng nhìn từ trên cao, người và áo chỉ được chấm `Person 0.3`, `vest 0.4`; ở công trường chụp xa có nhiều `no_helmet` nhưng điểm tin cậy chỉ khoảng `0.3`; cảnh tua-bin gió chụp ban đêm, `vest` cũng chỉ còn `0.3`. Ở ngưỡng chốt `0.4104` (mục 6) phần lớn các dự đoán này bị loại nên thành False Negative, khớp với khoảng cách `Precision` ≫ `Recall`.
- Nhầm giữa cặp lớp "có/không" mang bảo hộ — đúng ranh giới đội HSE quan tâm nhất: một ảnh có nhãn `no_vest` bị dự đoán thành `vest 0.6`, và một công nhân vừa bị gán `no_helmet 0.3` vừa `helmet 0.3` trên cùng vùng đầu. Nhầm theo chiều này nguy hiểm hơn bỏ sót vì có thể báo "đủ bảo hộ" trong khi thực tế đang thiếu.
- Các lớp PPE nhỏ và chồng lấn (`gloves`, `goggles`, `boots`) sinh nhiều hộp trùng với điểm thấp (`0.3–0.4`); một phần bị NMS loại hoặc rơi dưới ngưỡng.
- Ngược lại, các lớp lớn và đặc trưng rõ (`forklift`, `boots` cận cảnh) được phát hiện chắc chắn (`0.8–0.9`), cho thấy điểm yếu nằm ở đối tượng nhỏ/ở xa và ranh giới "có/không", không phải toàn bộ pipeline.

Ba giả thuyết kiểm được từ chẩn đoán trên:
- H1 (lịch LR WSD): Giữ LR ổn định ở đỉnh `0.002` lâu hơn rồi mới giảm ở 20% epoch cuối (`--schedule wsd --decay 0.2`) sẽ giúp model tận dụng thêm bước học và cải thiện `mAP50-95` cùng `recall` trong cùng ngân sách 30 epoch.
- H2 (augmentation độ sáng): Tăng `hsv_v=0.6` (so với mặc định `0.4`) giúp model tổng quát tốt hơn khi ảnh công trường có biến thiên ánh sáng mạnh, giảm bỏ sót.
- H3 (LP-FT): Đóng băng 10 lớp backbone đầu trong 10 epoch đầu rồi mở khoá fine-tune 20 epoch cuối ở LR `0.0002` (`--lpft 10 --freeze-layers 10`) giúp bảo toàn đặc trưng pretrained COCO khi tập train chỉ có 600 ảnh.

## 4. Thí nghiệm

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 (val) | Recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.5167 | 0.6765 | 8.37 | Baseline seed 0 |
| wsd_s0 | `--schedule wsd --decay 0.2` | H1 | 0.5200 | 0.6798 | 8.32 | Tăng nhẹ cả hai metric |
| hsv_s0 | `hsv_v=0.6` (thay cho `0.4`) | H2 | 0.5128 | 0.6686 | 8.35 | Giảm nhẹ, không giúp |
| lpft_s0 | `--lpft 10 --freeze-layers 10` | H3 | 0.4882 | 0.6212 | 8.43 | Tụt rõ rệt |
| base_s1 | `seed=1` (cấu hình baseline) | Ghép cặp | 0.5146 | 0.6746 | 8.52 | Baseline seed 1 |
| wsd_s1 | `--schedule wsd --decay 0.2`, `seed=1` | Ghép cặp H1 | 0.5176 | 0.6871 | 8.39 | Vượt baseline ở seed 1 |

![So sánh val mAP50-95 ở seed 0](runs/val_bars.png)

Phân tích kết quả từng kỹ thuật (seed 0):
- `wsd_s0`: Giữ `lr/pg0 = 0.002` từ epoch 4 đến epoch 25 rồi hạ nhanh trong 6 epoch cuối về `0.000193`, đạt `mAP50-95 = 0.5200` (`+0.0033`), `mAP50 = 0.7418`, `Precision = 0.8647`, `Recall = 0.6798` (`+0.0034`) với thời gian `8.32` phút.
- `hsv_s0`: Đạt `mAP50-95 = 0.5128` (`-0.0038`) và `Recall = 0.6686` (`-0.0079`). Mức `hsv_v=0.4` mặc định đã đủ; tăng lên `0.6` làm độ sáng ảnh biến dạng mạnh hơn cần thiết trong 30 epoch (`val/cls_loss` tại best epoch 27 là `0.7484`, cao hơn `0.7284` của `base_s0`).
- `lpft_s0`: Giảm mạnh xuống `mAP50-95 = 0.4882` (`-0.0285`) và `Recall = 0.6212` (`-0.0553`), dù `Precision` tăng lên `0.9025`. Stage 1 (10 epoch đóng băng 10 lớp đầu) mới đạt `mAP50-95 = 0.4612`; sang stage 2 mở khoá 20 epoch với `lr0 = 0.0002` (bằng 1/10 baseline) rồi giảm tuyến tính về `0.000012` là quá nhỏ để backbone kịp thích nghi với 12 lớp PPE (`val/cls_loss` cuối còn `0.8284` so với `0.7335` của `base_s0`).

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

Kết quả chạy `tools/compare.py` trên 2 seed ghép cặp `[0, 1]` trên tập `val`:

```text
metric: map50_95 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.5167  B 0.5200  B-A +0.0033
  seed 1:  A 0.5146  B 0.5176  B-A +0.0030
mean B-A +0.00314   [min, max] of 2 paired differences [+0.00297, +0.00330]   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

metric: recall (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.6765  B 0.6798  B-A +0.0034
  seed 1:  A 0.6746  B 0.6871  B-A +0.0126
mean B-A +0.00797   [min, max] of 2 paired differences [+0.00335, +0.01258]   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

Cả hai khoảng `[min, max]` cho `mAP50-95` (`[+0.00297, +0.00330]`) và `recall` (`[+0.00335, +0.01258]`) đều nằm hoàn toàn phía dương (không cắt 0), cho thấy `wsd` cải thiện đồng thời cả hai metric mà không đánh đổi `recall` lấy `mAP`. Tuy nhiên, với `n=2` seed, không thể tính 95% bootstrap CI và `sign-flip p = 0.500` là giá trị nhỏ nhất có thể; kết quả này mới cho thấy hướng cải thiện nhất quán trên 2 seed chứ chưa đủ làm bằng chứng thống kê chắc chắn.

## 6. Ngưỡng

![Precision, Recall và F1 theo ngưỡng trên val của wsd_s0](runs/wsd_s0/threshold.png)

Dùng `tools/calibrate.py runs/wsd_s0` theo quy tắc `f1` trên tập `val` (`runs/wsd_s0/threshold.json`):
- Ngưỡng được chọn: `conf = 0.4104` cho `Precision = 0.8955`, `Recall = 0.6672` (`F1 ≈ 0.7646`).
- So với ngưỡng mặc định thư viện `0.2503`: `Precision = 0.7904`, `Recall = 0.7095` (`F1 ≈ 0.7478`).

Ngưỡng `0.4104` nâng `Precision` lên `+0.1051` (giảm đáng kể cảnh báo giả) nhưng làm giảm `Recall` xuống `-0.0423`. Với người dùng HSE ở mục 1 (bỏ sót người thiếu PPE đắt hơn báo nhầm), nếu triển khai thực tế để cảnh báo an toàn, đội vận hành nên cân nhắc ngưỡng thấp hơn quanh `0.25` hoặc hiệu chỉnh lại trên `val` bằng `--rule recall --target 0.7`. Trong phạm vi đánh giá test ở bài này, giữ nguyên ngưỡng `0.4104` đã chốt trước khi đo test.

## 7. Test (một lần)

Số lượt đánh giá trên test theo `runs/TEST_LOG.txt`: `1 lần` (`2026-12-04 05:19:52  wsd_s0  threshold=0.4104`).

Kết quả của `wsd_s0` với ngưỡng `0.4104` trên tập `test` (200 ảnh, `runs/wsd_s0/eval_test.json`):
- `mAP50-95 = 0.5247` (`+0.0047` so với `0.5200` trên val)
- `mAP50 = 0.7373` (`-0.0045` so với `0.7418` trên val)
- `Precision = 0.8622` (`-0.0333` so với `0.8955` trên val tại ngưỡng `0.4104`)
- `Recall = 0.6735` (`+0.0063` so với `0.6672` trên val tại ngưỡng `0.4104`)

Kết quả trên `test` rất sát với `val`, không có dấu hiệu rò rỉ dữ liệu hay overfit vào tập `val`. Chênh lệch nhỏ ở `Precision` và `Recall` nằm trong mức dao động tự nhiên giữa hai tập 200 ảnh.

## 8. Hạn chế và bước tiếp

- Hạn chế hiện tại: mới ghép cặp trên 2 seed nên chưa đủ lực thống kê để tính 95% CI; 30 epoch chưa hội tụ hoàn toàn; tập train chỉ có 600 ảnh từ một nguồn và chia ngẫu nhiên theo ảnh do thiếu thông tin buổi chụp; chưa lưu kèm ảnh dự đoán lỗi từ `runs/_val/base_s0_val/` để phân tích lỗi theo từng lớp cụ thể; ngưỡng chọn theo `f1` ưu tiên `precision` hơn `recall` so với nhu cầu thực tế của HSE.
- Nếu có thêm 500 ảnh có nhãn hoặc 20 giờ GPU: với 500 ảnh mới, ưu tiên bổ sung ca ánh sáng khó, góc xa/vật nhỏ và các lớp ít mẫu rồi chia split theo buổi chụp; với 20 giờ GPU, chạy thêm lên ≥ 5 seed để lấy 95% bootstrap CI, tăng lên 50–60 epoch, thử `imgsz=800` hoặc `yolo26s.pt`, và chốt ngưỡng trên `val` bằng `--rule recall`.

## 9. Cách chạy lại

Môi trường đã chạy: Google Colab Tesla T4, `Python 3.13.16`, `torch 2.14.1+cu130`, `ultralytics 8.4.226`. Notebook Colab nằm tại `notebooks/n20_colab.ipynb`.

```bash
pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe --name construction-ppe

python tools/train.py --name base_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --reuse --preview
python tools/plots.py runs/base_s0

python tools/train.py --name wsd_s0 --reuse --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --reuse

python tools/train.py --name hsv_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 hsv_v=0.6 seed=0
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml --reuse

python tools/train.py --name lpft_s0 --reuse --lpft 10 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/lpft_s0 --data data/construction-ppe/data.yaml --reuse

python tools/plots.py runs/base_s0 runs/wsd_s0 runs/hsv_s0 runs/lpft_s0 --bars --out runs/val_bars.png

python tools/train.py --name base_s1 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml --reuse

python tools/train.py --name wsd_s1 --reuse --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/wsd_s1 --data data/construction-ppe/data.yaml --reuse

python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall

python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final --reuse
python verify.py
```

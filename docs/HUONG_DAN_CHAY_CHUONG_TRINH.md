# Hướng dẫn chạy chương trình

Các lệnh dưới đây chạy trong PowerShell trên Windows. Dự án PyBullet dùng PPO và task contract từ repository cha, vì vậy hãy giữ nguyên cấu trúc hai thư mục như hiện tại. Python tại `D:\software\miniconda\python.exe` đã được dùng để chạy pilot; nếu dùng môi trường khác, cần cài các dependency của dự án, gồm PyTorch, Gymnasium, PyBullet và NumPy.

Cấu hình thuật toán, state/action space, reward, curriculum và checkpoint của
entry point này được mô tả tại
[`configurations/MOTOR_TRAIN_PPO_CONFIGURATION.md`](configurations/MOTOR_TRAIN_PPO_CONFIGURATION.md).

## 1. Chuẩn bị

```powershell
cd "D:\thacsi\Control_drone\quad_Tiep_can_va_giucanbang_PPO - Copy\drone-control-using-reinforcement-learning"
& "D:\software\miniconda\python.exe" -c "import torch, gymnasium, pybullet, numpy; print('Dependencies OK')"
```

Nếu đường dẫn Miniconda khác, thay đường dẫn Python trong tất cả lệnh bên dưới. Xem tham số chính thức bằng `& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --help`.

## 2. Huấn luyện hover trong PyBullet

Chạy pilot 20.000 timestep với seed cố định:

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --max-timesteps 20000 --seed 42
```

Chương trình mặc định không mở GUI. Mỗi lần chạy tạo `run_id` mới và in đường dẫn `Final checkpoint` khi hoàn tất. Ngân sách mặc định khi bỏ `--max-timesteps` là 1.000.000 bước; chỉ dùng sau khi đã xem kết quả pilot.

Tiến độ được in mỗi 10 episode, gồm timestep, phần trăm hoàn thành, reward hiện
tại và trung bình 20 episode, survival, RMSE, curriculum stage, tốc độ và ETA.
Đổi chu kỳ hoặc cửa sổ trung bình bằng:

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --max-timesteps 20000 --seed 42 --monitor-every 5 --monitor-window 20
```

Snapshot mới nhất luôn được ghi tại
`log_dir/hover_motor_transfer/<run_id>/training_status.json`. Thêm
`--quiet-monitor` nếu không muốn in ra console nhưng vẫn muốn lưu status và CSV.

Một policy duy nhất học reach-and-hold qua bốn stage:
`takeoff → short_reaching → attitude_hover → robust_takeoff`. Stage `takeoff`
bắt đầu chính xác tại `[0,0,-0.5]`, hướng tới `[0,0,-2]` và không thêm nhiễu
hoặc domain randomization. Cột
`hold_progress_percent` cho biết phần trăm của 2 giây giữ ổn định; drone đi qua
mục tiêu với vận tốc hoặc angular velocity lớn không được tính success.

### Chạy nhanh để kiểm tra pipeline

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --max-timesteps 4000 --seed 42
```

Run này kiểm tra environment, hai lần PPO update và việc lưu checkpoint cuối. Không dùng kết quả 4.000 bước để kết luận policy đã học xong.

### Quan sát bằng PyBullet GUI

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --max-timesteps 4000 --seed 42 --gui
```

GUI làm training chậm hơn. Dùng chế độ này để kiểm tra hướng trục, chuyển động rotor và trạng thái mất ổn định; training dài nên chạy không GUI.

### Ghi video trực tiếp bằng PyBullet

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --max-timesteps 20000 --seed 42 --gui --record --record-every 50
```

Với `--gui --record`, PyBullet chỉ ghi các episode 50, 100, 150... theo giá trị
`--record-every` và lưu MP4 cuối vào
`results/recording_<timestamp>/output.mp4`. Nếu chỉ dùng `--record` mà không có
`--gui`, chương trình ghi từng frame PNG. Chỉ nên record run ngắn vì GUI và mã
hóa video làm training chậm hơn và tạo artifact lớn. Qua mỗi lần reset episode,
PyBullet tạo một đoạn tạm trong cùng thư mục; khi training kết thúc, chương trình
dùng `ffmpeg` ghép chúng thành duy nhất `output.mp4` rồi xóa các đoạn tạm. Nếu
ghép thất bại, các file `segment_*.mp4` được giữ lại để tránh mất dữ liệu.

### Huấn luyện đầy đủ và nhiều seed

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --max-timesteps 1000000 --seed 42
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --max-timesteps 1000000 --seed 43
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --max-timesteps 1000000 --seed 44
```

Chạy tuần tự nếu máy chỉ có một GPU hoặc CPU hạn chế. Mỗi seed tạo run riêng; so sánh success, survival và RMSE trên cùng curriculum stage.

## 3. Xem kết quả và xác minh checkpoint

Thay `<run_id>` và tên checkpoint bằng giá trị chương trình vừa in. PowerShell không tự mở rộng dấu `*` trong tham số checkpoint của Python, vì vậy hãy dùng tên file đầy đủ.

```powershell
Import-Csv "log_dir\hover_motor_transfer\<run_id>\training.csv" | Select-Object -Last 10
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --verify-checkpoint "checkpoints_motor_transfer\<run_id>\final_episode_000000_step_000020000.pth"
```

Checkpoint nằm trong `checkpoints_motor_transfer\<run_id>\` cùng file metadata `.pth.json`; log nằm trong `log_dir\hover_motor_transfer\<run_id>\training.csv`. Kiểm tra `stage_index`, `success`, `survived`, `termination_reason`, `position_rmse_m`, `attitude_rmse_rad`, `ppo_approx_kl` và `ppo_clip_fraction`. `status: compatible` chỉ xác nhận định dạng checkpoint, không chứng minh policy bay tốt ở mọi stage.

Có thể để PowerShell tìm checkpoint cuối thay vì gõ tên thủ công:

```powershell
$checkpoint = Get-ChildItem "checkpoints_motor_transfer\<run_id>\final_*.pth" | Sort-Object LastWriteTime | Select-Object -Last 1
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --verify-checkpoint $checkpoint.FullName
```

Xem phân bố nguyên nhân kết thúc:

```powershell
Import-Csv "log_dir\hover_motor_transfer\<run_id>\training.csv" |
  Group-Object termination_reason |
  Sort-Object Count -Descending |
  Select-Object Name, Count
```

### Đánh giá policy trong PyBullet

Chạy từ thư mục `drone-control-using-reinforcement-learning`. Giữ file
`.pth.json` cạnh checkpoint `.pth`.

```powershell
& "D:\software\miniconda\python.exe" test_motor.py `
  --checkpoint "checkpoints_motor_transfer\<run_id>\<checkpoint>.pth" `
  --speed 0.25
```


`test_motor.py` mặc định mở GUI và chạy một episode với seed 42. Console
in action của bốn rotor và trạng thái drone ở mỗi bước, sau đó in tổng
reward và nguyên nhân kết thúc. Dùng `--no-trace` để ẩn log từng bước hoặc
`--no-gui --no-trace` để đánh giá headless. Chọn số episode bằng `--episodes`.

Có thể gọi evaluator trực tiếp khi cần chạy nhiều episode:

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_evaluate `
  --checkpoint "checkpoints_motor_transfer\<run_id>\<checkpoint>.pth" `
  --episodes 5 --seed 42 --gui
```

GUI mặc định phát ở tốc độ `0.5` lần thời gian thực. Thêm `--speed 0.25`
để một giây mô phỏng hiển thị trong khoảng bốn giây. Bỏ `--gui` để đánh giá
headless ở tốc độ tối đa. Evaluator dùng action xác định từ policy
đã lưu. Mặc định mọi episode dùng stage ghi trong checkpoint. Dùng `--stage`
với `takeoff`, `short_reaching`, `attitude_hover` hoặc `robust_takeoff` để
chọn kịch bản khác. Tham số `--seed` là seed của episode đầu. Các episode
tiếp theo tăng seed thêm một.

Báo cáo JSON mặc định nằm trong `evaluation_results/` của repository con.
Dùng `--output` để chọn đường dẫn mới. Báo cáo có kết quả từng episode,
tỷ lệ thành công, tỷ lệ sống sót, RMSE vị trí và attitude, cùng số lần
kết thúc theo từng nguyên nhân. Checkpoint có reward version cũ vẫn có thể
đánh giá nếu contract policy tương thích. Báo cáo ghi riêng reward version
lúc huấn luyện và reward version hiện hành dùng để tính điểm.

## 4. Tiếp tục huấn luyện

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.learning.motor_train --resume "checkpoints_motor_transfer\<run_id>\<checkpoint>.pth" --max-timesteps 20000 --seed 42
```

`--max-timesteps` là số bước của run mới. Resume tạo thư mục artifact mới; giữ checkpoint và CSV cũ để so sánh. Khi muốn đánh giá khả năng khái quát, huấn luyện thêm các seed độc lập và xem kết quả từng stage, không chọn policy chỉ theo tổng reward.

## 5. Chạy PPO hover lịch sử 12D

Luồng này dùng `HoverAviary`, `ppo.py` tại thư mục gốc và checkpoint lịch sử. Nó khác policy motor-transfer 13D, nên không dùng checkpoint giữa hai luồng cho nhau.

```powershell
cd "D:\thacsi\Control_drone\quad_Tiep_can_va_giucanbang_PPO - Copy\drone-control-using-reinforcement-learning"
& "D:\software\miniconda\python.exe" train_hover.py
```

`train_hover.py` mặc định chạy 3.000.000 timestep, ghi log
`log_dir\PPO_log_hover_8.csv` và checkpoint trong `log_dir\hover_8\`. Script mở
log bằng chế độ ghi mới; dùng `--run-num` khác hoặc sao lưu log nếu cần giữ run
cùng tên.

Để vừa huấn luyện vừa ghi một video tổng hợp:

```powershell
& "D:\software\miniconda\python.exe" train_hover.py --gui --record-video --record-every 50 --max-timesteps 20000 --seed 42 --run-num hover_record_1
```

`--record-every 50` chỉ ghi các episode 50, 100, 150... `HoverAviary` kế thừa
recorder chung của `BaseAviary`; các episode được chọn sẽ tự động ghép thành
`results\recording_<timestamp>\output.mp4` khi training kết thúc.
Mỗi episode có tối đa 240 timestep, nên ngân sách phải đạt ít nhất khoảng 12.000
timestep mới có bản ghi đầu tiên tại episode 50.

Để chạy policy hover lịch sử với GUI:

```powershell
& "D:\software\miniconda\python.exe" test_hover.py
```

`test_hover.py` đang nạp cố định `log_dir\hover_8\2309_ppo_drone.pth`. Muốn thử checkpoint khác, sửa biến `checkpoint_path` trong script trước khi chạy.

## 6. Huấn luyện và test bay xuyên cổng

```powershell
& "D:\software\miniconda\python.exe" train_thrugate.py
& "D:\software\miniconda\python.exe" test_thrugate.py
```

`train_thrugate.py` dùng `FlyThruGateAvitary`, chạy cố định 3.000.000 timestep và ghi vào `log_dir\PPO_log_thrugate.csv` cùng `log_dir\thrugate\`. `test_thrugate.py` mở GUI và đang nạp cố định `log_dir\thrugate\2463_ppo_drone.pth`; sửa `checkpoint_path` nếu muốn dùng policy khác. Checkpoint through-gate không tương thích về nhiệm vụ với checkpoint hover motor-transfer.

## 7. Chạy example và kiểm thử dự án

Example Stable-Baselines3 cho hover đơn drone:

```powershell
& "D:\software\miniconda\python.exe" -m gym_pybullet_drones.examples.learn --multiagent false --gui true --record_video false --output_folder results
```

Example này có cấu hình riêng và có thể chạy tới 10.000.000 timestep khi `local=True`; không dùng nó thay cho `motor_train` khi mục tiêu là chuyển checkpoint sang ProjectAirSim.

Chạy các kiểm thử của package PyBullet:

```powershell
& "D:\software\miniconda\python.exe" -m unittest discover -s tests -p "test_*.py" -v
```

Chạy kiểm thử PPO và motor adapter từ repository cha:

```powershell
cd "D:\thacsi\Control_drone\quad_Tiep_can_va_giucanbang_PPO - Copy"
& "D:\software\miniconda\python.exe" -m unittest discover -s tests\common -p "test_*.py" -v
& "D:\software\miniconda\python.exe" -m unittest discover -s tests\action_spaces\motor_residual -p "test_*.py" -v
```

## 8. Đánh giá trên ProjectAirSim

Chỉ chạy khi đã kiểm tra scene, calibration, control clock và checkpoint đã đạt các stage cần thiết. Lệnh sau kết nối simulator; chạy từ repository cha:

```powershell
cd "D:\thacsi\Control_drone\quad_Tiep_can_va_giucanbang_PPO - Copy"
& "D:\software\miniconda\python.exe" -m drone_control.action_spaces.motor_residual.evaluate --checkpoint "drone-control-using-reinforcement-learning\checkpoints_motor_transfer\<run_id>\<checkpoint>.pth" --episodes 1 --seed 42
```

cd "D:\thacsi\Control_drone\quad_Tiep_can_va_giucanbang_PPO - Copy"
& "D:\software\miniconda\python.exe" -m drone_control.action_spaces.motor_residual.evaluate --checkpoint "drone-control-using-reinforcement-learning\checkpoints_motor_transfer\pybullet_motor_20261208_094916_911405\final_episode_001794_step_001000000.pth" --episodes 5 --seed 42

Evaluator ghi JSON mới trong `evaluation_results/`. Các pilot cũ dùng curriculum,
reward version và checkpoint schema trước reach-and-hold không được resume cho
profile mới.

Chỉ định nơi lưu báo cáo và chạy nhiều episode:

```powershell
& "D:\software\miniconda\python.exe" -m drone_control.action_spaces.motor_residual.evaluate `
  --checkpoint "drone-control-using-reinforcement-learning\checkpoints_motor_transfer\<run_id>\<checkpoint>.pth" `
  --episodes 10 `
  --seed 42 `
  --output "evaluation_results\motor_transfer_seed42.json"
```

File output phải chưa tồn tại; evaluator từ chối ghi đè báo cáo cũ.

## 9. Xử lý lỗi thường gặp

### `ModuleNotFoundError: No module named 'torch'`

Bạn đang dùng Python không có PyTorch. Chạy lại bằng `D:\software\miniconda\python.exe` hoặc kích hoạt Conda environment đã cài dependency.

### Không tìm thấy `gym_pybullet_drones` hoặc `drone_control`

Chạy lệnh từ đúng thư mục được ghi trong từng mục. `motor_train` và
`motor_evaluate` chạy tại repository con. Evaluator ProjectAirSim chạy tại
repository cha.

### Checkpoint bị báo không tương thích

Kiểm tra file `.pth.json` cạnh checkpoint. Motor-transfer yêu cầu schema 9,
state 13D, action 4D, observation schema 3 và action mapping version 5.
`--resume`, `--verify-checkpoint` và evaluator ProjectAirSim còn kiểm tra
reward version hiện hành.

### Training dừng nhiều vì `position_limit` hoặc `attitude_limit`

Xem nhóm `termination_reason` và curriculum stage trong CSV. Không tiếp tục ProjectAirSim khi policy chỉ đạt stage đầu; trước hết cần điều chỉnh training dựa trên kết quả nhiều seed và xác nhận lại trong PyBullet.

Chi tiết giả định vật lý và các quality gate: [kế hoạch huấn luyện](KE_HOACH_HUAN_LUYEN_PYBULLET_THU_PROJECTAIRSIM.md). Cấu hình hiện hành: [drone](DRONE_CONFIGURATION.md) và [từng chương trình điều khiển](configurations/README.md).

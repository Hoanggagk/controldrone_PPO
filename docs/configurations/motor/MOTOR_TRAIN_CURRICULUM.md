# Cấu hình curriculum của tác nhân trong motor_train.py

## 1. Vai trò và phạm vi

`gym_pybullet_drones.learning.motor_train` huấn luyện một policy PPO điều khiển
bốn rotor để drone tiếp cận và giữ ổn định tại điểm đặt trong
`ProjectAirSimMotorHoverAviary` trên PyBullet. Curriculum chọn điều kiện
khởi tạo của mỗi episode và chuyển stage khi policy đồng thời đạt các ngưỡng
hiệu năng. Cùng một policy học qua bốn stage với cùng contract observation
13D, action 4D và cấu hình reward.

| Thành phần | Vai trò |
| --- | --- |
| `CurriculumStage` | Miền lấy mẫu và tiêu chí chuyển của một stage |
| `EpisodeConditions` | Giá trị đã lấy mẫu cho episode và nhãn stage |
| `CurriculumWindow` | Kết quả tích lũy của các episode trong stage đang học |
| `MotorCurriculum` | Giữ chỉ số stage, lấy mẫu, ghi kết quả và xét chuyển stage |
| `ProjectAirSimMotorHoverAviary` | Áp điều kiện khi reset và ghi kết quả khi episode kết thúc |
| `motor_train.py` | Khởi tạo curriculum, huấn luyện, ghi log và lưu checkpoint |

Xem [cấu hình PPO tổng thể](../MOTOR_TRAIN_PPO_CONFIGURATION.md),
[không gian trạng thái](MOTOR_TRAIN_STATE_SPACE.md) và
[không gian hành động](MOTOR_TRAIN_ACTION_SPACE.md).

## 2. Bốn stage mặc định

Điểm đặt ở cả bốn stage là `[0, 0, -2]` m trong hệ NED, với trục `+z`
hướng xuống. Yaw đặt mặc định bằng 0 rad. Yaw ban đầu và vận tốc góc ban đầu
cũng bằng 0 trong cả bốn stage.

| Chỉ số | Stage | Mục tiêu học | `x, y` ban đầu (m) | `z` ban đầu (m) | Roll/pitch ban đầu | Vận tốc tuyến tính ban đầu |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | `takeoff` | Bay lên và tiếp cận từ độ cao khởi tạo 0,50 m | 0 | −0,50 | 0° | 0 m/s |
| 1 | `short_reaching` | Tiếp cận và hãm tại đích từ khoảng cách ngắn | ±0,10 | −1,50 | ±3° | ±0,05 m/s |
| 2 | `attitude_hover` | Giữ vị trí và tư thế khi bắt đầu ngay tại đích | 0 | −2,00 | 0° | 0 m/s |
| 3 | `robust_takeoff` | Tiếp cận và giữ với nhiễu và sai khác mô hình | ±0,10 | [−0,60; −0,40] | ±5° | ±0,10 m/s |

Các khoảng trong bảng được lấy mẫu uniform theo **từng thành phần**. Ví dụ,
`±0,10 m/s` ở `robust_takeoff` áp dụng riêng cho từng thành phần `vx`,
`vy` và `vz`. Với hai đầu khoảng bằng nhau, giá trị giữ cố định. Trường
`goal_xy_range_m` bằng 0 và `target_z_range_m` bằng `(-2.0, -2.0)`
trong cả bốn stage. Dù pose cố định ở `takeoff` và `attitude_hover`,
policy vẫn lấy mẫu action Gaussian trong lúc huấn luyện.

### Randomization và trễ điều khiển

| Trường cấu hình | Stage 0–2 | Stage 3 `robust_takeoff` | Cách áp dụng trong PyBullet |
| --- | --- | --- | --- |
| `disturbance_force_range_n` | 0 N | ±0,50 N theo từng trục NED | Lấy một vector mỗi episode, đổi sang hệ PyBullet và áp lực trong hệ thế giới ở mỗi physics substep |
| `mass_scale_range` | [1,00; 1,00] | [0,95; 1,05] | Nhân chung khối lượng và đường chéo tensor quán tính của thân drone |
| `thrust_scale_range` | [1,00; 1,00] | [0,95; 1,05] | Nhân lực rotor và mô-men yaw tính từ RPM |
| `motor_time_constant_scale_range` | [1,00; 1,00] | [0,90; 1,10] | Nhân hằng số thời gian motor 5 ms, cho khoảng 4,5–5,5 ms ở stage 3 |
| `sensor_noise_std` | 0 | 0,005 | Cộng nhiễu Gaussian trung bình 0 vào từng trường trong 13 trường mỗi lần tạo observation |
| `action_delay_steps` | 0 | 1 lệnh (trung bình 20 ms) | Áp lệnh của bước trước, với hàng đợi khởi tạo bằng action zero |
| `hover_signal_bias_range` | 0 | ±0,015 | Cộng bias vào tín hiệu hover trước khi ánh xạ action sang tín hiệu motor |

Lực ngoài, hệ số vật lý và hover bias giữ theo mẫu đã chọn trong cả episode.
Các mẫu nhiễu observation được lấy mới theo từng lần tạo observation.
Mapping v5 dùng `scale = 0,05` cố định ở mọi stage. Observation 13D
không có nhãn stage hay các hệ số randomization.

## 3. Vòng đời một episode

```text
Trainer tạo MotorCurriculum
→ Reset lấy điều kiện của current_stage
→ PyBullet áp pose, vận tốc, randomization và reset bộ đếm giữ
→ PPO thu transition, environment tích lũy sai số ở từng bước
→ Environment kết thúc episode và ghi kết quả một lần
→ Curriculum xét điều kiện chuyển stage
→ Lần reset tiếp theo lấy điều kiện theo stage hiện hành
```

Lượt chạy mới bắt đầu ở `stage_index = 0`. Nếu truyền `--seed`, trainer đặt
seed cho NumPy và Torch rồi truyền `seed + episode` cho reset, với episode đầu
có chỉ số 0. Environment dùng seed này để khởi tạo RNG cho curriculum và một
RNG riêng cho nhiễu cảm biến. Nếu không truyền seed, các RNG đang dùng tiếp
tục sinh mẫu.

Tần số điều khiển mặc định là 50 Hz và tần số vật lý là 240 Hz. Mỗi nhóm
5 lệnh chạy `4, 5, 5, 5, 5` bước vật lý. Giới hạn episode huấn luyện PPO-4R là
750 lệnh (15 s).
`_computeInfo()` chỉ ghi curriculum khi environment báo `terminated` hoặc
`truncated`. Cờ `_episode_recorded` bảo đảm kết quả chỉ cộng một lần.
Khi trainer chạm `--max-timesteps` giữa episode, bước cuối bị đánh dấu
truncation ở trainer để xử lý rollout. Episode dở dang không vào thống kê
curriculum nếu environment chưa tự kết thúc tại bước đó.

## 4. Cách xác định thành công

`SuccessTracker` phân biệt vào vùng mục tiêu với giữ ổn định ở mục tiêu.
Vào vùng mục tiêu nghĩa là khoảng cách dưới 0,20 m. Thành công đòi hỏi tất
cả điều kiện dưới đây cùng duy trì **2,0 s liên tục**, tương đương 100 lệnh
ở 50 Hz.

| Đại lượng của `TaskContract` | Ngưỡng mỗi bước |
| --- | ---: |
| Khoảng cách Euclid đến điểm đặt | < 0,20 m |
| Norm vận tốc tuyến tính ba trục | < 0,20 m/s |
| Norm của cặp roll/pitch | < 10° |
| Norm vận tốc góc ba trục | < 15°/s |
| Sai số yaw theo góc ngắn nhất so với hướng đặt | < 15° |

Vi phạm một điều kiện sẽ đặt lại bộ đếm giữ. Khi đủ thời gian và bước đó
không có lỗi, environment kết thúc sớm với lý do `success`. Cờ
`survived` được tính từ `not _crashed`. Episode `timeout` có thể được
tính là sống sót dù chưa thành công.

Các lý do lỗi gồm va chạm với mặt phẳng, roll hoặc pitch vượt 45°,
`z > -0,2 m` hoặc sai số vị trí vượt 5 m. Vận tốc lớn làm mất điều kiện
giữ mục tiêu nhưng environment này không kết thúc riêng do vận tốc vượt
5 m/s. Tiêu chí giữ đọc dữ liệu từ observation, gồm cả nhiễu ở stage 3.
Nếu nhiễu làm trường khoảng cách âm khi rất gần đích, tracker có thể báo
`ValueError` vì metric đầu vào phải không âm.
Xem [cách tạo observation](MOTOR_TRAIN_STATE_SPACE.md).

## 5. Điều kiện chuyển stage và cách tính metric

Riêng khi huấn luyện PPO-4R ở `takeoff`, Curriculum tính một episode đạt
khi drone sống sót và duy trì đồng thời khoảng cách đến mục tiêu **< 0,20 m**,
norm roll/pitch **< 10°** và sai số yaw **< 30°** trong **2 giây liên tục**
(100 bước ở 50 Hz). Vận tốc tuyến tính và vận tốc góc vẫn được ghi để theo dõi.
Tiêu chí ở mục 4 tiếp tục quyết định `termination_reason=success` và được
dùng để đánh giá checkpoint. Các stage sau dùng tiêu chí ở mục 4 cho cả
thành công của episode và Curriculum.

Hai trainer PPO-3R và PPO-4R dùng chung các ngưỡng dưới đây trong PyBullet.
`can_advance()` chỉ trả true nếu còn stage tiếp theo và tất cả các điều kiện
sau đều đạt. Giá trị đúng bằng ngưỡng được chấp nhận.

| Metric của stage hiện tại | Ngưỡng mặc định |
| --- | --- |
| `episode_count` | ≥ 10 episode đã được environment ghi nhận |
| `survival_rate` | ≥ 0,80 |
| `success_rate` | ≥ 0,70 |
| `position_rmse_m` | ≤ 1,10 m ở `takeoff`, ≤ 0,35 m ở các stage còn lại |
| `attitude_rmse_rad` | ≤ 15° (khoảng 0,26180 rad) |

Với đúng 10 episode, cần ít nhất 8 episode sống sót và 7 episode thành
công, đồng thời cả hai RMSE phải đạt. `can_advance()` chỉ đọc các metric
trong bảng. Tổng reward được ghi riêng để theo dõi PPO.

Với episode `j` gồm `T_j` control step và `N` episode trong cửa sổ,
mã tính MSE của từng episode trước rồi mới lấy căn bậc hai của trung bình
các MSE.

```text
position_error[j,t] = observation[j,t,12]
attitude_error[j,t] = sqrt(roll[j,t]^2 + pitch[j,t]^2)

mse_j      = (1 / T_j) * sum_t(error[j,t]^2)
rmse_stage = sqrt((1 / N) * sum_j(mse_j))
```

RMSE gồm toàn bộ bước đã chạy, kể cả lúc còn xa đích và bước kết thúc.
Mỗi episode được đặt trọng số bằng nhau dù thời lượng khác nhau. Yaw đi
vào ngưỡng `success`, còn `attitude_rmse_rad` chỉ dùng roll/pitch.

`CurriculumWindow` tích lũy mọi episode đã ghi kể từ khi vào stage.
Con số 10 là **số episode tối thiểu để xét chuyển stage**, không phải số
episode tối đa của cửa sổ. Nếu chưa đạt, episode mới tiếp tục được cộng
vào thống kê hiện có. Khi đạt, `advance_if_ready()` tăng chỉ số một đơn vị
và xóa cửa sổ. PPO tiếp tục với policy, optimizer và lịch exploration
đang dùng. Ở stage cuối `robust_takeoff`, curriculum giữ nguyên stage
và tiếp tục ghi metric cho đến khi lượt chạy kết thúc.

## 6. Đọc tiến độ và kết quả

| Nguồn | Dữ liệu curriculum |
| --- | --- |
| `info["curriculum"]` | Stage đã dùng để khởi tạo episode, điểm đặt và các tham số randomization được trả về |
| `info["curriculum_result"]` | Cờ sống sót, thành công, bốn metric của stage và cờ `advanced` ở bước kết thúc |
| `training.csv` | Một dòng mỗi episode với stage, metric, lý do kết thúc và `hold_progress_percent` |
| `training_status.json` | Snapshot của episode gần nhất, có thêm nhóm `rolling` để theo dõi |
| `<checkpoint>.pth.json` | Stage tại lúc lưu và cấu hình đầy đủ các stage trong `curriculum.stages` |

Hai tệp log nằm trong `log_dir/hover_motor_transfer/<run_id>/`.
`--monitor-window` mặc định là 20 episode và điều chỉnh cửa sổ thống kê
hiển thị. Cửa sổ này khác `CurriculumWindow`, có thể chứa kết quả từ hai
stage liên tiếp và không tham gia quyết định chuyển stage. Để xác định lý
do chưa chuyển stage, đọc `survival_rate`, `success_rate`,
`position_rmse_m` và `attitude_rmse_rad` theo đúng `stage_name`, rồi
đối chiếu số episode hoàn tất. Các cột `*_window` phục vụ theo dõi ngắn
hạn. `hold_progress_percent` là thời gian giữ liên tục ở bước cuối episode
quy đổi theo mốc 2 s. Ở `takeoff` của PPO-4R, `success` và
`hold_progress_percent` trong CSV phản ánh tiêu chí Curriculum nêu trên.
Một episode có thể đạt tiêu chí này và kết thúc với `termination_reason=timeout`.

Ở episode vừa kích hoạt chuyển stage, dòng CSV mang tên stage đã dùng để
chạy episode đó và metric được tính trước khi xóa cửa sổ. Lần reset sau
bắt đầu stage mới. Nếu checkpoint được lưu sau khi environment đã chuyển
stage, sidecar chứa stage mới dù dòng CSV cùng timestep còn mang tên stage
cũ.

## 7. Resume và đánh giá theo stage

- `--resume <checkpoint>` kiểm tra sidecar và nạp trọng số trong một run
  mới. Trainer dựng curriculum mặc định từ mã và khởi tạo ở
  `stage_index` đã lưu. Danh sách stage trong sidecar phục vụ đối chiếu.
  Cửa sổ metric, optimizer, rollout buffer, bộ đếm timestep/episode và
  lịch exploration được khởi tạo lại. `action_std` bắt đầu từ 0,60.
- CLI của trainer không có cờ chọn stage bắt đầu, chỉnh ngưỡng hay số episode
  tối thiểu. `make_training_curriculum()` trong trainer PyBullet lấy các
  stage từ `default_motor_curriculum()` và áp ngưỡng chuyển stage trong bảng.
- Khi đánh giá checkpoint, `motor_evaluate.py --stage` chọn một kịch bản cố
  định. Nếu bỏ `--stage`, evaluator dùng tên stage trong sidecar. Nó tạo
  curriculum chỉ có một stage, dùng action xác định và vẫn dùng tiêu chí
  giữ 2 s của environment PyBullet mặc định.

Lệnh đánh giá sau chạy từ thư mục `drone-control-using-reinforcement-learning`
và mở một lượt đánh giá PyBullet gồm 20 episode của `short_reaching`.

```powershell
python -m gym_pybullet_drones.learning.motor_evaluate --checkpoint "checkpoints_motor_transfer/<run_id>/<checkpoint>.pth" --stage short_reaching --episodes 20 --seed 42
```

## 8. Mã nguồn đối chiếu

- [Curriculum dùng chung](../../../../drone_control/action_spaces/motor_residual/curriculum.py)
  định nghĩa cấu hình, lấy mẫu, metric và tiêu chí chuyển stage.
- [Trainer motor_train.py](../../../gym_pybullet_drones/learning/motor_train.py)
  quản lý seed, resume, ghi CSV và lưu sidecar.
- [Environment motor PyBullet](../../../gym_pybullet_drones/envs/ProjectAirSimMotorHoverAviary.py)
  áp điều kiện reset và ghi kết quả cuối episode.
- [TaskContract và SuccessTracker](../../../../drone_control/task_contract.py)
  định nghĩa điểm đặt, giới hạn nhiệm vụ và thời gian giữ.
- [TrainingMonitor](../../../../drone_control/action_spaces/motor_residual/monitoring.py)
  định nghĩa cửa sổ hiển thị và snapshot.
- [Evaluator PyBullet](../../../gym_pybullet_drones/learning/motor_evaluate.py)
  chạy kịch bản cố định và xuất kết quả theo episode.
- [Kiểm thử curriculum](../../../../tests/action_spaces/motor_residual/test_curriculum.py)
  đối chiếu thứ tự stage, miền lấy mẫu và tiêu chí chuyển stage.

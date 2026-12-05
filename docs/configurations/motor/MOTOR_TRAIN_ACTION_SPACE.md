# Không gian hành động của tác nhân trong motor_train.py

## 1. Tổng quan

`gym_pybullet_drones.learning.motor_train` huấn luyện một policy PPO điều khiển bốn
rotor của một drone trong `ProjectAirSimMotorHoverAviary` (PyBullet). Mỗi bước,
policy phát một vector bốn số thực. Mỗi số điều chỉnh tín hiệu của một rotor quanh
mức hover đã hiệu chuẩn. Environment chuyển tín hiệu mục tiêu thành RPM, mô phỏng
độ trễ của motor, rồi dùng RPM thực tế để tính lực đẩy và mô-men.

```text
Observation 13D → Actor PPO → Action chuẩn hóa 4D → Hàng đợi trễ
→ Tín hiệu motor mục tiêu → RPM mục tiêu → RPM thực tế
→ Lực đẩy và mô-men trong PyBullet → Observation tiếp theo
```

| Thuộc tính | Giá trị |
| --- | --- |
| Kiểu Gymnasium | `Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)` |
| Số chiều action | 4, mỗi chiều tương ứng một rotor |
| Thứ tự | `[FL, FR, RL, RR]` |
| Đơn vị | Không thứ nguyên |
| Ý nghĩa `a_i = 0` | Rotor nhận tín hiệu hover hiệu dụng làm mục tiêu |
| Tần số điều khiển / vật lý | 50 Hz / 240 Hz |
| Action mapping | `hover_centered_symmetric_signal_residual`, version 5, `scale = 0,05` |

Đây là lệnh ở cấp rotor. Các thành phần roll, pitch, yaw và vận tốc trong
observation là dữ liệu phản hồi của drone. Policy phải học phối hợp bốn rotor
để điều chỉnh lực đẩy tổng và các mô-men. Xem
[cấu hình PPO tổng thể](../MOTOR_TRAIN_PPO_CONFIGURATION.md) cho observation,
reward, tiêu chí thành công và curriculum đầy đủ.

## 2. Contract giữa policy và environment

| Chỉ số | Rotor | Vị trí | Actuator trong ProjectAirSim | Link trong URDF |
| ---: | --- | --- | --- | --- |
| 0 | FL | Trước trái | `Prop_FL_actuator` | `prop_fl_link` |
| 1 | FR | Trước phải | `Prop_FR_actuator` | `prop_fr_link` |
| 2 | RL | Sau trái | `Prop_RL_actuator` | `prop_rl_link` |
| 3 | RR | Sau phải | `Prop_RR_actuator` | `prop_rr_link` |

`PPO.select_action()` trả về mảng NumPy dạng `(4,)`. Environment cũng chấp nhận
`(1, 4)` cho một drone và lấy hàng duy nhất trước khi xử lý. Dữ liệu được chuyển
sang `float64` để kiểm tra và tính toán. Shape khác `(4,)` sau bước này,
`NaN`, vô cực hoặc giá trị ngoài `[-1, 1]` gây `ValueError`. Hai đầu mút
được chấp nhận. Environment kiểm tra cận trực tiếp và không tự kẹp lệnh vượt cận.

### Actor sinh action như thế nào

Actor nhận trực tiếp observation 13D qua hai lớp ẩn 64 nút dùng `Tanh`,
rồi dùng `Linear(64, 4)` và `Tanh` để sinh mean. Lớp Linear cuối khởi
tạo weight và bias bằng 0 nên mean của bốn chiều ban đầu đều bằng 0.

Trong huấn luyện, `policy_old` lấy mẫu từ Gaussian đa biến bốn chiều.
Trainer clip mẫu ở ranh giới gọi environment.

```text
a_raw ~ Normal_4(mu(s), Sigma)
a_requested = clip(a_raw, -1.0, 1.0)
Sigma_ii = sigma^2
Sigma_ij = 0.20 * sigma^2  với i != j
```

`sigma` là độ lệch chuẩn của mẫu Gaussian thô và tương quan `0,20` áp
dụng trên các cặp thành phần Gaussian. Tương quan dương làm nhiễu thăm dò có xu hướng
cùng chiều, trong khi policy vẫn có thể phát lệnh khác nhau cho từng rotor.
Khi đánh giá bằng `motor_evaluate.py`, action xác định là `mu(s)`.
Một policy mới khởi tạo cho action xác định bằng 0 và vẫn có thể phát action
khác 0 lúc huấn luyện do lấy mẫu.

### Exploration trong quá trình huấn luyện

| Global timestep | `action_std` sau lần giảm tại mốc đó |
| ---: | ---: |
| 0 | 0,60 |
| 250.000 | 0,50 |
| 500.000 | 0,40 |
| 750.000 | 0,30 |
| 1.000.000 | 0,20 |
| 1.250.000 | 0,10 |

`action_std` giảm `0,10` mỗi `250.000` control step, cập nhật cho cả
`policy` và `policy_old`, với sàn `0,10`. Lượt chạy mặc định có ngân sách
`1.000.000` timestep. Mốc `1.250.000` chỉ áp dụng nếu ngân sách của một
lượt chạy đủ dài. Tham số exploration, tương quan, kích thước và cận action là cấu
hình trong mã. CLI có `--max-timesteps` và `--seed` để đặt ngân sách và seed.

### Action lưu trong PPO

`select_action()` lưu observation, mẫu Gaussian thô, log-probability và
value. PPO tính lại log-probability trực tiếp trên mẫu thô đó. Trainer
tạo một vector đã clip riêng để gửi vào environment, nơi có thể áp dụng
trễ action. `record_outcome()` lưu reward, trạng thái kết thúc và thông
tin cần để bootstrap từ observation tiếp theo. Trainer cập nhật PPO sau
mỗi 2.000 control step và đồng bộ trọng số mới sang `policy_old`. Hệ số
`eps_clip = 0,2` áp dụng cho tỷ số xác suất trong PPO loss.

## 3. Từ action chuẩn hóa đến tín hiệu motor

Environment tải hiệu chuẩn từ `config/motor_control.json` ở thư mục dự án cha.
Tệp phải có `max_rpm`, `hover_rpm`, `hover_control_signal` và đúng
`actuator_order`, cùng cờ `verification.passed = true`. Khi khởi tạo, environment
còn đối chiếu `MAX_RPM` và `HOVER_RPM` của mô hình URDF với hiệu chuẩn.

Gọi `h` là tín hiệu hover hiệu dụng và `a_applied_i` là lệnh chuẩn hóa sau
hàng đợi trễ. Tại mỗi bước điều khiển, environment dùng chung một `h` và một
hệ số `scale` cho bốn rotor.

```text
h            = hover_control_signal + hover_signal_bias
scale        = 0.05
signal_i     = h + scale * a_applied_i
target_rpm_i = max_rpm * sqrt(signal_i)
```

Khoảng tín hiệu khả dụng là `[h - 0.05, h + 0.05]`. Mapping yêu cầu
`h ∈ [0.05, 0.95]` để toàn bộ dải action tạo tín hiệu trong `[0, 1]`.
Với hiệu chuẩn hiện tại, `h = 0.640625` và `max_rpm = 6396.667`
ở điều kiện danh định.

| Action một rotor | Tín hiệu mục tiêu | RPM mục tiêu xấp xỉ |
| ---: | ---: | ---: |
| −1,0 | 0,5906250 | 4.915,97 |
| −0,5 | 0,6156250 | 5.018,94 |
| 0,0 | 0,6406250 | 5.119,83 |
| +0,5 | 0,6656250 | 5.218,77 |
| +1,0 | 0,6906250 | 5.315,88 |

Tại hiệu chuẩn này, `-1` vẫn yêu cầu lực đẩy dương và `0` yêu cầu mức
hover. Action tuyến tính theo `signal`; RPM mục tiêu thay đổi theo căn bậc hai.
Sau khi RPM xác lập và nếu các điều kiện khác giữ nguyên, lực rotor tỷ lệ tuyến
tính với `signal`.

## 4. Trễ điều khiển và động học motor

`_preprocessAction()` kiểm tra lệnh, lưu `requested_action` rồi lấy
`applied_action` từ hàng đợi nếu stage có trễ. Khi reset, RPM thực tế và các
vector theo dõi được khởi tạo bằng 0. Hàng đợi được điền các action zero tương
ứng số bước trễ. Nếu trễ một bước, bước đầu tiên dùng action zero để đặt RPM
mục tiêu ở mức hover hiệu dụng, trong khi RPM thực tế bắt đầu tăng từ 0.

Motor theo đáp ứng bậc nhất trong miền RPM:

```text
dt     = physics_steps_for_this_command / 240 s
tau    = 0.005 s * motor_time_constant_scale
alpha  = 1 - exp(-dt / tau)
rpm_i  = rpm_i + alpha * (target_rpm_i - rpm_i)
```

Environment cập nhật RPM một lần mỗi lệnh với thời lượng vật lý của lệnh đó.
PyBullet lặp mẫu `4, 5, 5, 5, 5` substep tại 240 Hz. Mỗi lệnh kéo dài
16,67 hoặc 20,83 ms, trung bình 20 ms.

| Stage | Trễ action | Hover bias | Hệ số `tau` | Hệ số lực đẩy |
| --- | ---: | --- | --- | --- |
| `takeoff`, `short_reaching`, `attitude_hover` | 0 bước | 0 | 1,00 | 1,00 |
| `robust_takeoff` | 1 lệnh (trung bình 20 ms) | [−0,015; +0,015] | [0,90; 1,10] | [0,95; 1,05] |

Ở `robust_takeoff`, hover bias, hệ số `tau` và hệ số lực đẩy được lấy mẫu
cho mỗi episode. Stage này còn thay đổi khối lượng và quán tính theo hệ số
`0,95–1,05`, thêm lực ngoài và nhiễu observation. Các yếu tố này thay đổi phản
ứng của drone với action. Shape, thứ tự và cận action giữ cùng contract qua
các stage. Điểm hover hiệu dụng xác định lệnh nền của mapping. Trạng thái cân
bằng thực tế còn phụ thuộc khối lượng, lực đẩy, tư thế và nhiễu.

## 5. Từ RPM đến lực và mô-men

`_physics()` dùng RPM thực tế sau lọc. Lực của mỗi rotor tác dụng theo trục
`+z` của link rotor trong PyBullet. Cánh tay đòn tại vị trí các rotor tạo mô-men
roll và pitch. Mô-men phản lực yaw được cộng theo dấu quay của bốn rotor và
áp dụng quanh trục `+z` của link tâm.

```text
F_i        = KF * thrust_scale * rpm_i^2
tau_yaw    = KM * thrust_scale * sum(sign_i * rpm_i^2)
sign       = [-1, +1, +1, -1]  # FL, FR, RL, RR trong hệ link PyBullet
```

Trong URDF hiện tại, `KF ≈ 1.140288e-7 N/RPM²` và
`KM ≈ 9.524780e-9 N·m/RPM²`. Dấu yaw trên là dấu dùng khi áp mô-men vào vật lý
PyBullet. Khi đọc observation theo quy ước NED/FRD, phép đổi hệ lật dấu thành
phần `y` và `z`.

Để hiểu cách bốn action phối hợp, xét các mẫu sau quanh mức hover, với
`u > 0` và cả bốn lệnh nằm trong miền hợp lệ.

| Mẫu action `[FL, FR, RL, RR]` | Tác động chính |
| --- | --- |
| `[+u, +u, +u, +u]` | Tăng lực đẩy tổng |
| `[+u, -u, +u, -u]` | Chênh lệch lực trái–phải để tạo roll |
| `[+u, +u, -u, -u]` | Chênh lệch lực trước–sau để tạo pitch |
| `[-u, +u, +u, -u]` | Tăng mô-men yaw theo trục `+z` của link PyBullet |

Các mẫu minh họa mô-men chủ đạo trong mô hình đối xứng, ở điều kiện danh định
sau khi RPM xác lập. Actor tự học bốn lệnh rotor. Bảng minh họa không phải bộ
trộn lệnh được áp dụng trong chương trình huấn luyện.

## 6. Quan sát và chẩn đoán action

| Trường trong `info` của environment | Ý nghĩa |
| --- | --- |
| `requested_action` | Vector chuẩn hóa do policy phát tại bước hiện tại |
| `applied_action` | Vector chuẩn hóa thực thi sau hàng đợi trễ |
| `motor_signal` | Tín hiệu mục tiêu sau mapping, trước đáp ứng motor |
| `motor_rpm` | RPM thực tế sau bước cập nhật động học motor |

`training.csv` ghi thống kê **theo episode**, tại
`log_dir/hover_motor_transfer/<run_id>/training.csv`.

- `applied_action_mean_*` và `applied_action_std_*` là trung bình và độ lệch
  chuẩn theo thời gian của action đã áp dụng, tính riêng mỗi rotor.
- `motor_signal_mean_*` là trung bình tín hiệu motor mục tiêu theo thời gian,
  với hậu tố `fl`, `fr`, `rl`, `rr` cho ba nhóm thống kê trên.
- `action_near_bound_fraction` là tỷ lệ số thành phần của **action policy yêu
  cầu** có `|a_i| >= 0.95`, tính trên tất cả bước và rotor trong episode.
- `final_saturation_fraction` là tỷ lệ rotor có **tín hiệu mục tiêu** ở bước cuối
  thỏa `signal_i <= 0.02` hoặc `signal_i >= 0.98`. Hai ngưỡng này lấy từ
  `saturation_margin = 0.02`.
- `action_std` là `sigma` hiện hành tại lúc ghi dòng log. Cột này khác
  `applied_action_std_*`, vốn được tính từ action đã áp dụng trong episode.

Hai chỉ số sát biên dùng miền giá trị và cửa sổ thời gian khác nhau. Chẳng hạn,
ở điều kiện danh định, `a_i = -1` được tính là sát biên action, còn tín hiệu
tương ứng `0.590625` nằm trong vùng vận hành của motor. Dải tín hiệu hẹp
tăng độ phân giải lệnh quanh hover nhưng giảm lực và mô-men hiệu chỉnh khả dụng.
Trainer có thể clip mẫu Gaussian vào đúng biên action. Reward v8 dùng vị trí,
tiếp cận, survival và attitude. Tín hiệu bão hòa được ghi để chẩn đoán.

## 7. Checkpoint, kiểm tra và chuyển sang ProjectAirSim

Tệp `.pth` lưu trọng số policy. Sidecar `.pth.json` dùng schema 9 và lưu các
thông tin liên quan đến action gồm `action_dim`, `action_bounds`,
`actuator_order`, tên và version mapping, `policy_distribution`, giới hạn
tín hiệu ProjectAirSim, hiệu chuẩn RPM/hover, chu kỳ điều khiển và cấu hình
exploration trong `ppo_config`. Khi đọc sidecar, trainer đối chiếu schema,
kiểu policy, kích thước, thứ tự rotor, mapping, phân phối, giới hạn tín hiệu và
contract observation/nhiệm vụ. `--resume` và `--verify-checkpoint` còn yêu cầu
reward version hiện hành. `motor_evaluate.py` cho phép reward version khác
khi các phần còn lại của contract tương thích và đánh giá bằng reward hiện hành.

`--resume` nạp trọng số, khởi tạo curriculum tại stage đã lưu và tạo lượt chạy
mới. Bộ đếm timestep và lịch exploration bắt đầu lại, nên `action_std` trở
về `0,60`. Khi chuyển policy sang ProjectAirSim, giữ nguyên thứ tự bốn rotor và
mapping version 5. Cùng một action trong checkpoint mapping v4 tạo tín hiệu
motor khác nên bộ kiểm tra từ chối nạp checkpoint đó cho mapping hiện tại.
Môi trường ProjectAirSim dùng tín hiệu chuẩn hóa sau mapping
cho actuator theo tên, còn PyBullet chuyển tín hiệu đó thành RPM mục tiêu.

Để kiểm tra checkpoint và một action xác định từ observation zero mà không mở
simulator, chạy từ thư mục `drone-control-using-reinforcement-learning`:

```powershell
python -m gym_pybullet_drones.learning.motor_train --verify-checkpoint "checkpoints_motor_transfer/<run_id>/<checkpoint>.pth"
```

Để xem action theo từng bước trong **một lượt đánh giá có chạy PyBullet**,
dùng `--trace` và chỉ định stage cần khảo sát. Lệnh dưới đây dùng
`attitude_hover` để kiểm tra action quanh trạng thái hover:

```powershell
python -m gym_pybullet_drones.learning.motor_evaluate --checkpoint "checkpoints_motor_transfer/<run_id>/<checkpoint>.pth" --stage attitude_hover --episodes 1 --trace
```

## 8. Mã nguồn đối chiếu

- [Trainer và cấu hình PPO](../../../gym_pybullet_drones/learning/motor_train.py)
  chứa các hằng số, vòng lặp điều khiển, logging, checkpoint và action xác định.
- [PPO và ActorCritic](../../../../drone_control/algorithms/ppo.py) định nghĩa
  Gaussian đa biến, phép `tanh`, log-probability và rollout buffer.
- [Mapping motor dùng chung](../../../../drone_control/action_spaces/motor_residual/action_mapping.py),
  [contract motor-transfer](../../../gym_pybullet_drones/motor_transfer.py) và
  [hiệu chuẩn motor](../../../../config/motor_control.json) xác định thứ tự rotor,
  cận, phép đổi hệ trục và mapping.
- [Environment motor](../../../gym_pybullet_drones/envs/ProjectAirSimMotorHoverAviary.py),
  [BaseAviary](../../../gym_pybullet_drones/envs/BaseAviary.py) và
  [URDF](../../../gym_pybullet_drones/assets/projectairsim_motor.urdf) mô tả trễ
  điều khiển, RPM, physics substep, vị trí rotor và lực/mô-men.
- [Curriculum](../../../../drone_control/action_spaces/motor_residual/curriculum.py),
  [reward dùng chung](../../../../drone_control/action_spaces/motor_residual/reward.py) và
  [môi trường ProjectAirSim](../../../../drone_control/action_spaces/motor_residual/env.py)
  xác định randomization theo stage, ngưỡng bão hòa và cách gửi tín hiệu sang actuator.
- [Mã đánh giá](../../../gym_pybullet_drones/learning/motor_evaluate.py),
  [kiểm thử motor-transfer](../../../tests/test_motor_transfer.py),
  [kiểm thử environment PyBullet](../../../tests/test_projectairsim_motor_env.py) và
  [kiểm thử action của PPO](../../../../tests/common/test_ppo_action_bounds.py)
  là các điểm đối chiếu hành vi và contract.

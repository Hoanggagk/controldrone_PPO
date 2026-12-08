# Cấu hình PPO của `motor_train.py`

## 1. Phạm vi và nguồn cấu hình

Tài liệu này mô tả đúng profile PPO motor-transfer được chạy bằng:

```powershell
python -m gym_pybullet_drones.learning.motor_train
```

Biến thể PPO-3R dùng cùng vòng huấn luyện PyBullet và tính tổng phần thưởng
vị trí, tư thế và duy trì hoạt động. Chương trình trên tiếp tục chạy PPO-4R.

```powershell
python -m gym_pybullet_drones.learning.motor_train_3r --seed 42
```

Các lượt PPO-3R mang tiền tố `pybullet_motor_3r_`. Checkpoint dùng
`reward_version = 9` và cần đúng điểm chạy khi dùng `--resume` hoặc
`--verify-checkpoint`. Evaluator PyBullet hiện chấm cả hai biến thể với
cùng hàm phần thưởng 4R và báo phiên bản phần thưởng huấn luyện riêng.

Profile này huấn luyện trong PyBullet nhưng tạo checkpoint có cùng kiến trúc
policy và contract với phương pháp `motor_residual` của ProjectAirSim. Đây là
profile riêng, không dùng cấu hình PPO lịch sử 12D trong `train_hover.py`.

Nguồn có thẩm quyền của cấu hình:

- [`motor_train.py`](../../gym_pybullet_drones/learning/motor_train.py): tham số
  PPO, vòng lặp training, checkpoint và logging.
- [`ProjectAirSimMotorHoverAviary.py`](../../gym_pybullet_drones/envs/ProjectAirSimMotorHoverAviary.py):
  observation, action, reward và điều kiện kết thúc episode.
- [`motor_transfer.py`](../../gym_pybullet_drones/motor_transfer.py): mapping motor
  và thứ tự actuator.
- [`reward.py`](../../../drone_control/action_spaces/motor_residual/reward.py):
  công thức và hệ số PPO-4R dùng chung.
- [`../../../drone_control/algorithms/ppo.py`](../../../drone_control/algorithms/ppo.py):
  implementation Actor-Critic, GAE và PPO update dùng chung.
- [`../../../drone_control/action_spaces/motor_residual/curriculum.py`](../../../drone_control/action_spaces/motor_residual/curriculum.py):
  bốn curriculum stage và quality gate chuyển stage.

Nếu tài liệu và source khác nhau, source là giá trị cần dùng.

## 2. Bảng cấu hình nhanh

| Nhóm        | Tham số              |         Giá trị hiện tại |
| ----------- | -------------------- | -----------------------: |
| Kích thước  | `state_dim`          |                       13 |
| Kích thước  | `action_dim`         |                        4 |
| Policy      | Distribution         | `mean_tanh_gaussian` |
| Policy      | `action_correlation` |                     0,20 |
| Exploration | `action_std_init`    |                      0,6 |
| Exploration | Mức giảm / chu kỳ    |  0,10 / 250.000 timestep |
| Exploration | `min_action_std`     |                      0,1 |
| PPO         | `gamma`              |                    0,995 |
| PPO         | `gae_lambda`         |                    0,975 |
| PPO         | `eps_clip`           |                      0,2 |
| PPO         | `K_epochs`           |                tối đa 80 |
| PPO         | `target_kl`          |                     `None` |
| Optimizer   | Actor learning rate  |                   `3e-4` |
| Optimizer   | Critic learning rate |                   `3e-4` |
| Training    | Chu kỳ update        |           2.000 timestep |
| Training    | Ngân sách mặc định   |       1.000.000 timestep |
| Training    | Giới hạn episode     |          750 bước = 15 s |
| Checkpoint  | Chu kỳ lưu           |         100.000 timestep |
| Mô phỏng    | Control / physics    |           50 Hz / 240 Hz |

Các hyperparameter PPO trên là hằng số trong source, không phải tùy chọn CLI.
`--max-timesteps`, `--seed`, GUI, recording và monitoring có thể thay đổi từ
command line.

PyBullet phân bổ `4, 5, 5, 5, 5` bước vật lý cho mỗi nhóm 5 lệnh. Một giây
mô phỏng có đúng 50 lệnh và 240 bước vật lý. Lịch PPO update, exploration và
checkpoint tính theo số lệnh toàn run. Ví dụ, 2.000 lệnh tương ứng 40 s mô phỏng.

## 3. Kiến trúc Actor-Critic

Cả actor và critic nhận trực tiếp observation 13D.

```text
Actor:  13 -> Linear(64) -> Tanh
       -> Linear(64) -> Tanh -> Linear(4) -> Tanh

Critic: 13 -> Linear(64) -> Tanh
       -> Linear(64) -> Tanh -> Linear(1)
```

Lớp Linear cuối của actor có weight và bias khởi tạo bằng 0. `Tanh` đặt
cận cho mean, ban đầu bằng 0. Policy lấy mẫu action thô từ Gaussian đa
biến. Trainer clip mẫu về `[-1, 1]` trước `env.step()` và giữ mẫu thô
cho PPO. Đánh giá xác định trả mean của actor.

Với `action_std = sigma` và `action_correlation = 0,20`, covariance có:

```text
Sigma_ii = sigma^2
Sigma_ij = 0,20 * sigma^2, i != j
```

Tương quan dương tạo thành phần collective chung giữa bốn rotor, trong khi vẫn
giữ nhiễu vi sai để policy học điều khiển attitude.

## 4. Không gian trạng thái 13D

Observation dùng hệ tọa độ NED/FRD và có layout schema version 3:

```text
s_t = [x, y, z, roll, pitch, yaw,
       v_x, v_y, v_z,
       omega_x, omega_y, omega_z,
       distance_to_goal]
```

| Chỉ số | Thành phần                              | Đơn vị |
| -----: | --------------------------------------- | ------ |
|    0–2 | Vị trí `x, y, z` trong NED              | m      |
|    3–5 | `roll, pitch, yaw` trong FRD            | rad    |
|    6–8 | Vận tốc tuyến tính `v_x, v_y, v_z`      | m/s    |
|   9–11 | Vận tốc góc `omega_x, omega_y, omega_z` | rad/s  |
|     12 | Khoảng cách Euclidean tới goal          | m      |

Goal mặc định là `[0, 0, -2] m`. Observation space không đặt cận hữu hạn.
Ở stage robust, sensor noise được cộng vào toàn bộ vector observation.

## 5. Không gian hành động và mapping motor

Action có thứ tự cố định:

```text
a_t = [FL, FR, RL, RR], a_i in [-1, 1]
```

Tên actuator tương ứng là `Prop_FL_actuator`, `Prop_FR_actuator`,
`Prop_RL_actuator`, `Prop_RR_actuator`. Với hover signal hiệu dụng `h`, mapping
version 5 dùng `scale = 0,05` cố định.

```text
scale    = 0.05
signal_i = h + scale * a_i
RPM_i    = max_rpm * sqrt(signal_i)
```

Giá trị calibration mặc định là `h = 0,640625`, `max_rpm = 6396,667` và
`hover_rpm = 5119,831688`. Tín hiệu motor mục tiêu nằm trong
`[0,590625; 0,690625]` ở điều kiện danh định. Ở stage robust, `hover_signal_bias` có thể thay đổi
`h`. Environment còn mô phỏng motor lag bậc nhất với time constant mặc định
`5 ms`; stage robust có thể scale time constant từ 0,90 đến 1,10.

## 6. PPO update và GAE

Mỗi transition lưu state, action thô, log-probability Gaussian, value, reward, next value,
`terminated` và `truncated`. Cứ 2.000 timestep, toàn bộ rollout buffer được dùng
cho một PPO update; implementation hiện tại không chia mini-batch.

GAE dùng:

```text
delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V(s_t)
A_t     = delta_t + gamma * lambda * A_{t+1}
```

Recursion dừng tại cả `terminated` và `truncated`. Tuy nhiên, time-limit
truncation vẫn bootstrap `V(s_{t+1})`, còn terminal thật đặt next value bằng 0.
Advantage được chuẩn hóa trước khi tối ưu.

Objective actor dùng PPO clipped surrogate với `eps_clip = 0,2`. Loss tổng:

```text
loss = policy_loss + 0,5 * MSE(V, return) - 0,01 * entropy
```

Mỗi update chạy 80 epoch theo mặc định với `target_kl = None`.
Approximate KL vẫn được ghi để theo dõi. Entropy là entropy Gaussian
với covariance do lịch exploration đặt. Sau update, policy mới được copy
sang `policy_old` và buffer được xóa.

## 7. Lịch exploration

`action_std` giảm theo tổng timestep, không phụ thuộc số episode:

|  Timestep | `action_std` |
| --------: | -----------: |
|         0 |        0,600 |
|   250.000 |        0,500 |
|   500.000 |        0,400 |
|   750.000 |        0,300 |
| 1.000.000 |        0,200 |
| 1.250.000 |        0,100 |

Do đó sàn 0,1 không đạt tới trong một run mặc định 1.000.000 timestep. Lịch
theo timestep giúp episode crash sớm không làm exploration giảm nhanh hơn.

## 8. Reward version 8 (PPO-4R)

PyBullet và ProjectAirSim cùng dùng reward dựa trên PPO-4R ở Mục 2.3.3,
phương trình (6)–(10) của bài báo, với yaw được bổ sung vào thành phần Attitude.
Đặt `d_t` là khoảng cách Euclid tới mục tiêu. Các góc dùng radian.
Reward tổng là tổng bốn thành phần.

| Thành phần | Công thức mỗi control step |
|---|---|
| Position | `max(0, 1 - d_t / 0,5)` |
| Approach | `2,0 * (d_(t-1) - d_t)` |
| Survival | `0,1` nếu bước thực thi an toàn, `0` nếu kết thúc do lỗi |
| Attitude | `-0,15 * (abs(roll) + abs(pitch) + abs(yaw_error))` |

`yaw_error` là sai số `yaw - yaw_target` quy về khoảng `[-π, π]`.
Bán kính reward vị trí là `0,5 m`. Cấu hình motor dùng hệ số approach `2,0`
và attitude `0,15`. Survival `0,1` mỗi bước lấy trực tiếp từ bài báo.
Công thức áp dụng trực tiếp cho từng lệnh ở 50 Hz, với
`d_(t-1)` của bước đầu lấy từ trạng thái sau reset. Reward dùng khoảng cách
và attitude trước khi thêm sensor noise vào observation.

Thành công được ghi nhận sau 2 s liên tục thỏa các điều kiện:

- Sai số vị trí `< 0,20 m`.
- Norm vận tốc `< 0,20 m/s`.
- Norm roll/pitch `< 10 deg`.
- Norm vận tốc góc `< 15 deg/s`.
- Sai số yaw `< 15 deg`.

Trong PyBullet, episode kết thúc khi success, collision, vượt giới hạn attitude
hoặc vị trí, chạm đất hoặc timeout sau 15 s. Vận tốc trên 5 m/s tự nó không kết
thúc episode khi chạy `motor_train.py` hoặc `test_motor.py`. Tiêu chí giữ mục
tiêu vẫn yêu cầu vận tốc dưới 0,20 m/s. Ở bước kết thúc do lỗi, ba thành phần
position, approach và attitude vẫn được tính.

## 9. Curriculum

Một policy duy nhất học tuần tự bốn stage:

| Stage            | Điều kiện khởi tạo và randomization chính                                                                                                                                              |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `takeoff`        | Bắt đầu tại `z=-0,50 m`, goal `z=-2 m`; không nhiễu/randomization.                                                                                                                     |
| `short_reaching` | `x,y ±0,10 m`, tilt `±3 deg`, velocity `±0,05 m/s`, bắt đầu `z=-1,50 m`.                                                                                                               |
| `attitude_hover` | Bắt đầu ngay tại goal, không perturbation.                                                                                                                                             |
| `robust_takeoff` | `x,y ±0,10 m`, tilt `±5 deg`, velocity `±0,10 m/s`, lực ngoài `±0,50 N`, mass/thrust `0,95–1,05`, motor time constant `0,90–1,10`, noise `0,005`, delay 1 step và hover bias `±0,015`. |

PPO-3R và PPO-4R dùng cùng ngưỡng chuyển stage trong PyBullet. Để chuyển stage,
cần ít nhất 10 episode trong cửa sổ hiện tại và đồng thời đạt các điều kiện sau.

- Survival rate `>= 0,80`.
- Success rate `>= 0,70`.
- Attitude RMSE `<= 15 deg`.
- Position RMSE `<= 1,10 m` ở `takeoff`, `<= 0,35 m` ở stage khác.

Khi chuyển stage, cửa sổ metric được xóa.

## 10. Checkpoint, resume và artifact

Mỗi run tạo thư mục mới, không ghi đè artifact:

```text
log_dir/hover_motor_transfer/<run_id>/
  training.csv
  training_status.json

checkpoints_motor_transfer/<run_id>/
  episode_<episode>_step_<timestep>.pth
  episode_<episode>_step_<timestep>.pth.json
  final_<...>.pth
  final_<...>.pth.json
```

File `.pth` chứa `state_dict` của policy. Sidecar `.pth.json` schema 9 lưu
observation/action contract, reward version 8, PPO config, curriculum stage,
calibration, simulator config, runtime version và source fingerprint.

`--resume` yêu cầu sidecar có `action_mapping_version = 5` và
`reward_version = 8`. Sau khi kiểm tra contract,
nó nạp trọng số policy và khởi tạo curriculum
tại stage đã lưu. Nó tạo run mới và **không khôi phục** optimizer state, rollout
buffer, cửa sổ curriculum, timestep/episode counter hoặc lịch `action_std`;
`action_std` bắt đầu lại từ 0,6. Vì vậy đây là tiếp tục từ trọng số, không phải
khôi phục bit-for-bit toàn bộ training state.

Kiểm tra tương thích checkpoint mà không chạy simulator training:

```powershell
python -m gym_pybullet_drones.learning.motor_train `
  --verify-checkpoint "checkpoints_motor_transfer\<run_id>\<checkpoint>.pth"
```

Để chạy policy trong PyBullet và ghi báo cáo theo episode, dùng
[`motor_evaluate`](../HUONG_DAN_CHAY_CHUONG_TRINH.md#đánh-giá-policy-trong-pybullet).

## 11. Monitoring

`training.csv` ghi reward, survival/success, curriculum metrics, RMSE,
`action_std`, termination reason, motor statistics và ba chẩn đoán PPO gần nhất:

- `ppo_approx_kl`.
- `ppo_clip_fraction`.
- `ppo_epochs_completed`.

`training_status.json` là snapshot tiến độ mới nhất. Mặc định console báo cáo
mỗi 10 episode với cửa sổ rolling 20 episode. `--quiet-monitor` chỉ tắt output
console; status và CSV vẫn được ghi.

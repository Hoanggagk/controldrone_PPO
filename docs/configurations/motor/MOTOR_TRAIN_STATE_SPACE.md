# Không gian trạng thái của tác nhân trong motor_train.py

## 1. Contract đầu vào của policy

`gym_pybullet_drones.learning.motor_train` huấn luyện PPO để một drone tiếp
cận điểm đặt và giữ ổn định trong `ProjectAirSimMotorHoverAviary`, chạy trên
PyBullet. Trong tài liệu này, **observation** là vector trạng thái mà actor
và critic nhận tại mỗi bước điều khiển. Trạng thái nội bộ của môi trường còn
bao gồm động học motor, thông tin episode và điều kiện mô phỏng.

| Thuộc tính | Giá trị trong `motor_train.py` |
| --- | --- |
| Số chiều observation | `STATE_DIM = len(OBSERVATION_LAYOUT) = 13` |
| Kiểu và shape | `np.float32`, `(13,)` |
| Observation space | `Box(low=-inf, high=inf, shape=(13,), dtype=np.float32)` |
| Nguồn dữ liệu | Kinematic state của drone duy nhất, chỉ số 0 |
| Phiên bản observation | `OBSERVATION_SCHEMA_VERSION = 3` |
| Tọa độ vị trí và vận tốc tuyến tính | NED, với trục `+z` hướng xuống |
| Điểm đặt và hướng đặt mặc định | `[0, 0, -2]` m và `yaw_target_rad = 0` |
| Nhịp observation | 50 Hz trung bình, một observation sau mỗi nhóm 4 hoặc 5 bước ở 240 Hz |
| Tiền xử lý trong mạng | Actor và critic nhận observation 13D trực tiếp |

Cận vô hạn là khai báo của `Box`. Environment giữ đơn vị vật lý của dữ liệu
và không kẹp từng trường vào khoảng hữu hạn. Các ngưỡng kết thúc episode thuộc
`TaskContract` và environment. Xem
[cấu hình PPO tổng thể](../MOTOR_TRAIN_PPO_CONFIGURATION.md) và
[tài liệu action space](MOTOR_TRAIN_ACTION_SPACE.md).

## 2. Bố cục vector 13 chiều

```text
s = [x, y, z, roll, pitch, yaw,
     vx, vy, vz, omega_x, omega_y, omega_z, distance_to_goal]
```

| Chỉ số | Tên chính thức trong `OBSERVATION_LAYOUT` | Đơn vị | Ý nghĩa |
| ---: | --- | --- | --- |
| 0 | `x_m` | m | Vị trí tuyệt đối theo trục Bắc |
| 1 | `y_m` | m | Vị trí tuyệt đối theo trục Đông |
| 2 | `z_m` | m | Tọa độ theo trục hướng xuống. Drone phía trên mốc có `z < 0`. |
| 3 | `roll_rad` | rad | Góc Euler roll sau đổi quy ước trục |
| 4 | `pitch_rad` | rad | Góc Euler pitch sau đổi quy ước trục |
| 5 | `yaw_rad` | rad | Góc Euler yaw sau đổi quy ước trục |
| 6 | `vx_mps` | m/s | Vận tốc theo trục Bắc |
| 7 | `vy_mps` | m/s | Vận tốc theo trục Đông |
| 8 | `vz_mps` | m/s | Vận tốc theo trục hướng xuống. Drone đi lên có `vz < 0`. |
| 9 | `roll_rate_radps` | rad/s | Thành phần vận tốc góc quanh trục `x` thế giới trong PyBullet sau đổi dấu |
| 10 | `pitch_rate_radps` | rad/s | Thành phần vận tốc góc quanh trục `y` thế giới trong PyBullet sau đổi dấu |
| 11 | `yaw_rate_radps` | rad/s | Thành phần vận tốc góc quanh trục `z` thế giới trong PyBullet sau đổi dấu |
| 12 | `distance_to_goal_m` | m | Khoảng cách Euclid từ vị trí drone đến điểm đặt trước khi cộng nhiễu |

Ba thành phần vị trí là tọa độ tuyệt đối. Trường cuối chỉ biểu diễn độ lớn
khoảng cách. Hai vị trí ở hai phía đối diện của mục tiêu có thể có cùng giá
trị ở trường cuối và vẫn phân biệt được qua các trường 0–2. Với mục tiêu cố
định, trường khoảng cách là một đặc trưng suy ra từ vị trí.

## 3. Nguồn dữ liệu và đổi hệ trục

`BaseAviary` đọc pose của thân drone từ `getBasePositionAndOrientation()`,
chuyển quaternion thành Euler bằng `getEulerFromQuaternion()`, rồi đọc vận
tốc bằng `getBaseVelocity()`. `_getDroneStateVector(0)` ghép các giá trị
thành vector nội bộ 20 chiều.

| Slice trong state nội bộ | Dữ liệu | Vào observation PPO |
| --- | --- | --- |
| `state[0:3]` | Vị trí thế giới PyBullet | Các trường 0–2 sau đổi trục |
| `state[3:7]` | Quaternion | Dùng để tính Euler ở lớp cơ sở |
| `state[7:10]` | Euler roll, pitch, yaw | Các trường 3–5 sau đổi dấu |
| `state[10:13]` | Vận tốc tuyến tính thế giới | Các trường 6–8 sau đổi trục |
| `state[13:16]` | Vận tốc góc thế giới | Các trường 9–11 sau đổi trục |
| `state[16:20]` | RPM đã dùng ở bước vật lý gần nhất | Phục vụ state nội bộ |

`_build_observation()` gọi `pybullet_to_ned()` cho từng nhóm ba phần tử.
Hàm nhân theo thành phần với `[+1, -1, -1]`. Với vị trí và vận tốc tuyến
tính, PyBullet NWU (Bắc, Tây, Lên) được chuyển sang NED (Bắc, Đông, Xuống).
Với Euler, mã giữ dấu roll và đảo dấu pitch, yaw khi chuyển sang quy ước
tư thế của profile motor. Chiều chuyển ngược dùng cùng phép đổi dấu.

Trong PyBullet, ba trường có hậu tố `_rate_radps` lấy từ **vector vận tốc
góc trong hệ thế giới** và chỉ đổi dấu theo trục. Các trường này khác đạo hàm
theo thời gian của ba góc Euler và không được xoay sang hệ thân theo quaternion.
Tham khảo [PyBullet Quickstart Guide, getBaseVelocity](https://raw.githubusercontent.com/bulletphysics/bullet3/master/docs/pybullet_quickstartguide.pdf#page=33).

```text
position_ned = [x_py, -y_py, -z_py]
distance     = norm(position_ned - goal_position_ned)
s_clean      = float32(concat(position_ned, rpy, velocity, omega, distance))
s_observed   = s_clean + noise  # chỉ cộng nếu sensor_noise_std > 0
```

Ví dụ, vị trí PyBullet `[0,2; −0,1; 1,0]` m chuyển thành
`[0,2; 0,1; −1,0]` m trong NED. Với điểm đặt `[0; 0; −2]` m, trường
cuối trước nhiễu là `sqrt(1,05) ≈ 1,0247 m`. Ở lần reset của stage
`takeoff`, observation danh định là `[0, 0, -0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.5]`.

## 4. Reset, nhiễu và nhịp cập nhật observation

`reset()` lấy điều kiện từ curriculum, đặt pose và vận tốc ban đầu, đặt
vận tốc góc ban đầu bằng 0 và tạo observation đầu tiên từ kinematics vừa
cập nhật. Mỗi bước sau đó, `BaseAviary.step()` áp dụng RPM qua 4 hoặc 5 physics
substep theo mẫu lặp `4, 5, 5, 5, 5`, cập nhật kinematics, gọi `_computeObs()`, rồi tính reward và
trạng thái kết thúc. Environment lưu observation trong `self._observation`
và trả bản sao cho trainer.

| Stage | Vị trí ban đầu NED | Tư thế và vận tốc tuyến tính ban đầu | Độ lệch chuẩn nhiễu |
| --- | --- | --- | ---: |
| `takeoff` | `x=y=0`, `z=-0,50` m | Euler và vận tốc bằng 0 | 0 |
| `short_reaching` | `x,y ±0,10` m, `z=-1,50` m | Roll/pitch `±3°`, mỗi thành phần vận tốc `±0,05 m/s` | 0 |
| `attitude_hover` | Ngay tại điểm đặt `[0,0,-2]` m | Euler và vận tốc bằng 0 | 0 |
| `robust_takeoff` | `x,y ±0,10` m, `z ∈ [-0,60; -0,40]` m | Roll/pitch `±5°`, mỗi thành phần vận tốc `±0,10 m/s` | 0,005 |

Yaw ban đầu bằng 0 trong cả bốn stage. Các khoảng randomization áp dụng theo
từng thành phần. Khi có `--seed`, trainer đặt seed cho NumPy và Torch rồi
truyền `seed + episode` vào mỗi lần reset. Environment dùng seed episode để
khởi tạo RNG riêng cho nhiễu observation và RNG của curriculum.

Ở `robust_takeoff`, mã cộng mẫu Gaussian trung bình 0 với cùng độ lệch
chuẩn số học `0,005` vào **từng trường trong 13 trường** theo đơn vị của trường
đó. Nhiễu của trường khoảng cách được lấy mẫu riêng sau khi tính khoảng cách
từ vị trí sạch. Vì vậy trường 12 có thể khác khoảng cách suy lại từ ba trường
vị trí đã nhiễu.

### Dữ liệu nào được dùng cho reward và tiêu chí thành công

| Thành phần | Nguồn dữ liệu trong PyBullet |
| --- | --- |
| Observation cấp cho actor/critic | Vector `float32` sau khi cộng nhiễu nếu có |
| Kiểm tra va chạm và lỗi | Va chạm lấy trực tiếp từ PyBullet. Giới hạn vị trí và roll/pitch đọc từ `self._observation`. |
| Tiêu chí tiếp cận và giữ mục tiêu | Khoảng cách, vận tốc, roll/pitch và vận tốc góc lấy từ `self._observation`. Sai số yaw được tính từ yaw trong observation so với hướng đặt, theo góc ngắn nhất. |
| Reward vị trí, tiếp cận và attitude | Tính từ vị trí và Euler trước nhiễu. Thành phần survival dùng cờ lỗi của bước. |
| Metric curriculum | RMSE vị trí và roll/pitch tích lũy từ observation của từng bước |

Mặc định, giữ mục tiêu yêu cầu liên tục đủ 2 s với khoảng cách dưới 0,20 m,
norm vận tốc tuyến tính dưới 0,20 m/s, norm roll/pitch dưới 10°, norm vận
tốc góc dưới 15°/s và sai số yaw dưới 15°. Các giới hạn lỗi gồm va chạm,
roll hoặc pitch vượt 45°, `z > -0,2 m` hoặc sai số vị trí vượt 5 m. Episode
cũng có thể hết thời lượng 15 s trong huấn luyện. Các ngưỡng này thuộc nhiệm vụ, không phải
cận observation.

**Trường hợp biên trong mã hiện tại**. Khi bật nhiễu và drone ở rất gần
đích, mẫu nhiễu có thể làm trường 12 âm. Environment không kẹp trường này
trước khi gửi vào `SuccessTracker.update()`, nên tracker có thể báo
`ValueError` vì khoảng cách đầu vào phải không âm. Giá trị khoảng cách dùng
cho reward được tính lại từ trạng thái vật lý nên vẫn không âm.

## 5. Observation đi vào actor, critic và rollout

`PPO.select_action()` chuyển observation thành tensor `float32` trên thiết bị
của PPO. Cả actor sinh mean action và critic ước lượng `V(s)` từ vector 13D
gốc. Trong profile Mean-Tanh, `state_norm` là `Identity`, nên các
giá trị đầu vào giữ đơn vị vật lý.

```text
Actor:   observation 13D → 64 → 64 → 4 → Tanh
Critic:  observation 13D → 64 → 64 → 1
```

Actor và critic có hai lớp ẩn `Tanh`. `state_dict` của profile này lưu
trọng số actor và critic. `state_norm` không có tham số học được.

- Rollout buffer lưu observation ở đầu transition, cùng mẫu Gaussian
  thô, log-probability và value. PPO cập nhật trên observation đã lưu.
- `record_outcome()` dùng observation tiếp theo để ước lượng
  `V(s_next)` khi transition không phải terminal thật. Timeout vẫn có
  bootstrap từ observation cuối, còn terminal thật dùng next value bằng 0.
  Buffer giữ next value cho GAE. Đệ quy GAE dừng ở cả `terminated`
  và `truncated`.
- `motor_evaluate.py` chọn action xác định bằng mean của actor.

Observation là một lát cắt kinematic tại một thời điểm. Các biến mô tả
RPM hiện tại, action trước đó hoặc đang nằm trong hàng đợi trễ, tham số vật lý
randomized và thời gian đã giữ mục tiêu thuộc trạng thái nội bộ. Vector 13D
cũng không chứa quaternion, tọa độ goal riêng hay yaw setpoint. Khi bật nhiễu
hoặc trễ điều khiển, hai bước có cùng observation có thể dẫn đến diễn biến
khác nhau do các biến nội bộ đó.

## 6. Theo dõi và tương thích checkpoint

`training.csv` lưu tổng hợp theo episode. Các cột
`final_position_error_m`, `final_velocity_norm_mps`,
`final_attitude_error_rad` và `final_angular_velocity_norm_radps` lấy
từ các chẩn đoán vật lý trước nhiễu ở bước cuối. `final_attitude_error_rad`
là norm roll/pitch. `position_rmse_m` và `attitude_rmse_rad` trong log
là metric của cửa sổ curriculum, dùng chuỗi observation đã thu thập.
CSV huấn luyện không ghi đầy đủ 13 trường theo từng bước. Cờ `--trace` của
`motor_evaluate.py` in action và gọi `env.render()`, nơi hiển thị kinematics
gốc của PyBullet, với góc Euler đổi sang độ. Khi đọc trace, phân biệt số liệu
hiển thị này với vector NED dùng làm đầu vào policy.

Sidecar `.pth.json` có `schema_version = 9` và ghi `state_dim = 13`,
`observation_schema_version = 3`, danh sách `observation_layout` đúng thứ tự,
chu kỳ điều khiển và `task_contract`. Bộ kiểm tra checkpoint đối chiếu
kích thước, schema, từng tên trường theo thứ tự và version của
`task_contract`, cùng các phần của contract action. `--resume` và
`--verify-checkpoint` còn kiểm tra reward version hiện hành. Chỉ có cùng kích
thước 13D chưa đủ nếu thứ tự, quy ước trục hoặc tiền xử lý khác nhau.

### Khi chuyển policy sang ProjectAirSim

ProjectAirSim dùng cùng layout 13D. Môi trường ProjectAirSim đọc vị trí và
tư thế từ `actual_pose`. Nó ước lượng vận tốc tuyến tính bằng sai phân vị trí
theo thời gian mô phỏng và ước lượng các trường vận tốc góc bằng sai phân
Euler đã wrap theo góc ngắn nhất, rồi chia cho khoảng thời gian giữa hai
mẫu. PyBullet lấy trực tiếp vector vận tốc do engine trả về. Do đó, khi đối
chiếu log hai simulator, cần đọc cùng tên trường theo nguồn và cách tính của
từng simulator, đặc biệt ở chỉ số 9–11.

## 7. Mã nguồn đối chiếu

- [Trainer motor_train.py](../../../gym_pybullet_drones/learning/motor_train.py)
  dùng observation trong rollout, logging và checkpoint.
- [Contract motor_transfer.py](../../../gym_pybullet_drones/motor_transfer.py)
  định nghĩa layout, version và phép đổi dấu trục.
- [ProjectAirSimMotorHoverAviary.py](../../../gym_pybullet_drones/envs/ProjectAirSimMotorHoverAviary.py)
  tạo observation PyBullet, cộng nhiễu và tính trạng thái nhiệm vụ.
- [BaseAviary.py](../../../gym_pybullet_drones/envs/BaseAviary.py) lấy phiên
  bản kinematic state nội bộ và điều phối từng bước vật lý.
- [Curriculum](../../../../drone_control/action_spaces/motor_residual/curriculum.py)
  và [TaskContract](../../../../drone_control/task_contract.py) định nghĩa
  điều kiện reset, mức nhiễu và bộ theo dõi thành công.
- [PPO và ActorCritic](../../../../drone_control/algorithms/ppo.py) triển khai
  actor–critic, rollout và GAE.
- [Môi trường ProjectAirSim](../../../../drone_control/action_spaces/motor_residual/env.py)
  và [chương trình đánh giá PyBullet](../../../gym_pybullet_drones/learning/motor_evaluate.py)
  là các điểm đối chiếu khi chuyển hoặc nạp policy.

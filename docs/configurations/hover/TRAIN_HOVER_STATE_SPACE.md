# Không gian trạng thái của tác nhân trong train_hover.py

## 1. Observation mà PPO thực sự nhận

`train_hover.py` huấn luyện PPO cho một drone CF2X trong `HoverAviary`,
với mục tiêu hover tại `[0, 0, 1]` m trong hệ tọa độ thế giới của PyBullet.
Ở đây, **observation** là dữ liệu đưa vào actor và critic ở từng bước.
Environment giữ một vector kinematic nội bộ rộng hơn để phục vụ mô phỏng.

| Thuộc tính | Giá trị |
| --- | --- |
| Chế độ quan sát | `ObservationType.KIN`, CLI `--obs kin` |
| Observation trả về từ `reset()` và `step()` | NumPy `float32`, shape `(1, 12)` |
| Kích thước trong trainer | `state_dim = 12` |
| Số drone | 1, ứng với một hàng observation |
| `observation_space` được khai báo | `gymnasium.spaces.Box`, `float32`, shape `(1, 72)` |
| Tần số điều khiển / vật lý | 30 Hz / 240 Hz, tương ứng 8 physics substep mỗi control step |

Trainer chỉ chấp nhận kết hợp `--obs kin` và `--act rpm`. Enum dùng
chung có thêm `rgb` và các mode action khác, nhưng trainer báo lỗi khi
chọn ngoài kết hợp này. Xem [cấu hình tổng thể](../TRAIN_HOVER_CONFIGURATION.md),
[không gian hành động](TRAIN_HOVER_ACTION_SPACE.md) và
[hàm phần thưởng](TRAIN_HOVER_REWARD_FUNCTION.md).

## 2. Bố cục vector 12 chiều

```text
obs[0] = [x, y, z, roll, pitch, yaw,
          vx, vy, vz, omega_x, omega_y, omega_z]
```

| Chỉ số trong hàng | Trường | Đơn vị | Ý nghĩa |
| ---: | --- | --- | --- |
| 0 | `x` | m | Vị trí tuyệt đối theo trục x thế giới PyBullet |
| 1 | `y` | m | Vị trí tuyệt đối theo trục y thế giới PyBullet |
| 2 | `z` | m | Vị trí theo trục đứng, chiều dương hướng lên |
| 3 | `roll` | rad | Góc Euler roll của thân drone |
| 4 | `pitch` | rad | Góc Euler pitch của thân drone |
| 5 | `yaw` | rad | Góc Euler yaw của thân drone |
| 6 | `vx` | m/s | Vận tốc tuyến tính theo trục x thế giới |
| 7 | `vy` | m/s | Vận tốc tuyến tính theo trục y thế giới |
| 8 | `vz` | m/s | Vận tốc tuyến tính theo trục z thế giới, dương khi đi lên |
| 9 | `omega_x` | rad/s | Thành phần vận tốc góc quanh trục x thế giới |
| 10 | `omega_y` | rad/s | Thành phần vận tốc góc quanh trục y thế giới |
| 11 | `omega_z` | rad/s | Thành phần vận tốc góc quanh trục z thế giới |

Environment giữ nguyên hệ tọa độ PyBullet và đơn vị vật lý. Vị trí là tọa
độ tuyệt đối. Goal `[0, 0, 1]`, vector sai số vị trí và khoảng cách đến
goal không được nối thêm vào observation. `getBaseVelocity()` trả hai
vector vận tốc trong hệ thế giới. Các thành phần `omega_*` được lấy trực
tiếp từ vector vận tốc góc và khác đạo hàm của các góc Euler.
[PyBullet Quickstart Guide, getBaseVelocity](https://raw.githubusercontent.com/bulletphysics/bullet3/master/docs/pybullet_quickstartguide.pdf#page=33)

## 3. Từ trạng thái PyBullet đến input của PPO

`BaseAviary._updateAndStoreKinematicInformation()` đọc vị trí và quaternion
của thân qua `getBasePositionAndOrientation()`, chuyển quaternion thành
Euler qua `getEulerFromQuaternion()`, rồi đọc vận tốc tuyến tính và vận
tốc góc. `_getDroneStateVector(0)` ghép các nhóm thành vector nội bộ 20D.

| Slice của vector nội bộ | Dữ liệu | Vị trí trong observation 12D |
| --- | --- | --- |
| `state[0:3]` | Vị trí `x, y, z` | 0–2 |
| `state[3:7]` | Quaternion PyBullet `[qx, qy, qz, qw]` | Dùng để tính Euler ở lớp cơ sở |
| `state[7:10]` | Euler `roll, pitch, yaw` | 3–5 |
| `state[10:13]` | Vận tốc tuyến tính | 6–8 |
| `state[13:16]` | Vận tốc góc | 9–11 |
| `state[16:20]` | Bốn giá trị RPM đã dùng ở bước gần nhất | Chỉ giữ trong state nội bộ |

`BaseRLAviary._computeObs()` chọn bốn nhóm cần thiết, xếp thành một hàng
cho mỗi drone rồi chuyển sang `float32`. Nhánh KIN hiện tính một ma trận
quay từ quaternion nhưng phần ghép ma trận vào observation đang được comment.
Đoạn dùng `_clipAndNormalizeState()` cũng đang được comment. Trainer đưa
observation trực tiếp vào PPO. Đường input này không có phép chuẩn hóa
theo từng biến, bộ lọc lịch sử hay nhiễu cảm biến nhân tạo.

### Shape khai báo và shape trả về

`_observationSpace()` khai báo 12 tọa độ kinematic và thêm chỗ cho 15
action gần nhất. Mỗi action có bốn phần tử, nên shape khai báo là
`(1, 12 + 15 × 4) = (1, 72)`. Với 12 tọa độ đầu, cận dưới của z là 0,
các cận dưới còn lại là `-inf` và mọi cận trên là `+inf`. 60 tọa độ
lịch sử action khai báo cận `[-1, 1]`.

`action_buffer` vẫn ghi action trong `_preprocessAction()`. Đoạn ghép
buffer vào observation ở `_computeObs()` đang được comment, nên
`reset()` và `step()` trả `(1, 12)`. Do lệch shape,
`observation_space.contains(obs)` sẽ trả `False` với observation hiện tại.
Trainer chạy theo `state_dim = 12` đặt trực tiếp trong mã. Code tích hợp
đọc số chiều từ `observation_space.shape` sẽ nhận 72 và cần xử lý sự
khác biệt của contract này.

## 4. Reset và nhịp lấy mẫu

Trainer không truyền pose tùy chỉnh vào `HoverAviary`. Với CF2X, chiều cao
hình va chạm là 0,025 m và độ lệch z của hình va chạm bằng 0. Công thức
`COLLISION_H / 2 - COLLISION_Z_OFFSET + 0.1` đặt drone ban đầu ở
`[0, 0, 0.1125]` m, với roll, pitch và yaw bằng 0. Observation đầu tiên
được đọc sau khi reset thế giới và nạp drone, trước lệnh điều khiển đầu tiên.

Sau mỗi lệnh, `BaseAviary.step()` chạy tám physics substep, cập nhật cache
kinematics và tạo observation mới. Trainer dùng observation đó để chọn
action cho bước kế tiếp. Reward và các cờ kết thúc của cùng transition
được tính từ trạng thái vật lý sau lệnh. Reward đọc vị trí, Euler và vận
tốc góc từ state nội bộ, còn các ngưỡng kết thúc đọc khoảng cách đến
đích, vị trí và roll/pitch. Chi tiết nằm trong
[tài liệu reward](TRAIN_HOVER_REWARD_FUNCTION.md).

Trainer chuyển `--seed` mặc định 42 vào `env.reset()` ở mỗi episode.
`BaseAviary.reset()` hiện chưa khởi tạo RNG theo đối số này, và trainer
không dùng nó để đặt seed Torch. Observation không được cộng nhiễu theo
seed, nhưng quá trình lấy mẫu action của policy vẫn có tính ngẫu nhiên.

## 5. Actor, critic và lưu checkpoint

`PPO.select_action()` chuyển observation thành tensor `torch.float32`
trên CPU rồi gọi `policy_old.act()`. Lớp đầu của actor và critic đều là
`Linear(12, 64)`, sau đó đến tầng ẩn 64 nút và đầu ra riêng. `Tanh`
được dùng trong mạng. PPO này không có lớp `LayerNorm` ở đầu vào.

```text
Observation (1, 12) → FloatTensor → policy_old
                      ├─ Actor: mean của bốn action rotor
                      └─ Critic: V(s)
```

Rollout buffer lưu tensor observation của thời điểm chọn action, cùng
action, log-probability và value. `PPO.update()` ghép các observation
trong buffer để đánh giá lại policy. Critic học từ return tính trong
buffer. Checkpoint `.pth` lưu `policy_old.state_dict()`, gồm trọng số
của actor và critic. Trainer không tạo metadata thuyết minh thứ tự
observation. Khi nạp lại, giữ đúng 12 đầu vào và thứ tự trường như lúc
huấn luyện. `test_hover.py` cũng dựng PPO với `state_dim = 12`.

## 6. Xem dữ liệu và đối chiếu với motor-transfer

CSV của trainer chỉ ghi `episode,timestep,reward`, và
`HoverAviary._computeInfo()` trả dictionary minh họa. Các giá trị observation
theo từng bước không có trong CSV mặc định. `test_hover.py` gọi
`env.render()` để in kinematics. `render()` hiển thị Euler theo độ,
trong khi observation dùng radian.

`gym_pybullet_drones.learning.motor_train` dùng contract 13D với đổi trục
sang NED và trường khoảng cách đến đích. `train_hover.py` dùng 12D theo
hệ PyBullet phía trên. Sự khác biệt ảnh hưởng cả thứ tự, số chiều và quy
ước tọa độ khi tái sử dụng mô hình. Xem
[không gian trạng thái motor-transfer](../motor/MOTOR_TRAIN_STATE_SPACE.md).

## 7. Mã nguồn đối chiếu

- [train_hover.py](../../../train_hover.py) định nghĩa mode quan sát, đầu vào
  12D và vòng lặp sử dụng observation.
- [HoverAviary.py](../../../gym_pybullet_drones/envs/HoverAviary.py) định nghĩa
  mô hình, nhịp mô phỏng, mục tiêu, reward và ngưỡng kết thúc.
- [BaseRLAviary.py](../../../gym_pybullet_drones/envs/BaseRLAviary.py) khai
  báo `observation_space` và tạo vector KIN thực tế.
- [BaseAviary.py](../../../gym_pybullet_drones/envs/BaseAviary.py) đọc
  kinematics, ghép state nội bộ và quản lý reset, step, render.
- [cf2x.urdf](../../../gym_pybullet_drones/assets/cf2x.urdf) cung cấp thông
  số hình va chạm dùng trong công thức độ cao ban đầu.
- [ppo.py](../../../ppo.py) định nghĩa actor, critic và rollout buffer.
- [test_hover.py](../../../test_hover.py) sử dụng observation 12D để đánh giá.

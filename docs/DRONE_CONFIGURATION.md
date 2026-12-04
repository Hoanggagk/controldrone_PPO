# Cấu hình drone trong `drone-control-using-reinforcement-learning`

## 1. Phạm vi tài liệu

Tài liệu này mô tả cấu hình drone đang được source code sử dụng, gồm:

- Model và thông số vật lý trong các file URDF.
- Cấu hình physics, tần số mô phỏng và trạng thái ban đầu.
- Action space, observation space và cách action được đổi thành RPM.
- Cấu hình hai nhiệm vụ `hover` và `through-gate`.
- Tham số PID liên quan trực tiếp đến drone.

Các giá trị được ghi theo source hiện tại, không phải thông số hiệu chuẩn cho phần cứng thật.

## 2. Nguồn cấu hình có thẩm quyền

| Nội dung | File nguồn |
| --- | --- |
| Danh sách model, physics, action và observation | [`../gym_pybullet_drones/utils/enums.py`](../gym_pybullet_drones/utils/enums.py) |
| Cấu hình mô phỏng và công thức suy ra RPM/lực/moment | [`../gym_pybullet_drones/envs/BaseAviary.py`](../gym_pybullet_drones/envs/BaseAviary.py) |
| Giao diện RL và chuyển action thành RPM | [`../gym_pybullet_drones/envs/BaseRLAviary.py`](../gym_pybullet_drones/envs/BaseRLAviary.py) |
| Thông số Crazyflie dạng X | [`../gym_pybullet_drones/assets/cf2x.urdf`](../gym_pybullet_drones/assets/cf2x.urdf) |
| Thông số Crazyflie dạng `+` | [`../gym_pybullet_drones/assets/cf2p.urdf`](../gym_pybullet_drones/assets/cf2p.urdf) |
| Thông số racer drone | [`../gym_pybullet_drones/assets/racer.urdf`](../gym_pybullet_drones/assets/racer.urdf) |
| Nhiệm vụ hover | [`../gym_pybullet_drones/envs/HoverAviary.py`](../gym_pybullet_drones/envs/HoverAviary.py) |
| Nhiệm vụ bay xuyên cổng | [`../gym_pybullet_drones/envs/FlyThruGateAvitary.py`](../gym_pybullet_drones/envs/FlyThruGateAvitary.py) |
| PID controller | [`../gym_pybullet_drones/control/DSLPIDControl.py`](../gym_pybullet_drones/control/DSLPIDControl.py) |

Cấu hình thuật toán PPO được tách theo từng entry point trong
[`configurations/README.md`](configurations/README.md).

## 3. Các model drone

Enum `DroneModel` hỗ trợ ba model:

| Enum | URDF | Cấu hình rotor | Ghi chú |
| --- | --- | --- | --- |
| `DroneModel.CF2X` | `cf2x.urdf` | X | Model mặc định của tất cả environment trong repository. |
| `DroneModel.CF2P` | `cf2p.urdf` | `+` | Crazyflie 2.0 với rotor nằm trên hai trục thân. |
| `DroneModel.RACE` | `racer.urdf` | X | Racer drone lớn và nặng hơn; không được `DSLPIDControl` hỗ trợ. |

Khi khởi tạo environment, tên URDF được lấy bằng:

```python
self.URDF = self.DRONE_MODEL.value + ".urdf"
```

## 4. Thông số vật lý và khí động học

### 4.1. Thông số riêng của từng model

| Thông số | Đơn vị | CF2X | CF2P | RACE |
| --- | ---: | ---: | ---: | ---: |
| Khối lượng `M` | kg | 0.027 | 0.027 | 0.830 |
| Chiều dài tay đòn `L` | m | 0.0397 | 0.0397 | 0.109 |
| `Ixx` | kg·m² | 1.4e-5 | 2.3951e-5 | 0.003113 |
| `Iyy` | kg·m² | 1.4e-5 | 2.3951e-5 | 0.003113 |
| `Izz` | kg·m² | 2.17e-5 | 3.2347e-5 | 0.003113 |
| Hệ số lực nâng `KF` | N/RPM² | 3.16e-10 | 3.16e-10 | 8.47e-9 |
| Hệ số moment `KM` | N·m/RPM² | 7.94e-12 | 7.94e-12 | 2.13e-11 |
| Tỷ lệ thrust/weight | — | 2.25 | 2.25 | 4.17 |
| Tốc độ cực đại khai báo | km/h | 30 | 30 | 200 |
| Bán kính cánh quạt | m | 0.0231348 | 0.0231348 | 0.127 |

Ma trận quán tính được tạo dưới dạng:

```text
J = diag(Ixx, Iyy, Izz)
```

### 4.2. Hệ số đang dùng chung trong URDF

Ba model hiện khai báo cùng các hệ số sau:

| Thông số | Giá trị |
| --- | ---: |
| Ground-effect coefficient `gnd_eff_coeff` | 11.36859 |
| Drag coefficient theo X/Y `drag_coeff_xy` | 9.1785e-7 |
| Drag coefficient theo Z `drag_coeff_z` | 10.311e-7 |
| Downwash coefficient 1 `dw_coeff_1` | 2267.18 |
| Downwash coefficient 2 `dw_coeff_2` | 0.16 |
| Downwash coefficient 3 `dw_coeff_3` | -0.11 |

### 4.3. Collision geometry

Các URDF hiện dùng một cylinder cho thân drone:

| Thông số | Giá trị |
| --- | ---: |
| Collision radius | 0.06 m |
| Collision height | 0.025 m |
| Collision Z offset | 0 m |

## 5. Bố trí bốn rotor

Các tọa độ dưới đây nằm trong body frame và có dạng `(x, y, z)` tính bằng mét.

### CF2X

```text
prop0 = ( 0.028, -0.028, 0)
prop1 = (-0.028, -0.028, 0)
prop2 = (-0.028,  0.028, 0)
prop3 = ( 0.028,  0.028, 0)
```

### CF2P

```text
prop0 = ( 0.0397,  0,      0)
prop1 = ( 0,       0.0397, 0)
prop2 = (-0.0397,  0,      0)
prop3 = ( 0,      -0.0397, 0)
```

### RACE

```text
prop0 = ( 0.0850,  0.0675, 0)
prop1 = (-0.0850,  0.0675, 0)
prop2 = (-0.0850, -0.0675, 0)
prop3 = ( 0.0850, -0.0675, 0)
```

## 6. Các đại lượng được suy ra trong `BaseAviary`

Các giá trị sau không được ghi trực tiếp trong URDF. Chúng được tính với `g = 9.8 m/s²`:

```text
GRAVITY      = g × M
HOVER_RPM    = sqrt(GRAVITY / (4 × KF))
MAX_RPM      = sqrt((thrust2weight × GRAVITY) / (4 × KF))
MAX_THRUST   = 4 × KF × MAX_RPM²
MAX_Z_TORQUE = 2 × KM × MAX_RPM²
```

| Đại lượng suy ra | CF2X | CF2P | RACE |
| --- | ---: | ---: | ---: |
| Trọng lực `GRAVITY` (N) | 0.264600 | 0.264600 | 8.134000 |
| `HOVER_RPM` | 14,468.43 | 14,468.43 | 15,494.60 |
| `MAX_RPM` | 21,702.64 | 21,702.64 | 31,640.87 |
| `MAX_THRUST` (N) | 0.595350 | 0.595350 | 33.918780 |
| `MAX_XY_TORQUE` (N·m) | 0.008356 | 0.005909 | 1.307139 |
| `MAX_Z_TORQUE` (N·m) | 0.007480 | 0.007480 | 0.042649 |
| Ground-effect clip height (m) | 0.037764 | 0.037764 | 0.207306 |

`MAX_XY_TORQUE` của layout X (`CF2X`, `RACE`) và layout `+` (`CF2P`) dùng hai công thức khác nhau trong source.

## 7. Cấu hình mô phỏng mặc định

### 7.1. Cấu hình chung

| Tham số | `BaseAviary` | `HoverAviary` | `FlyThruGateAvitary` |
| --- | ---: | ---: | ---: |
| Model | CF2X | CF2X | CF2X |
| Số drone | 1 | 1 | 1 |
| Physics | `Physics.PYB` | `Physics.PYB` | `Physics.PYB` |
| PyBullet frequency | 240 Hz | 240 Hz | 240 Hz |
| Control frequency | 240 Hz | 30 Hz | 30 Hz |
| Physics steps/control step | 1 | 8 | 8 |
| Physics timestep | 1/240 s | 1/240 s | 1/240 s |
| Control timestep | 1/240 s | 1/30 s | 1/30 s |
| GUI mặc định của environment | `False` | `False` | `False` |
| Record mặc định | `False` | `False` | `False` |

`pyb_freq` phải chia hết cho `ctrl_freq`; nếu không, constructor ném `ValueError`.

### 7.2. Trạng thái ban đầu

Khi không truyền `initial_xyzs` và `initial_rpys`:

```text
position[i] = (i × 4L, i × 4L, collision_height/2 - collision_z_offset + 0.1)
orientation[i] = (roll=0, pitch=0, yaw=0)
```

Với một drone và các URDF hiện tại:

```text
initial position = (0, 0, 0.1125) m
initial RPY      = (0, 0, 0) rad
```

### 7.3. Các chế độ physics

| Enum | Ý nghĩa |
| --- | --- |
| `PYB` | Physics mặc định của PyBullet. |
| `DYN` | Mô hình động lực học explicit. |
| `PYB_GND` | PyBullet cộng ground effect. |
| `PYB_DRAG` | PyBullet cộng aerodynamic drag. |
| `PYB_DW` | PyBullet cộng downwash. |
| `PYB_GND_DRAG_DW` | Kết hợp ground effect, drag và downwash. |

## 8. Action space

Mọi action space đều có bound `[-1, 1]` cho từng chiều.

| `ActionType` | Số chiều mỗi drone | Ý nghĩa và mapping |
| --- | ---: | --- |
| `RPM` | 4 | Mỗi chiều điều khiển một rotor: `rpm = HOVER_RPM × (1 + 0.05 × action)`. Vì vậy action không phải RPM tuyệt đối mà là sai lệch ±5% quanh hover RPM. |
| `PID` | 3 | Vector vị trí đích; controller PID đổi target thành bốn RPM. |
| `VEL` | 4 | Ba chiều đầu là hướng vận tốc; chiều thứ tư là độ lớn. PID giữ yaw hiện tại và đổi target velocity thành RPM. |
| `ONE_D_RPM` | 1 | Một action được lặp cho cả bốn rotor, cũng theo công thức ±5% quanh hover RPM. |
| `ONE_D_PID` | 1 | Điều khiển dịch chuyển theo trục Z qua PID. |

Với cấu hình PPO hiện tại:

```text
ActionType = RPM
action_dim = 4
effective RPM range = [0.95 × HOVER_RPM, 1.05 × HOVER_RPM]
```

Đối với CF2X/CF2P, khoảng lệnh này xấp xỉ `13,745.01–15,191.85 RPM` mỗi rotor.

## 9. Observation và state

### 9.1. State nội bộ 20 chiều

`BaseAviary._getDroneStateVector()` ghép:

```text
[position_xyz(3), quaternion_xyzw(4), rpy(3),
 linear_velocity_xyz(3), angular_velocity_xyz(3), last_motor_action(4)]
```

Tổng cộng: `3 + 4 + 3 + 3 + 3 + 4 = 20` phần tử.

### 9.2. Kinematic observation thực tế

`ObservationType.KIN` hiện trả về 12 phần tử cho mỗi drone:

```text
[x, y, z, roll, pitch, yaw, vx, vy, vz, wx, wy, wz]
```

Hai script huấn luyện vì vậy dùng:

```text
state_dim = 12
```

### 9.3. RGB observation

Khi dùng `ObservationType.RGB`:

| Tham số | Giá trị |
| --- | ---: |
| Kích thước ảnh | 64 × 48 pixel |
| Số kênh | 4 (RGBA) |
| Tần số capture | 24 FPS |
| Shape | `(NUM_DRONES, 48, 64, 4)` |

### 9.4. Lưu ý về action buffer

`BaseRLAviary._observationSpace()` khai báo thêm action buffer dài `ctrl_freq // 2`. Với `ctrl_freq = 30 Hz` và action RPM bốn chiều, shape khai báo tương ứng `12 + 15 × 4 = 72` phần tử.

Tuy nhiên, phần ghép action buffer trong `_computeObs()` đang bị comment, nên observation thực tế chỉ có 12 phần tử. Các script PPO cũng cấu hình `state_dim = 12`. Đây là khác biệt giữa declared observation space và dữ liệu thực trả về cần lưu ý khi dùng wrapper hoặc environment checker của Gymnasium.

## 10. Cấu hình nhiệm vụ

### 10.1. Hover

| Tham số | Giá trị |
| --- | --- |
| Environment | `HoverAviary` |
| Target position | `(0, 0, 1)` m |
| Episode length | 8 s |
| Model/physics mặc định | CF2X / PYB |
| Observation/action mặc định | KIN / RPM |

Reward:

```text
max(0, 1 - ||target_position - position||)
- 0.001 × ||roll, pitch, yaw||
- 0.001 × ||angular_velocity||
```

Episode kết thúc thành công khi khoảng cách tới target nhỏ hơn `0.001 m`.

Episode bị truncate khi một trong các điều kiện xảy ra:

- `|x| > 1.5 m` hoặc `|y| > 1.5 m`.
- `z > 2.0 m`.
- `|roll| > 0.4 rad` hoặc `|pitch| > 0.4 rad`.
- Thời gian vượt 8 giây.

### 10.2. Fly through gate

| Tham số | Giá trị |
| --- | --- |
| Environment | `FlyThruGateAvitary` (tên class trong source) |
| Episode length | 8 s |
| Gate position | `(0, -1, 0)` |
| Gate yaw | `1.5 rad` |
| Model/physics mặc định | CF2X / PYB |
| Observation/action mặc định | KIN / RPM |

Target thay đổi theo thời gian chuẩn hóa:

```text
target(t) = (0, -2 × normalized_episode_time, 0.75)
reward    = max(0, 1 - ||target(t) - position||)
```

Ngưỡng truncate về vị trí, góc nghiêng và thời gian giống nhiệm vụ hover.

## 11. PID controller

`DSLPIDControl` chỉ chấp nhận `CF2X` và `CF2P`.

| Nhóm gain | X | Y | Z/yaw |
| --- | ---: | ---: | ---: |
| Position P | 0.4 | 0.4 | 1.25 |
| Position I | 0.05 | 0.05 | 0.05 |
| Position D | 0.2 | 0.2 | 0.5 |
| Attitude P | 70,000 | 70,000 | 60,000 |
| Attitude I | 0 | 0 | 500 |
| Attitude D | 20,000 | 20,000 | 12,000 |

PWM/RPM:

```text
PWM2RPM_SCALE = 0.2685
PWM2RPM_CONST = 4070.3
MIN_PWM       = 20000
MAX_PWM       = 65535
```

Mixer matrix CF2X:

```text
[-0.5, -0.5, -1]
[-0.5,  0.5,  1]
[ 0.5,  0.5, -1]
[ 0.5, -0.5,  1]
```

Mixer matrix CF2P:

```text
[ 0, -1, -1]
[ 1,  0,  1]
[ 0,  1, -1]
[-1,  0,  1]
```

## 12. Cách thay đổi cấu hình an toàn

### Đổi model drone

```python
env = HoverAviary(
    drone_model=DroneModel.CF2P,
    obs=ObservationType.KIN,
    act=ActionType.RPM,
)
```

Nếu dùng `ActionType.PID`, `VEL` hoặc `ONE_D_PID`, chỉ chọn `CF2X` hoặc `CF2P` vì `DSLPIDControl` không hỗ trợ `RACE`.

### Đổi tần số

```python
env = HoverAviary(pyb_freq=240, ctrl_freq=30)
```

Luôn bảo đảm:

```text
pyb_freq % ctrl_freq == 0
```

Khi đổi `ctrl_freq`, cần kiểm tra lại action buffer, control timestep và các checkpoint đã huấn luyện.

### Đổi thông số vật lý

Chỉnh đúng file URDF tương ứng trong `gym_pybullet_drones/assets/`, sau đó kiểm tra lại tối thiểu:

- `HOVER_RPM` và `MAX_RPM`.
- Khả năng hover ổn định.
- Collision geometry.
- PID gains và mixer matrix.
- Tính tương thích của checkpoint cũ.

Không nên dùng thông số URDF mô phỏng trực tiếp cho drone thật nếu chưa hiệu chuẩn motor, propeller, khối lượng, moment quán tính và giới hạn an toàn của phần cứng.

## 13. Profile chuyển policy sang ProjectAirSim

Profile mới dùng `DroneModel.PROJECTAIRSIM` và environment `ProjectAirSimMotorHoverAviary`; các environment CF2X cũ không đổi.

| Thuộc tính | Giá trị |
| --- | ---: |
| URDF | `gym_pybullet_drones/assets/projectairsim_motor.urdf` |
| Khối lượng tương đương | 1,22 kg |
| Arm radius | 0,357796 m |
| Inertia | `[0.01524565, 0.01693731, 0.03187229] kg·m²` |
| `max_rpm` | 6396,667 RPM |
| `hover_rpm` | 5119,8317 RPM |
| `hover_control_signal` | 0,640625 |
| Physics/control | 500 Hz / 100 Hz |
| Motor time constant | 0,005 s |
| Rotor order | `[FL, FR, RL, RR]` |

`KF=1.1402879816959829e-7 N/RPM²` được suy ra từ khối lượng 1,22 kg và hover RPM đã được ProjectAirSim xác minh. `KM=9.524780208314342e-9 N·m/RPM²` giữ tỷ lệ coefficient torque/thrust và đường kính propeller trong robot config. Hai giá trị này là model ban đầu cho sim-to-sim transfer; cần cập nhật nếu phép đo open-loop giữa hai simulator cho thấy sai lệch đáng kể.

PyBullet dùng frame NWU/FLU cho profile này. Adapter đổi vector sang NED/FRD bằng `diag(1,-1,-1)`, gồm position, Euler angle, linear velocity và angular velocity. Observation thực trả và khai báo đều có shape `(13,)`:

```text
[x, y, z, roll, pitch, yaw, vx, vy, vz,
 roll_rate, pitch_rate, yaw_rate, distance_to_goal]
```

Action mapping giống schema v2 của ProjectAirSim. Với `h=hover_control_signal + hover_signal_bias`:

```text
a < 0: signal = h * (1 + a)
a ≥ 0: signal = h + a * (1 - h)
rpm = max_rpm * sqrt(signal)
```

Environment từ chối action sai shape, không hữu hạn hoặc nằm ngoài `[-1,1]`. Motor lag hiện được cập nhật một lần mỗi control step; đây là giới hạn cần đánh giá lại bằng open-loop identification trước khi kết luận hai simulator tương đương.

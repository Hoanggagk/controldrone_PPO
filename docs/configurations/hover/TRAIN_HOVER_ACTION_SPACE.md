# Không gian hành động của tác nhân trong train_hover.py

## 1. Contract của tác nhân

`train_hover.py` huấn luyện một tác nhân PPO điều khiển bốn rotor của drone
`CF2X` trong `HoverAviary`. Mục tiêu vị trí là `[0, 0, 1]` m trong hệ tọa độ
PyBullet. Mỗi phần tử action điều chỉnh RPM của một rotor so với RPM hover
danh định. Tác nhân học phối hợp bốn rotor để tạo lực nâng và mô-men roll,
pitch, yaw.

| Thuộc tính | Giá trị trong `train_hover.py` |
| --- | --- |
| Policy | `PPO` từ `ppo.py` trong cùng repository với trainer |
| Observation thực tế | KIN 12 thành phần, shape `(1, 12)`, `float32` |
| Action mode | `ActionType.RPM`, CLI `--act rpm` |
| Action policy trả về | NumPy shape `(4,)`, bốn số thực không thứ nguyên |
| Action truyền vào `env.step()` | Shape `(1, 4)` sau `np.expand_dims(action, axis=0)` |
| Action space khai báo | `gymnasium.spaces.Box`, shape `(1, 4)`, `float32`, cận `[-1, 1]` cho mỗi rotor |
| Nhịp điều khiển / vật lý | `30 Hz / 240 Hz`, tương ứng 8 physics substep mỗi control step |

Trainer chỉ chấp nhận `--obs kin` và `--act rpm`. Danh sách lựa chọn
argparse hiển thị lấy từ các enum dùng chung, nhưng trainer báo lỗi khi chọn
mode khác. Xem [cấu hình huấn luyện tổng thể](../TRAIN_HOVER_CONFIGURATION.md)
và [bố cục observation 12D](TRAIN_HOVER_STATE_SPACE.md).

```text
Observation KIN → Actor sinh mean 4D → Lấy mẫu Gaussian → Action 4D
→ Thêm chiều drone → _preprocessAction() → RPM của bốn rotor
→ 8 substep vật lý với cùng lệnh RPM → Observation và reward mới
```

## 2. Thứ tự rotor và quy ước dấu

Action có thứ tự `[a0, a1, a2, a3]`. Chỉ số phần tử trùng với chỉ số rotor
trong `BaseAviary._physics()`. Tọa độ lấy từ URDF `cf2x`, theo hệ thân mô
hình PyBullet với `+x` về trước, `+y` về trái và `+z` hướng lên khi
drone nằm ngang.

| Chỉ số | Link | Vị trí `(x, y, z)` trong URDF (m) | Vị trí trên thân | Dấu mô-men yaw |
| ---: | --- | --- | --- | ---: |
| 0 | `prop0_link` | `(+0.028, -0.028, 0)` | Trước phải | − |
| 1 | `prop1_link` | `(-0.028, -0.028, 0)` | Sau phải | + |
| 2 | `prop2_link` | `(-0.028, +0.028, 0)` | Sau trái | − |
| 3 | `prop3_link` | `(+0.028, +0.028, 0)` | Trước trái | + |

Thứ tự này thuộc mô hình `CF2X`. Trong `train_hover.py`, hệ số `0.05` là
tỷ lệ thay đổi quanh RPM hover trong công thức RPM. Trong
`gym_pybullet_drones.learning.motor_train`, `scale = 0.05` áp dụng trên
tín hiệu motor chuẩn hóa trước phép đổi sang RPM. Hai hồ sơ cũng dùng thứ tự
rotor riêng. Xem [tài liệu action space của motor-transfer](../motor/MOTOR_TRAIN_ACTION_SPACE.md).

## 3. Policy sinh và lưu action

Actor là MLP `12 → 64 → 64 → 4`, với `Tanh` sau mỗi lớp tuyến tính.
`Tanh` cuối giới hạn **mean** của Gaussian. PPO dùng `policy_old` để lấy mẫu
action trong lúc thu rollout.

```text
mu_i(s) = output Tanh của actor
Sigma   = diag(sigma^2, sigma^2, sigma^2, sigma^2)
a       ~ Normal_4(mu(s), Sigma)
```

Bốn thành phần nhiễu độc lập có điều kiện theo observation và dùng cùng độ
lệch chuẩn `sigma`. Lớp output dùng khởi tạo mặc định của PyTorch. Mean ban đầu
phụ thuộc trọng số khởi tạo và observation. **Action lấy mẫu có thể vượt
`[-1, 1]`** vì policy dùng trực tiếp mẫu Gaussian.

`select_action()` lưu state, mẫu action, log-probability Gaussian và value vào
rollout buffer trước khi trả vector NumPy. Trainer thêm chiều drone để gọi
`env.step()`, rồi lưu reward và `done = terminated or truncated` của bước đó.
Khi cập nhật, `PPO.update()` tính lại log-probability Gaussian trên các mẫu đã
lưu. `--eps-clip` mặc định `0,2` đặt cận kẹp tỷ số xác suất trong nhánh
clipped surrogate của PPO loss.
Tham số này không giới hạn giá trị action hay RPM.

### Exploration

| Tham số CLI | Mặc định | Tác dụng |
| --- | ---: | --- |
| `--action-std` | 0,60 | Độ lệch chuẩn Gaussian ban đầu cho mỗi chiều |
| `--action-std-decay-rate` | 0,05 | Mức giảm mỗi lần cập nhật exploration |
| `--action-std-decay-freq` | 250.000 | Số control step giữa hai lần giảm |
| `--min-action-std` | 0,10 | Sàn của lịch giảm độ lệch chuẩn |
| `--seed` | 42 | Giá trị truyền vào `env.reset()` ở mỗi episode |

Với cấu hình mặc định, `sigma` giảm từ `0,60` xuống `0,55` ở bước
250.000, `0,50` ở bước 500.000, `0,40` ở bước 1.000.000 và chạm
`0,10` ở bước 2.500.000. Script áp dụng mức mới cho cả `policy` và
`policy_old` sau bước chạm mốc. PPO update mặc định sau mỗi 960 control step,
tính bằng `8 × 30 × 4`. Các episode có thể dừng sớm nên 960 bước không nhất
thiết tương ứng đúng bốn episode đã kết thúc.

Trainer không truyền `--seed` cho bộ lấy mẫu Torch.
`BaseAviary.reset()` cũng chưa khởi tạo RNG từ seed nhận vào. Vì vậy,
chỉ đặt `--seed` chưa đủ để tái lập chuỗi action.

## 4. Ánh xạ action sang RPM

`BaseRLAviary._preprocessAction()` lấy bốn phần tử ở hàng của drone và dùng
trực tiếp công thức của nhánh `ActionType.RPM`.

```text
rpm_i     = HOVER_RPM * (1 + 0.05 * a_i)
HOVER_RPM = sqrt(M * g / (4 * KF))
MAX_RPM   = sqrt(thrust2weight * M * g / (4 * KF))
```

Với URDF `cf2x.urdf`, `M = 0,027 kg`, `g = 9,8 m/s²`,
`KF = 3,16e-10 N/RPM²` và `thrust2weight = 2,25`. Các giá trị suy ra là
`HOVER_RPM ≈ 14.468,43` và `MAX_RPM ≈ 21.702,64`. Khi cả bốn action bằng
0, các rotor tạo tổng lực đẩy bằng trọng lượng theo mô hình. Lực đẩy hướng
lên theo phương thẳng đứng khi thân drone nằm ngang.

| Action một rotor | RPM so với hover | RPM xấp xỉ | Lực rotor so với hover |
| ---: | ---: | ---: | ---: |
| −1,5 | 92,5% | 13.383,30 | 85,5625% |
| −1,0 | 95,0% | 13.745,01 | 90,25% |
| −0,5 | 97,5% | 14.106,72 | 95,0625% |
| 0,0 | 100,0% | 14.468,43 | 100,00% |
| +0,5 | 102,5% | 14.830,14 | 105,0625% |
| +1,0 | 105,0% | 15.191,85 | 110,25% |
| +1,5 | 107,5% | 15.553,56 | 115,5625% |

Hai dòng `±1,5` minh họa một mẫu Gaussian vượt cận khai báo.
Trong luồng này, `env.step()` không gọi `action_space.contains()` hay
`np.clip()`. Biến nội bộ `clipped_action` giữ RPM sau ánh xạ để đưa vào vật lý.
Nhánh `rpm` cũng không gọi `BaseAviary._normalizedActionToRPM()`.
Vì vậy, khoảng `95%–105% HOVER_RPM` chỉ mô tả action nằm trong Box, và
`MAX_RPM` là hằng số của mô hình. Nhánh RPM truyền kết quả phép ánh xạ vào
vật lý trực tiếp. Ví dụ, `a_i = +1.5` vượt cận Box nhưng cho khoảng
15.553,56 RPM, vẫn dưới `MAX_RPM ≈ 21.702,64` của CF2X.

Ví dụ, nếu cả bốn mean bằng 0 và `sigma = 0,60`, xác suất vượt `[-1,1]`
là khoảng **9,56%** trên một chiều và **33,09%** cho ít nhất một trong bốn
chiều mỗi bước. Tỷ lệ thực tế phụ thuộc observation, trọng số policy và
`action_std` tại lúc lấy mẫu.

## 5. Lực và mô-men trong PyBullet

`BaseAviary.step()` dùng cùng lệnh RPM trong 8 physics substep, mỗi substep
`1/240 s`. Mô hình `Physics.PYB` dùng RPM trực tiếp để tính lực. Lệnh của
bước hiện tại tác dụng ngay từ substep đầu tiên.

```text
F_i     = KF * rpm_i^2
tau_yaw = KM * (-rpm_0^2 + rpm_1^2 - rpm_2^2 + rpm_3^2)
```

`KM = 7,94e-12 N·m/RPM²` lấy từ URDF. Mỗi rotor tác dụng lực theo `+z`
của link rotor. Lực tại bốn vị trí tạo mô-men roll và pitch. Mô-men yaw được
áp lên link tâm quanh trục `+z`. Đường RPM thực thi trực tiếp mà không qua
PID, bộ lọc trễ motor hay hàng đợi trì hoãn lệnh.

| Mẫu theo thứ tự `[a0, a1, a2, a3]` | Tác động chính quanh hover, với `0 < u ≤ 1` |
| --- | --- |
| `[+u, +u, +u, +u]` | Tăng lực đẩy tổng |
| `[-u, -u, +u, +u]` | Tăng lực phía trái để tạo mô-men roll dương |
| `[-u, +u, +u, -u]` | Tăng lực phía sau để tạo mô-men pitch dương |
| `[-u, +u, -u, +u]` | Tăng mô-men yaw dương theo trục `+z` |

Đây là các mẫu minh họa cho mô hình đối xứng. Vì lực phụ thuộc bình phương
RPM, điều chỉnh RPM đối xứng quanh hover vẫn làm lực đẩy tổng thay đổi bậc hai.
Actor phát bốn phần tử trực tiếp và environment thực thi chúng theo thứ tự rotor.

## 6. Action buffer, reward và theo dõi huấn luyện

- `action_buffer` là deque dài `30 // 2 = 15` bước, tương ứng 0,5 s.
  `_preprocessAction()` ghi action đầu vào rồi dùng ngay để tính RPM.
  Khai báo `observation_space` dành thêm 60 phần tử cho lịch sử action,
  tạo shape `(1, 72)`. Nhánh KIN trong `_computeObs()` trả `(1, 12)`
  vì đoạn nối lịch sử đang được comment. Actor thực tế chỉ nhận 12 giá trị
  kinematic.
- `last_clipped_action` lưu bốn RPM đã dùng gần nhất và nằm ở bốn phần tử
  cuối của state nội bộ 20 chiều. `_computeObs()` bỏ qua bốn phần tử đó khi
  tạo observation cho actor.
- Reward phụ thuộc khoảng cách đến điểm đặt, norm góc roll/pitch/yaw và
  norm vận tốc góc. Action ảnh hưởng reward thông qua chuyển động của drone.
  Công thức hiện tại không phạt trực tiếp độ lớn action, RPM, thay đổi lệnh
  hay số lần vượt cận Box. Xem [hàm phần thưởng](TRAIN_HOVER_REWARD_FUNCTION.md).
- `<log-dir>/PPO_log_<run-num>.csv` chỉ ghi `episode,timestep,reward`.
  `HoverAviary._computeInfo()` trả giá trị minh họa `{"answer": 42}`.
  Để theo dõi action vượt cận và mức điều khiển rotor, cần đo riêng
  `abs(a_i) > 1` trên action PPO và RPM trong `last_clipped_action`.
  Hai đại lượng dùng ngưỡng và đơn vị khác nhau.

## 7. Checkpoint và đánh giá action

Trainer lưu `policy_old.state_dict()` mỗi 100.000 control step theo mặc định,
tại `<log-dir>/<run-num>/<episode>_ppo_drone.pth`. Checkpoint lưu trọng số
mạng. Phân phối lấy mẫu, `action_std`, thứ tự rotor và công thức RPM được
xác định bởi chương trình sử dụng checkpoint. Trainer không tạo sidecar về
action mapping và không có cờ `--resume`. Khi nạp lại để đánh giá, cần dựng
đúng actor nhận 12 chiều và phát 4 chiều cùng thứ tự rotor và mapping RPM.

`test_hover.py` dựng `HoverAviary` với `kin/rpm`, dùng `action_std = 0,1`
và gọi `select_action()` để lấy mẫu Gaussian. Script in action thô từng bước.
Một cách đánh giá xác định là dùng trực tiếp mean từ actor với cùng observation
và mapping RPM. Script hiện tại chưa có cờ CLI cho cách đánh giá này.

## 8. Mã nguồn đối chiếu

- [train_hover.py](../../../train_hover.py) định nghĩa CLI, kích thước actor,
  vòng lặp action và các mốc update, log, lưu checkpoint.
- [ppo.py](../../../ppo.py) định nghĩa actor, Gaussian, rollout, lịch
  `action_std` và cách lưu hoặc nạp trọng số.
- [HoverAviary.py](../../../gym_pybullet_drones/envs/HoverAviary.py) chọn CF2X,
  nhịp điều khiển, mục tiêu, reward và điều kiện kết thúc.
- [BaseRLAviary.py](../../../gym_pybullet_drones/envs/BaseRLAviary.py) khai báo
  Box, xử lý action, ánh xạ RPM và tạo KIN observation.
- [BaseAviary.py](../../../gym_pybullet_drones/envs/BaseAviary.py) thực thi
  physics substep, tính lực và mô-men, lưu RPM đã dùng.
- [cf2x.urdf](../../../gym_pybullet_drones/assets/cf2x.urdf) và
  [enums.py](../../../gym_pybullet_drones/utils/enums.py) xác định tham số mô
  hình, vị trí rotor và các giá trị `kin/rpm`.
- [test_hover.py](../../../test_hover.py) đánh giá có lấy mẫu Gaussian và
  in action tại từng bước.

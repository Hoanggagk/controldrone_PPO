# Cấu hình `train_thrugate.py`

## 1. Phạm vi

Entry point [`../../train_thrugate.py`](../../train_thrugate.py) huấn luyện PPO
để drone bám quỹ đạo đi qua cổng trong
[`FlyThruGateAvitary`](../../gym_pybullet_drones/envs/FlyThruGateAvitary.py).
Chương trình dùng implementation PPO lịch sử tại
[`../../ppo.py`](../../ppo.py).

## 2. Cấu hình cố định

Khác `train_hover.py`, script này chưa có CLI để thay đổi cấu hình training.

| Nhóm | Tham số | Giá trị |
| --- | --- | ---: |
| Không gian | `state_dim` / `action_dim` | 12 / 4 |
| Exploration | `action_std` ban đầu | 0,6 |
| Exploration | Mức giảm / chu kỳ / sàn | 0,05 / 250.000 bước / 0,1 |
| PPO | `K_epochs` | 80 |
| PPO | `gamma` | 0,99 |
| PPO | `eps_clip` | 0,2 |
| Optimizer | Actor / critic learning rate | 0,0003 / 0,001 |
| Training | Tổng timestep | 3.000.000 |
| Training | Chu kỳ update | 960 bước |
| Logging | Chu kỳ CSV / console | 480 / 2.400 bước |
| Checkpoint | Chu kỳ lưu | 100.000 bước |
| Episode | Thời lượng / control rate | 8 s / 30 Hz = 240 bước |
| Runtime | Seed truyền cho mỗi `reset()` | 42 |
| Runtime | GUI / recording | Tắt / tắt |

Biến `random_seed = 0` được khai báo nhưng không được sử dụng. NumPy và PyTorch
không được seed riêng nên kết quả không bảo đảm tái lập bit-for-bit.

## 3. Actor-Critic và PPO update

Kiến trúc và thuật toán giống profile lịch sử của `train_hover.py`:

```text
Actor:  12 -> 64 -> 64 -> 4 -> Tanh
Critic: 12 -> 64 -> 64 -> 1
```

Policy dùng Gaussian covariance đường chéo, Monte Carlo discounted return và
PPO clipped objective. Không có GAE, mini-batch, target KL hoặc `LayerNorm`.

## 4. Không gian trạng thái và hành động

Observation KIN 12D:

```text
s_t = [x, y, z, roll, pitch, yaw,
       v_x, v_y, v_z, omega_x, omega_y, omega_z]
```

Action 4D điều khiển residual RPM của bốn rotor:

```text
RPM_i = HOVER_RPM * (1 + 0,05 * a_i)
```

Action space khai báo `[-1,1]`, nhưng mẫu Gaussian không được clip sau khi lấy
mẫu nên action thực tế có thể vượt khoảng này.

## 5. Reward và quỹ đạo tham chiếu

Với `T = 8 s` và `tau_t = simulation_time / T`:

```text
p_ref(t) = [0, -2 * tau_t, 0,75] m
d_t      = ||p_ref(t) - p_t||_2
r_t      = max(0, 1 - d_t)
```

Điểm tham chiếu đi từ `[0,0,0,75]` tới `[0,-2,0,75]`; cổng nằm quanh `y=-1`.
Reward không có penalty riêng cho attitude/angular velocity và không có bonus
xác nhận đã xuyên cổng.

Episode bị truncate khi `|x| > 1,5 m`, `|y| > 1,5 m`, `z > 2 m`,
`|roll| > 0,4 rad`, `|pitch| > 0,4 rad`, hoặc quá 8 giây. `_computeTerminated()`
chỉ trở thành `True` khi hết thời gian, không kiểm tra sự kiện qua cổng.

## 6. Artifact và tương thích

- CSV: `log_dir/PPO_log_thrugate.csv`.
- Checkpoint: `log_dir/thrugate/<episode>_ppo_drone.pth`.

Script mở CSV bằng chế độ ghi mới và có thể ghi đè file cũ. Checkpoint có cùng
shape mạng với `train_hover.py`, nhưng policy học nhiệm vụ/reward khác nên không
nên coi hai checkpoint là tương đương về hành vi.


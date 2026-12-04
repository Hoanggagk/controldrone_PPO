# Cấu hình `train_hover.py`

## 1. Phạm vi

Entry point [`../../train_hover.py`](../../train_hover.py) huấn luyện PPO để
drone hover tại `[0, 0, 1] m` trong
[`HoverAviary`](../../gym_pybullet_drones/envs/HoverAviary.py). Chương trình dùng
implementation PPO lịch sử tại [`../../ppo.py`](../../ppo.py), không dùng PPO
motor-transfer của repository cha.

## 2. Cấu hình mặc định

| Nhóm        | Tham số CLI / nội bộ       |                   Giá trị mặc định |
| ----------- | -------------------------- | ---------------------------------: |
| Không gian  | `state_dim` / `action_dim` |                             12 / 4 |
| Exploration | `--action-std`             |                                0,6 |
| Exploration | `--action-std-decay-rate`  |                               0,05 |
| Exploration | `--min-action-std`         |                                0,1 |
| Exploration | `--action-std-decay-freq`  |                   250.000 timestep |
| PPO         | `--k-epochs`               |                                 80 |
| PPO         | `--gamma`                  |                               0,99 |
| PPO         | `--eps-clip`               |                                0,2 |
| Optimizer   | `--lr-actor`               |                             0,0003 |
| Optimizer   | `--lr-critic`              |                              0,001 |
| Training    | `--max-timesteps`          |                          3.000.000 |
| Training    | `--update-episodes`        |               4 episode = 960 bước |
| Logging     | `--log-episodes`           |               2 episode = 480 bước |
| Console     | `--print-episodes`         |            10 episode = 2.400 bước |
| Checkpoint  | `--save-model-freq`        |                       100.000 bước |
| Episode     | Thời lượng / control rate  |             8 s / 30 Hz = 240 bước |
| Runtime     | `--seed`                   |                                 42 |
| Runtime     | GUI                        |  Bật mặc định; tắt bằng `--no-gui` |
| Recording   | `--record-every`           | 50 episode khi có `--record-video` |

`--obs` hiện chỉ chấp nhận `kin` và `--act` chỉ chấp nhận `rpm`; script báo lỗi
nếu chọn loại khác. Mỗi episode gọi `env.reset(seed=args.seed)`. Seed này không
được truyền riêng cho NumPy/PyTorch nên không bảo đảm tái lập bit-for-bit toàn
bộ quá trình tối ưu.

## 3. Actor-Critic và PPO update

Actor và critic đều là MLP hai hidden layer 64 neuron với activation `Tanh`:

```text
Actor:  12 -> 64 -> 64 -> 4 -> Tanh
Critic: 12 -> 64 -> 64 -> 1
```

Actor sinh mean, sau đó policy lấy mẫu Gaussian độc lập với covariance đường
chéo `action_std^2`. PPO dùng clipped surrogate, Monte Carlo discounted return,
chuẩn hóa return, 80 epoch trên toàn rollout buffer và loss:

```text
loss = policy_loss + 0,5 * value_loss - 0,01 * entropy
```

Implementation không dùng GAE, mini-batch, target KL hoặc `LayerNorm`.

## 4. Không gian trạng thái

KIN observation thực tế cho một drone có shape `(1, 12)`:

```text
s_t = [x, y, z, roll, pitch, yaw,
       v_x, v_y, v_z, omega_x, omega_y, omega_z]
```

| Chỉ số | Thành phần                   | Đơn vị |
| -----: | ---------------------------- | ------ |
|    0–2 | Vị trí world-frame `x, y, z` | m      |
|    3–5 | Góc Euler `roll, pitch, yaw` | rad    |
|    6–8 | Vận tốc tuyến tính           | m/s    |
|   9–11 | Vận tốc góc                  | rad/s  |

Quaternion và action buffer không được đưa vào policy. Observation không được
normalize hoặc clip trong script trước khi truyền cho PPO.

## 5. Không gian hành động

Action có bốn phần tử, một phần tử cho mỗi rotor. Environment ánh xạ:

```text
RPM_i = HOVER_RPM * (1 + 0,05 * a_i)
```

Action space khai báo `[-1, 1]`, tương ứng khoảng `95%–105% HOVER_RPM` nếu mẫu
nằm trong cận. Tuy nhiên, implementation PPO lấy mẫu Gaussian quanh mean Tanh
và không clip mẫu trước khi gọi environment; action thực tế có thể vượt cận
khai báo.

## 6. Reward và kết thúc episode

Với `d_t = ||[0,0,1] - p_t||_2`:

```text
r_t = max(0, 1 - d_t)
      - 0,001 * ||[roll, pitch, yaw]||_2
      - 0,001 * ||omega||_2
```

Episode `terminated=True` khi `d_t < 0,001 m`. Episode bị truncate khi vượt một
trong các giới hạn `|x| > 1,5 m`, `|y| > 1,5 m`, `z > 2 m`,
`|roll| > 0,4 rad`, `|pitch| > 0,4 rad`, hoặc quá 8 giây.

## 7. Artifact

- CSV: `<log-dir>/PPO_log_<run-num>.csv`.
- Checkpoint định kỳ: `<log-dir>/<run-num>/<episode>_ppo_drone.pth`.
- Giá trị mặc định: `log-dir=log_dir`, `run-num=hover_8`.

Script mở CSV bằng chế độ ghi mới và có thể ghi đè file cùng tên. Khi cần giữ
kết quả cũ, truyền `--run-num` và/hoặc `--log-dir` mới.

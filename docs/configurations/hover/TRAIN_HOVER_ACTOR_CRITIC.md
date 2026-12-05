# Mạng actor–critic của tác nhân trong train_hover.py

## 1. Vai trò và giao diện của mạng

`train_hover.py` huấn luyện PPO cho một drone CF2X giữ vị trí trong
`HoverAviary`. Lệnh `from ppo import PPO` dùng `ppo.py` trong cùng
thư mục với trainer. **Actor** tạo mean cho phân phối action của bốn rotor.
**Critic** ước lượng `V(s)`, giá trị của observation hiện tại, để xây dựng
advantage. Trong implementation này, critic được huấn luyện bằng return
đã chuẩn hóa trên rollout.

| Thuộc tính | Cấu hình hiện hành |
| --- | --- |
| Đầu vào | Observation KIN `float32`, gồm 12 đặc trưng, shape `(1, 12)` với một drone |
| Đầu ra actor | Mean bốn chiều theo thứ tự rotor `[a0, a1, a2, a3]` |
| Action thực thi | Mẫu Gaussian bốn chiều; trainer thêm chiều drone để gọi `env.step()` với shape `(1, 4)` |
| Đầu ra critic | Một số thực `V(s)` cho mỗi observation |
| Thiết bị Torch | CPU, đặt trực tiếp bằng `torch.device('cpu')` |

Environment khai báo shape `(1, 72)` nhưng thực tế trả `(1, 12)` do
đoạn ghép lịch sử action đang được comment. Trainer đặt `state_dim = 12`
trực tiếp và truyền observation vào PPO. Xem
[không gian trạng thái](TRAIN_HOVER_STATE_SPACE.md),
[không gian hành động](TRAIN_HOVER_ACTION_SPACE.md) và
[hàm phần thưởng](TRAIN_HOVER_REWARD_FUNCTION.md).

## 2. Kiến trúc và số tham số

```text
Observation 12D
  ├─ Actor:  Linear(12, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 4) → Tanh
  └─ Critic: Linear(12, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 1)
```

Actor và critic là hai MLP với tham số riêng. Cả hai nhận cùng vector
observation trước khi đi vào lớp tuyến tính đầu tiên. Kiến trúc không có
`LayerNorm`, lớp trích xuất đặc trưng dùng chung hay bộ nhớ hồi tiếp.
Các lớp `Linear` dùng khởi tạo mặc định của PyTorch. Mean ban đầu
phụ thuộc observation và trọng số khởi tạo.

| Khối | Cách đếm trọng số và bias | Tham số học được |
| --- | --- | ---: |
| Actor | `(12+1)×64 + (64+1)×64 + (64+1)×4` | 5.252 |
| Critic | `(12+1)×64 + (64+1)×64 + (64+1)×1` | 5.057 |
| Tổng trong một `ActorCritic` | Actor + critic | **10.309** |

`PPO` giữ hai instance. `policy` là mạng được Adam cập nhật.
`policy_old` thu rollout bằng `torch.no_grad()`, sinh mẫu action và tính
`V_old(s)`. Khi khởi tạo và sau mỗi PPO update, mã copy trọng số từ
`policy` sang `policy_old`. Bộ tối ưu chỉ quản lý tham số của
`policy`.

## 3. Actor, phân phối và exploration

Actor dùng `Tanh` ở lớp cuối để giới hạn **mean**. `ActorCritic.act()`
sinh action bằng cách lấy mẫu trực tiếp từ Gaussian đa biến.

```text
mu(s) = actor(s)
Sigma = diag(sigma², sigma², sigma², sigma²)
a     ~ Normal_4(mu(s), Sigma)
```

Covariance có đường chéo và dùng chung `sigma` cho bốn chiều, nên nhiễu
các rotor độc lập khi đã biết observation. `action_var` giữ phương sai
theo lịch trainer, nằm ngoài tham số Adam của actor. Khi `sigma = 0,60`,
mỗi chiều có phương sai 0,36. Mẫu Gaussian không đi qua `Tanh` lần nữa
và có thể vượt cận Box `[-1, 1]`. `HoverAviary` chuyển trực tiếp
mẫu đó thành RPM theo `HOVER_RPM * (1 + 0.05 * a_i)`.

`act()` lưu log-probability của mẫu dưới Gaussian đã dùng.
`evaluate()` tính lại log-probability trên cùng action bằng mean hiện
tại và phương sai hiện hành. Công thức dùng log-probability của Gaussian
trực tiếp vì action được lấy mẫu trực tiếp trong miền thực thi.

| Cờ trainer | Mặc định | Ý nghĩa |
| --- | ---: | --- |
| `--action-std` | 0,60 | `sigma` ban đầu |
| `--action-std-decay-rate` | 0,05 | Mức giảm mỗi lần |
| `--action-std-decay-freq` | 250.000 | Số control step giữa hai lần giảm |
| `--min-action-std` | 0,10 | Sàn độ lệch chuẩn |

Lịch mặc định cho `sigma` bằng 0,55 sau 250.000 bước, 0,50 sau
500.000 bước, 0,40 sau 1.000.000 bước và chạm sàn 0,10 sau 2.500.000
bước. `set_action_std()` cập nhật cả hai instance. Mốc giảm std tính theo
global timestep và có thể rơi giữa hai lần PPO update. Khi đó buffer có thể
chứa các mẫu được thu với nhiều giá trị std. Log-probability cũ vẫn là giá
trị đã lưu lúc lấy mẫu, còn lần đánh giá lại dùng std hiện hành.

## 4. Rollout, critic và target huấn luyện

`select_action()` chuyển observation thành tensor `float32`, gọi
`policy_old.act()` rồi lưu state, mẫu action, log-probability và
`V_old(s_t)`. Sau `env.step()`, trainer lưu `r_t` và
`done_t = terminated_t or truncated_t`. Critic không nhận action làm đầu
vào. Nó chỉ dự đoán value của observation.

Trong `PPO.update()`, mã duyệt reward từ cuối buffer để tính return
Monte Carlo, rồi chuẩn hóa return trên toàn buffer:

```text
G_t          = r_t + gamma * (1 - done_t) * G_(t+1)
G_norm_t     = (G_t - mean(G)) / (std(G) + 1e-7)
advantage_t  = G_norm_t - V_old(s_t)
target_value = G_norm_t
```

Return ngoài cuối buffer được khởi tạo bằng 0. Với mỗi cờ `done` đã lưu,
reward của transition đó vẫn được tính và phần return tương lai bị cắt.
Mã dùng `torch.std()` với thiết lập mặc định. Actor dùng trực tiếp hiệu
`G_norm_t - V_old(s_t)`; critic hồi quy bằng MSE đến `G_norm_t`.
Implementation này không dùng GAE hoặc bootstrap value tại timeout.

Vòng lặp trainer có thể dừng sau 240 bước mặc dù environment chưa trả
`terminated` hay `truncated`. Nếu vậy và rollout còn chứa episode
kế tiếp, return có thể cộng qua lần reset đó. Xem
[cách đánh dấu kết thúc trong tài liệu reward](TRAIN_HOVER_REWARD_FUNCTION.md#3-điều-kiện-kết-thúc-và-tác-động-lên-reward).

## 5. Tối ưu bằng PPO

| Tham số | Mặc định |
| --- | ---: |
| Optimizer | Adam |
| `--lr-actor` | `3e-4` |
| `--lr-critic` | `1e-3` |
| `--gamma` | 0,99 |
| `--eps-clip` | 0,20 |
| `--k-epochs` | 80 epoch mỗi update |
| `--update-episodes` | 4, quy đổi thành `8 × 30 × 4 = 960` control step |

Chu kỳ update tính theo số bước toàn lượt chạy. Số episode hoàn tất trong
mỗi buffer có thể khác bốn nếu episode dừng sớm. Mỗi epoch dùng toàn bộ
buffer cho một bước Adam. Vòng lặp chạy đủ số epoch đã cấu hình, không chia
mini-batch hoặc dừng sớm theo KL. Sau update, mã copy trọng số sang
`policy_old` và xóa buffer. Trainer không thực hiện update bổ sung riêng
cho phần buffer còn lại khi hết vòng lặp huấn luyện.

```text
ratio_t  = exp(log pi_new(a_t | s_t) - log pi_old(a_t | s_t))
L_actor  = -mean(min(ratio_t * A_t, clip(ratio_t, 0.8, 1.2) * A_t))
L_critic = MSE(V_new(s_t), G_norm_t)
L_total  = L_actor + 0.5 * L_critic - 0.01 * mean(entropy)
```

Khoảng `[0.8, 1.2]` là cận kẹp tỷ số trong một nhánh của PPO loss khi
dùng `eps_clip = 0.20`. Cận này không giới hạn RPM. Entropy lấy từ
`MultivariateNormal.entropy()`. Do covariance được đặt từ std bên ngoài
mạng và Gaussian có entropy độc lập với mean, khoản entropy trong mã hiện
tại không tạo gradient lên trọng số actor. Exploration thay đổi theo lịch
std đã cấu hình.

## 6. Đánh giá, checkpoint và chẩn đoán

- `.pth` lưu `policy_old.state_dict()`, gồm trọng số và bias của actor
  và critic. `action_var` là tensor thường, không nằm trong `state_dict`.
  File cũng không chứa optimizer state, rollout, thứ tự observation hoặc
  lịch exploration. Trainer lưu định kỳ theo `--save-model-freq`, mặc định
  100.000 bước, và không có cờ `--resume`.
- `PPO.load()` nạp trọng số vào `policy_old` và `policy`. Khi sử dụng
  lại checkpoint, chương trình phải dựng đúng mạng 12D/4D, giữ thứ tự
  observation và thứ tự rotor của profile hover.
- `test_hover.py` đặt `action_std = 0.1` và gọi `select_action()`, nên
  quá trình đánh giá hiện vẫn lấy mẫu Gaussian. Đánh giá xác định có thể
  dùng mean từ actor với cùng observation và mapping RPM. Script hiện chưa
  có cờ CLI cho chế độ đó.
- `PPO_log_<run-num>.csv` ghi episode, timestep và reward trung bình các
  episode đã hoàn tất trong kỳ ghi. CSV mặc định không xuất riêng actor loss,
  critic loss, KL hoặc entropy. Muốn phân tích học của hai mạng từ log,
  cần ghi thêm các chỉ số đó trong quá trình huấn luyện.

Profile motor-transfer dùng kiến trúc và cơ chế sinh action khác. Xem
[mạng actor–critic motor-transfer](../motor/MOTOR_TRAIN_ACTOR_CRITIC.md).

## 7. Mã nguồn đối chiếu

- [train_hover.py](../../../train_hover.py) đặt kích thước mạng, tham số
  optimizer, lịch exploration, chu kỳ update và checkpoint.
- [ppo.py](../../../ppo.py) định nghĩa mạng actor–critic, phân phối Gaussian,
  rollout buffer, return và PPO loss.
- [HoverAviary.py](../../../gym_pybullet_drones/envs/HoverAviary.py) định nghĩa
  điều kiện nhiệm vụ và nguồn reward.
- [BaseRLAviary.py](../../../gym_pybullet_drones/envs/BaseRLAviary.py) tạo
  observation KIN, khai báo Box và chuyển action sang RPM.
- [test_hover.py](../../../test_hover.py) dựng lại mạng và dùng checkpoint
  trong lượt đánh giá.

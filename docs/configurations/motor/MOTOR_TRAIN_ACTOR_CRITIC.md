# Mạng actor–critic của tác nhân trong motor_train.py

## 1. Phạm vi và vai trò

`gym_pybullet_drones.learning.motor_train` huấn luyện một policy PPO điều khiển
bốn rotor để drone tiếp cận và giữ ổn định tại điểm đặt trong PyBullet.
`make_agent()` khởi tạo `PPO` từ module dùng chung
`drone_control.algorithms.ppo`. **Actor** xác định phân phối của lệnh điều
khiển. **Critic** ước lượng giá trị trạng thái `V(s)`, tức tổng reward tương
lai có chiết khấu mà policy kỳ vọng từ trạng thái đó. Ước lượng này được dùng
để tính advantage và huấn luyện PPO.

| Thuộc tính | Cấu hình của trainer |
| --- | --- |
| Đầu vào mỗi mẫu | Observation `float32` gồm 13 phần tử, schema 3 |
| Đầu ra actor | Bốn mean sau `Tanh` theo thứ tự `[FL, FR, RL, RR]` |
| Action đưa vào môi trường | Mẫu Gaussian đã clip vào `[-1, 1]` trong trainer |
| Đầu ra critic | Một giá trị thực `V(s)` |
| Thiết bị Torch | CUDA nếu khả dụng, CPU trong trường hợp còn lại |

Xem [không gian trạng thái](MOTOR_TRAIN_STATE_SPACE.md),
[không gian hành động](MOTOR_TRAIN_ACTION_SPACE.md) và
[curriculum](MOTOR_TRAIN_CURRICULUM.md) để đối chiếu dữ liệu đầu vào,
ý nghĩa từng lệnh rotor và điều kiện lấy mẫu episode.

## 2. Kiến trúc và tham số học được

```text
Observation 13D
  ├─ Actor:  Linear(13,64) → Tanh → Linear(64,64) → Tanh → Linear(64,4) → Tanh
  └─ Critic: Linear(13,64) → Tanh → Linear(64,64) → Tanh → Linear(64,1)
```

Hai MLP nhận observation 13D trực tiếp. `state_norm` là `Identity` và
không có tham số. Actor đặt `Tanh` sau `Linear(64,4)` để giới hạn mean.
Critic kết thúc bằng lớp `Linear` và sinh giá trị thực.

| Khối | Số tham số học được trong một `ActorCritic` |
| --- | ---: |
| Actor | 5.316 |
| Critic | 5.121 |
| **Tổng** | **10.437** |

`PPO` giữ hai instance có cùng kiến trúc. `policy` nhận gradient và được
cập nhật bằng Adam. `policy_old` lấy mẫu action và ước lượng value trong
rollout với `torch.no_grad()`. Trọng số của `policy_old` được đồng bộ từ
`policy` khi khởi tạo và sau mỗi PPO update. Lịch exploration cập nhật độ
lệch chuẩn cho cả hai instance.

## 3. Actor và phân phối action

Trainer dùng `mean_tanh_gaussian`. Actor tính `mu(s)` trong `[-1, 1]`
và lấy mẫu thô từ Gaussian đa biến bốn chiều. Trainer clip action khi thực thi.

```text
a_raw ~ Normal_4(mu(s), Sigma)
a_env = clip(a_raw, -1.0, 1.0)
Sigma[i,i] = sigma²
Sigma[i,j] = 0,20 × sigma²   (i khác j)
```

`sigma` là độ lệch chuẩn của mẫu Gaussian thô, áp dụng cho cả bốn chiều. Với
`sigma = 0,60` ban đầu, phương sai từng chiều là 0,36 và hiệp phương sai
giữa hai chiều là 0,072. Tương quan 0,20 được áp dụng trên các mẫu thô.
Nhiễu dương tương quan làm các lệnh rotor có xu hướng biến thiên cùng chiều,
trong khi actor vẫn phát được bốn mean khác nhau. Độ lệch chuẩn và tương quan
do trainer định cấu hình, ngoài tập tham số được Adam cập nhật.

Lớp Linear cuối của actor được khởi tạo với weight và bias bằng 0, nên
`mu(s) = 0` cho mọi observation tại lúc khởi tạo. Action xác định khi đó
bằng 0, tương ứng lệnh nền hover theo ánh xạ motor. Các action lấy mẫu trong
huấn luyện vẫn biến thiên theo `sigma`. Các lớp tuyến tính còn lại dùng
khởi tạo mặc định của PyTorch.

| Global timestep | `action_std` sau mốc giảm với cấu hình mặc định |
| ---: | ---: |
| 0 | 0,60 |
| 250.000 | 0,50 |
| 500.000 | 0,40 |
| 750.000 | 0,30 |
| 1.000.000 | 0,20 |
| 1.250.000 | 0,10 |

Mỗi lần giảm 0,10 sau 250.000 timestep, với sàn 0,10. Một lượt chạy mặc định
có ngân sách 1.000.000 timestep. Mốc 1.250.000 chỉ áp dụng cho lượt chạy có
ngân sách đủ dài. Trainer thực hiện lần giảm sau PPO update nếu hai mốc
trùng nhau.

### Log-probability của action

PPO lưu log-probability của Gaussian trên **action thô**.

```text
log pi(a_raw | s) = log Normal_4(a_raw; mu(s), Sigma)
```

`act()` và `evaluate()` tính Gaussian trực tiếp trên cùng mẫu thô để
so sánh log-probability cũ và mới. Ngay cả khi mẫu vượt cận và lệnh thực thi
rơi đúng biên, phép tính PPO vẫn dùng giá trị thô.

## 4. Critic, rollout và advantage

Mỗi lần `select_action()` ghi `s_t`, action Gaussian thô,
log-probability và `V_old(s_t)`. Khi nhận kết quả từ environment,
`record_outcome()` lưu reward, hai cờ kết thúc và next value.

| Loại transition | Giá trị dùng để bootstrap | Đệ quy GAE sang bước tiếp |
| --- | --- | --- |
| Bước thường | `V_old(s_next)` | Có, nếu rollout còn bước tiếp |
| `terminated` do thành công hoặc lỗi | 0 | Dừng |
| `truncated` do timeout hoặc giới hạn ngân sách | `V_old(s_next)` | Dừng |

Với `b_t = 1` khi `terminated` hoặc `truncated`, và `b_t = 0` ở
các bước còn lại, `compute_gae()` tính từ cuối rollout về đầu:

```text
delta_t = r_t + gamma * (1 - terminated_t) * V_old(s_next) - V_old(s_t)
A_t     = delta_t + gamma * lambda * (1 - b_t) * A_(t+1)
R_t     = A_t + V_old(s_t)
```

Giá trị `A` ngoài cuối buffer được khởi tạo bằng 0. PPO chuẩn hóa
`A_t` trên toàn rollout bằng trung bình và độ lệch chuẩn với
`unbiased=False`, cộng `1e-8` ở mẫu số. Actor dùng advantage chuẩn hóa.
Critic dùng `R_t` trực tiếp làm target hồi quy. Vì vậy cùng một rollout cung
cấp tín hiệu cho cả cập nhật phân phối action và cập nhật value.

## 5. Tối ưu actor và critic

| Tham số | Mặc định của `motor_train.py` |
| --- | ---: |
| Optimizer | Adam |
| Learning rate của actor | `3e-4` |
| Learning rate của critic | `3e-4` |
| Chiết khấu `gamma` | 0,995 |
| Hệ số GAE `gae_lambda` | 0,975 |
| `eps_clip` | 0,20 |
| `K_epochs` | 80 epoch mỗi update |
| `target_kl` | `None`, tắt dừng sớm theo KL |
| Chu kỳ update | 2.000 control step |

Mỗi epoch dùng toàn bộ rollout trong một lần cập nhật Adam. Buffer có
thể chứa nhiều episode và cả phần đầu hoặc cuối của một episode tại mốc
update. Trainer còn cập nhật với phần buffer còn lại khi kết thúc lượt
huấn luyện. Giá trị mặc định trong bảng là hằng số trong trainer.

```text
ratio_t    = exp(log pi_new(a_t | s_t) - log pi_old(a_t | s_t))
L_actor    = -mean(min(ratio_t * A_norm_t, clip(ratio_t, 0.8, 1.2) * A_norm_t))
L_critic   = 0.5 * MSE(V_new(s_t), R_t)
H_gaussian = mean(entropy(Normal_4(mu(s), Sigma)))
L_total    = L_actor + L_critic - 0.01 * H_gaussian
```

Entropy Gaussian phụ thuộc covariance, được trainer đặt theo lịch.
Khoản entropy không tạo gradient lên mean của actor với covariance cố định.
Mã ghi norm gradient của hai mạng để chẩn đoán.

Mỗi epoch tính `approx_kl = mean((ratio_t - 1) - log(ratio_t))` từ
forward pass rồi thực hiện bước Adam. PyBullet ghi KL để theo dõi và chạy
đủ 80 epoch mặc định. Sau update, trainer đồng bộ `policy_old` và xóa
rollout buffer.

## 6. Đọc chỉ số huấn luyện

| Nhóm | Cách đọc |
| --- | --- |
| `ppo_approx_kl` | Trong CSV, KL xấp xỉ trung bình qua các epoch đã chạy của lần update gần nhất |
| `ppo_clip_fraction` | Tỷ lệ trung bình các phần tử có `abs(ratio - 1) > eps_clip`. Đây là chỉ số của tỷ số chính sách. |
| `ppo_epochs_completed` | Số epoch thực sự đã cập nhật trong lần update gần nhất |
| `policy_loss`, `value_loss`, `entropy` | Chỉ số trong nhóm `ppo` của `training_status.json`, lấy trung bình qua các epoch đã chạy |
| `explained_variance` | `1 - Var(R - V) / Var(R)`, dùng value dự đoán của forward pass ở epoch cuối; giá trị không hữu hạn được ghi thành `null` trong snapshot |
| `actor_grad_norm`, `critic_grad_norm` | Norm gradient trung bình qua các epoch của từng mạng |

Một dòng CSV diễn giải episode và chỉ số của **lần PPO update gần nhất**.
Nhiều dòng episode có thể lặp lại cùng một bộ chỉ số nếu giữa chúng chưa
đến chu kỳ update. Để theo dõi action yêu cầu sát cận môi trường, đọc
`action_near_bound_fraction`. Để theo dõi tín hiệu motor sát ngưỡng, đọc
`final_saturation_fraction`. Hai chỉ số này khác `ppo_clip_fraction`.

## 7. Đánh giá, checkpoint và resume

- `motor_evaluate.py` dùng `policy_old.act_deterministic()` để trả trực
  tiếp `mu(s)`. Đường suy luận này bỏ bước lấy mẫu Gaussian và không gọi critic.
- `.pth` lưu `policy_old.state_dict()`, gồm trọng số và bias của
  actor và critic. Sidecar `.pth.json` schema 9 ghi layout
  observation, contract action, kiểu phân phối và cấu hình PPO như learning
  rate, GAE, KL và lịch exploration. `action_var` là tensor thông thường,
  ngoài các tham số và buffer được lưu trong `state_dict()`.
- `--resume` kiểm tra contract rồi nạp cùng trọng số vào `policy` và
  `policy_old`. Trainer dựng optimizer mới, bắt đầu lịch `action_std`
  từ 0,60 và dùng chỉ số curriculum trong sidecar. Checkpoint không khôi
  phục rollout buffer, optimizer state hay giá trị `action_std` của bước
  đã lưu.
- Checkpoint `tanh_squashed_gaussian` bị từ chối do khác distribution và
  kiến trúc mạng. Giữ nguyên sidecar để xác định đúng profile đã huấn luyện.
- `--verify-checkpoint` kiểm tra sidecar và thử một action xác định từ
  observation zero bằng mạng đã nạp. Đây là kiểm tra contract và khả năng
  suy luận của mạng bằng một đầu vào cố định.

## 8. Mã nguồn đối chiếu

- [Trainer motor_train.py](../../../gym_pybullet_drones/learning/motor_train.py)
  định nghĩa profile PPO, vòng lặp rollout, checkpoint và action xác định.
- [PPO và ActorCritic](../../../../drone_control/algorithms/ppo.py) triển khai
  kiến trúc, phân phối action, rollout buffer, GAE và tối ưu.
- [Motor transfer](../../../gym_pybullet_drones/motor_transfer.py) định nghĩa
  contract observation và thứ tự rotor.
- [Evaluator PyBullet](../../../gym_pybullet_drones/learning/motor_evaluate.py)
  dùng action xác định và ghi kết quả đánh giá.
- [TrainingMonitor](../../../../drone_control/action_spaces/motor_residual/monitoring.py)
  chuyển các metric PPO vào snapshot và CSV.
- [Cấu hình PPO tổng thể](../MOTOR_TRAIN_PPO_CONFIGURATION.md) liên kết kiến
  trúc mạng với reward, curriculum và thông số mô phỏng.

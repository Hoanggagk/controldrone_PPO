# Hàm phần thưởng của tác nhân trong motor_train.py

## 1. Phạm vi và thời điểm tính reward

`gym_pybullet_drones.learning.motor_train` huấn luyện một policy PPO điều
khiển bốn rotor để tiếp cận và giữ ổn định tại điểm đặt trong PyBullet.
`ProjectAirSimMotorHoverAviary` gọi hàm `ppo_4r_terms()` dùng chung với
môi trường ProjectAirSim. Cấu hình đang dùng là **reward v8**, với điểm
đặt mặc định `[0, 0, -2]` m trong NED và hướng đặt `yaw_target = 0 rad`.

Mỗi control step kéo dài trung bình 20 ms. Sau khi áp lệnh motor qua 4 hoặc 5
physics substep ở 240 Hz, environment cập nhật trạng thái, tạo observation, kiểm tra lỗi
và thành công, rồi trả một reward. Các hệ số trong công thức áp dụng trực
tiếp theo bước, không nhân với `dt`.

Xem [cấu hình PPO tổng thể](../MOTOR_TRAIN_PPO_CONFIGURATION.md),
[không gian trạng thái](MOTOR_TRAIN_STATE_SPACE.md),
[không gian hành động](MOTOR_TRAIN_ACTION_SPACE.md) và
[cấu hình curriculum](MOTOR_TRAIN_CURRICULUM.md).

## 2. Công thức và tham số

```text
d_t          = norm_2(position_ned_t - goal_position_ned)
yaw_error_t  = remainder(yaw_t - yaw_target, 2*pi)

r_position   = max(0, 1 - d_t / 0.50)
r_approach   = 2.0 * (d_previous - d_t)
r_survival   = 0.10 nếu bước không gặp lỗi, bằng 0 nếu crashed
r_attitude   = -0.15 * (abs(roll_t) + abs(pitch_t) + abs(yaw_error_t))

r_t          = r_position + r_approach + r_survival + r_attitude
```

| Thành phần | Tham số mặc định | Cách diễn giải |
| --- | ---: | --- |
| `position` | `position_radius_m = 0.50` m | Giảm tuyến tính từ 1 tại đích xuống 0 khi `d_t ≥ 0,50 m`. Thành phần này không âm. |
| `approach` | `approach_weight = 2.0` | Tích cực khi khoảng cách giảm, âm khi khoảng cách tăng và bằng 0 khi đứng yên hoặc chỉ di chuyển trên mặt cầu cùng khoảng cách. |
| `survival` | `survival_reward = 0.10` | Thưởng mỗi bước không có lỗi kết thúc. Bước thành công và bước timeout vẫn nhận khoản này nếu không gặp lỗi. |
| `attitude` | `attitude_weight = 0.15` | Phạt tổng độ lớn roll, pitch và sai số yaw tính bằng radian. Sai số yaw dùng góc ngắn nhất trong `[-π, π]`. |

Khi reset, environment lưu khoảng cách thật ban đầu làm `d_previous`.
Vì vậy bước điều khiển đầu tiên có thể nhận thưởng tiếp cận nếu drone đã
tiến gần điểm đặt. Sau mỗi control step, `d_previous` được cập nhật bằng
giá trị `d_t` của bước đó. Nếu gọi hàm reward với khoảng cách trước
bằng `None`, hàm dùng `d_t` và trả thành phần approach bằng 0.

Chỉ thành phần position được chặn dưới tại 0. Tổng reward có thể âm khi
drone đi xa đích hoặc nghiêng nhiều. Khi drone đứng yên đúng điểm đặt, tư
thế đúng và bước không gặp lỗi, reward bằng 1,10. Một bước tiến đến đúng
đích còn có thể nhận thêm approach.

### Ví dụ tính một bước

Các trường hợp sau giả định roll, pitch và sai số yaw bằng 0, trừ khi được
ghi rõ trong cột tình huống.

| Tình huống | `d_previous` (m) | `d_t` (m) | Position | Approach | Survival | Attitude | Tổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Giữ yên tại đích | 0,00 | 0,00 | 1,00 | 0,00 | 0,10 | 0,00 | 1,10 |
| Tiến gần đích, tổng độ lớn ba sai số góc bằng 0,35 rad | 0,30 | 0,25 | 0,50 | 0,10 | 0,10 | −0,0525 | 0,6475 |
| Đi xa đích qua bán kính thưởng vị trí | 0,40 | 0,55 | 0,00 | −0,30 | 0,10 | 0,00 | −0,20 |
| Giữ yên ngoài bán kính thưởng vị trí | 0,70 | 0,70 | 0,00 | 0,00 | 0,10 | 0,00 | 0,10 |
| Bước báo lỗi dù vị trí vừa tiến gần | 0,30 | 0,25 | 0,50 | 0,10 | 0,00 | 0,00 | 0,60 |

## 3. Nguồn dữ liệu, nhiễu và kết thúc episode

`_computeReward()` đọc vị trí và góc Euler từ trạng thái PyBullet rồi đổi
sang quy ước trục của profile motor. Position, approach và attitude dùng
trạng thái vật lý **trước nhiễu observation**. Survival dùng cờ lỗi của
bước. Kiểm tra va chạm lấy trực tiếp từ PyBullet. Các kiểm tra giới hạn
vị trí và roll/pitch dùng observation, nên nhiễu có thể ảnh hưởng survival
gián tiếp thông qua cờ lỗi.

| Tình huống kết thúc | Cách environment và reward xử lý |
| --- | --- |
| `collision` | Có tiếp xúc với mặt phẳng. Đặt `terminated=True` và survival bằng 0. |
| `attitude_limit`, `ground_touch`, `position_limit` | Roll hoặc pitch vượt 45°, `z > -0.2 m` hoặc sai số vị trí vượt 5 m. Đặt `terminated=True` và survival bằng 0. |
| `success` | Giữ đủ điều kiện và bước không có lỗi. Đặt `terminated=True` và tính đủ bốn thành phần như một bước an toàn. |
| `timeout` | Chạm giới hạn huấn luyện 15 s khi chưa terminal. Đặt `truncated=True` và vẫn tính reward của bước. |
| Chạm ngân sách `--max-timesteps` | Trainer đánh dấu `truncated` cho transition nếu bước chưa terminal. Reward vẫn là giá trị environment đã trả. |

`SuccessTracker` yêu cầu đồng thời khoảng cách dưới 0,20 m, tốc độ dưới
0,20 m/s, norm roll/pitch dưới 10°, norm vận tốc góc dưới 15°/s và sai số yaw
dưới 15° trong 2 s liên tục (100 control step). Tracker đọc observation,
gồm nhiễu ở `robust_takeoff`. Vận tốc vượt 5 m/s tự nó không kết thúc
episode trong environment PyBullet này.

Các giá trị tốc độ tuyến tính, tốc độ góc, RPM, thay đổi action và tỷ lệ
bão hòa motor không có hệ số phạt trực tiếp trong reward v8. Tốc độ vẫn
ảnh hưởng tiêu chí giữ mục tiêu. Lỗi kết thúc chỉ bỏ khoản survival của
bước đó. Hàm không thêm thưởng riêng khi hoàn thành hoặc khoản phạt
terminal cố định khi gặp lỗi.

### Ảnh hưởng của dừng sớm khi đọc return

Nếu drone đứng yên đúng vị trí và tư thế, trường hợp yaw đúng hướng kết
thúc thành công sau 100 bước, còn trường hợp lệch yaw 20° có thể tiếp tục
đến timeout ở 750 bước. Với `gamma = 0.995`, tổng reward có chiết khấu
đến thời điểm dừng là khoảng **86,73** và **204,65** tương ứng. Hai trường
hợp giả định cùng bắt đầu ngay tại đích, các đại lượng khác bằng 0 và không
có lỗi. Phép tính chỉ cộng reward đã nhận, chưa kể bootstrap của critic
ở timeout. Ví dụ minh họa lý do reward cao và tỷ lệ thành công có thể
thay đổi theo hai hướng khác nhau.

## 4. PPO sử dụng reward

Trainer cộng `r_t` vào tổng episode và gọi `record_outcome()` để lưu reward,
hai cờ kết thúc và next value. PPO tính GAE với `gamma = 0.995` và
`gae_lambda = 0.975`.

```text
delta_t = r_t + gamma * (1 - terminated_t) * V_old(s_next) - V_old(s_t)
A_t     = delta_t + gamma * lambda * (1 - done_t) * A_(t+1)
R_t     = A_t + V_old(s_t)
done_t  = terminated_t or truncated_t
```

Terminal thật dùng next value bằng 0. Timeout và truncation theo ngân sách
vẫn bootstrap từ next observation, nhưng đệ quy GAE dừng tại các ranh giới
này. Actor dùng advantage đã chuẩn hóa. Critic hồi quy về `R_t`. Xem
[mạng actor–critic](MOTOR_TRAIN_ACTOR_CRITIC.md).

## 5. Chẩn đoán và đọc log

Environment trả `info["reward_terms"]` ở từng bước với các thành phần
`position`, `approach`, `survival`, `attitude` và `total`. Ngoài
ra, dictionary này chứa các chẩn đoán sau. Chúng được thêm **sau khi**
đã cộng tổng reward.

| Trường | Ý nghĩa |
| --- | --- |
| `position_error_m` | Khoảng cách vật lý đến đích |
| `velocity_norm_mps` | Norm vận tốc tuyến tính từ trạng thái vật lý |
| `angular_rate_norm_radps` | Norm vận tốc góc từ trạng thái vật lý |
| `attitude_error_rad` | Norm roll/pitch. Khoản phạt attitude dùng thêm sai số yaw. |
| `saturation_fraction` | Tỷ lệ rotor có tín hiệu motor mục tiêu ≤ 0,02 hoặc ≥ 0,98, theo `saturation_margin` mặc định |

`log_dir/hover_motor_transfer/<run_id>/training.csv` ghi `reward` là tổng
**chưa chiết khấu** của episode, `steps` là số control step và các trường
`final_*` lấy từ chẩn đoán ở bước cuối. CSV mặc định không ghi bốn thành
phần reward theo từng bước. Khi so sánh các episode độ dài khác nhau, có
thể đọc thêm `reward / steps` và đối chiếu `success`,
`termination_reason` và `hold_progress_percent`. Reward trung bình mỗi
bước cũng không thay thế tỷ lệ giữ thành công.

`training_status.json` ghi snapshot gần nhất và nhóm `rolling` chứa
reward trung bình theo episode. Curriculum xét số episode, tỷ lệ sống sót,
tỷ lệ thành công và RMSE vị trí/roll–pitch. Tổng reward không tham gia
điều kiện chuyển stage. Báo cáo của `motor_evaluate.py` ghi tổng reward
theo episode và trung bình trên các episode đánh giá.

## 6. Cấu hình và tương thích checkpoint

`RewardConfig` trong mã dùng chung định nghĩa các hệ số. Constructor của
environment có thể nhận `reward_config` riêng. Trainer hiện khởi tạo
environment với mặc định và CLI không có cờ chỉnh các hệ số reward.
Các hệ số phải hữu hạn và không âm. Bán kính vị trí và hệ số approach phải
dương, còn `saturation_margin` thuộc `[0, 0.5)`.

Sidecar `.pth.json` lưu `reward_version` và bộ tham số tại
`reward_weights`. `--resume` và `--verify-checkpoint` kiểm tra reward
version cùng các contract liên quan. Bộ kiểm tra version không so sánh
từng hệ số trong `reward_weights`. Khi resume, trainer dựng environment
với cấu hình reward trong mã hiện tại. `motor_evaluate.py` cho phép
checkpoint có reward version khác nếu các contract còn lại tương thích.
Evaluator dùng reward hiện hành và ghi cả phiên bản huấn luyện lẫn phiên
bản đánh giá để đối chiếu.

## 7. Mã nguồn đối chiếu

- [Reward PPO-4R dùng chung](../../../../drone_control/action_spaces/motor_residual/reward.py)
  định nghĩa phiên bản, hệ số và bốn thành phần reward.
- [Environment motor PyBullet](../../../gym_pybullet_drones/envs/ProjectAirSimMotorHoverAviary.py)
  cung cấp dữ liệu vật lý, kiểm tra kết thúc và xuất chẩn đoán.
- [TaskContract và SuccessTracker](../../../../drone_control/task_contract.py)
  định nghĩa mục tiêu, ngưỡng và bộ đếm thời gian giữ.
- [Trainer motor_train.py](../../../gym_pybullet_drones/learning/motor_train.py)
  ghi reward vào rollout, CSV và metadata checkpoint.
- [PPO dùng chung](../../../../drone_control/algorithms/ppo.py) tính GAE,
  bootstrap và target của critic.
- [Evaluator PyBullet](../../../gym_pybullet_drones/learning/motor_evaluate.py)
  tổng hợp reward và phiên bản reward khi đánh giá.
- [Kiểm thử reward](../../../../tests/action_spaces/motor_residual/test_reward.py)
  đối chiếu công thức, sai số yaw, survival và các trường chẩn đoán.

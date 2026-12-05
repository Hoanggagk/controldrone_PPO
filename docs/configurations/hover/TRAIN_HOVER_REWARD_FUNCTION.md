# Hàm phần thưởng của tác nhân trong train_hover.py

## 1. Phạm vi và thời điểm tính reward

`train_hover.py` huấn luyện PPO cho một drone CF2X trong `HoverAviary`.
Điểm đặt là `[0, 0, 1]` m trong hệ tọa độ PyBullet có trục z hướng lên.
Hàm reward nằm tại `HoverAviary._computeReward()`. Trainer dùng PPO từ
`ppo.py` trong cùng repository.

`BaseAviary.step()` thực thi lệnh motor, chạy tám bước vật lý tại 240 Hz,
cập nhật trạng thái drone rồi tính reward từ trạng thái mới. Với tần số
điều khiển 30 Hz, environment trả **một reward cho mỗi control step**,
tương đương khoảng 33,3 ms mô phỏng. Reward của bước cuối vẫn được trả và
lưu vào buffer trước khi trainer thoát vòng lặp episode.

Xem [cấu hình huấn luyện tổng thể](../TRAIN_HOVER_CONFIGURATION.md) và
[không gian hành động](TRAIN_HOVER_ACTION_SPACE.md).

## 2. Công thức đang thực thi

```text
goal      = [0, 0, 1]
d         = norm_2(goal - position)
r_pos     = max(0, 1 - d)
r_angle   = -0.001 * norm_2([roll, pitch, yaw])
r_ang_vel = -0.001 * norm_2([omega_x, omega_y, omega_z])
reward    = r_pos + r_angle + r_ang_vel
```

| Thành phần | Dữ liệu từ `_getDroneStateVector(0)` | Tác dụng |
| --- | --- | --- |
| Vị trí | `state[0:3]`, tọa độ thế giới `x, y, z` tính bằng m | Thưởng cao hơn khi gần điểm đặt. Trong vùng `d < 1 m`, giảm sai số 0,10 m làm tăng reward 0,10 nếu các thành phần khác giữ nguyên. |
| Tư thế | `state[7:10]`, roll/pitch/yaw Euler tính bằng rad | Phạt độ lớn tổng hợp của ba góc so với tư thế `[0, 0, 0]`. Mã dùng trực tiếp góc Euler do PyBullet trả về. |
| Vận tốc góc | `state[13:16]`, vector từ `getBaseVelocity()` tính bằng rad/s | Phạt tốc độ quay theo norm ba trục. Mã dùng vector vận tốc góc do engine cung cấp. |

Chỉ `r_pos` được chặn dưới tại 0. Với `d ≥ 1 m`, các khoản phạt góc
và vận tốc góc vẫn được tính. Reward có thể âm. Giá trị tối đa mỗi bước
là 1, đạt khi vị trí đúng điểm đặt, ba góc và vận tốc góc bằng 0.
Các hệ số trong hàm áp dụng trực tiếp theo bước và không nhân với
chu kỳ điều khiển.

Hàm đang chạy có ba thành phần trên. Vận tốc tuyến tính, RPM, thay đổi
action và mức tiêu thụ năng lượng không xuất hiện trực tiếp. Reward
cũng không dùng khoảng cách ở bước trước, thưởng sống sót, thưởng hoàn
thành hay phạt va chạm riêng. Các công thức thử nghiệm và khoản thưởng
`1000` trong phần comment của `HoverAviary.py` không được thực thi.

### Ví dụ tính reward một bước

| Khoảng cách `d` | Norm Euler | Norm vận tốc góc | Reward |
| ---: | ---: | ---: | ---: |
| 0,00 m | 0 rad | 0 rad/s | 1,0000 |
| 0,20 m | 0,30 rad | 0,50 rad/s | 0,7992 |
| 0,95 m | 0 rad | 0 rad/s | 0,0500 |
| 1,20 m | 0,30 rad | 0,50 rad/s | −0,0008 |

Ở hàng thứ hai, reward vị trí là 0,80 và tổng hai khoản phạt là 0,0008.
Ở hàng cuối, reward vị trí bằng 0 nên chỉ còn hai khoản phạt.

## 3. Điều kiện kết thúc và tác động lên reward

| Điều kiện | Cờ hoặc hành vi |
| --- | --- |
| Sai số vị trí `d < 0.001 m` | `terminated=True` |
| `abs(x) > 1.5 m`, `abs(y) > 1.5 m` hoặc `z > 2.0 m` | `truncated=True` |
| `abs(roll) > 0.4 rad` hoặc `abs(pitch) > 0.4 rad` | `truncated=True` |
| `step_counter / PYB_FREQ > EPISODE_LEN_SEC` | `truncated=True` theo kiểm tra thời gian của environment |
| Trainer đã thực thi đủ `8 × 30 = 240` control step | Vòng lặp episode kết thúc theo giới hạn riêng của trainer |

Điều kiện `terminated` chỉ kiểm tra vị trí tại bước hiện tại. Một lần đi
qua điểm đặt có thể kết thúc episode kể cả khi drone còn chuyển động.
Hàm không yêu cầu giữ đích liên tục hoặc thỏa ngưỡng vận tốc và yaw để
báo `terminated`. Các điều kiện lỗi và thời gian cũng không sửa reward
đã tính của bước đó.

`BaseAviary.step()` kiểm tra `truncated` **trước** khi tăng
`step_counter`. Với mặc định 240 bước, trainer có thể reset sau bước 240
trong khi cả hai cờ của bước cuối vẫn là `False`. Khi đó buffer thiếu
dấu ngắt episode tại lần reset này. Nếu cùng rollout chứa transition của
episode sau, phép tính return có thể cộng reward qua ranh giới reset.

## 4. PPO sử dụng reward như thế nào

Trainer ghi `reward` vào `buffer.rewards` và ghi
`done = terminated or truncated` vào `buffer.is_terminals`. Sau mỗi
960 control step theo mặc định (`8 × 30 × --update-episodes` với giá trị
mặc định là 4), PPO tính return có chiết khấu từ cuối buffer về đầu.

```text
G_t = r_t + gamma * (1 - done_t) * G_(t+1)
target_t = (G_t - mean(G)) / (std(G) + 1e-7)
advantage_t = target_t - V_old(s_t)
```

`--gamma` mặc định là 0,99. PPO khởi tạo return ngoài cuối buffer bằng 0
và reset phần return tương lai ở mỗi cờ `done` đang có trong buffer.
Critic học hồi quy về return đã chuẩn hóa trên toàn buffer. Actor dùng
advantage trong PPO clipped surrogate. Implementation này tính return
Monte Carlo trên dữ liệu đã thu, không bootstrap riêng cho time-limit
truncation và không dùng GAE.

## 5. Cách đọc log và so sánh episode

- Trainer cộng reward thô mỗi bước vào `current_ep_reward`. Tổng episode
  này không có chiết khấu và giữ nguyên thang reward của environment.
- `<log-dir>/PPO_log_<run-num>.csv` có các cột `episode,timestep,reward`.
  Cột `reward` là trung bình **tổng reward của các episode đã hoàn tất**
  kể từ lần ghi trước. Mặc định trainer ghi sau mỗi 480 control step
  và làm tròn đến bốn chữ số thập phân.
- Console in trung bình theo cách tương tự sau mỗi 2.400 control step
  theo mặc định và làm tròn đến hai chữ số thập phân. Episode đang chạy
  tại mốc ghi chỉ được cộng vào thống kê sau khi vòng lặp của nó kết thúc.
- `HoverAviary._computeInfo()` không có trường chi tiết từng thành phần
  reward. CSV mặc định không có số bước từng episode, sai số vị trí, cờ
  thành công hoặc thời gian giữ. Trong `test_hover.py`, reward in ra là
  tổng chưa chiết khấu. Vòng lặp đánh giá hiện chỉ thoát sớm theo
  `terminated`, nên cách tính độ dài episode có thể khác trainer.

**Hệ quả của việc cộng reward theo bước.** Nếu drone giữ yên cách đích
0,05 m và các khoản phạt bằng 0, nó nhận 0,95 mỗi bước. Kịch bản minh họa
kéo dài 240 bước cho tổng 228 điểm và khoảng 86,49 điểm chiết khấu tại
`gamma = 0,99`. Kịch bản chạm đúng điểm đặt ở bước đầu và kết thúc ngay
chỉ nhận 1 điểm với cùng giả định. Đây là phép so sánh theo công thức của
hai chuỗi giả định. Khi đọc tổng reward, cần đối chiếu độ dài episode và
sai số vị trí để biết policy tiến bộ ở mặt nào.

## 6. Vị trí cấu hình và mã nguồn

Mục tiêu, các hệ số phạt và ngưỡng kết thúc được khai báo trong
`HoverAviary.py`. CLI của `train_hover.py` có `--gamma`,
`--update-episodes`, `--log-episodes` và `--print-episodes` để điều
chỉnh chiết khấu và chu kỳ. CLI hiện không có cờ đổi điểm đặt hoặc trọng
số reward.

- [HoverAviary.py](../../../gym_pybullet_drones/envs/HoverAviary.py) định nghĩa
  điểm đặt, reward, `terminated` và `truncated`.
- [BaseAviary.py](../../../gym_pybullet_drones/envs/BaseAviary.py) xây dựng
  vector trạng thái và xác định thứ tự xử lý reward trong mỗi bước.
- [train_hover.py](../../../train_hover.py) thu reward vào buffer và ghi log.
- [ppo.py](../../../ppo.py) tính return, chuẩn hóa và tối ưu PPO.
- [test_hover.py](../../../test_hover.py) cộng và in reward trong lượt đánh giá.

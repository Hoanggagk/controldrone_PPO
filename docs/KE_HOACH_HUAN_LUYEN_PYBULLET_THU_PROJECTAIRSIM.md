# Kế hoạch huấn luyện PPO trên gym-pybullet-drones và thử trên ProjectAirSim

## 1. Mục tiêu và phạm vi

Huấn luyện **policy điều khiển bốn rotor** trong `drone-control-using-reinforcement-learning`, sau đó nạp đúng checkpoint đó vào pipeline `drone_control.action_spaces.motor_residual` của repository cha để đánh giá trên ProjectAirSim. Bài toán đầu tiên là hover tại một mục tiêu cố định; chỉ mở rộng sang through-gate sau khi hover chuyển miền đạt yêu cầu.

Nguồn chuẩn cho policy đích là `../../docs/PPO_CONFIG_TABLE.md` mục 10 và `../../docs/PPO_REWARD_FUNCTION.md` mục 4, đối chiếu với `../../drone_control/action_spaces/motor_residual/{train.py,env.py,curriculum.py}`, `../../drone_control/algorithms/ppo.py`, `../../config/motor_control.json` và `../../sim_config/`. `DRONE_CONFIGURATION.md` và các tài liệu trong `configurations/` mô tả **trạng thái hiện tại của code PyBullet**, chưa phải cấu hình chuyển sang ProjectAirSim. Nếu giá trị trong tài liệu lệch source, xác minh source trước khi triển khai.

Không dùng checkpoint `velocity_ned` hoặc các checkpoint hover cũ trong `log_dir/` làm policy chuyển miền: ý nghĩa action, số chiều state, phân phối action và model drone khác nhau. Giữ nguyên các kết quả và script cũ; tạo một profile huấn luyện motor riêng.

## 2. Chênh lệch phải xử lý trước

| Hạng mục | PyBullet hiện tại | ProjectAirSim motor hiện tại | Việc cần làm |
| --- | --- | --- | --- |
| Drone | `CF2X`, URDF khối lượng 0,027 kg, `KF=3.16e-10 N/RPM²` | Robot config có thân 1,0 kg và bốn rotor 0,055 kg/rotor; tổng khai báo 1,22 kg; motor có `max-rpm=6396.667` | Tạo model PyBullet tương ứng với robot ProjectAirSim; đo/kiểm tra lực, moment, quán tính, bố trí rotor và đáp ứng động cơ. Không coi các hệ số thrust ở hai simulator là cùng đơn vị khi chưa xác minh. |
| Control clock | `HoverAviary` 30 Hz, physics 240 Hz, episode 8 s | Policy motor 100 Hz, episode tối đa 1.000 bước; scene `step-ns=5.000.000` (5 ms) | Đặt control 100 Hz và physics là bội số nguyên của 100 Hz, đủ phân giải motor; xác nhận bằng simulation timestamps rằng mỗi action tiến đúng 10 ms. |
| Observation | 12D `[x,y,z,rpy,v,omega]`, shape `(1,12)` | 13D `[x,y,z,rpy,v,omega,distance_to_goal]`, frame NED | Tạo observation 13D đúng thứ tự, đơn vị và frame; chuyển vị trí/vận tốc/góc giữa world frame PyBullet và NED nhất quán. Goal cố định `[0,0,-2]` NED; điểm tương ứng trong PyBullet phải được xác nhận bằng phép đổi frame. |
| Action | `RPM_i=HOVER_RPM*(1+0.05*a_i)`; Gaussian có thể sinh action ngoài `[-1,1]` | `[FL,FR,RL,RR]`, tanh-squashed Gaussian; action `[-1,1]` đổi thành control signal quanh hover đã hiệu chuẩn | Dùng **cùng một** hàm mapping theo metadata v2; trong PyBullet đổi `signal` sang `rpm=max_rpm*sqrt(signal)`. Kiểm tra thứ tự và chiều quay rotor bằng một lệnh đơn rotor trước huấn luyện. |
| PPO | 12→64→64→4, Gaussian thường; Monte Carlo return, 80 epochs | 13D + LayerNorm, tanh-squashed Gaussian, GAE, 10 epochs và target KL | Port/đóng gói đúng implementation motor của PPO dùng chung, không chỉ copy các con số. Kiểm tra khả năng nạp `state_dict` vào model ProjectAirSim. |
| Reward và kết thúc | Hover tại `[0,0,1]`, reward và ngưỡng kết thúc riêng | Reward v3, `SuccessTracker`, crash và time limit riêng | Cùng task contract, reward, tiêu chí success và termination trong PyBullet; phân biệt `terminated` với `truncated` để GAE bootstrap đúng. |
| Observation space | Khai báo thêm action buffer nhưng `_computeObs()` chỉ trả 12D | Policy đích nhận đúng 13D | Sửa khai báo và dữ liệu thực trả về đồng nhất trước khi dùng checker hoặc train. |

## 3. Các giai đoạn thực hiện

### Giai đoạn 0 — Đóng băng contract và mốc so sánh

1. Ghi lại commit của hai repo, version dependency, nội dung cấu hình drone, hiệu chuẩn motor và scene vào run manifest; lưu mốc đo hiện tại mà không ghi đè artifact cũ.
2. Chốt một bảng contract dùng cho cả hai simulator: `observation_layout` 13D, NED, goal, action order, mapping version 2, `control_dt=0.01 s`, reward version 3, giới hạn episode và policy distribution. Đối chiếu `task_contract` và `SuccessTracker` ở repo cha.
3. Xác minh phép đổi frame bằng các trạng thái có thể tính tay (hover, dịch chuyển theo từng trục, yaw và angular rate); xác minh thứ tự rotor bằng geometry và phản ứng moment. Không suy ra thứ tự rotor chỉ từ tên `prop0..3`.

**Đạt khi:** có contract bằng máy đọc được hoặc assert tương đương; cùng một trạng thái vật lý tạo đúng vector 13D trong hai adapter, và `a=0` ra lệnh hover đã hiệu chuẩn.

### Giai đoạn 1 — Dựng drone PyBullet tương ứng

1. Thêm model/URDF riêng thay vì sửa `cf2x.urdf`. Chuyển khối lượng, tâm khối, inertia, tay đòn, rotor position, chiều quay, collision geometry và giới hạn RPM từ `../../sim_config/robot_quadrotor_motor.jsonc`. Tính lại thông số mà `BaseAviary` suy ra (`HOVER_RPM`, `MAX_RPM`, thrust/moment); kiểm tra đơn vị và dấu của thrust/torque bằng thử nghiệm offline.
2. Áp dụng độ trễ motor (`smoothing-tc=0.005 s` trong ProjectAirSim) và physics cần thiết nếu PyBullet hiện dùng motor tức thời. Giá trị hệ số lực/moment chỉ được chốt sau khi so đáp ứng open-loop ở cùng RPM: hover, bước tăng đồng đều và xung từng rotor. Ghi sai lệch theo thời gian, không chỉ so giá trị cuối.
3. Thiết lập `ctrl_freq=100`; chọn `pyb_freq` là bội số nguyên của 100 và đủ bước physics cho motor. Giá trị ban đầu đề xuất 500 Hz là **giả định cần kiểm chứng**, không phải thông số đã xác nhận tương đương ProjectAirSim.

**Đạt khi:** model hover với action 0, xu hướng roll/pitch/yaw khi kích từng rotor đúng, và đường đáp ứng open-loop được đối chiếu với ProjectAirSim trong một thí nghiệm riêng đã được cho phép.

### Giai đoạn 2 — Môi trường huấn luyện cùng contract

1. Thêm environment/profile hover mới trong `gym_pybullet_drones/envs/`, dùng các hàm nền sẵn có của `BaseAviary` nhưng chỉ thay các phần cần khác: model, observation 13D, action mapping, reward, termination và reset. Không thay hành vi chung của `HoverAviary` và through-gate.
2. Cổng PyBullet nhận action `(4,)` trong `[-1,1]`, trả observation `(13,)`; lớp adapter của API nhiều drone chỉ thêm/bỏ chiều batch ở ranh giới. Reject NaN, sai shape và action ngoài miền. Action 0 tương ứng `hover_control_signal=0.640625` của cấu hình ProjectAirSim hiện tại **chỉ khi** model PyBullet đã được hiệu chuẩn tương ứng; nếu operating point khác, ghi giá trị riêng và đánh giá khoảng cách miền.
3. Port reward v3 với `dt/0.02` cho position, attitude, alive, hover liên tục; giữ approach delta, success một lần và crash `-2` là event. Port logic `SuccessTracker` và termination, trả riêng `terminated`/`truncated`; goal cố định trong bản đầu vì state chỉ có scalar distance, không có hướng tới goal.
4. Dùng cùng chuỗi curriculum theo từng stage sau khi baseline hover ổn định; domain randomization chỉ trong biên vật lý đo được, lưu seed và phân phối trong metadata. Không đưa nhiễu rộng vào ngay từ đầu để che sai lệch model.

**Đạt khi:** Gymnasium checker thông qua; kiểm tra reset/step cho shape, frame, reward, termination và action mapping; trace một episode ngắn cho thấy thời gian tăng 0,01 s mỗi bước.

### Giai đoạn 3 — PPO và artifact chuyển miền

1. Chuyển đúng motor profile từ `../../drone_control/algorithms/ppo.py` và `../../drone_control/action_spaces/motor_residual/train.py`: `LayerNorm(13)`, actor/critic 64–64, tanh-squashed Gaussian có Jacobian log-prob, GAE với bootstrap ở truncation, target KL và cập nhật `policy_old`. Giữ `ppo.py` và script cũ hoạt động cho checkpoint lịch sử; dùng module/profile mới nếu việc sửa trực tiếp làm thay đổi nghĩa checkpoint cũ.
2. Cấu hình khởi đầu: action std `0.10`, giảm `0.005` mỗi 100 episode đến `0.03`; tối đa `1.000.000` bước, `1.000` bước/episode, update mỗi `4.000` bước, lưu mỗi `100.000` bước; `K_epochs=10`, `eps_clip=0.1`, `gamma=0.995`, `GAE_lambda=0.975`, `target_KL=0.01`, actor LR `3e-5`, critic LR `3e-4`. Đây là baseline từ ProjectAirSim; chỉnh sau pilot bằng evidence, không thay âm thầm giữa các run.
3. Mỗi run tạo thư mục mới, lưu `.pth` kèm `.pth.json` và source/config fingerprint. Metadata tối thiểu ghi `state_dim=13`, `action_dim=4`, observation layout/schema 3, `[FL,FR,RL,RR]`, action mapping/version 2, policy distribution, reward version 3, control frequency, calibration, model PyBullet, PPO config, seed, curriculum và run ID. Bảo toàn format `state_dict` mà loader ProjectAirSim mong đợi hoặc cung cấp converter được kiểm thử; tuyệt đối không đổi nhãn schema 5 nếu cấu trúc thực không tương thích.
4. Kiểm tra nạp checkpoint PyBullet vào policy ProjectAirSim trong chế độ **offline**, so cùng input 13D cho cùng deterministic actor output. Chỉ coi chuyển artifact đạt khi output và action mapping khớp trong sai số số học đã định nghĩa.

**Đạt khi:** test PPO cho action bounds, log-prob/GAE, checkpoint round-trip và metadata pass; không có checkpoint hoặc CSV cũ bị ghi đè.

### Giai đoạn 4 — Pilot, huấn luyện, đánh giá

1. Chạy pilot PyBullet ngắn trên seed cố định trước; theo dõi success rate, survival, position/attitude RMSE, saturation, action std, KL và loss. Nếu action bão hòa, KL bất thường hoặc hover open-loop sai thì dừng để sửa nguyên nhân trước khi chạy đủ ngân sách.
2. Huấn luyện nhiều seed, tách seed đánh giá, chọn checkpoint theo success/survival/RMSE trên validation PyBullet, không theo reward tổng đơn độc. Lưu policy và toàn bộ manifest để tái lập.
3. Chạy đánh giá PyBullet trên các điều kiện từ dễ đến khó, gồm sai lệch khối lượng/thrust, motor lag, sensor noise, action delay và disturbance đã định nghĩa; báo cáo phân phối kết quả, không chỉ một episode đẹp.
4. Khi được cho phép thử ProjectAirSim: kiểm tra scene, calibration và clock trước; chạy deterministic policy ở scenario hover an toàn, thời lượng ngắn, có điều kiện dừng/zero all rotors. Sau đó dùng cùng bộ seed/scenario và metric với PyBullet, ghi sim timestamps, trajectory, actuator signals, termination reason và sai lệch miền. Nếu không đạt, quay về model identification/domain randomization hoặc fine-tune có kiểm soát; không gọi đó là chuyển thành công chỉ vì checkpoint load được.

**Đạt khi:** bảng so sánh PyBullet/ProjectAirSim có success rate, survival, RMSE vị trí/góc, saturation và nguyên nhân kết thúc cho cùng task contract; checkpoint và manifest truy vết được về run huấn luyện.

## 4. File dự kiến phải chạm khi triển khai

| Nhóm | Vị trí dự kiến |
| --- | --- |
| Drone và physics | `gym_pybullet_drones/assets/` (model mới), `gym_pybullet_drones/envs/BaseAviary.py` chỉ nếu cần hook motor lag/model; scene ProjectAirSim giữ làm chuẩn đối chiếu |
| Environment | `gym_pybullet_drones/envs/` (profile motor mới), dùng `BaseRLAviary.py` khi cần sửa contract chung về declared observation; giữ `HoverAviary.py` cũ |
| PPO và entry point | module PPO motor mới hoặc thay đổi có kiểm soát tại `ppo.py`; script train/test motor riêng; loader offline tại repo cha nếu format cần chuyển |
| Kiểm thử | test observation/frame, rotor mapping, open-loop dynamics, reward/termination, PPO log-prob/GAE, checkpoint compatibility và metadata |
| Tài liệu | cập nhật `DRONE_CONFIGURATION.md`, tài liệu tương ứng trong `configurations/`, hướng dẫn chạy và manifest sau khi code/profile đã được chốt |

Các quyết định còn cần số đo: hệ số lực/moment tương đương, motor lag PyBullet, phép đổi frame góc/vận tốc góc, độ phân giải physics và ngưỡng chấp nhận sai lệch open-loop. Không nên bắt đầu run dài trước khi các mục này qua kiểm tra.

## 5. Trạng thái triển khai

Đã hoàn thành trong code:

- Contract dùng chung 13D NED/FRD, action mapping v2 và thứ tự `[FL,FR,RL,RR]`.
- URDF `projectairsim_motor.urdf` tách biệt với CF2X, dùng tổng khối lượng và inertia tương đương robot ProjectAirSim.
- Environment `ProjectAirSimMotorHoverAviary` ở 100 Hz, physics 500 Hz, reward v3, `SuccessTracker`, curriculum, domain randomization cơ bản, action delay và motor lag.
- PPO dùng trực tiếp implementation chung của repo cha; checkpoint `.pth` và sidecar schema 5 nạp được bởi validator ProjectAirSim.
- Entry point huấn luyện, resume và xác minh checkpoint offline.
- Entry point đánh giá deterministic trong ProjectAirSim; module không kết nối simulator khi import.
- Kiểm thử frame, action mapping, rotor moments, open-loop hover, Gymnasium API và checkpoint round-trip.
- Pilot 4.000 timestep với seed 42, gồm đúng một PPO update và checkpoint cuối tương thích schema 5.

Kết quả baseline offline: action zero đạt success contract sau 200 bước (2 giây), độ lệch cao độ khoảng 0,055 m và tốc độ đứng khoảng 0,027 m/s trong lần kiểm tra ngày 2026-11-18.

Pilot `pybullet_motor_20261118_231144_545243` tạo 24 episode với trung bình 166,7 bước/episode. PPO chạy đủ 10 epoch, approximate KL khoảng 0,00020 và clip fraction khoảng 0,00175 sau khi actor motor được zero-initialize tại action hover. Pilot chưa có episode thành công: 18 episode dừng vì attitude, 4 vì velocity, 1 vì position và episode cuối dừng theo ngân sách. Chẩn đoán cùng seed cho thấy exploration độc lập từng motor ở `action_std=0,10` quá lớn đối với residual quanh hover; `0,001` đạt 10/10 episode success ở stage đầu, còn `0,002` chỉ đạt 4/10. Vì vậy profile PyBullet được hiệu chỉnh có truy vết thành `0,001`, giảm `0,0001` mỗi 100 episode đến sàn `0,0005`; baseline ProjectAirSim gốc vẫn được ghi ở mục 3. Pilot kế tiếp đạt 20/20 success và chuyển sang stage 1, nhưng KL `0,0799` vượt target `0,01`, nên actor LR riêng của PyBullet được giảm từ `3e-5` xuống `3e-6` trước khi chạy lại gate.

Pilot gate cuối `pybullet_motor_20261118_232059_934876` đạt 20/20 success ở stage 0, trung bình 200 bước/episode, position RMSE `0,0407 m`, attitude RMSE `0,00794 rad`, KL `0,000629`, clip fraction `0,0210` và đủ 10 PPO epoch. Sidecar ghi curriculum đã chuyển sang stage 1. Đánh giá deterministic với seed tách biệt đạt 10/10 ở stage 0 nhưng 0/10 ở stage 1 (đều chạm `position_limit`), vì vậy checkpoint này chỉ đạt gate hover cơ bản và **chưa** được chạy trên ProjectAirSim.

Chưa thực hiện:

- Huấn luyện tiếp qua stage 1–7, chạy nhiều seed và chỉ mở rộng tới ngân sách 1.000.000 bước sau khi từng gate ổn định.
- Đo open-loop tương ứng trên ProjectAirSim và hiệu chỉnh lại `KF`, `KM`, motor lag nếu cần.
- Chạy checkpoint đã huấn luyện trên ProjectAirSim và lập bảng so sánh nhiều seed.

Các bước này tạo experiment artifact hoặc kết nối simulator nên chỉ chạy trong phiên thí nghiệm được yêu cầu rõ ràng.

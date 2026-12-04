# Cấu hình các chương trình điều khiển

Mỗi entry point huấn luyện có một tài liệu cấu hình riêng. Không dùng thông số
của chương trình này cho chương trình khác chỉ vì chúng cùng dùng PPO.

| Chương trình | Nhiệm vụ | Observation / action | Tài liệu |
| --- | --- | --- | --- |
| `train_hover.py` | Hover tại `[0, 0, 1]` trong PyBullet | KIN 12D / residual RPM 4D | [`TRAIN_HOVER_CONFIGURATION.md`](TRAIN_HOVER_CONFIGURATION.md) |
| `train_thrugate.py` | Bám quỹ đạo đi qua cổng | KIN 12D / residual RPM 4D | [`TRAIN_THRUGATE_CONFIGURATION.md`](TRAIN_THRUGATE_CONFIGURATION.md) |
| `gym_pybullet_drones.learning.motor_train` | Motor-transfer PyBullet sang ProjectAirSim | NED 13D / motor signal residual 4D | [`MOTOR_TRAIN_PPO_CONFIGURATION.md`](MOTOR_TRAIN_PPO_CONFIGURATION.md) |

Thông số vật lý dùng chung của drone được mô tả tại
[`../DRONE_CONFIGURATION.md`](../DRONE_CONFIGURATION.md). Hướng dẫn lệnh chạy
nằm tại [`../HUONG_DAN_CHAY_CHUONG_TRINH.md`](../HUONG_DAN_CHAY_CHUONG_TRINH.md).


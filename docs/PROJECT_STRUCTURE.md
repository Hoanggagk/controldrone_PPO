# Cấu trúc dự án `drone-control-using-reinforcement-learning`

## 1. Tổng quan

Thư mục này là một repository độc lập dùng PPO để huấn luyện và đánh giá quadcopter trong môi trường `gym-pybullet-drones`. Hai bài toán chính được triển khai ở cấp root:

- Giữ vị trí bay (`hover`) bằng `HoverAviary`.
- Bay xuyên cổng (`through-gate`) bằng `FlyThruGateAvitary`.

Package mô phỏng nằm trong `gym_pybullet_drones/`; mã PPO và các entry point huấn luyện/đánh giá nằm ở root. Checkpoint, log và video kết quả được lưu riêng trong `log_dir/` và `results/`.

## 2. Cây thư mục

```text
drone-control-using-reinforcement-learning/
├── .github/
│   └── workflows/
│       ├── push.yml
│       └── release.yml
├── docs/
│   ├── configurations/
│   │   ├── README.md
│   │   ├── TRAIN_HOVER_CONFIGURATION.md
│   │   ├── TRAIN_THRUGATE_CONFIGURATION.md
│   │   └── MOTOR_TRAIN_PPO_CONFIGURATION.md
│   ├── DRONE_CONFIGURATION.md
│   ├── PPO_CONFIGURATION.md
│   ├── HUONG_DAN_CHAY_CHUONG_TRINH.md
│   └── PROJECT_STRUCTURE.md
├── gym_pybullet_drones/
│   ├── __init__.py
│   ├── assets/
│   │   ├── architrave.urdf
│   │   ├── beta-presets-bak.txt
│   │   ├── beta-traj.csv
│   │   ├── box.urdf
│   │   ├── cf2.dae
│   │   ├── cf2p.urdf
│   │   ├── cf2x.urdf
│   │   ├── clone_bfs.sh
│   │   ├── eeprom.bin
│   │   ├── ffmpeg_png2mp4.sh
│   │   ├── gate.obj
│   │   ├── gate.urdf
│   │   ├── helix.gif
│   │   ├── helix.png
│   │   ├── marl.gif
│   │   ├── racer.urdf
│   │   └── rl.gif
│   ├── control/
│   │   ├── __init__.py
│   │   ├── BaseControl.py
│   │   ├── CTBRControl.py
│   │   └── DSLPIDControl.py
│   ├── envs/
│   │   ├── __init__.py
│   │   ├── BaseAviary.py
│   │   ├── BaseRLAviary.py
│   │   ├── BetaAviary.py
│   │   ├── CtrlAviary.py
│   │   ├── FlyThruGateAvitary.py
│   │   ├── HoverAviary.py
│   │   ├── MultiHoverAviary.py
│   │   └── VelocityAviary.py
│   ├── examples/
│   │   ├── __init__.py
│   │   ├── beta.py
│   │   ├── debug.py
│   │   ├── downwash.py
│   │   ├── learn.py
│   │   ├── pid.py
│   │   └── pid_velocity.py
│   └── utils/
│       ├── __init__.py
│       ├── enums.py
│       ├── Logger.py
│       └── utils.py
├── log_dir/
│   ├── 4/
│   │   ├── 4957_ppo_drone.pth
│   │   └── PPO_log_4.csv
│   ├── 5/
│   │   ├── 3577_ppo_drone.pth
│   │   └── PPO_log_5.csv
│   ├── 6/
│   │   ├── 4436_ppo_drone.pth
│   │   └── PPO_log_6.csv
│   ├── hover_8/
│   │   ├── 2309_ppo_drone.pth
│   │   └── PPO_log_hover_8.csv
│   └── thrugate/
│       └── 2463_ppo_drone.pth
├── results/
│   ├── 202312301513.gif
│   ├── 202312301513.mp4
│   ├── 202312301540.gif
│   ├── 202312301540.mp4
│   ├── fly_gate.gif
│   └── fly_gate.mp4
├── tests/
│   ├── test_build.py
│   └── test_examples.py
├── .gitignore
├── build_project.sh
├── CITATION.cff
├── LICENSE
├── ppo.py
├── pypi_description.md
├── pyproject.toml
├── README.md
├── test_hover.py
├── test_thrugate.py
├── train_hover.py
└── train_thrugate.py
```

Thư mục metadata nội bộ `.git/` không được liệt kê chi tiết vì không thuộc cấu trúc source của dự án.

## 3. Vai trò các thư mục chính

### `.github/workflows/`

Chứa GitHub Actions:

- `push.yml`: cài package bằng Python 3.10 và chạy `pytest` sau mỗi lần push.
- `release.yml`: chạy test, build package bằng Poetry và publish distribution lên Test PyPI khi một release được phát hành.

### `gym_pybullet_drones/`

Package Python chính của simulator và môi trường điều khiển drone.

| Thư mục | Vai trò |
| --- | --- |
| `assets/` | Model drone, cổng, vật thể PyBullet, trajectory mẫu và hình minh họa. Các file `.urdf`, `.dae`, `.obj` mô tả hình học/vật lý; `.gif` và `.png` phục vụ minh họa. |
| `control/` | Các controller cổ điển. `BaseControl.py` định nghĩa nền tảng controller; `DSLPIDControl.py` triển khai PID; `CTBRControl.py` xử lý điều khiển body-rate/thrust. |
| `envs/` | Các environment PyBullet/Gymnasium. `BaseAviary.py` là lớp mô phỏng nền; `BaseRLAviary.py` bổ sung giao diện RL; các file còn lại triển khai nhiệm vụ hoặc kiểu điều khiển cụ thể. |
| `examples/` | Ví dụ chạy simulator, PID, velocity control, downwash và workflow học tăng cường. |
| `utils/` | Enum cấu hình, logger và các hàm tiện ích dùng chung. |

### `log_dir/`

Chứa artifact huấn luyện đã có:

- `*.pth`: checkpoint PyTorch của policy PPO.
- `*.csv`: log episode, timestep và reward.
- Các thư mục con (`4`, `5`, `6`, `hover_8`, `thrugate`) phân tách từng run hoặc nhiệm vụ.

Đây là dữ liệu thí nghiệm, không phải source code. Không nên ghi đè hoặc xóa khi chỉ sửa chương trình.

### `results/`

Chứa video/GIF minh họa kết quả hover và bay xuyên cổng. Đây là output trình diễn, không tham gia trực tiếp vào quá trình import package.

### `tests/`

- `test_build.py`: kiểm tra package sau khi build/cài đặt.
- `test_examples.py`: kiểm tra các example entry point của package.

## 4. Các file Python quan trọng ở root

| File | Vai trò |
| --- | --- |
| `ppo.py` | Cài đặt PPO dùng chung, gồm `RolloutBuffer`, mạng `ActorCritic` và lớp `PPO`. |
| `train_hover.py` | Huấn luyện PPO cho nhiệm vụ hover bằng `HoverAviary`. |
| `test_hover.py` | Nạp policy/checkpoint và đánh giá nhiệm vụ hover. |
| `train_thrugate.py` | Huấn luyện PPO cho nhiệm vụ bay xuyên cổng bằng `FlyThruGateAvitary`. |
| `test_thrugate.py` | Nạp policy/checkpoint và đánh giá nhiệm vụ bay xuyên cổng. |

Luồng phụ thuộc chính:

```text
train_*.py / test_*.py
├── ppo.py
└── gym_pybullet_drones/
    ├── envs/
    ├── utils/
    ├── control/
    └── assets/
```

## 5. Các file cấu hình và tài liệu ở root

| File | Vai trò |
| --- | --- |
| `pyproject.toml` | Khai báo package Poetry `gym-pybullet-drones` phiên bản `2.0.0`, Python `^3.10` và các dependency như PyBullet, Gymnasium, NumPy, SciPy, Matplotlib và Stable-Baselines3. |
| `build_project.sh` | Gỡ package cũ, build wheel bằng Poetry, cài wheel và chạy `tests/test_build.py`. |
| `README.md` | Giới thiệu các bài toán hover/through-gate, cách chạy và tài liệu tham khảo. |
| `pypi_description.md` | Mô tả dài dùng khi đóng gói/publish package. |
| `CITATION.cff` | Metadata trích dẫn dự án. |
| `LICENSE` | Giấy phép MIT. |
| `.gitignore` | Quy tắc loại trừ file sinh tự động hoặc artifact khỏi Git. |

## 6. Điểm vào sử dụng

Chạy từ root của repository này:

```powershell
# Huấn luyện hover
python train_hover.py

# Đánh giá hover
python test_hover.py

# Huấn luyện bay xuyên cổng
python train_thrugate.py

# Đánh giá bay xuyên cổng
python test_thrugate.py

# Chạy test package
python -m pytest tests
```

Các lệnh huấn luyện và đánh giá có thể mở GUI PyBullet, tạo log, checkpoint hoặc video. Chỉ chạy chúng khi simulator và dependency đã được cấu hình phù hợp.

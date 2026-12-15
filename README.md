# Robot Data Collection

用于 **UR10 + GELLO 单臂**和 **RM65 + U-Arm 双臂**的真机遥操作采集程序。UR10 四相机入口保存原始轨迹、视频和各视角时间戳。RM65 五相机入口把双臂状态、动作与图像对齐后写入 LeRobot v3 数据集。

| 采集链路 | 默认采样 | 保存格式 |
| --- | --- | --- |
| UR10 四相机 | 25 Hz 控制，四路 640 × 480 RGB，默认 30 FPS | 每条独立的 MP4、时间戳 JSON、轨迹 JSON 和指令标签 |
| RM65 五相机 | 50 Hz 跟随控制，五路 640 × 480 RGB，30 FPS 采集，15 FPS 数据集 | LeRobot v3，包含 MP4、Parquet 和元数据 |

## 环境与快速检查

在 Linux 上使用 Python 3.11。下列依赖用于离线配置检查和测试。实机环境还需要对应的设备驱动与支持机器人接口的 LeRobot 源码。

```bash
git clone https://github.com/Demian1789/robot-data-collection.git
cd robot-data-collection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy av dynamixel-sdk pytest
mkdir -p captures

python scripts/collect_ur10_task1.py --instruction I01 --check-config
python -m scripts.run_rm65_five_camera_collection T05-I01 \
  --output-parent "$PWD/captures" --check-config
```

`--check-config` 核对采集参数、输出目录和已保存条数，不连接设备。RM65 的 `--output-parent` 必须已存在。配置保留了采集工作站的设备绑定，换机器时要核对下列参数再启动实机。

| 采集链路 | 实机依赖与配置 |
| --- | --- |
| UR10 四相机 | 使用包含 `ur10_follower` 的 LeRobot 源码。采集入口通过 `--lerobot-root` 指向源码目录。安装 RealSense Python 驱动 `pyrealsense2`，GELLO 使用 `dynamixel-sdk`，Linux 小键盘模式使用 `evdev`。 |
| RM65 五相机 | 安装随仓库提供的 U-Arm 接口包 `python -m pip install -e third_party/uarm_rm65`，并安装 `pyrealsense2` 和 `evdev`。在五相机 TOML 的 `[paths]` 中设置 `lerobot_root`。 |

## UR10 单臂

用 `--instruction` 选择任务中的指令。任务各自有保存目录和条数配额。

| 任务 | 指令 | 每条指令配额 | 入口 |
| --- | --- | --- | --- |
| T01 物品入篮 | I01–I06 各放一种物品，I07 放全部六种 | I01–I06 各 25 条，I07 50 条 | [任务一](scripts/collect_ur10_task1.py) |
| T03 物品放入碗中 | I01 海绵，I02 方块，I03 玩具购物车 | 50 条 | [任务三](scripts/collect_ur10_task3.py) |
| T04 顺序放置 | I01 苹果入篮后香蕉放盘，I02 反过来 | 100 条 | [任务四](scripts/collect_ur10_task4.py) |
| T06 相对位置 | I01 左，I02 右，I03 前，I04 后 | 50 条 | [任务六](scripts/collect_ur10_task6.py) |
| T07 马克笔姿态 | I01 立着，I02 躺着 | 100 条 | [任务七](scripts/collect_ur10_task7.py) |
| T08 按数量放球 | I01–I05 分别放 1–5 个球 | 50 条 | [任务八](scripts/collect_ur10_task8.py) |

另有 [三路外部视角入口](scripts/collect_ur10_three_camera.py)和 [T02 颜色抓取的 LeRobot 入口](scripts/run_ur10_color_grasp.py)。T02 使用独立的 [任务配置](config/data_collection/)和采集管理器。详见 [UR10 单臂采集说明](docs/ur10-single-arm-collection.md)。

### 设备参数与启动

- 核对 `--robot-host`、`--gripper-ip` 和 `--lerobot-root`。如需切换归位点，使用与设备现场一致的 `--home-tcp-pose`。
- 四路视角分别为 `third`、`side_left`、`side_right`、`wrist`。对应的命令行参数为 `--third-camera-serial`、`--side-left-camera-serial`、`--side-right-camera-serial` 和 `--wrist-camera-serial`，序列号必须各不相同。
- 默认使用 `--controls keypad`，可用 `--keypad-device` 绑定设备。使用终端键盘时传入 `--controls keyboard`。
- 用 `--root` 指定当前指令的输出目录。沿用原目录续采时，指令、相机和采集合同必须与已有记录一致。T06 补采模式使用 `--recollect`，输出到单独的批次目录。

在实机环境中，先使用同一组配置参数运行 `--check-config`。确认设备绑定和归位路径后，再将末尾切换为 `--execute`。下面以 T01-I01 为例，按现场配置补充上面的设备参数。

```bash
python scripts/collect_ur10_task1.py --help
python scripts/collect_ur10_task1.py --instruction I01 \
  --lerobot-root /absolute/path/to/lerobot --check-config
python scripts/collect_ur10_task1.py --instruction I01 \
  --lerobot-root /absolute/path/to/lerobot --execute
```

正式启动会先打开相机，再连接并归位机械臂。程序归位完成后等待开始键。

## RM65 双臂

五相机正式入口支持 12 条指令，每条指令按累计 **50 条**采集。完整英文标签见 [任务入口](scripts/run_rm65_five_camera_collection.py)。

| 任务组 | 指令 | 采集内容 |
| --- | --- | --- |
| T05 | I01–I04 | 双臂按指定次序把杯子和盘子放入篮筐 |
| T09 | I01–I04 | 一侧扶住篮筐，另一侧按指令放置方块或圆柱 |
| T10 | I01–I04 | 一侧稳住碗或杯子，另一侧挤压空瓶 |

### 设备参数与启动

在 [五相机 TOML](config/data_collection/rm65-dual-five-camera-test.toml) 中核对以下配置。

- `[paths]` 中设置本机的 `lerobot_root`。随仓库提供的 `uarm_root` 指向 `third_party/uarm_rm65`。
- `[left]` 和 `[right]` 分别配置从臂地址、主臂串口、关节方向、初始关节角和夹爪校准值。
- `[cameras]` 绑定左右手腕及三个外部视角。按配置键逐一确认画面方向及相机序列号。
- `[recording]` 中的 `keypad_device` 须指向实际使用的小键盘。通过 `--output-parent` 指定写入位置。

使用同一个任务编号和输出父目录重启即可续采。先离线检查，再使用 `--check-hardware` 检查双臂、主臂串口和相机。确认现场就绪后，使用 `--execute` 开始正式采集。正式启动会自动归位并打开夹爪。

```bash
python -m scripts.run_rm65_five_camera_collection T05-I01 \
  --output-parent "$PWD/captures" --check-hardware
python -m scripts.run_rm65_five_camera_collection T05-I01 \
  --output-parent "$PWD/captures" --execute
```

详见 [RM65 五相机启动与续采](docs/RM65_双臂五相机采集_跨账号启动说明.md)和 [异步保存说明](docs/RM65_异步保存说明.md)。

## 操作与保存

| 按键 | 操作 |
| --- | --- |
| `S` | 就绪后开始录制并对齐遥操作起点。 |
| `E` | 录满 3 秒后结束当前条并提交保存。提前按下会继续录制，满 3 秒后需要再按一次。 |
| `D` | 丢弃当前尚未提交的片段。 |
| `Q` | 退出，等待已提交的后台保存完成。 |

UR10 四相机入口还支持 `H` 复播最近已落盘的一条轨迹。两条链路都以保存成功后更新的计数为准。后台队列满时，等已有条目落盘再开始下一条。

- **UR10** 默认写入 `captures/ur10-Txx-four-cameras/<指令目录>/`。根目录的 `collection.json` 保存采集合同。每个 `episode_XXXX/` 包含四路 MP4、各路 `*_timestamps.json`、`trajectory.json`、`episode.json` 和 `instruction.txt`。相机保留各自的帧接收时间戳。
- **RM65** 写入 `<output-parent>/rm65-dual-<任务编号>-five-cameras/`。数据包含 14 维 `observation.state`、14 维 `action` 和五路 `observation.images.*`。时间字段为 `observation.sample_time` 与 `observation.camera_time`。查看 `meta/info.json` 的 `total_episodes` 或终端的 `SAVED` 确认落盘数量。

录制输出和训练数据由采集环境单独保存。

## 验证与常见问题

在无硬件环境运行测试。默认测试集会跳过需要指定设备环境或 LeRobot 数据集环境的用例。

```bash
python -m pytest -q scripts "Data labeling/tests/test_rm65_dual_collection.py"
```

| 现象 | 检查项 |
| --- | --- |
| 离线检查找不到目录 | RM65 先创建 `--output-parent`；UR10 用 `--root` 选定对应指令目录。 |
| 找不到 LeRobot 或设备模块 | 核对当前 Python 环境、LeRobot 源码路径及机器人和相机驱动。 |
| 相机无画面或按键无响应 | 核对设备序列号、USB 连接、设备文件路径及当前用户访问权限。 |
| 续采时提示配置不匹配 | 恢复原批次的设备和数据格式设置，或换一个新输出目录。 |
| 按了 E 但计数没增加 | 核对当前录制是否达到 3 秒，再查看后台队列、对齐校验或写盘报错。 |

## 仓库结构

- [scripts/](scripts/) 包含采集入口、设备控制、录像和落盘实现，以及配套测试。
- [config/data_collection/](config/data_collection/) 存放设备和任务配置。
- [third_party/uarm_rm65/](third_party/uarm_rm65/) 提供 RM65 主臂遥操作接口和包依赖。
- [docs/](docs/) 存放操作说明和数据保存说明。

## 许可证

见 [LICENSE](LICENSE)（Apache License 2.0）。

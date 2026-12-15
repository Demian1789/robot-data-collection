# UR10 单臂数据采集

四相机采集使用 UR10、GELLO 和四台 RealSense。每条记录包含各相机的 MP4 和独立时间戳、机器人反馈及任务标签。默认在仓库的 `captures/` 下按指令保存，可用 `--root` 指定目录。

| 任务 | 入口 | 指令 |
| --- | --- | --- |
| T01 物品入篮 | [run_ur10_task1_collection.sh](../scripts/run_ur10_task1_collection.sh) | I01–I07 |
| T03 物品放入碗中 | [run_ur10_task3_collection.sh](../scripts/run_ur10_task3_collection.sh) | I01–I03 |
| T04 顺序放置 | [run_ur10_task4_collection.sh](../scripts/run_ur10_task4_collection.sh) | I01–I02 |
| T06 相对位置 | [run_ur10_task6_collection.sh](../scripts/run_ur10_task6_collection.sh) | I01–I04 |
| T07 马克笔姿态 | [run_ur10_task7_collection.sh](../scripts/run_ur10_task7_collection.sh) | I01–I02 |
| T08 按数量放球 | [run_ur10_task8_collection.sh](../scripts/run_ur10_task8_collection.sh) | I01–I05 |

在仓库根目录离线核对 T01-I01 和补采批次的配置、输出路径与进度。

```bash
bash scripts/run_ur10_task1_collection.sh --instruction I01 --check-config
bash scripts/check_ur10_remaining_single_arm.sh
```

用 `UR10_PYTHON` 指向采集环境的 Python。正式采集使用 `--execute`，LeRobot 目录可用 `--lerobot-root` 指定。接入设备前，用各入口的 `--help` 查看机器人地址、相机序列号及键盘参数。启动后程序会连接硬件并归位。按 S 开始，录满 3 秒后按 E 提交保存并归位，D 丢弃当前录制，H 复播最近已落盘的一条，Q 等待已提交记录落盘后退出。

T02 颜色抓取使用 [run_ur10_color_grasp.py](../scripts/run_ur10_color_grasp.py) 和 [对应的配置](../config/data_collection/ur10-gello-color-grasp-blue-block-to-blue-plate-keypad.toml)。用 `python scripts/run_ur10_color_grasp.py preflight --task I01` 查看检查结果。

T07-I01 和 T07-I02 的数据标签分别为 `Place the upright marker in the toolbox.` 和 `Place the marker that is lying down in the toolbox.`。

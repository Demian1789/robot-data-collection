# Robot Data Collection

UR10 单臂与 RM65 双臂机器人的遥操作数据采集程序。

| 机器人 | 采集入口 | 使用说明 |
| --- | --- | --- |
| UR10 + GELLO | [任务一四相机入口](scripts/run_ur10_task1_collection.sh) | [单臂采集任务与指令](docs/ur10-single-arm-collection.md) |
| RM65 + U-Arm | [双臂五相机入口](scripts/run_rm65_five_camera_collection.sh) | [双臂采集、环境与设备配置](docs/RM65_双臂五相机采集_跨账号启动说明.md) |

运行需要 Python 3.11。采集所用的 LeRobot 版本及硬件参数由各入口和配置指定。先用 `--check-config` 检查指令及路径。RM65 五相机入口的 `--output-parent` 必须为已有目录。

```bash
python scripts/collect_ur10_task1.py --instruction I01 --check-config
python -m scripts.run_rm65_five_camera_collection T05-I01 --output-parent /path/to/datasets --check-config
```

正式采集需要在相应的机器人环境安装 LeRobot、相机及设备驱动。开始采集前在配置中核对相机序列号、机器人地址、USB 设备路径和输出目录。

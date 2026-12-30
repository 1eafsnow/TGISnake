# TGI Snake — Newton 曲折通道训练

独立项目，采用 TGI ANYmal 的「物理采集 → 地形条件世界模型 → 接触力监督 → 可微想象 rollout → actor/critic」思路重新适配蛇形履带机器人。
物理使用 Newton 的 SolverMuJoCo GPU 后端（MuJoCo Warp），不以 CPU MuJoCo 环境替代，不依赖 Isaac Lab 的 ANYmal 专用环境。
这不是对官方 ANYmal-D 配置和 checkpoint 的直接替换；原例依赖 Isaac Lab 3。

## 1. 安装

GitHub 版本可直接克隆：

```bash
git clone https://github.com/1eafsnow/TGISnake.git
cd TGISnake
```

`logs/` 由 .gitignore 忽略，不随 Git 提交、克隆或拉取；训练输出和 checkpoint 由本机独立保存。


解压在原 TGI 仓库旁或内部的任意位置（例如 terrain-grounded-imagination/tgi_snake_newton）。
在已有 CUDA PyTorch、Newton、Warp 和 MuJoCo Warp 的容器里：

```bash
cd tgi_snake_newton
python -m pip install -r requirements.txt
python scripts/check_map.py
python scripts/check_sim.py --device cuda:0
```

需要 Newton SolverMuJoCo 与支持 `geom_surfacevel` 的 MuJoCo Warp（以及 GPU 接触力接口）。
注意：不是所有 Newton/MuJoCo Warp 版本都实现此字段；若报缺少字段，请升级兼容的 GPU 后端，不能用 CPU MuJoCo 或轮子伪装。
本包基于官方 Newton 当前公开接口编写；本地未安装 CUDA/Newton，未执行 GPU 测试。
`check_sim.py` 是实际推进方向的验收测试，不是已通过的结果。
如果在你的版本发生 API/容量异常，先保存完整 traceback，调整 --nconmax / --njmax（接触、约束容量）或核对安装版本。

## 2. 固定动作远程测试

```bash
python scripts/test_fixed.py --device cuda:0 --host 0.0.0.0 --port 8080 --speed 6
```

在另一台电脑访问 `http://<Thor的IP>:8080`。
若 Docker 使用 host 网络，不必额外映射端口；否则映射 TCP 8080，如 `-p 8080:8080`。
只允许可信局域网访问，不建议暴露公网。
固定动作为前后履带均 +6 rad/s、四个关节位置目标均 0 rad；速度可在网页中调整。
默认显示碰撞体（绿色）、多段履带（橙色）和 TGI 实际地形扫描点，不显示 STL。可以暂停、重置、查看实际履带转速和进度。
TGI 扫描点复用 Actor 的 terrain_scan 函数，从同一地形高度图查询 36×11=396 个采样点；扫描覆盖基座前方 5 m、后方 2 m、左右各 1 m，前后与左右采样间隔均为 0.2 m，随基座水平朝向变化。
点颜色：青色（高度低于 2.5 cm）、黄色（2.5–25 cm）、红色（25 cm 及以上，通常为墙面）；显示高度比原始采样高 2 cm，以减少与碰撞表面重叠，仅影响可视化。
网页可勾选“显示 TGI 地形扫描”实时开关；命令行 --hide_scan 默认隐藏、--scan_point_size 0.045 调节点大小。
这不是物理激光雷达点云，而是当前策略实际读取的稀疏地形高度采样。未连接网页或关闭扫描显示时不进行扫描可视化查询及传输。
默认无浏览器连接时暂停测试仿真、没有动态姿态上传；用 --run_without_client 可以持续执行。
这一固定动作只是动力学/履带测试，遇到弯道或障碍可能停住，不代表已经具备规划能力。
每 60 秒生成新随机通道并重置（--episode_seconds 可调整）。添加 --fixed_map 时，每次重置保持同一地图。

## 3. 训练

第一次建议先小规模：

```bash
python scripts/train.py --device cuda:0 --num_envs 8 --iterations 500 --log_dir logs/smoke
```

正式训练：

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --seed 42 --obstacles 12 --log_dir logs/corridor
```

### 两种训练地图模式

仅弯曲通道（无障碍物，仍然每轮随机生成弯道和墙壁）：

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --terrain_mode corridor --log_dir logs/corridor_only
```

随机障碍物（默认，5–20 cm；数量由 --obstacles 指定）：

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --terrain_mode obstacles --obstacles 12 --log_dir logs/obstacles
```

可先训练无障碍通道，再用 --resume 加载 checkpoint 继续障碍训练；--iterations 为累计目标迭代数，恢复时请显式指定地图模式。网络输入、状态及模型维度不变，旧 checkpoint 可以继续加载，但奖励改变后需要重新适应，旧训练成绩不可直接比较。验证默认使用 checkpoint 地图模式、障碍物数量和停滞阈值，支持命令行 --terrain_mode、--obstacles、--stall_seconds、--stall_distance 覆盖。

### 奖励与终止（corridor_v3_wall_force）

参数集中于 tgi_snake/reward_config.py。原有前进、成功、失败、时间、墙壁侵入、动作幅度与平滑奖励保留，新增以下项（每个 20 ms 控制周期）：

| 项目 | 默认值 | 说明 |
|---|---:|---|
| 履带横滚 | 0.03 | 两履带 mean(1-cos(roll))；近垂直时忽略不可靠的横滚角，俯仰不直接惩罚 |
| 履带侧翻 | 75° / -8 | 任意履带可靠横滚角超阈值则失败；与原 base 翻倒/越界失败不重复扣分 |
| 实际墙壁接触力 | 0.12 | 每个物理子步求和所有 robot–wall 接触的力幅值，20 ms 内取平均，5 N 死区、100 N 归一化、代价限幅 3；不计地面、障碍、自碰撞 |
| 非履带碰撞 | 0.08 | 几何体平均净接触力幅值超过 5 N 的部分求和 / 100 N，限幅 3；保留 base_link_pad 和 track_pad 为允许接触 |
| 关节力矩 | 0.025 | 四实体关节末步 PI 力矩重建值除以 60 Nm 后的均方；不是实际积分能耗 |
| 履带滑移 | 0.08 | 接触力加权、局部 +X 表面速度加几何代表点切向速度，按最大履带线速度归一化后平方限幅；是纵向滑移代理量 |
| 停滞 | 10 s / 0.10 m / -5 | 在最近一次有效进度之后连续未增加 0.10 m 则终止；后退/摆动不重计时；成功和其他失败优先 |

真实奖励使用 Newton 返回的每几何体平均净接触力及单独统计的实际墙壁接触力；想象奖励使用世界模型预测力。墙壁通过 geom→Newton shape 标签识别，单接触力先取幅值再求和，不会因左右墙反向受力抵消。实际墙壁力仍保留原有几何侵入惩罚，不因撞墙直接终止。世界模型新增一个独立标量墙壁力预测头，并额外监督 0.25 × MSE(预测墙壁力/100 N, 真实墙壁力/100 N)。力矩和滑移均使用相同的可微代理，净力可能因多个接触方向抵消，不能替代逐接触点传感器。Replay 额外保留停滞参考进度和步数，想象 rollout 从采样时的计时状态开始；Actor 观察维度不变（计时器不直接作为观察输入）。
地图结束日志新增失败原因与最高通道完成率平均值（0–1），以及各项未经奖励权重乘法的平均代价；墙壁力日志给出活跃步平均值、最大控制周期平均值（N）与世界模型墙壁力 MSE。checkpoint 保存仍静默。旧 checkpoint 仍可验证；继续训练时保留原网络权重和 Actor/Critic 优化器，新增预测头初始化为零，世界模型优化器重建，默认暂停 Actor/Critic 更新 100 次迭代（--wall_warmup），让新预测头先学习。

### 性能

合并严格直线段的投影计算（保留所有弯道原始弦段），复用想象 rollout 的观察，减少 replay 布尔索引同步，前后等段数履带控制批量计算，缓存每控制周期内可复用的张量视图和索引，Adam 使用 foreach。停滞终止减少同步地图轮次等待。默认仍使用物理 1 ms 子步和原求解迭代数。可选 `--fast_matmul` 允许学习与 FK 的 float32 矩阵乘法降低内部精度；默认关闭。实际 GPU 加速幅度需要在 Thor 实测。

可逐步增加并行环境数量；所有环境通过 Newton 单一批量 solver 并行，而非逐个启动 CPU MuJoCo。
默认每批并行 episode 使用同一张随机地图，各环境拥有独立状态、动作、履带速度和接触。
当所有并行 episode 成功、失败或超时后，生成新随机通道，并重建一次 Newton 批量 solver。
提前结束的环境不在旧地图开始下一 episode，等待期间不写入 replay、不计入成绩。
使用 --num_envs 1 时，每个单独 episode 结束立即重建地图；此设计避免未知版本下原位改写 Newton 静态碰撞几何，但批次边界有重建开销。
--seed 是可复现的地图序列基础种子，每轮结束时汇总该轮实际 map_seed；--fixed_map 可关闭动态随机，用于对比调试。
Replay Buffer 对每个地图的连续转移区间保存对应 Terrain：世界模型监督及想象 rollout 都使用采样数据所属地图。
--max_replay_maps（默认 64）限制可保留的旧地形数量；仍受 --buffer 转移数量限制。
尚未实现官方 SGS 地形课程。
可先使用 --obstacles 0/4/8 降低障碍难度，再继续训练更高难度地图（模型和观察维度保持不变）。
从 checkpoint 恢复时不恢复 replay buffer，重新采集 warmup，并从已记录 round_index 的下一张地图继续生成。控制版本和观察版本均匹配的 checkpoint 才能继续训练或验证；旧版 125 点 checkpoint 无法直接加载。

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --resume logs/corridor/latest.pt --log_dir logs/corridor
python scripts/validate.py --device cuda:0 --checkpoint logs/corridor/latest.pt --seed 1000003 --episodes 20 --port 8080
```

默认训练完全 headless，不开启任何网页服务器或渲染。validate / play 是独立验证进程，会占用额外 GPU 仿真资源。
正式训练默认收集前 300 步随机探索，前 300 迭代训练世界模型，再开启想象优化。
默认每完成 100 次迭代写入 latest.pt，保存三个网络及优化器状态。可用 `--ckpt_every 500` 改为每 500 次迭代保存（必须为正整数）；最后一次迭代始终保存。继续训练时按全局迭代次数计算保存周期，每次覆盖 latest.pt，不生成额外历史文件。训练目标不是复刻官方权重格式。
训练仅在整批并行 episode 全部结束、即将重建地图时打印一份汇总（固定地图模式则在整批重置时打印），checkpoint 保存不打印，首次构建也不打印。包含本轮和本次运行累计成功率、失败/超时、真实奖励、episode 长度、世界模型/Actor/Critic 的平均 loss、更新次数、replay 容量和采集速率。loss 按两次地图边界之间实际完成的优化更新统计（replay 可采样旧地图），没有更新的网络显示 N/A；未完成的最后一轮不打印。使用 Warp 警告级别日志，保留警告和错误。恢复运行时统计从本次启动重新累计。

## 4. Checkpoint 随机地图验证与远程网页

```bash
python scripts/validate.py --device cuda:0 --checkpoint logs/corridor/latest.pt --episodes 20 --seed 1000003 --host 0.0.0.0 --port 8080
```

远程浏览器访问 `http://<Thor IP>:8080`。每个验证 episode 均生成新地图，默认验证种子不同于训练基础种子。
验证仅加载 Actor，确定性执行，不加入探索噪声、不更新模型、不写训练 replay。
页面显示当前通道、真实碰撞体、396 点 TGI 扫描（可开关，支持 --hide_scan / --scan_point_size）、地图随机种子、时间、实际履带速度、当前进度、最远进度、成功率，并支持暂停、跟随和跳过地图。手动跳过不计入成功率。
默认浏览器未连接时暂停仿真，无动态姿态上传；--run_without_client 可让验证继续执行。
默认每回合完成后自动生成下一地图，全部验证结束后保留最后画面，以 Ctrl+C 关闭；--exit_on_finish 可自动退出。
--episode_steps 和 --obstacles 默认为 checkpoint 中保存的训练设置（缺失时 3500 和 12），可以手动覆盖。
验证报告默认保存 logs/validation/results.json，包含每轮种子、结果、耗时、最终/最大进度、汇总成功率及失败原因。可通过 --output 指定路径。
--headless 可执行无网页的快速批量验证，不限实时速度。scripts/play.py 与 validate.py 是同一验证入口。

```bash
python scripts/validate.py --checkpoint logs/corridor/latest.pt --episodes 100 --seed 1000003 --headless --output logs/validation/batch.json
```

## 5. 环境参数

- 通道设计净宽 1.00 m；圆弧半径 1.50 m；最大切向变化 90°。
- 每轮随机 5–8 个弯道；随机左右顺序、角度、直道长度和障碍物分布。中心线 X 方向单调，避免通道折返自交；不是任意方向的迷宫。
- 两侧墙高 1.00 m、厚 0.10 m，以约 12 cm 长的碰撞盒拼接。
- 直段净宽严格为 1 m；弯道使用有限碰撞盒逼近圆弧，局部有毫米级近似偏差。
- 通道两头开放，起点和目标位于端部内侧约 1.15 m，以容纳机器人身体。
- 默认 12 个随机长方体障碍，高度 0.05–0.20 m，随机宽度、长度及横向偏移。
  障碍物有间隔且不侵入起终点，部分偏置可绕过，较宽的障碍需要越障。
- 地形高度查询栅格：4 cm，仿真碰撞几何由同一组 box 生成，不以栅格替代实体墙。
- 目标：达到通道尾端；基于中心线弧长进度奖励、侧墙侵入惩罚、动作幅值与平滑惩罚。
  base 翻倒、履带侧翻、严重离开通道、停滞或超时终止。墙碰撞本身不会立刻结束，允许纠正。
- 地形生成：tgi_snake/terrain.py。

## 6. 六电机定义

顺序与实机一致：

| Action | 类型 | 默认归一化 ±1 对应 |
|---|---|---|
| 0 | 前履带速度 | ±20 rad/s |
| 1 | front_joint1 角度 | ±3.14 rad |
| 2 | front_joint2 角度 | ±3.14 rad |
| 3 | back_joint1 角度 | ±3.14 rad |
| 4 | back_joint2 角度 | ±3.14 rad |
| 5 | 后履带速度 | ±20 rad/s |

控制周期固定 20 ms (50 Hz)，物理周期默认 1 ms (1000 Hz)。训练、验证、固定动作测试均支持 `--physics_hz`（必须是 50 的正整数倍，例如 500/1000/2000），控制周期内对应 10/20/40 个物理子步。验证默认读取 checkpoint 的频率；训练和固定测试默认 1000 Hz。修改频率会同步更新生成的 MJCF timestep、Newton 求解步长、控制器子步和接触力平均步数。降低频率可能影响接触/积分稳定性，不保证与默认物理一致。
四实体关节为位置 P → 速度 PI（位置 Kp=10，速度 Kp=15、Ki=10，限速 5 rad/s，力矩限幅 60 Nm）。积分贡献以 Nm 存储，并按剩余输出裕量执行抗积分饱和。
前后履带速度 P (Kp=20，最高 120 Nm，半径 0.075 m，等效惯量 0.08 kg·m²，阻尼 0.2 Nm·s/rad)，零目标速度失能、仅失能时有 0.5 Nm 库仑/静摩擦阻力。
控制参数集中在 tgi_snake/control.py，训练与测试共用。保留训练动作平滑，履带零目标立即失能。固定测试仍默认 6 rad/s。
本次扫描更新未改控制器或动作范围，但 Actor、Critic、世界模型的输入均已增大。checkpoint 须同时匹配 control_version 和 observation_version；旧版 159 维输入权重不兼容，需要重新训练。
多段履带每个接触面独立设置局部 +X surfacevel，滚动方向跟随弧段；接触反力加载到虚拟电机。
原始模型 4 个实体关节、2 个虚拟速度变量，并未添加虚构的物理转动轴。

原始 MJCF 完整保留于 description/mjcf/snake_robot_tracks.xml；五个 STL 来自用户此前提供的项目。
运行时生成临时 scene.xml 添加 floor、墙和障碍，源文件不改动。
Newton 导入时移除源 XML 的 surfacevel 初始零值及 motor 节点，由控制器设置 GPU surfacevel 和 generalized torque。
显式地面接触对由 Newton 的 MJCF 导入器解析；是否与原 MuJoCo 接触参数完全一致依赖安装的 Newton 版本，应在实机容器验证。

## 7. 训练结构

- 38 维状态：位置、旋转矩阵、基座速度、4 关节角度及速度、2 履带速度、6 滤波动作、4 PI 积分力矩（除以 60 Nm 归一化）。
- 430 维 actor 输入：29 维本体状态、396 维局部地形采样、5 维导航特征（沿中心线的前瞻目标、剩余距离、偏离、基座高度）。
- 34 个机器人接触几何的世界坐标接触力作为 world model 监督标签。
- 世界模型结合地形与机器人可微 FK，联合预测接触力及状态转移；actor/critic 通过可微想象、多步折扣回报更新。
- 当前使用单步监督而非原 ANYmal 的多步模型训练、无动力学域随机化和完整官方 SGS，属于独立适配版。

文件：
```
description/           最新 MJCF 与 STL
tgi_snake/model.py     加载模型、生成场景
tgi_snake/terrain.py   每轮随机地图生成、通道进度
tgi_snake/replay_history.py 地图与转移索引配对
tgi_snake/control.py   电机默认参数与控制算法
tgi_snake/sim.py       Newton batched GPU 仿真和电机控制
tgi_snake/learning.py  几何、地形查询、世界模型、奖励
tgi_snake/scan_config.py 训练、测试、验证共用的扫描和观察维度
tgi_snake/train.py     训练、回放、checkpoint
tgi_snake/preview.py   Viser 网页固定动作测试
tgi_snake/validate.py  加载 checkpoint 的独立验证
tgi_snake/web_viewer.py 验证网页渲染与控制
scripts/              命令入口
tests/                地图及 XML 结构测试
```

测试：

```bash
python -m unittest discover -s tests -v
python -m compileall -q tgi_snake scripts tests
```

参考：官方 https://github.com/leggedrobotics/terrain-grounded-imagination （tgi_anymal），
Newton https://github.com/newton-physics/newton ，MuJoCo Warp https://github.com/google-deepmind/mujoco_warp 。

# TGI Snake — Newton 开放地形目标导航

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

## 2. 平滑随机动作远程测试

```bash
python scripts/test_fixed.py --device cuda:0 --host 0.0.0.0 --port 8080 --speed 6
```

在另一台电脑访问 `http://<Thor的IP>:8080`。
若 Docker 使用 host 网络，不必额外映射端口；否则映射 TCP 8080，如 `-p 8080:8080`。
只允许可信局域网访问，不建议暴露公网。
默认六电机平滑随机控制：每 2.5 s 生成独立随机目标，三次 smoothstep 插值、端点零斜率；关节目标默认 ±60°（可调至 ±90°），两条履带默认独立随机前进，名义 6 rad/s 对应 3–9 rad/s。自动延长过渡时间以限制关节目标变化率 90°/s、履带目标转速变化率 8 rad/s²。网页可调名义速度、过渡时间、关节角度范围及允许反向。
使用 --random_period、--joint_range_deg、--allow_reverse 调整初值；--fixed_action 恢复前后履带同速前进、四关节目标 0 rad；--checkpoint 可测试训练后的策略。
默认显示碰撞体（绿色）、多段履带 pad（橙色）和 TGI 实际地形扫描点，不显示 STL。可以暂停、重置、查看履带目标/实际转速、关节目标和进度。
测试使用训练同一奖励函数；触地组（橙色）、非履带净接触力超过 5 N 的碰撞体（红色），同时触发时橙色优先，右侧分别列出；机身/连杆触地组共同高亮。网页还提示打滑、较大关节力矩、停滞和越界（打滑和力矩警告阈值分别为归一化代价 0.1、0.5）。各项加权惩罚按两个网页帧之间峰值显示，最新单步 reward 单独显示；短暂事件保留 0.6 秒仿真时间。诊断每控制步累计，仅网页刷新时传回 CPU，测试不会因这些训练惩罚提前重置。
TGI 扫描点复用 Actor 的 terrain_scan：前后履带各独立 29×17=493 点，覆盖各自中心 1.4×0.8 m，间隔 0.05 m，随履带平面朝向和关节姿态移动。共 986 点，每点使用地形高度相对于对应履带中心的高度差。
点颜色：青色（高度低于 2.5 cm）、黄色（2.5–25 cm）、红色（25 cm 及以上，通常为墙面）；显示高度比原始采样高 2 cm，以减少与碰撞表面重叠，仅影响可视化。
网页可勾选“显示 TGI 地形扫描”实时开关；命令行 --hide_scan 默认隐藏、--scan_point_size 0.025 调节点大小。
这不是物理激光雷达点云，而是当前策略实际读取的稀疏地形高度采样。未连接网页或关闭扫描显示时不进行扫描可视化查询及传输。
默认无浏览器连接时暂停测试仿真、没有动态姿态上传；用 --run_without_client 可以持续执行。
随机及固定动作均只是动力学/履带测试，遇到弯道或障碍可能停住，不代表已经具备规划能力。
每 60 秒生成新随机地形并重置（--episode_seconds 可调整）。添加 --fixed_map 时，每次重置保持同一地图。

## 3. 训练

第一次建议先小规模：

```bash
python scripts/train.py --device cuda:0 --num_envs 8 --iterations 500 --log_dir logs/smoke
```

正式训练：

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --seed 42 --obstacles 20 --log_dir logs/open
```

### 地形与目标

默认 `--terrain_mode open`：24×24 m 开放平地，无墙；每轮随机生成距离起点 3–10 m、方位随机的目标点，机器人初始朝向独立随机，目标可出现在相对机器人任意 360° 方向。目标半径 0.5 m；默认 3500 控制步（70 s），可通过 --episode_steps 修改。默认 20 个随机箱体，5–20 cm 高，起点和目标保留空间，首个障碍放在直达目标的路径中部，其余随机分布。

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --terrain_mode open --obstacles 20 --log_dir logs/open
python scripts/train.py --device cuda:0 --num_envs 32 --terrain_mode open --obstacles 0 --log_dir logs/open_flat
```

--arena_size、--goal_min_distance、--goal_max_distance 可调整开放地形和目标距离。保留旧模式 --terrain_mode obstacles（曲折通道+障碍）和 --terrain_mode corridor（曲折通道无障碍）。
验证默认继承 checkpoint 中保存的地图参数（可通过 --arena_size 24 --goal_min_distance 3 --goal_max_distance 10 --obstacles 20 覆盖）。目标距离奖励与成功判定仍使用真实距离；Actor 的目标局部坐标保留 5 m 范数限幅以保持已有 checkpoint 的观测兼容性，远处仍保留正确方向。旧 checkpoint（含 ±180° 的 986 点版本）不兼容，必须重新训练。

### 奖励与终止（open_goal_ground_contact_posture_v6）

参考官方 ANYmal 的目标位置局部坐标、目标方向和剩余时间输入，以及逆平方距离接近奖励和远离目标时朝向奖励；针对蛇形机器人的较慢速度，保留连续距离进度奖励，不要求固定最终朝向、不等待回合结束。开放模式目标距离小于等于 0.5 m 且未越界即成功。通道模式保留沿中心线的前瞻与进度。

| 项目 | 默认值 | 说明 |
|---|---:|---|
| 距离进度 | +8 / m | 开放地形为前后两步到目标的欧氏距离之差 |
| 接近目标 | +1.0 / s | 1/(1+0.25×距离²)，开放地形 |
| 朝向目标 | +0.5 / s | 距离目标较远时奖励朝向目标，开放地形 |
| 成功 / 失败 | +15 / -8 | 成功半径 0.5 m；越界失败，触地不终止 |
| 每步时间 | -0.015 | 鼓励尽快到达 |
| 动作 / 平滑 | -0.01 / -0.015 | 操作幅值与相邻动作变化 |
| 俯仰动作变化 | -0.12 | front_joint1/back_joint1 的归一化目标变化均方，额外叠加 |
| 俯仰偏离零位 | -0.05 | 两俯仰实际角度 / 90° 的均方 |
| Base 重心高度 | -0.08 | 相对局部地面超过 0.12 m 的部分，按 0.10 m 归一化后平方，限幅 4 |
| 碰撞体触地 | -0.03 | 按机身/连杆、前履带、后履带三组分别统计 floor 接触力；每组 5 N 达满惩罚，最高 0.09/步 |
| 非履带碰撞 | -0.08 | 几何体平均净接触力超过 5 N 的部分求和 / 100 N，限幅 3；允许 base_link_pad 和 track_pad 接触 |
| 关节力矩 | -0.025 | 四实体关节末步 PI 力矩的归一化均方 |
| 履带滑移 | -0.08 | 接触力加权的纵向滑移代理量 |
| 停滞 | 20 s / 0.10 m / -5 | 连续未取得至少 0.10 m 的新进度则提前终止 |

墙壁几何侵入奖励、独立墙壁碰撞力奖励及世界模型墙壁力预测头均已移除；仍保留所有物理接触与非履带碰撞代价。履带和障碍物接触不直接惩罚，以允许主动越障。真实和想象使用相同奖励，剩余时间随 replay 保存并在想象中递减。每轮日志报告最高进度比例、成功率和各项代价，不输出墙壁力指标。

碰撞体触地仅由 Newton 的实际 floor–collision 接触对判定（任意正的接触力），不使用横滚角、俯仰角或机身高度。三个组只包含五个具名 collision 外壳；base_link_pad 与 track_pad、障碍物接触、自碰撞均不计入触地分类。保留一般非履带净接触力惩罚。翻倒后继续采集、控制和想象；只有成功、越界、原有停滞规则或超时终止（数值异常仍按错误处理）。

世界模型另有三维 floor 接触力预测头，使用每个控制周期的分组接触力之和的子步均值作为监督，损失添加 0.25 × MSE(预测/50, 真实/50)。日志中的 base_fall 和 track_fall 现在指本轮曾发生相应碰撞体触地的 episode 数量，可以重叠、也可以同时计为成功，不再是失败原因。success_after_contact 表示触地后成功的 episode 数，contact_step_fraction 表示活跃控制步中碰撞体触地的比例。

新增三项姿态代价使用同一平地权重：前后履带和基座附近的地形高度跨度 ≤3 cm 时为全权重，3–10 cm 线性下降，≥10 cm 时保留 25% 权重，允许越障。基座高度使用 MJCF 的 base_link 惯性中心相对其下方地形高度；保持低于目标高度时不再奖励降低，以免鼓励下沉或翻倒。原通用平滑惩罚、非履带碰撞和滑移等保持不变。俯仰角度与变化代价只作用于 front_joint1 和 back_joint1，不增加转向关节的代价。
训练日志新增 pitch_change_cost、pitch_neutral_cost、base_height_cost（均为未乘奖励权重的平均代价）与 mean_base_height_m（相对地面高度，米）。测试网页同步显示三项加权惩罚。
停滞默认 20 秒（1000 控制步），有效进度阈值仍为 0.10 m；--stall_seconds 可覆盖。兼容上一版 ±90°/986 点 checkpoint，继续训练用新奖励；旧奖励版本的 checkpoint 在验证/测试中默认使用 20 秒，新版本验证保留其保存的停滞设置。随机预采集动作不变，Actor 在世界模型预训练后学习新姿态奖励。

### 性能

合并严格直线段的投影计算（保留所有弯道原始弦段），复用想象 rollout 的观察，减少 replay 布尔索引同步，前后等段数履带控制批量计算，缓存每控制周期内可复用的张量视图和索引，Adam 使用 foreach。停滞终止减少同步地图轮次等待。默认仍使用物理 1 ms 子步和原求解迭代数。可选 `--fast_matmul` 允许学习与 FK 的 float32 矩阵乘法降低内部精度；默认关闭。实际 GPU 加速幅度需要在 Thor 实测。

可逐步增加并行环境数量；所有环境通过 Newton 单一批量 solver 并行，而非逐个启动 CPU MuJoCo。
默认每批并行 episode 使用同一张随机地图，各环境拥有独立状态、动作、履带速度和接触。
当所有并行 episode 成功、失败或超时后，生成新随机地形，并重建一次 Newton 批量 solver。
提前结束的环境不在旧地图开始下一 episode，等待期间不写入 replay、不计入成绩。
使用 --num_envs 1 时，每个单独 episode 结束立即重建地图；此设计避免未知版本下原位改写 Newton 静态碰撞几何，但批次边界有重建开销。
--seed 是可复现的地图序列基础种子，每轮结束时汇总该轮实际 map_seed；--fixed_map 可关闭动态随机，用于对比调试。
Replay Buffer 对每个地图的连续转移区间保存对应 Terrain：世界模型监督及想象 rollout 都使用采样数据所属地图。
--max_replay_maps（默认 64）限制可保留的旧地形数量；仍受 --buffer 转移数量限制。
尚未实现官方 SGS 地形课程。
可先使用 --obstacles 0/4/8 降低障碍难度，再继续训练更高难度地图（模型和观察维度保持不变）。
从 checkpoint 恢复时不恢复 replay buffer，重新采集 warmup，并从已记录 round_index 的下一张地图继续生成。控制版本和观察版本均匹配的 checkpoint 才能继续训练或验证；旧版 125/396 点 checkpoint 无法直接加载。

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --resume logs/open/latest.pt --log_dir logs/open
python scripts/validate.py --device cuda:0 --checkpoint logs/open/latest.pt --seed 1000003 --episodes 20 --port 8080
```

默认训练完全 headless，不开启任何网页服务器或渲染。validate / play 是独立验证进程，会占用额外 GPU 仿真资源。
正式训练默认收集前 300 步随机探索，前 300 迭代训练世界模型，再开启想象优化。
默认每完成 100 次迭代写入 latest.pt，保存三个网络及优化器状态。可用 `--ckpt_every 500` 改为每 500 次迭代保存（必须为正整数）；最后一次迭代始终保存。继续训练时按全局迭代次数计算保存周期，每次覆盖 latest.pt，不生成额外历史文件。训练目标不是复刻官方权重格式。
训练仅在整批并行 episode 全部结束、即将重建地图时打印一份汇总（固定地图模式则在整批重置时打印），checkpoint 保存不打印，首次构建也不打印。包含本轮和本次运行累计成功率、失败/超时、真实奖励、episode 长度、世界模型/Actor/Critic 的平均 loss、更新次数、replay 容量和采集速率。loss 按两次地图边界之间实际完成的优化更新统计（replay 可采样旧地图），没有更新的网络显示 N/A；未完成的最后一轮不打印。使用 Warp 警告级别日志，保留警告和错误。恢复运行时统计从本次启动重新累计。

## 4. Checkpoint 随机地图验证与远程网页

```bash
python scripts/validate.py --device cuda:0 --checkpoint logs/open/latest.pt --episodes 20 --seed 1000003 --host 0.0.0.0 --port 8080
```

远程浏览器访问 `http://<Thor IP>:8080`。每个验证 episode 均生成新地图，默认验证种子不同于训练基础种子。
验证仅加载 Actor，确定性执行，不加入探索噪声、不更新模型、不写训练 replay。
页面显示当前地形、目标、真实碰撞体、986 点 TGI 扫描（可开关，支持 --hide_scan / --scan_point_size）、地图随机种子、时间、实际履带速度、当前进度、最远进度、成功率，并支持暂停、跟随和跳过地图。手动跳过不计入成功率。
默认浏览器未连接时暂停仿真，无动态姿态上传；--run_without_client 可让验证继续执行。
默认每回合完成后自动生成下一地图，全部验证结束后保留最后画面，以 Ctrl+C 关闭；--exit_on_finish 可自动退出。
--episode_steps 和 --obstacles 默认为 checkpoint 中保存的训练设置（缺失时 3500 和 20），可以手动覆盖。
验证报告默认保存 logs/validation/results.json，包含每轮种子、结果、耗时、最终/最大进度、汇总成功率及失败原因。可通过 --output 指定路径。
--headless 可执行无网页的快速批量验证，不限实时速度。scripts/play.py 与 validate.py 是同一验证入口。

```bash
python scripts/validate.py --checkpoint logs/open/latest.pt --episodes 100 --seed 1000003 --headless --output logs/validation/batch.json
```

## 5. 环境参数（兼容通道模式）

- 通道设计净宽 1.00 m；圆弧半径 1.50 m；最大切向变化 90°。
- 每轮随机 5–8 个弯道；随机左右顺序、角度、直道长度和障碍物分布。中心线 X 方向单调，避免通道折返自交；不是任意方向的迷宫。
- 两侧墙高 1.00 m、厚 0.10 m，以约 12 cm 长的碰撞盒拼接。
- 直段净宽严格为 1 m；弯道使用有限碰撞盒逼近圆弧，局部有毫米级近似偏差。
- 通道两头开放，起点和目标位于端部内侧约 1.15 m，以容纳机器人身体。
- 默认 20 个随机长方体障碍，高度 0.05–0.20 m，随机宽度、长度及横向偏移。
  障碍物有间隔且不侵入起终点，部分偏置可绕过，较宽的障碍需要越障。
- 地形高度查询栅格：4 cm，仿真碰撞几何由同一组 box 生成，不以栅格替代实体墙。
- 目标：达到通道尾端；基于中心线弧长进度奖励、动作幅值与平滑惩罚。
  严重离开通道、停滞或超时终止；碰撞体触地不终止。墙碰撞本身不会立刻结束，允许纠正。
- 地形生成：tgi_snake/terrain.py。

## 6. 六电机定义

顺序与实机一致：

| Action | 类型 | 默认归一化 ±1 对应 |
|---|---|---|
| 0 | 前履带速度 | ±20 rad/s |
| 1 | front_joint1 角度 | ±π/2 rad（±90°） |
| 2 | front_joint2 角度 | ±π/2 rad（±90°） |
| 3 | back_joint1 角度 | ±π/2 rad（±90°） |
| 4 | back_joint2 角度 | ±π/2 rad（±90°） |
| 5 | 后履带速度 | ±20 rad/s |

控制周期固定 20 ms (50 Hz)，物理周期默认 1 ms (1000 Hz)。训练、验证、固定动作测试均支持 `--physics_hz`（必须是 50 的正整数倍，例如 500/1000/2000），控制周期内对应 10/20/40 个物理子步。验证默认读取 checkpoint 的频率；训练和固定测试默认 1000 Hz。修改频率会同步更新生成的 MJCF timestep、Newton 求解步长、控制器子步和接触力平均步数。降低频率可能影响接触/积分稳定性，不保证与默认物理一致。
四实体关节为位置 P → 速度 PI（位置 Kp=10，速度 Kp=15、Ki=10，限速 5 rad/s，力矩限幅 60 Nm）。积分贡献以 Nm 存储，并按剩余输出裕量执行抗积分饱和。
前后履带速度 P (Kp=20，最高 120 Nm，半径 0.075 m，等效惯量 0.08 kg·m²，阻尼 0.2 Nm·s/rad)，零目标速度失能、仅失能时有 0.5 Nm 库仑/静摩擦阻力。
控制参数集中在 tgi_snake/control.py，训练与测试共用。保留训练动作平滑，履带零目标立即失能。固定测试仍默认 6 rad/s；随机测试默认名义 6 rad/s。
当前四个实体关节在控制器及 MJCF 中均限制为 ±π/2 rad；物理求解器软约束仍可能有微小越界。履带电机及 PID 参数保持不变。采样仍为 986 点、1020 维输入，但控制版本与世界模型预测头已改变，旧 checkpoint 不兼容，需要重新训练。
多段履带每个接触面独立设置局部 +X surfacevel，滚动方向跟随弧段；接触反力加载到虚拟电机。
原始模型 4 个实体关节、2 个虚拟速度变量，并未添加虚构的物理转动轴。

最新 MJCF（四关节限位已更新）保存在 description/mjcf/snake_robot_tracks.xml；五个 STL 来自用户此前提供的项目。
运行时生成临时 scene.xml 添加 floor、墙和障碍，源文件不改动。
Newton 导入时移除源 XML 的 surfacevel 初始零值及 motor 节点，由控制器设置 GPU surfacevel 和 generalized torque。
显式地面接触对由 Newton 的 MJCF 导入器解析；是否与原 MuJoCo 接触参数完全一致依赖安装的 Newton 版本，应在实机容器验证。

## 7. 训练结构

- 38 维状态：位置、旋转矩阵、基座速度、4 关节角度及速度、2 履带速度、6 滤波动作、4 PI 积分力矩（除以 60 Nm 归一化）。
- 1020 维 actor 输入：29 维本体状态、986 维局部地形采样、5 维导航特征（目标局部 X/Y、目标方位 sin/cos、剩余时间比例）。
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

### 目标方向速度与到达后静止奖励（v7）

在原奖励基础上增加 `move_reward=0.75`（每秒）和 `settle_reward=1.0`（每秒），每步乘 0.02 秒。移动奖励仅在目标区外生效，鼓励以 0.15–1.20 m/s 的速度朝目标（旧通道模式朝路线前视点）行进，方向余弦以 0.5 为软阈值；实际使用平滑 sigmoid，不是硬速度限制。静止奖励仅在目标区内生效，通过机身线/角速度、四关节角速度以及两履带线速度的平方构造平滑指数奖励。已有前进进度、姿态、触地、打滑和其它代价保持不变。

到达目标不再立即结束 episode：开阔地图仍使用 0.5 m 的目标半径，进入后需持续 0.5 s（25 控制步）满足机身线速度 ≤ 0.10 m/s、角速度 ≤ 0.35 rad/s，每关节角速度 ≤ 0.35 rad/s、每履带线速度 ≤ 0.10 m/s，才发放原成功奖励并结束。离开目标区或超出任意阈值清零计时；有效静止确认期间不触发停滞失败。超时及越界逻辑保持不变。训练真实轨迹、replay 中的静止计时、想象 rollout 和验证共用此规则；test 继续运行用于查看诊断，不因到达或其它惩罚自动重置。旧 v6 checkpoint 的网络结构兼容，可继续训练适应新奖励，测试/验证继续保留 v6 已保存的停滞时间设置。

每轮地图打印 Motion：move_score 为目标区外的平均原始行进奖励分数，settle_score 为目标区内平均原始静止奖励分数（若未到达目标则打印 N/A），mean_speed_mps 为平均水平速度，goal_step_fraction 为目标区内步数比例。测试网页同步显示即时加权奖励及静止确认进度。

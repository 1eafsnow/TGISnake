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
测试使用训练同一 AME2 奖励函数。触地组（橙色）与净接触力超过 150 N 的外壳（红色）分别提示，同时触发时橙色优先；各项加权惩罚显示帧间峰值。显示目标最终朝向、位置/朝向/行进/静止奖励和连续触地计时；连续触地达到 --fall_seconds（默认 10 秒）时也自动重置。其它危险状态在测试中仅提示，训练及验证按实际终止规则执行。
TGI 扫描点复用 Actor 的 terrain_scan：前后履带各独立 29×17=493 点，覆盖各自中心 1.4×0.8 m，间隔 0.05 m，随履带平面朝向和关节姿态移动。共 986 点，每点使用地形高度相对于对应履带中心的高度差。
点颜色：青色（高度低于 2.5 cm）、黄色（2.5–25 cm）、红色（25 cm 及以上，通常为墙面）；显示高度比原始采样高 2 cm，以减少与碰撞表面重叠，仅影响可视化。
网页可勾选“显示 TGI 地形扫描”实时开关；命令行 --hide_scan 默认隐藏、--scan_point_size 0.025 调节点大小。
这不是物理激光雷达点云，而是当前策略实际读取的稀疏地形高度采样。未连接网页或关闭扫描显示时不进行扫描可视化查询及传输。
默认无浏览器连接时暂停测试仿真、没有动态姿态上传；用 --run_without_client 可以持续执行。
随机及固定动作均只是动力学/履带测试，遇到弯道或障碍可能停住，不代表已经具备规划能力。
无 checkpoint 时每 60 秒生成新随机地形并重置（--episode_seconds 可调整）；使用 checkpoint 时默认继承训练回合时长。添加 --fixed_map 时，每次重置保持同一地图。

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
验证默认继承 checkpoint 中保存的地图参数（可通过 --arena_size 24 --goal_min_distance 3 --goal_max_distance 10 --obstacles 20 覆盖）。目标距离奖励与成功判定仍使用真实距离；Actor 的目标局部坐标保留 5 m 范数限幅，远处仍保留方向。开放地形还为每张地图独立生成目标最终朝向，追加朝向和触地计时观测，因此 v7 及更早 checkpoint 不兼容，必须重新训练。

### 奖励与终止（ame2_goal_joint_neutral_v13）

以用户提供的 AME2 风格目标奖励为基础，增加地形自适应俯仰姿态与角速度惩罚、履带局部横滚角速度及自适应转向角度惩罚。所有权重乘以控制周期 DT=0.02 s；目标距离和指定最终朝向奖励分别只在回合最后 4 s、2 s 生效。0.5 m 目标半径内不立即结束，截止时在目标区内且没有危险状态即成功。没有原先的每步进度奖励、独立成功奖励、低重心、履带打滑、非履带碰撞专项及 20 秒停滞终止。

| 项目 | 权重 | 说明 |
|---|---:|---|
| 目标位置 | +100 | 最后 4 s，1/[4(1+0.25d²)] |
| 目标最终朝向 | +30 | 最后 2 s，目标附近的期望航向余弦奖励 |
| 行进 | +5 | 目标外鼓励朝目标以 0.15–1.20 m/s 行进；目标附近逐渐转为静止 |
| 静止 | +5 | 目标附近鼓励低速、低角速度、姿态直立 |
| 面向目标 | +2 | 目标外鼓励机身前方向目标 |
| 横向速度平方 | -0.5 | base 局部 Y 轴线速度 |
| 横滚角速度平方 | -0.1 | base 局部 X 轴角速度，降低翻滚 |
| 履带横滚角速度平方和 | -0.1 | 前后履带各自局部 X 轴角速度平方和；用 base 角速度与关节实际角度、角速度通过运动学推导 |
| 自适应转向角度 | -3.0 | front_joint2、back_joint2 的实际角度除以 π/2 后平方均值 + 0.5 × 原始归一化目标角度平方均值；朝向误差 10–60° 或局部高差 2.5–12 cm 时从100%平滑降至15% |
| 滤波动作变化平方和 | -0.1 | 全部六电机 |
| 机械功率 | -0.002 | 六电机估算的绝对力矩×角速度之和 |
| 四关节角速度平方和 | -0.002 | 关节稳定 |
| 俯仰中立姿态及角速度 | -4.0 | 两个俯仰角归一化平方均值 + 0.5 × 原始归一化目标角度平方均值 + 0.15 × 俯仰角速度归一化平方均值；随局部地形高差从100%平滑降低至6% |
| 接触冲击 | -2 | 仅五个 collision 外壳净接触力模长超过 150 N 的部分之和 / 100；所有 pad 接触均豁免 |
| 关节极限 | -100 | 实体关节角度绝对值超过 π/2 rad（90°）的部分平方和；软限位微小越界也计入 |
| 危险状态 | -500 | 越界、异常高度或持续碰撞体触地超时 |

当前版本新增网络归一化、世界模型增量输出和 Actor EMA。v9 及之前 checkpoint 不兼容，必须重新训练。四关节控制目标和机械限位仍是 ±90°，履带速度仍为 ±20 rad/s，零输出保持零速失能。

机械功率项使用现有 Newton 串级 PI 与履带速度 P 控制器的末步估算力矩，不使用参考 MuJoCo 脚本不同的控制增益。

翻倒仅由 Newton 实际 floor–collision 接触对判定（每 20 ms 分组子步平均力任意正值）。五个 collision 外壳分为机身/连杆、前履带和后履带三组；正常 base_link_pad、track_pad、障碍物及自碰撞不算翻倒。只要任一组持续触地 10 s（500 个控制步）才终止当前 episode，奖励 -500×DT=-10；任何一个控制步完全脱离地面立即清零计时，跨不同外壳的连续触地不中断计时。通过 --fall_seconds 修改阈值。参考的越界、base 世界 Z<-0.28 m 或离地 >1.7 m 仍是独立安全终止条件，不是翻倒角度判断；通道模式保留原中心线横向越界 0.7 m，开放地形使用边界内缩 1 m。

真实采集、replay 及想象 rollout 保存和更新连续触地计时以及剩余时间。真实判定用实际接触力，想象使用世界模型预测的分组三维 floor 力（监督损失 0.25 × MSE(预测/50, 真实/50)）。每张开放地图随机指定目标朝向；旧通道模式采用终点切向。观测增加目标朝向 sin/cos 和归一化连续触地计时，当前 1023 维输入，必须用新 checkpoint。成功仅检查截止时距离 <0.5 m，不硬性要求朝向或静止阈值；后两者由原奖励鼓励。

每轮日志输出连续触地超时次数、最长连续触地秒数、base/track_fall 曾经触地次数、成功率、位置/朝向/速度/静止得分、横滚及横向速度代价、机械功率和冲击等。未超过触地阈值的 episode 可恢复正常行驶并成功。

### 性能

合并严格直线段的投影计算（保留所有弯道原始弦段），复用想象 rollout 的观察，减少 replay 布尔索引同步，前后等段数履带控制批量计算，缓存每控制周期内可复用的张量视图和索引，Adam 使用 foreach。连续触地超时终止用于减少倒地后无效采集。默认仍使用物理 1 ms 子步和原求解迭代数。可选 `--fast_matmul` 允许学习与 FK 的 float32 矩阵乘法降低内部精度；默认关闭。实际 GPU 加速幅度需要在 Thor 实测。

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
从 checkpoint 恢复时不恢复 replay buffer，重新采集 warmup，并从已记录 round_index 的下一张地图继续生成。控制、观察和 learning_version 均匹配的 checkpoint 才能继续训练或验证；1020 维及更早版本 checkpoint 无法直接加载。

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --resume logs/open/latest.pt --log_dir logs/open
python scripts/validate.py --device cuda:0 --checkpoint logs/open/latest.pt --seed 1000003 --episodes 20 --port 8080
```

默认训练完全 headless，不开启任何网页服务器或渲染。validate / play 是独立验证进程，会占用额外 GPU 仿真资源。
正式训练默认收集前 300 步随机探索，前 300 迭代训练世界模型，再开启想象优化。
默认每完成 100 次迭代写入 latest.pt，保存三个网络及优化器状态。可用 `--ckpt_every 500` 改为每 500 次迭代保存（必须为正整数）；最后一次迭代始终保存。继续训练时按全局迭代次数计算保存周期，每次覆盖 latest.pt，不生成额外历史文件。训练目标不是复刻官方权重格式。
训练仅在整批并行 episode 全部结束时打印精简汇总：本轮/累计成功率、失败/超时、平均峰值进度、峰值有效推进距离、实际累计水平位移长度、终点剩余直线距离、真实每步/每回合平均 reward、平均速度、俯仰绝对角度和持续触地超时次数。不再打印各网络 loss 及详细代价列表。checkpoint 保存不打印，恢复后统计从本次启动重新累计。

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
- 目标：截止时到达通道尾端；使用相同 AME2 目标奖励，中心线进度用于日志。
  严重离开通道、持续触地超时、危险高度或回合截止终止。短时碰撞本身不会立刻结束。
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
当前四个实体关节在控制器及 MJCF 中均限制为 ±π/2 rad；物理求解器软约束仍可能有微小越界。履带电机及 PID 参数保持不变。采样仍为 986 点、1023 维输入；旧观测版本 checkpoint 不兼容，需要重新训练。
多段履带每个接触面独立设置局部 +X surfacevel，滚动方向跟随弧段；接触反力加载到虚拟电机。
原始模型 4 个实体关节、2 个虚拟速度变量，并未添加虚构的物理转动轴。

最新 MJCF（四关节限位已更新）保存在 description/mjcf/snake_robot_tracks.xml；五个 STL 来自用户此前提供的项目。
运行时生成临时 scene.xml 添加 floor、墙和障碍，源文件不改动。
Newton 导入时移除源 XML 的 surfacevel 初始零值及 motor 节点，由控制器设置 GPU surfacevel 和 generalized torque。
显式地面接触对由 Newton 的 MJCF 导入器解析；是否与原 MuJoCo 接触参数完全一致依赖安装的 Newton 版本，应在实机容器验证。

## 7. 训练结构

- 38 维状态：位置、旋转矩阵、基座速度、4 关节角度及速度、2 履带速度、6 滤波动作、4 PI 积分力矩（除以 60 Nm 归一化）。
- 1023 维 actor 输入：29 维本体状态、986 维局部地形采样、8 维导航特征（目标局部 X/Y、目标方位 sin/cos、剩余时间比例、期望朝向 sin/cos、连续触地时间比例）。
- 34 个机器人接触几何的世界坐标接触力作为 world model 监督标签。
- 世界模型结合地形与机器人可微 FK，联合预测接触力及状态转移；actor/critic 通过可微想象、多步折扣回报更新。
- 当前使用连续 8 步自回归模型监督，仍无动力学域随机化和完整官方 SGS，属于独立适配版。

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


## 稳定姿态训练升级（normalized_multistep_ema_v1）

- 四关节目标和物理上限维持 ±90°；履带零输出仍是零速度，不增加默认前进偏置。
- Actor 最终层权重乘 0.01、偏置置零；Actor/Critic 与世界模型输入使用在线运行均值方差。动力学输出使用归一化状态增量。
- 世界模型默认拟合 8 步连续真实序列，同一环境 lane、同一地图及回合内链接；不足 8 步的尾部用 mask 排除，不跨终止或覆盖的数据。默认每次更新 128 条序列、每迭代 2 次更新。可用 `--wm_window`、`--wm_batch`、`--wm_batches` 调节算力开销。
- Actor EMA 默认衰减 0.995，验证和 checkpoint 预览默认使用 EMA，`--raw_actor` 切换实时 Actor。
- 开阔地形训练初始面向目标允许误差 ±30°，模型预训练结束后随 10000 个训练迭代线性扩大至 ±180°，仅影响初始朝向，不改变地图、障碍和目标最终朝向。参数 `--heading_start_deg`、`--heading_curriculum_iters`、`--spawn_yaw_deg` 可配置；固定地图使用最终范围且不逐轮改变朝向。验证默认从完整 ±180° 测试，可用 `--spawn_yaw_deg 30` 单独验证容易场景。
- v11 的 `--pitch_posture 2.0`（v13 默认 4.0）惩罚两个俯仰关节偏离零位的平方，`--pitch_velocity_ratio 0.15` 同时惩罚俯仰转动速度（归一化上限 5 rad/s）。在平地权重为100%，局部高差 2.5–12 cm 时线性降低至6%，高差较大时角度项有效权重 0.12，接近 v10 的 0.1125。仍允许越障，不设置硬性姿态门控。所有其他 AME2 项、碰撞冲击规则和触地10秒终止保留。v10 的 normalized_multistep_ema_v1 checkpoint 可直接续训；验证默认使用 checkpoint 保存的奖励配置。
- 旧 learning_version 缺失的 checkpoint 无法直接加载；请使用新日志目录重新训练。多步模型训练比原先单步开销大，可先试 `--wm_batch 64` 或 `--wm_window 4`。

```bash
python scripts/train.py --device cuda:0 --num_envs 32 --iterations 30000 --log_dir logs/posture_v10
python scripts/validate.py --device cuda:0 --checkpoint logs/posture_v10/latest.pt --episodes 20 --port 8080
```


### v12 新增稳定性奖励参数

- `--track_roll_velocity 0.1`：前后履带各自局部纵轴角速度的平方和，保留 base 原有横滚惩罚。通过刚体运动学根据实际状态计算，不把履带电机转速当作横滚速度，不增加状态维数。
- v12 的 `--steering_posture 1.0`（v13 默认 3.0）：自适应转向中立姿态惩罚。平坦且朝向误差不超过 10° 时全权重，误差 10–60° 或附近地形高差 2.5–12 cm 时线性减弱，最大转弯/障碍需求时保留 15%。开放地图使用目标方向，通道使用前方 1.5 m 路径参考点，目标附近平滑切换为目标最终朝向。门控依据动作前状态并停止梯度；不限制转向动作本身。附近高差与俯仰奖励复用同一批采样。
- 两项均使用 DT 缩放，设权重为 0 可禁用。v11 checkpoint 可直接续训新 reward；验证或预览旧 checkpoint 时两项默认关闭，以保留原奖励。新 checkpoint 保存两项配置。
- 回合日志的 `track_roll_cost`、`steering_cost` 是未乘权重或 DT 的平均代价值。预览网页显示乘权重及 DT 后的峰值惩罚。


### v13 起步姿态收敛

- 默认 `--pitch_posture 4.0 --steering_posture 3.0 --joint_target_ratio 0.5`。保留俯仰/转向地形门控与原有俯仰速度成本，分别将两组实际角度成本加倍、增至三倍。
- 两组还分别增加原始 Actor 归一化角度目标（动作索引 1、3 为俯仰，2、4 为转向）的平方均值乘以 0.5；采用同组自适应权重。即使物理状态尚未转动或世界模型低估实际角度，Actor 也会直接收到惩罚梯度。履带动作不参与这项新惩罚。
- 不改变关节限位、初始朝向课程、默认零动作、控制器、网络维度或任务终止条件。v12 及兼容版本可继续训练；旧 checkpoint 验证保持原配置、目标角度附加项默认关闭。
- 验证网页同时显示实际角度和滤波后的目标角度，顺序为前俯仰、前转向、后俯仰、后转向。排查平地起步可用 `--obstacles 0 --spawn_yaw_deg 0`，与正常随机目标朝向验证分别对比。

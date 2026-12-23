# AHEOMTraffic　第三阶段

当前进度、E/F/G 启动方式和后续调参顺序见 [AHEOMTraffic 实验计划](traffic_v2.md)。本页以下参数对应原环境。

新环境在 [aheom_traffic.py](../env/aheom_traffic.py)，场景和交通参与者运动在 [traffic_scenes.py](../env/traffic_scenes.py)。下方另有原环境 [AHEOMCross](#aheomcross) 的说明。

每个环境一辆 ego，从西侧进入。东西方向每条车道宽 3.7 m，南北方向 3.3 m，均为双向两车道。四个角各用八段折线，路界按原多边形缩放系数评价。ego 保留 2.625 × 1.647 m 实车尺寸，最低速度为 0。停车后仍有速度跟踪误差，策略需要自己学习何时让行和起步。

图始终预留 8 个障碍物槽位。`--obs` 指定有效数量上限，范围为 0 至 8。无效槽位的节点特征置零、边指向填充节点，不计入安全代价和实际碰撞。节点特征共 13 维，包括六维状态、四维障碍物类型独热编码和三维节点类别。尺寸由类型查表，仍用于安全评价和渲染。第一阶段 15 维检查点无法直接加载，请新建训练目录。通信半径只控制图的可见性，AHEOM 距离筛选和真实碰撞检查分别计算。

| 场景 | 随机训练中的运动方式 | 固定样例的障碍物数（上限 8） |
| --- | --- | ---: |
| S1 正常通行 | 可包含同向前车、跟随 ego 的后车、对向车或转弯 | 0 |
| S2 横穿 | 行人或非机动车从南侧横穿，调整出发时刻 | 3 |
| S3 侧向切入 | 非机动车或机动车从右侧起步，沿 12 m 长的五次多项式曲线向车道中心靠拢，然后继续直行 | 2 |
| S4 无保护左转 | ego 从西向北左转，随机选择东、南、北入口之一的左转或直行车流 | 8 |
| S5 停车占道 | 保留停车占道，部分回合增加主动绕行的机动车或非机动车 | 4 |

每回合 S4 随机选择一股车流，按两条路径的最近位置安排首车到达时差（±1 s）。南北方向左转、北侧直行和对向直行产生交叉，南侧直行为同向汇入，东侧左转保留为无交叉的对照。机动车跟随前方同向目标调速，未引入多股车流协商。固定样例沿用原有场景生成方式。固定样例编号从 S1 开始，CSV 文件从 epi00 开始。

## 随机交通交互

[traffic_rules.py](../env/traffic_rules.py) 包含机动车跟驰、转弯车队间距计算和绕行规则。跟驰考虑投影后的车身边界、前车速度、1 s 车头时距和 1.5 m 停车间距。转弯车队额外使用轨迹弧长，避免只依靠直线判断漏掉弯道前车。纵向加速度限制为 −3 至 2 m/s²。S2 根据横穿者的加减速时间安排对向车流。S3 随机切入者和 ego 初始纵向坐标差为 12 m。

随机 S5 中，至少有两个有效槽位时，75% 的样本安排前方参与者绕过停靠车。其中非机动车占 45%。槽位 0 是停靠车，槽位 1 负责绕行，另有至多 3 辆对向车。其余 S5 仍由 ego 自己处理占道。绕行者根据两车宽度和 0.55 m 侧向余量计算偏移，横向空间不足时检查对向来车在预计返回前是否会进入绕行区。未获得间隙时停车等待，获得间隙后沿两段 10 m 五次曲线横移和回正。进入绕行后保持决定，未实现临时中止和多车协商。该逻辑只控制障碍物，训练时 ego 的动作完全由策略输出。

## 训练前查看交通交互

以下命令调用 `test.py` 的脚本预览模式，使用与训练相同的随机重置和环境步进，不加载检查点。画面中的蓝色 ego 由 [traffic_preview.py](../../scripts/traffic_preview.py) 控制，按参考轨迹行驶并在部分场景主动制动。S5 中 ego 停在停靠车后方，主要观察前车如何绕行。红框仍按真实的 ISSf-CBF 评价，视频不显示学习得到的 z 值。此模式的安全率不能用于评价策略。

```bash
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python test.py \
  --visible-devices 1 --traffic-preview --path logs/AHEOMTraffic/phase3/review \
  --scene-seeds 521 3 114 14 2 539 --obs 8 --max-step 360 --output-csv --dpi 80
```

| 随机种子 | 重点观察 |
| --- | --- |
| 521 | 机动车制动、等对向车驶过、绕行及回正 |
| 3 | 非机动车从本车道剩余空间通过 |
| 114 | ego 制动及再起步时，后车的速度变化 |
| 14 | 行人横穿与 ego 等待 |
| 2 | 机动车从路缘起步并切入 |
| 539 | 南侧左转来车与 ego 的交叉 |

用训练好的模型在同样的随机样本上复测时，去掉 `--traffic-preview`，把 `--path` 改为包含模型的运行目录并保留 `--scene-seeds`。每个种子独立复现初始状态。后续障碍车会对新的 ego 动作作出反应，轨迹可以不同。

### 如何判读红框

视频中每个激活车对的裕度为 `m = alpha - beta + (h_dot - epsilon * g_dot²) / lambda`。诊断 CSV 的 `g_dot` 列存的是输入通道梯度的范数。界面显示所有激活车对的最小裕度和对应对象。负裕度会触发红框，数值求解失败也会触发红框并显示 FAIL。训练代价对正值额外加 1 并截断，不能直接用代价的相反数还原原始裕度。

REAL 时间条和 Physical 一栏使用当前物理轮廓与道路边界单独判断。CLEAR 可以与负裕度同时出现。随机回归检查区分障碍物相互重叠与 ego 需要处理的冲突，未用红框筛除训练样本。脚本预览中的 S1 还包含从后方逼近的车。后车加速时，前向预测包络可能在实际车距增加时仍向 ego 扩展。

## 转向障碍物

障碍物状态为 `[x, y, heading_x, heading_y, speed, yaw_rate]`，位置取几何中心。横摆角速度单位为 rad/s，左正右负。ego 的最后一维仍是前轮转角。S4 左转车沿半径 21.75 m 的四分之一圆及其两条切线行驶，弧段角速度为 v/R，切点处曲率阶跃。S3 以横向偏移的一、二阶导数计算航向和曲率，乘实际速度得到横摆角速度。

论文式（13）至（17）中，取纵向扩展量 `Tp*v`，横向扩展量 `Tp*Lω*ω`。默认 `Tp=1.5 s`，`Lω=aheom_yaw_length_ratio × 障碍物全长`，系数暂取 0.5，两个方向的 tanh 斜率参数均为 2。新车对的历史接触点缓存为两个归一化坐标和有效标志，横向包络变化后重新映射。求解距离阈值在原基础上增加横向扩展量的绝对值。

按式（32）至（33），在障碍物坐标系内令 `(X,Y)` 为 ego 几何中心，`θ` 为 ego 与障碍物航向之差，`(gx,gy,gθ)` 为缩放系数对这三项的导数。障碍物运动贡献为 `χ = -v gx + ω (Y gx - X gy - gθ)`。每步按当前速度和角速度更新包络，名义导数对位姿求导，未加入纵向加速度和角加速度对应的包络变化项。侧向扩展表示运动趋势，不能视作整段未来轨迹的精确扫掠区域。

真实碰撞使用同尺寸小车、4 × 2 m 汽车、1.8 × 0.7 m 非机动车的矩形，以及半径 0.30 m 的行人圆盘。后两者是暂定尺寸。四类参与者的 AHEOM 都由外接四阶超椭圆构造，行人按圆盘的外包正方形确定初始半轴。CSV 每步 0.05 s，ego 位置指后轴中心，障碍物位置指几何中心。障碍物状态文件额外包含 `valid,kind,length,width`，空槽不生成状态文件。安全诊断保留 8 组列，未激活槽位的缩放值 0 为占位值。

在项目根目录运行以下检查。短训练命令的迭代编号从 0 到 1。

```bash
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m scripts.traffic_check
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m scripts.interaction_check
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m scripts.turn_check
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m scripts.aheom_smoke --traffic

CUDA_VISIBLE_DEVICES=1 python train.py --visible-devices 1 --disable-wandb \
  --env AHEOMTraffic --algo defmarl --num-agents 1 --obs 8 --comm-radius 60 \
  --reward-min -50 --max-step 128 --n-env-train-per-gpu 8 --n-env-eval-per-gpu 4 \
  --batch-size 1024 --rnn-step 16 --epoch_ppo 1 --gnn-layers 2 --Vh-gnn-layers 2 \
  --iters 1 --eval-interval 1 --full-eval-interval 1 --save-interval 1
```

手动启动一万轮测试可在仓库根目录运行 `bash scripts/train_traffic.sh --use-proxy`。默认使用 GPU1，保留此前学习率、熵系数和 PPO 裁剪系数调度，W&B 项目名为 `AHEOMTraffic_test`。无需代理时省略 `--use-proxy`，离线本地运行可加 `--disable-wandb`。

将 `RUN` 设为本次生成的、包含 `config.yaml` 的运行目录。随机测试可通过 `--seed` 复现。

```bash
CUDA_VISIBLE_DEVICES=1 python test.py --visible-devices 1 --path "$RUN" \
  --epi 10 --seed 24 --max-step 512 --output-csv
```

# AHEOMCross

在项目根目录的 `ttc_efrl` 环境中使用 `--env AHEOMCross --algo defmarl --obs 2`。新训练和训练期间的评估默认在每个路口拐角使用八段折线。场景、随机与固定场景混合比例、两个预瞄相关目标、动作滤波和奖励沿用 WestEnter Preview。当前场景始终生成一辆静态车和一辆固定航向的动态车。自车之间的代价通道沿用原来的固定值 -3。

训练启动时会打印 `AHEOMCross train/eval: 8 segments per corner`，并把实际段数记入运行目录的 `config.yaml`。续训和测试默认读取该值。缺少 `corner_segments` 的旧 AHEOMCross 配置按一条斜边处理。训练和测试都支持显式指定 `--corner-segments 1` 或 `--corner-segments 8`。切换几何开展新实验时请使用新的运行目录，避免混用不同几何的检查点。

## 验证

```bash
python -m scripts.aheom_check
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m scripts.aheom_smoke
```

第一条命令用独立的三变量 SLSQP 参考解和中心差分检查缩放及梯度，也覆盖下界、备用搜索、历史映射和环境代价。第二条直接执行两轮 DEF-MARL 采样和更新，检查策略、Vl、Vh 参数变化、梯度异常标志和正负障碍物代价。按实际设备选择 GPU 编号。

小规模验证训练入口可用以下命令。现有 Trainer 从第 0 轮开始，包含末轮，`--iters 1` 会执行两轮更新。

```bash
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python train.py \
  --env AHEOMCross --algo defmarl -n 4 --obs 2 --max-step 128 \
  --n-env-train-per-gpu 8 --n-env-eval-per-gpu 2 --batch-size 1024 \
  --rnn-step 16 --epoch_ppo 1 --iters 1 --debug --disable-wandb
```

正式实验可沿用已有 WestEnter 训练参数，替换环境名，移除短测用的 `--debug` 和轮次限制并显式指定目标轮次。训练入口默认会使用 W&B，离线本地训练可保留 `--disable-wandb`。新实验不指定旧的 `--path`。

## 测试与视频

下面的示例用八段拐角测试原单斜边模型。去掉 `--corner-segments 8` 即可按该模型的原训练几何回放。需要系统提供带 libx264 的 FFmpeg。

```bash
python test.py --path logs/AHEOMCross/defmarl/seed20261216_1216100415 \
  --from-iter 10000 --epi 1 --seed 1234 --max-step 512 --corner-segments 8
```

视频位于检查点目录下的 `videos/10000/`，默认 1600 × 900，按环境步长 0.05 s 输出 20 fps。可以用 `--dpi 150` 放大，用 `--deterministic-scene` 测试四个固定场景。关闭视频用 `--no-video`。

- 八段模式在原有两个端点间对四分之一椭圆等角取样，八条弦加两条直路边界共十个半平面。画面、道路代价、物理越界和安全率同步切换，参考轨迹和策略不变。八段会收窄可行驶区域，`--log` 单独写入 `test_log_arc8.csv`。
- 总览左下有 10 m 比例尺，随车辆范围变化。右侧每辆车都有独立的 17 m 宽视图。两侧的紫色线（Reference）显示本回合生成的参考轨迹，浅蓝色线（Trail）记录最近 3 秒车身中心的实际轨迹。白点和绿色点分别表示跟踪和预瞄目标。青色轮廓为自车单位缩放的四次超椭圆，橙色轮廓为障碍物随速度变化的预测包络，黑色细框对应真实矩形。
- 车身填色来自 `rollout.zs`，蓝到红对应 `[-reward_max, -reward_min]`。DEF-MARL 测试时将各车候选 z 的最大值广播给所有车，同帧同色是正常的。可用 `-z min` 或 `-z max` 测试固定的策略输入。
- 红色预警框沿车身矩形内侧绘制，触发条件为本帧 `costs[..., 1] > 0`。CBF 数字使用同一状态、动作与接触缓存复算，显示激活障碍物中最小的有符号裕度（式 (36) 残差除以 λ，非负表示满足该瞬时约束）。车辆已重叠但正在分离时，裕度也可能为正，实际碰撞请看 Physical。Static 和 Dynamic 标明对应障碍物。FAR 表示全部超出距离门限，FAIL 表示求解失败。
- Road α 为道路缩放系数，低于训练阈值时标为橙色。Physical 根据测试脚本的 `costs_real >= 1e-6` 判定，HIT 为与障碍车重叠，OFF 为越界，CLEAR 为两者都未发生。顶部 CBF 和 REAL 色条标记任意一辆车出现相应事件的时间段，白线为当前帧。

## 模型与参数

- 环境在 `defmarl/env/aheom_cross.py`。只在新环境的 `PARAMS` 中配置 `aheom_*` 参数。旧环境的 gamma 和动态 epsilon 不参与新代价。
- 自车和障碍车都采用等比例外接四次超椭圆。给定真实车长 L 和车宽 W，名义半轴为 `(a,b) = 2^(1/4) × (L/2,W/2)`。四角各自满足 `(x/a)^4 + (y/b)^4 = 1`。求解器、诊断和视频共用 `env.aheom_shape`。回放旧模型时也按当前外接几何重新评价，旧视频里的障碍物裕度可能不同。
- `geometry.py` 使用障碍车坐标系。障碍车在外接半轴基础上按式 (17) 平滑增加纵向预测量，保持 `Tp × v` 原值，默认预测 1.5 s、平滑系数 2。当前障碍车横摆率为零，横向半轴固定。改变场景动力学时须同步扩展横向包络、历史映射和障碍车旋转导数。
- `seeds.py` 比较几何候选和历史接触点。图的环境状态保留每对车辆的归一化纵坐标、局部横坐标和有效标志。缓存不进入节点特征，重置、未激活、下界和失败时清零。
- `solver.solve` 接收末维为 5 的相对几何状态，返回显式位姿梯度和求解状态。需要 JAX 一阶自动微分时调用 `solver.pose_scale(pose, extension)`，其中 pose 为相对中心位置和相对航向角，extension 为预测时间乘障碍车速度。速度在位姿微分中保持不变。
- 接触分支对式 (26) 消去缩放量，正则系数为 1e-6。中心进入包络或缩放达到 1e-3 下界时，返回下界和零梯度。正常分支用三维 KKT 和式 (30) 的伴随形式计算缩放量的一阶导数。实际返回缩放量，不含正则项。
- 障碍物通道按式 (36) 对各车的负残差除以 λ 后取最大值。默认 β=1.05、λ=1.5、ε=0.02。自车位置由后轴换算到几何中心，航向导数包含该偏置。道路通道仅使用原多边形的 `alpha_thresh - alpha`。正代价加 1 后截断到 [-3,3]。物理指标 `cost_real` 和 `unsafe_mask` 直接使用矩形车身和路口多边形，不依赖预测包络。
- 默认距离掩码为 `20 + 3*abs(v_obstacle)` 米，范围外训练代价为 -3。该阈值是当前参数的经验选择，调整鲁棒项、车辆速度范围、尺寸或预测时间后应重新对照 `aheom_gate=False`。掩码保持静态批次形状，仍有部分并行运算。图的通信半径独立配置。

## 数值诊断

`env.step(graph, action, get_eval_info=True)` 返回值最后一项中的 `info["aheom"]` 给出各车对的 `active, floor, warm, extra, fallback, failed, residual, tangent_step`。未激活和失败时的 alpha=0 为诊断占位值。兼容原 CSV 的 `get_safety_diagnostics` 将障碍物 g_dot 记为两个输入通道的范数，道路导数字段填零。

先迭代 6 次。残差大于 1e-5、切向估计修正量大于 1e-4 m 或曲率检查失败时，最多再迭代 6 次。仍不合格则沿包络独立搜索 32 个方向，二分切向驻点并做 3 次修正。极近距离下浮点减法易丢失有效位，备用分支只在边界误差不超过 1e-6 时允许对小于 0.1 的缩放使用 1e-4 驻点残差和 1e-5 m 切向阈值。仍失败则该车对训练代价取 +3，同时失效历史缓存。数值检查不构成全局最优性或闭环安全性证明。

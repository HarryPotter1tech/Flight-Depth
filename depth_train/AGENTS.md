# AGENTS.md

本项目的代码风格遵循 C++ 面向对象思想。

## 总体原则

- 除了纯数据结构/结构体（只承载字段的小对象），功能逻辑一律收敛为类的方法，不要把成组逻辑散落成顶层自由函数。
- 高层类负责调度，低层方法负责具体处理，保持清晰的上下层级。例如：
  - `Dataloader` 是高层数据加载调度类。
  - batch 处理/拼接位于 `Dataloader` 下层，作为其成员方法被调用。
  - 单条数据的 h5 读取、增强、Tensor 转换由 `Dataloader` 内部方法组织。
- `main.py` 只保留程序入口和公共调度函数（配置加载、文件列表、命令分发），不放训练/评估实现。
- 公共函数放 `main.py` 或入口层；业务方法归属对应类。
- 公共函数采用数据注入接口：外部只传入原始数据/状态，格式判断、计算和输出逻辑收敛在函数内部，不与调用类耦合。
- 调用方只注入原始数据，不预先做 `len(...)`、`.item()`、单位换算、累计平均、耗时统计等转换；这些处理统一在公共函数内部完成。
- 训练循环内的进度、epoch 指标、保存状态等打印输出统一收敛到公共函数（如 `main.py` 的 `progress`），业务类只调用并注入原始数据，不自行拼装输出。

## 模块职责

- `main.py`：入口、配置读取、文件列表扫描 `filelist`、公共输出函数 `formattime`/`progress`、训练/评估命令分发；文件列表由 `main` 传给 `Train`/`Evaluate`。
- `dataloader.py`：数据加载类 `Dataloader`，包括文件列表、h5 读取、单条数据处理、batch 处理、多进程 DataLoader 组装和全量 Tensor 加载。
- `train.py`：`Train` 类，负责模型、优化器、训练增强 `dataenhance`、训练循环、验证和 checkpoint 保存。
- `evaluate.py`：`Evaluate` 类，负责评估指标计算和 checkpoint 评估。
- `model_fastdepth.py`：`DepthModel` 模型结构。

## 归属规则

- 训练专属逻辑归 `Train` 类，例如数据增强。
- 如果某段逻辑不被 `Dataloader` 直接调用且属于训练阶段，应从 `dataloader.py` 移出到 `Train`。
- 评估逻辑归 `Evaluate` 类。
- 只有被 `Dataloader` 调度使用的数据读取/转换逻辑才留在 `Dataloader` 内部。
- 不要把训练循环写回 `main.py`，也不要让 `main.py` 承担数据或模型逻辑。

## 命名风格

- 命名要短、语义清晰，采用模块/加载器式名词风格。
- 尽量少用下划线，复合词优先连写：
  - `dataloader`
  - `dataenhance`
  - `rgbnormalizer`
  - `h5filelist`
  - `h5loader`
  - `tensorloader`
  - `itemloader`
  - `batchdataprocessor`
  - `alltensors`
- 数据单位统一使用 `data`，不使用 `sample`。
- 类名使用大驼峰：`Dataloader`、`Train`、`Evaluate`、`DepthModel`。
- 外部已有 API 的字段名/参数名（如 YAML 中的 `batch_size`、`num_workers`、`max_depth`，以及 PyTorch DataLoader 的 kwargs）保持原样。

## 类与方法风格

- 一个类只保留一个真正的 `__init__`，初始化逻辑集中在 `__init__`。
- 数据结构和字段初始化可拆成 `__init__` 调用的成员方法。
- 纯工具逻辑可写成 `@staticmethod` 成员方法。
- 只有当静态方法被所属类内部使用时，才留在该类；没有被该类调用、仅供训练/评估流程使用的方法归 `Train` 类。
- 使用明确的参数和返回值类型标注，保持函数短小、职责单一。
- 类型标注保持简单，优先使用内置类型、`Any` 和已有类；不为标注额外引入 `TypedDict`、`Sized`、`TYPE_CHECKING`、`from __future__ import annotations` 等复杂封装。
- `progress` 负责训练进度相关的全部逻辑：从注入的 loader 取总步数、从注入的 loss 取数值、按 `max_depth` 换算、累计平均、判断打印间隔、计时、计算速度/ETA/百分比、格式化并打印。
- `progress` 的调用方只注入原始数据（loader、loss、`max_depth`、metrics、`saved_best`），不传 `steps_per_epoch`、`loss.item()`、已换算/已平均的 loss 或时间。
- 进度状态用简单的模块级 `progressstate` 字典保存，不在业务类中保存步数、损失累计或计时字段。
- 避免无意义的中间类和过度抽象；优先选择简单直接的类方法实现。
- 注释只用于解释非显而易见的约束或原因，不写无信息量的解释。

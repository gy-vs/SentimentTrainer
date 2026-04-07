# PyTorch 文本情感分类训练平台

基于 PyTorch 的文本情感分类模型训练平台，提供 Web 界面进行数据管理、模型训练、过程监控和在线预测。

## 1. How to Run

```bash
docker compose up --build -d
```

> 首次构建约需 2-3 分钟，后续启动约 10 秒

## 2. Services

| 服务 | 地址 | 说明 |
|------|------|------|
| Admin UI | http://localhost:8081 | 训练平台管理界面 |
| Backend API | http://localhost:8000 | FastAPI 后端服务 |
| API Docs | http://localhost:8000/docs | Swagger API 文档 |
| TensorBoard | http://localhost:6006 | 训练日志可视化 |

## 3. 测试账号

本项目无需登录认证，直接访问即可使用。

**快速体验**:
1. 访问 http://localhost:8081
2. 点击「数据集」→「加载示例数据集」
3. 点击「训练」→ 选择数据集和模型 → 开始训练
4. 训练完成后，点击「预测」→ 输入文本测试

---

## 项目简介

### 核心功能

| 模块 | 功能 |
|------|------|
| 数据管理 | 内置示例数据集 (IMDb/中文情感)，支持 CSV/JSON 上传 |
| 模型架构 | FastText (Baseline)、TextCNN (Baseline)、BERT (SOTA) |
| 训练监控 | 实时进度、Loss/Accuracy 曲线、TensorBoard 集成 |
| 模型管理 | 模型列表、设置默认、下载权重 |
| 在线预测 | 文本输入、情感分类、置信度展示 |

### 技术栈

| 层级 | 技术 |
|------|------|
| 前端 | React 18 + TypeScript + Vite + Tailwind CSS + Shadcn/UI + Recharts |
| 后端 | FastAPI + Python 3.11 + PyTorch 2.2 (CPU) |
| NLP | HuggingFace Transformers + Jieba 分词 |
| 可视化 | TensorBoard + Recharts |
| 数据库 | SQLite + SQLAlchemy (异步) |
| 容器化 | Docker + Docker Compose (多阶段构建) |

### 项目结构

```
label-01937/
├── .alkaid-sop              # SOP 激活标识
├── docker-compose.yml       # Docker 编排配置
├── README.md
├── docs/                    # 文档
│   ├── Requirements.md      # 需求文档
│   ├── Roadmap.md           # 开发路线图
│   ├── DesignSpec.md        # 设计规范
│   ├── AuditReport.md       # 审计报告
│   └── SelfTestReport.md    # 自测报告
├── backend/                 # FastAPI 后端
│   ├── Dockerfile           # 多阶段构建
│   ├── requirements.txt     # Python 依赖
│   └── app/
│       ├── main.py          # 应用入口
│       ├── api/             # API 路由 (4 files)
│       ├── models/          # ORM 模型 (3 files)
│       ├── services/        # 业务逻辑 (3 files)
│       ├── schemas/         # Pydantic 模式 (2 files)
│       ├── ml/              # 机器学习模块 (7 files)
│       │   ├── base.py      # 模型基类
│       │   ├── fasttext.py  # FastText 实现
│       │   ├── textcnn.py   # TextCNN 实现
│       │   ├── bert.py      # BERT 实现
│       │   ├── trainer.py   # 训练器
│       │   ├── vocab.py     # 词汇表
│       │   └── data_loader.py
│       └── core/            # 核心配置
└── frontend-admin/          # React 前端
    ├── Dockerfile           # Nginx 静态服务
    ├── nginx.conf           # 反向代理配置
    ├── package.json
    └── src/
        ├── components/      # UI 组件
        │   ├── ui/          # Shadcn 组件 (8 files)
        │   └── layout/      # 布局组件 (3 files)
        ├── pages/           # 页面组件 (5 files)
        │   ├── DatasetsPage.tsx
        │   ├── TrainingPage.tsx
        │   ├── MonitorPage.tsx
        │   ├── ModelsPage.tsx
        │   └── PredictPage.tsx
        └── lib/             # 工具函数
```

## 使用指南

### 1. 数据集管理

- 点击「加载示例数据集」快速体验 (内置 IMDb 英文 + 中文情感数据)
- 上传自定义数据集，支持 CSV/JSON 格式
- 格式要求: 必须包含 `text` 和 `label` 列

### 2. 模型训练

1. 选择数据集
2. 选择模型类型 (FastText/TextCNN/BERT)
3. 配置超参数 (Epochs、Batch Size、学习率)
4. 点击「开始训练」

### 3. 训练监控

- 实时查看训练进度百分比
- Loss/Accuracy 曲线动态更新
- 训练完成自动保存模型

### 4. 在线预测

- 从模型仓库选择已训练模型
- 输入文本进行情感分析
- 查看预测结果和各类别置信度

## 开发文档

| 文档 | 说明 |
|------|------|
| [Requirements.md](./docs/Requirements.md) | 功能需求与非功能需求 |
| [Roadmap.md](./docs/Roadmap.md) | 开发阶段与任务清单 |
| [DesignSpec.md](./docs/DesignSpec.md) | UI/UX 设计规范 |
| [AuditReport.md](./docs/AuditReport.md) | 第三方审计报告 |
| [SelfTestReport.md](./docs/SelfTestReport.md) | 自测验收报告 |

## 冲突解决日志

| 冲突点 | AI 分析 | 用户决策 |
|--------|---------|----------|
| 暂无冲突 | - | - |

## 5. ⚠️ Deviations

| 偏差项 | Requirements 定义 | 实际实现 | 原因 |
|--------|------------------|---------|------|
| 混淆矩阵 | P1 优先级 | 未实现 | P1 为可选功能，核心 P0 已全部完成 |

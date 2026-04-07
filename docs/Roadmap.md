# Roadmap.md - PyTorch 文本情感分类训练平台

> **Version**: 1.0  
> **Created**: 2026-02-08  
> **Status**: ✅ 已完成

---

## 开发阶段总览

| 阶段 | 名称 | 预计任务数 | 状态 |
|------|------|-----------|------|
| P0 | 基础设施 | 4 | ✅ 已完成 |
| P1 | 后端核心 | 6 | ✅ 已完成 |
| P2 | 前端界面 | 5 | ✅ 已完成 |
| P3 | 集成联调 | 3 | ✅ 已完成 |
| P4 | 部署交付 | 4 | ✅ 已完成 |

---

## Phase 0: 基础设施 ✅

### P0-1: 项目结构初始化 ✅
- [x] 创建目录结构 (backend, frontend-admin)
- [x] 初始化 Git 仓库
- [x] 生成 .gitignore
- [x] 创建 docker-compose.yml 骨架

### P0-2: 后端项目初始化 ✅
- [x] FastAPI 项目结构
- [x] 依赖管理 (requirements.txt)
- [x] Dockerfile 配置

### P0-3: 前端项目初始化 ✅
- [x] React + TypeScript + Vite 项目
- [x] Tailwind CSS + Shadcn/UI 配置
- [x] Dockerfile 配置

### P0-4: 数据库设计 ✅
- [x] SQLite Schema 设计
- [x] SQLAlchemy 模型定义

---

## Phase 1: 后端核心 ✅

### P1-1: 数据集管理 API ✅
- [x] 内置数据集加载 (IMDb 子集)
- [x] 文件上传接口 (CSV/JSON)
- [x] 数据预览接口
- [x] 数据预处理管道

### P1-2: 模型架构实现 ✅
- [x] FastText 模型类
- [x] TextCNN 模型类
- [x] BERT 模型类 (HuggingFace)
- [x] 统一模型接口抽象

### P1-3: 训练引擎 ✅
- [x] 训练任务管理器 (异步)
- [x] 训练循环实现
- [x] 检查点保存机制
- [x] 训练中断/恢复

### P1-4: 日志与监控 ✅
- [x] TensorBoard 集成
- [x] CSV Log 记录器
- [x] 训练进度 API

### P1-5: 模型评估 ✅
- [x] 测试集评估 API
- [x] 指标计算 (Acc/P/R/F1)
- [x] 模型保存

### P1-6: 在线预测 ✅
- [x] 模型加载服务
- [x] 预测推理接口
- [x] 置信度计算

---

## Phase 2: 前端界面 ✅

### P2-1: 布局与导航 ✅
- [x] Dashboard 布局框架
- [x] 侧边栏导航
- [x] 主题切换 (深色/浅色)

### P2-2: 数据集管理页 ✅
- [x] 数据集列表
- [x] 上传组件
- [x] 数据预览表格
- [x] 类别分布展示

### P2-3: 训练配置页 ✅
- [x] 模型选择卡片
- [x] 参数配置表单
- [x] 训练启动按钮

### P2-4: 训练监控页 ✅
- [x] 实时进度条
- [x] Loss/Accuracy 曲线 (Recharts)
- [x] 训练控制 (停止)

### P2-5: 模型仓库 & 预测页 ✅
- [x] 模型列表卡片
- [x] 文本预测输入框
- [x] 预测结果展示

---

## Phase 3: 集成联调 ✅

### P3-1: 前后端联调 ✅
- [x] API 接口对接
- [x] 错误处理统一

### P3-2: 端到端测试 ✅
- [x] 冒烟测试流程设计
- [x] TensorBoard 配置

---

## Phase 4: 部署交付 ✅

### P4-1: Docker 优化 ✅
- [x] 多阶段构建
- [x] ARM64/AMD64 兼容基础镜像

### P4-2: 文档与报告 ✅
- [x] README.md 完善
- [x] SelfTestReport.md
- [x] AuditReport.md
- [x] 启动验证

---

## 技术架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    Docker Compose                           │
├─────────────────┬─────────────────┬─────────────────────────┤
│  frontend-admin │    backend      │     tensorboard         │
│  (React+Vite)   │   (FastAPI)     │    (TensorBoard)        │
│  :8081          │   :8000         │    :6006                │
├─────────────────┴─────────────────┴─────────────────────────┤
│                      Volumes                                 │
│  ./data (数据集) │ ./models (模型) │ ./logs (TensorBoard)   │
└─────────────────────────────────────────────────────────────┘
```

---

## 目录结构

```
label-01937/
├── .alkaid-sop
├── .gitignore
├── docker-compose.yml
├── README.md
├── docs/
│   ├── Requirements.md
│   ├── Roadmap.md
│   └── DesignSpec.md
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   ├── models/
│   │   ├── services/
│   │   ├── schemas/
│   │   ├── ml/
│   │   └── core/
│   ├── data/
│   └── logs/
└── frontend-admin/
    ├── Dockerfile
    ├── package.json
    ├── vite.config.ts
    ├── tailwind.config.js
    └── src/
        ├── components/
        ├── pages/
        ├── hooks/
        └── lib/
```

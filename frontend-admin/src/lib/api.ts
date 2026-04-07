import axios from 'axios'

// API 基础配置
const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// ==================== 类型定义 ====================

// 数据集统计信息
export interface DatasetStats {
  total_samples: number
  num_classes: number
  labels: string[]
  label_distribution: Record<string, number>
}

// 数据集
export interface Dataset {
  id: number
  name: string
  description: string | null
  source: 'builtin' | 'upload'
  file_path: string
  file_format: 'csv' | 'json'
  file_size: number
  text_column: string
  label_column: string
  stats: DatasetStats
  created_at: string
}

// 数据集列表响应
export interface DatasetListResponse {
  items: Dataset[]
  total: number
  page: number
  page_size: number
}

// 超参数
export interface HyperParameters {
  epochs: number
  batch_size: number
  learning_rate: number
  optimizer: string
  max_length: number
  embedding_dim: number
  num_filters: number
  filter_sizes: number[]
  dropout: number
  train_ratio: number
  val_ratio: number
}

// 训练历史记录项
export interface TrainingHistoryItem {
  epoch: number
  train_loss: number
  train_accuracy: number
  val_loss: number
  val_accuracy: number
}

// 训练任务
export interface TrainingJob {
  id: number
  dataset_id: number
  model_type: string
  model_name: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  hyperparameters: HyperParameters
  current_epoch: number
  total_epochs: number
  current_step: number
  total_steps: number
  train_loss: number | null
  train_accuracy: number | null
  val_loss: number | null
  val_accuracy: number | null
  training_history: TrainingHistoryItem[] | null
  error_message: string | null
  log_dir: string | null
  created_at: string
  started_at: string | null
  completed_at: string | null
}

// 创建训练任务请求
export interface CreateTrainingRequest {
  dataset_id: number
  model_type: string
  model_name: string
  hyperparameters?: Partial<HyperParameters>
}

// 已训练模型
export interface TrainedModel {
  id: number
  job_id: number
  name: string
  description: string | null
  model_type: string
  model_path: string
  vocab_path: string | null
  config_path: string | null
  file_size: number
  num_classes: number
  labels: string[]
  test_accuracy: number | null
  test_precision: number | null
  test_recall: number | null
  test_f1: number | null
  is_default: boolean
  created_at: string
}

// 预测结果
export interface PredictionResult {
  text: string
  prediction: {
    label: string
    confidence: number
    probabilities: Record<string, number>
  }
  model_id: number
  model_name: string
  model_type: string
}

// ==================== API 方法 ====================

// 数据集 API
export const datasetApi = {
  // 获取数据集列表
  list: (page = 1, pageSize = 10) => {
    return api.get<DatasetListResponse>('/datasets', {
      params: { page, page_size: pageSize },
    })
  },

  // 获取单个数据集
  get: (id: number) => {
    return api.get<Dataset>(`/datasets/${id}`)
  },

  // 上传数据集
  upload: (formData: FormData) => {
    return api.post<Dataset>('/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
  },

  // 获取/创建内置数据集
  getBuiltin: () => {
    return api.get<Dataset>('/datasets/builtin')
  },

  // 删除数据集
  delete: (id: number) => {
    return api.delete(`/datasets/${id}`)
  },

  // 预览数据集
  preview: (id: number, limit = 10) => {
    return api.get(`/datasets/${id}/preview`, {
      params: { limit },
    })
  },
}

// 训练 API
export const trainingApi = {
  // 获取训练任务列表
  list: () => {
    return api.get<TrainingJob[]>('/training')
  },

  // 获取单个训练任务
  get: (id: number) => {
    return api.get<TrainingJob>(`/training/${id}`)
  },

  // 创建训练任务
  create: (data: CreateTrainingRequest) => {
    return api.post<TrainingJob>('/training', data)
  },

  // 停止训练任务
  stop: (id: number) => {
    return api.post(`/training/${id}/stop`)
  },
}

// 模型 API
export const modelApi = {
  // 获取模型列表
  list: () => {
    return api.get<TrainedModel[]>('/models')
  },

  // 获取单个模型
  get: (id: number) => {
    return api.get<TrainedModel>(`/models/${id}`)
  },

  // 设置默认模型
  setDefault: (id: number) => {
    return api.post(`/models/${id}/set-default`)
  },

  // 删除模型
  delete: (id: number) => {
    return api.delete(`/models/${id}`)
  },
}

// 预测 API
export const predictionApi = {
  // 单条预测
  predict: (text: string, modelId?: number) => {
    return api.post<PredictionResult>('/prediction', {
      text,
      model_id: modelId,
    })
  },

  // 批量预测
  predictBatch: (texts: string[], modelId?: number) => {
    return api.post<{ results: PredictionResult[]; total: number }>('/prediction/batch', {
      texts,
      model_id: modelId,
    })
  },
}

export default api

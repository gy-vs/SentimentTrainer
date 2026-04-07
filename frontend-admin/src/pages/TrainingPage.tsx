import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Play, Zap, Brain } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { datasetApi, trainingApi, type Dataset, type HyperParameters } from '@/lib/api'

const MODEL_TYPES = [
  { value: 'fasttext', label: 'FastText', description: '轻量快速，适合 CPU 环境' },
  { value: 'textcnn', label: 'TextCNN', description: '经典 CNN 文本分类' },
  { value: 'bert', label: 'BERT', description: '高准确率 SOTA，需要 GPU' },
]

const DEFAULT_PARAMS: HyperParameters = {
  epochs: 10,
  batch_size: 32,
  learning_rate: 0.001,
  optimizer: 'adam',
  max_length: 128,
  embedding_dim: 128,
  num_filters: 100,
  filter_sizes: [2, 3, 4],
  dropout: 0.5,
  train_ratio: 0.8,
  val_ratio: 0.1,
}

export function TrainingPage() {
  const navigate = useNavigate()
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  
  const [form, setForm] = useState({
    datasetId: '',
    modelType: 'textcnn',
    modelName: '',
    params: { ...DEFAULT_PARAMS },
  })

  useEffect(() => {
    const fetchDatasets = async () => {
      try {
        const response = await datasetApi.list()
        setDatasets(response.data.items)
      } catch (error) {
        console.error('获取数据集失败:', error)
      } finally {
        setLoading(false)
      }
    }
    fetchDatasets()
  }, [])

  const handleSubmit = async () => {
    if (!form.datasetId || !form.modelName) {
      alert('请填写完整信息')
      return
    }

    try {
      setSubmitting(true)
      const response = await trainingApi.create({
        dataset_id: parseInt(form.datasetId),
        model_type: form.modelType,
        model_name: form.modelName,
        hyperparameters: form.params,
      })
      
      // 跳转到监控页面
      navigate(`/monitor?job=${response.data.id}`)
    } catch (error) {
      console.error('创建任务失败:', error)
      alert('创建训练任务失败')
    } finally {
      setSubmitting(false)
    }
  }

  const updateParam = (key: keyof HyperParameters, value: number | string) => {
    setForm(prev => ({
      ...prev,
      params: { ...prev.params, [key]: value },
    }))
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold">模型训练</h2>
        <p className="text-muted-foreground">配置并启动情感分类模型训练</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left: Config */}
        <div className="lg:col-span-2 space-y-6">
          {/* Dataset Selection */}
          <Card>
            <CardHeader>
              <CardTitle>选择数据集</CardTitle>
              <CardDescription>选择用于训练的数据集</CardDescription>
            </CardHeader>
            <CardContent>
              {loading ? (
                <p className="text-muted-foreground">加载中...</p>
              ) : datasets.length === 0 ? (
                <p className="text-muted-foreground">暂无可用数据集，请先上传</p>
              ) : (
                <Select
                  value={form.datasetId}
                  onValueChange={(value) => setForm(prev => ({ ...prev, datasetId: value }))}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="选择数据集" />
                  </SelectTrigger>
                  <SelectContent>
                    {datasets.map((ds) => (
                      <SelectItem key={ds.id} value={ds.id.toString()}>
                        {ds.name} ({ds.stats.total_samples} 样本, {ds.stats.num_classes} 类)
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            </CardContent>
          </Card>

          {/* Model Selection */}
          <Card>
            <CardHeader>
              <CardTitle>选择模型</CardTitle>
              <CardDescription>选择训练的模型架构</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-3 gap-4">
                {MODEL_TYPES.map((model) => (
                  <div
                    key={model.value}
                    className={`border rounded-lg p-4 cursor-pointer transition-colors ${
                      form.modelType === model.value
                        ? 'border-primary bg-primary/5'
                        : 'hover:border-primary/50'
                    }`}
                    onClick={() => setForm(prev => ({ ...prev, modelType: model.value }))}
                  >
                    <div className="flex items-center gap-2 mb-2">
                      {model.value === 'bert' ? (
                        <Brain className="h-5 w-5 text-primary" />
                      ) : (
                        <Zap className="h-5 w-5 text-primary" />
                      )}
                      <h4 className="font-medium">{model.label}</h4>
                    </div>
                    <p className="text-sm text-muted-foreground">{model.description}</p>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* Hyperparameters */}
          <Card>
            <CardHeader>
              <CardTitle>超参数配置</CardTitle>
              <CardDescription>调整训练超参数</CardDescription>
            </CardHeader>
            <CardContent>
              <Tabs defaultValue="basic">
                <TabsList className="mb-4">
                  <TabsTrigger value="basic">基础参数</TabsTrigger>
                  <TabsTrigger value="model">模型参数</TabsTrigger>
                  <TabsTrigger value="data">数据参数</TabsTrigger>
                </TabsList>

                <TabsContent value="basic" className="space-y-4">
                  <div className="grid grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <Label>训练轮数 (Epochs)</Label>
                      <Input
                        type="number"
                        value={form.params.epochs}
                        onChange={(e) => updateParam('epochs', parseInt(e.target.value))}
                        min={1}
                        max={100}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label>批次大小 (Batch Size)</Label>
                      <Input
                        type="number"
                        value={form.params.batch_size}
                        onChange={(e) => updateParam('batch_size', parseInt(e.target.value))}
                        min={1}
                        max={256}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label>学习率</Label>
                      <Input
                        type="number"
                        value={form.params.learning_rate}
                        onChange={(e) => updateParam('learning_rate', parseFloat(e.target.value))}
                        step={0.0001}
                        min={0.0001}
                        max={1}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label>优化器</Label>
                      <Select
                        value={form.params.optimizer}
                        onValueChange={(value) => updateParam('optimizer', value)}
                      >
                        <SelectTrigger>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="adam">Adam</SelectItem>
                          <SelectItem value="sgd">SGD</SelectItem>
                          <SelectItem value="adamw">AdamW</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  </div>
                </TabsContent>

                <TabsContent value="model" className="space-y-4">
                  <div className="grid grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <Label>最大序列长度</Label>
                      <Input
                        type="number"
                        value={form.params.max_length}
                        onChange={(e) => updateParam('max_length', parseInt(e.target.value))}
                        min={16}
                        max={512}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label>Dropout</Label>
                      <Input
                        type="number"
                        value={form.params.dropout}
                        onChange={(e) => updateParam('dropout', parseFloat(e.target.value))}
                        step={0.1}
                        min={0}
                        max={0.9}
                      />
                    </div>
                    {form.modelType !== 'bert' && (
                      <>
                        <div className="space-y-2">
                          <Label>词向量维度</Label>
                          <Input
                            type="number"
                            value={form.params.embedding_dim}
                            onChange={(e) => updateParam('embedding_dim', parseInt(e.target.value))}
                            min={32}
                            max={512}
                          />
                        </div>
                        {form.modelType === 'textcnn' && (
                          <div className="space-y-2">
                            <Label>卷积核数量</Label>
                            <Input
                              type="number"
                              value={form.params.num_filters}
                              onChange={(e) => updateParam('num_filters', parseInt(e.target.value))}
                              min={16}
                              max={512}
                            />
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </TabsContent>

                <TabsContent value="data" className="space-y-4">
                  <div className="grid grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <Label>训练集比例</Label>
                      <Input
                        type="number"
                        value={form.params.train_ratio}
                        onChange={(e) => updateParam('train_ratio', parseFloat(e.target.value))}
                        step={0.1}
                        min={0.5}
                        max={0.9}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label>验证集比例</Label>
                      <Input
                        type="number"
                        value={form.params.val_ratio}
                        onChange={(e) => updateParam('val_ratio', parseFloat(e.target.value))}
                        step={0.05}
                        min={0.05}
                        max={0.3}
                      />
                    </div>
                  </div>
                  <p className="text-sm text-muted-foreground">
                    测试集比例: {(1 - form.params.train_ratio - form.params.val_ratio).toFixed(2)}
                  </p>
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>
        </div>

        {/* Right: Summary & Action */}
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>训练配置摘要</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <Label>模型名称</Label>
                <Input
                  value={form.modelName}
                  onChange={(e) => setForm(prev => ({ ...prev, modelName: e.target.value }))}
                  placeholder="给你的模型起个名字"
                />
              </div>

              <div className="space-y-2 text-sm">
                <div className="flex justify-between py-2 border-b">
                  <span className="text-muted-foreground">模型类型</span>
                  <span className="font-medium">
                    {MODEL_TYPES.find(m => m.value === form.modelType)?.label}
                  </span>
                </div>
                <div className="flex justify-between py-2 border-b">
                  <span className="text-muted-foreground">训练轮数</span>
                  <span className="font-medium">{form.params.epochs}</span>
                </div>
                <div className="flex justify-between py-2 border-b">
                  <span className="text-muted-foreground">批次大小</span>
                  <span className="font-medium">{form.params.batch_size}</span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-muted-foreground">学习率</span>
                  <span className="font-medium">{form.params.learning_rate}</span>
                </div>
              </div>

              <Button
                className="w-full"
                size="lg"
                onClick={handleSubmit}
                disabled={!form.datasetId || !form.modelName || submitting}
              >
                <Play className="h-5 w-5 mr-2" />
                {submitting ? '创建中...' : '开始训练'}
              </Button>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}

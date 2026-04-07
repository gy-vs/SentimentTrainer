import { useEffect, useState } from 'react'
import { Box, Star, CheckCircle, Trash2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { modelApi, type TrainedModel } from '@/lib/api'

export function ModelsPage() {
  const [models, setModels] = useState<TrainedModel[]>([])
  const [loading, setLoading] = useState(true)
  const [deleting, setDeleting] = useState<number | null>(null)

  const fetchModels = async () => {
    try {
      setLoading(true)
      const response = await modelApi.list()
      setModels(response.data)
    } catch (error) {
      console.error('获取模型失败:', error)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchModels()
  }, [])

  const handleSetDefault = async (id: number) => {
    try {
      await modelApi.setDefault(id)
      fetchModels()
    } catch (error) {
      console.error('设置默认模型失败:', error)
    }
  }

  const handleDelete = async (id: number, name: string) => {
    if (!window.confirm(`确定要删除模型「${name}」吗？此操作不可撤销。`)) {
      return
    }
    
    try {
      setDeleting(id)
      await modelApi.delete(id)
      fetchModels()
    } catch (error) {
      console.error('删除模型失败:', error)
      alert('删除模型失败，请重试')
    } finally {
      setDeleting(null)
    }
  }

  const formatSize = (bytes: number) => {
    if (bytes === 0) return '0 B'
    const k = 1024
    const sizes = ['B', 'KB', 'MB', 'GB']
    const i = Math.floor(Math.log(bytes) / Math.log(k))
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i]
  }

  const formatDate = (dateStr: string) => {
    return new Date(dateStr).toLocaleDateString('zh-CN')
  }

  const getModelTypeLabel = (type: string) => {
    const labels: Record<string, string> = {
      fasttext: 'FastText',
      textcnn: 'TextCNN',
      bert: 'BERT',
    }
    return labels[type] || type
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold">模型仓库</h2>
        <p className="text-muted-foreground">管理已训练的情感分类模型</p>
      </div>

      {/* Model List */}
      {loading ? (
        <div className="text-center py-12 text-muted-foreground">加载中...</div>
      ) : models.length === 0 ? (
        <Card className="py-12">
          <div className="text-center">
            <Box className="h-12 w-12 mx-auto text-muted-foreground mb-4" />
            <h3 className="text-lg font-medium mb-2">暂无模型</h3>
            <p className="text-muted-foreground">完成训练后，模型将显示在这里</p>
          </div>
        </Card>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {models.map((model) => (
            <Card key={model.id} className={model.is_default ? 'border-primary' : ''}>
              <CardHeader className="pb-2">
                <div className="flex items-start justify-between">
                  <div>
                    <CardTitle className="text-lg flex items-center gap-2">
                      {model.name}
                      {model.is_default && (
                        <span className="px-2 py-0.5 text-xs bg-primary text-primary-foreground rounded-full">
                          默认
                        </span>
                      )}
                    </CardTitle>
                    <CardDescription>{model.description || getModelTypeLabel(model.model_type)}</CardDescription>
                  </div>
                </div>
              </CardHeader>
              <CardContent>
                <div className="space-y-3">
                  {/* Metrics */}
                  <div className="grid grid-cols-2 gap-2 text-sm">
                    <div className="p-2 bg-secondary/50 rounded">
                      <p className="text-muted-foreground">准确率</p>
                      <p className="font-bold text-lg">
                        {model.test_accuracy 
                          ? `${(model.test_accuracy * 100).toFixed(1)}%` 
                          : '-'}
                      </p>
                    </div>
                    <div className="p-2 bg-secondary/50 rounded">
                      <p className="text-muted-foreground">F1 分数</p>
                      <p className="font-bold text-lg">
                        {model.test_f1 
                          ? `${(model.test_f1 * 100).toFixed(1)}%` 
                          : '-'}
                      </p>
                    </div>
                  </div>

                  {/* Info */}
                  <div className="space-y-1 text-sm">
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">模型类型</span>
                      <span className="font-medium">{getModelTypeLabel(model.model_type)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">类别数</span>
                      <span className="font-medium">{model.num_classes}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">文件大小</span>
                      <span className="font-medium">{formatSize(model.file_size)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">创建时间</span>
                      <span className="font-medium">{formatDate(model.created_at)}</span>
                    </div>
                  </div>

                  {/* Labels */}
                  <div>
                    <p className="text-sm text-muted-foreground mb-1">支持类别</p>
                    <div className="flex flex-wrap gap-1">
                      {model.labels.map((label: string) => (
                        <span
                          key={label}
                          className="px-2 py-0.5 text-xs bg-secondary rounded-md"
                        >
                          {label}
                        </span>
                      ))}
                    </div>
                  </div>

                  {/* Actions */}
                  <div className="flex gap-2 pt-2">
                    {!model.is_default && (
                      <Button
                        variant="outline"
                        size="sm"
                        className="flex-1"
                        onClick={() => handleSetDefault(model.id)}
                      >
                        <Star className="h-4 w-4 mr-1" />
                        设为默认
                      </Button>
                    )}
                    {model.is_default && (
                      <Button variant="outline" size="sm" className="flex-1" disabled>
                        <CheckCircle className="h-4 w-4 mr-1" />
                        当前默认
                      </Button>
                    )}
                    <Button
                      variant="outline"
                      size="sm"
                      className="text-destructive hover:text-destructive hover:bg-destructive/10"
                      onClick={() => handleDelete(model.id, model.name)}
                      disabled={deleting === model.id}
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </div>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  )
}

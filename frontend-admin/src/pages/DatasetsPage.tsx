import { useEffect, useState, useCallback } from 'react'
import { createPortal } from 'react-dom'
import { useDropzone } from 'react-dropzone'
import { Upload, Database, Trash2, Eye, Plus, FileText, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { datasetApi, type Dataset } from '@/lib/api'

interface PreviewData {
  samples: Array<{ text: string; label: string }>
  total: number
}

export function DatasetsPage() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [showUpload, setShowUpload] = useState(false)
  const [uploadForm, setUploadForm] = useState({
    name: '',
    description: '',
    textColumn: 'text',
    labelColumn: 'label',
  })
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewDataset, setPreviewDataset] = useState<Dataset | null>(null)
  const [previewData, setPreviewData] = useState<PreviewData | null>(null)
  const [previewLoading, setPreviewLoading] = useState(false)

  const fetchDatasets = async () => {
    try {
      setLoading(true)
      const response = await datasetApi.list()
      setDatasets(response.data.items)
    } catch (error) {
      console.error('获取数据集失败:', error)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchDatasets()
  }, [])

  const onDrop = useCallback((acceptedFiles: File[]) => {
    if (acceptedFiles.length > 0) {
      setSelectedFile(acceptedFiles[0])
      setUploadForm(prev => ({
        ...prev,
        name: acceptedFiles[0].name.replace(/\.[^/.]+$/, ''),
      }))
    }
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'text/csv': ['.csv'],
      'application/json': ['.json'],
    },
    maxFiles: 1,
  })

  const handleUpload = async () => {
    if (!selectedFile) return

    try {
      setUploading(true)
      const formData = new FormData()
      formData.append('file', selectedFile)
      formData.append('name', uploadForm.name)
      formData.append('description', uploadForm.description)
      formData.append('text_column', uploadForm.textColumn)
      formData.append('label_column', uploadForm.labelColumn)

      await datasetApi.upload(formData)
      setShowUpload(false)
      setSelectedFile(null)
      setUploadForm({ name: '', description: '', textColumn: 'text', labelColumn: 'label' })
      fetchDatasets()
    } catch (error) {
      console.error('上传失败:', error)
    } finally {
      setUploading(false)
    }
  }

  const handleCreateBuiltin = async () => {
    try {
      await datasetApi.getBuiltin()
      fetchDatasets()
    } catch (error) {
      console.error('创建内置数据集失败:', error)
    }
  }

  const handleDelete = async (id: number, name: string) => {
    if (!confirm(`确定要删除数据集「${name}」吗？此操作不可撤销。`)) return
    
    try {
      await datasetApi.delete(id)
      fetchDatasets()
    } catch (error) {
      console.error('删除失败:', error)
      alert('删除失败，请重试')
    }
  }

  const handlePreview = async (dataset: Dataset) => {
    setPreviewDataset(dataset)
    setPreviewLoading(true)
    try {
      const response = await datasetApi.preview(dataset.id, 10)
      setPreviewData(response.data)
    } catch (error) {
      console.error('获取预览失败:', error)
      alert('获取预览数据失败')
      setPreviewDataset(null)
    } finally {
      setPreviewLoading(false)
    }
  }

  const closePreview = () => {
    setPreviewDataset(null)
    setPreviewData(null)
  }

  const formatSize = (bytes: number) => {
    if (bytes === 0) return '0 B'
    const k = 1024
    const sizes = ['B', 'KB', 'MB', 'GB']
    const i = Math.floor(Math.log(bytes) / Math.log(k))
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i]
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold">数据集管理</h2>
          <p className="text-muted-foreground">上传和管理训练数据集</p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" onClick={handleCreateBuiltin}>
            <Database className="h-4 w-4 mr-2" />
            加载示例数据集
          </Button>
          <Button onClick={() => setShowUpload(true)}>
            <Plus className="h-4 w-4 mr-2" />
            上传数据集
          </Button>
        </div>
      </div>

      {/* Upload Modal */}
      {showUpload && (
        <Card>
          <CardHeader>
            <CardTitle>上传数据集</CardTitle>
            <CardDescription>支持 CSV 和 JSON 格式</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {/* Dropzone */}
            <div
              {...getRootProps()}
              className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
                isDragActive ? 'border-primary bg-primary/5' : 'border-muted-foreground/25'
              }`}
            >
              <input {...getInputProps()} />
              <Upload className="h-10 w-10 mx-auto mb-4 text-muted-foreground" />
              {selectedFile ? (
                <p className="font-medium">{selectedFile.name}</p>
              ) : (
                <p className="text-muted-foreground">
                  拖拽文件到这里，或点击选择文件
                </p>
              )}
            </div>

            {/* Form */}
            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label>数据集名称</Label>
                <Input
                  value={uploadForm.name}
                  onChange={(e) => setUploadForm(prev => ({ ...prev, name: e.target.value }))}
                  placeholder="输入名称"
                />
              </div>
              <div className="space-y-2">
                <Label>描述 (可选)</Label>
                <Input
                  value={uploadForm.description}
                  onChange={(e) => setUploadForm(prev => ({ ...prev, description: e.target.value }))}
                  placeholder="输入描述"
                />
              </div>
              <div className="space-y-2">
                <Label>文本列名</Label>
                <Input
                  value={uploadForm.textColumn}
                  onChange={(e) => setUploadForm(prev => ({ ...prev, textColumn: e.target.value }))}
                  placeholder="text"
                />
              </div>
              <div className="space-y-2">
                <Label>标签列名</Label>
                <Input
                  value={uploadForm.labelColumn}
                  onChange={(e) => setUploadForm(prev => ({ ...prev, labelColumn: e.target.value }))}
                  placeholder="label"
                />
              </div>
            </div>

            {/* Actions */}
            <div className="flex justify-end gap-2">
              <Button variant="outline" onClick={() => setShowUpload(false)}>
                取消
              </Button>
              <Button onClick={handleUpload} disabled={!selectedFile || !uploadForm.name || uploading}>
                {uploading ? '上传中...' : '上传'}
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Dataset List */}
      {loading ? (
        <div className="text-center py-12 text-muted-foreground">加载中...</div>
      ) : datasets.length === 0 ? (
        <Card className="py-12">
          <div className="text-center">
            <FileText className="h-12 w-12 mx-auto text-muted-foreground mb-4" />
            <h3 className="text-lg font-medium mb-2">暂无数据集</h3>
            <p className="text-muted-foreground mb-4">上传数据集开始训练模型</p>
          </div>
        </Card>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {datasets.map((dataset) => (
            <Card key={dataset.id}>
              <CardHeader className="pb-2">
                <div className="flex items-start justify-between">
                  <div>
                    <CardTitle className="text-lg">{dataset.name}</CardTitle>
                    <CardDescription>{dataset.description || '无描述'}</CardDescription>
                  </div>
                  <span className={`px-2 py-1 text-xs rounded-full ${
                    dataset.source === 'builtin' 
                      ? 'bg-blue-100 text-blue-800 dark:bg-blue-900 dark:text-blue-200' 
                      : 'bg-green-100 text-green-800 dark:bg-green-900 dark:text-green-200'
                  }`}>
                    {dataset.source === 'builtin' ? '内置' : '上传'}
                  </span>
                </div>
              </CardHeader>
              <CardContent>
                <div className="space-y-2 text-sm">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">样本数</span>
                    <span className="font-medium">{dataset.stats.total_samples}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">类别数</span>
                    <span className="font-medium">{dataset.stats.num_classes}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">文件大小</span>
                    <span className="font-medium">{formatSize(dataset.file_size)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">格式</span>
                    <span className="font-medium uppercase">{dataset.file_format}</span>
                  </div>
                </div>

                {/* Labels */}
                <div className="mt-4">
                  <p className="text-sm text-muted-foreground mb-2">类别标签</p>
                  <div className="flex flex-wrap gap-1">
                    {dataset.stats.labels.map((label: string) => (
                      <span
                        key={label}
                        className="px-2 py-0.5 text-xs bg-secondary rounded-md"
                      >
                        {label} ({dataset.stats.label_distribution[label]})
                      </span>
                    ))}
                  </div>
                </div>

                {/* Actions */}
                <div className="flex gap-2 mt-4 pt-4 border-t">
                  <Button 
                    variant="outline" 
                    size="sm" 
                    className="flex-1"
                    onClick={() => handlePreview(dataset)}
                  >
                    <Eye className="h-4 w-4 mr-1" />
                    预览
                  </Button>
                  {dataset.source !== 'builtin' && (
                    <Button
                      variant="outline"
                      size="sm"
                      className="text-destructive hover:text-destructive hover:bg-destructive/10"
                      onClick={() => handleDelete(dataset.id, dataset.name)}
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  )}
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}

      {/* Preview Modal - 使用 Portal 渲染到 body */}
      {previewDataset && createPortal(
        <div 
          className="fixed inset-0 z-[9999] flex items-center justify-center"
          style={{ margin: 0, padding: 0 }}
        >
          {/* 遮罩层 */}
          <div 
            className="absolute inset-0 bg-black/70 backdrop-blur-sm"
            onClick={closePreview}
          />
          
          {/* 弹窗内容 */}
          <div 
            className="relative z-10 w-full max-w-3xl mx-4 bg-background rounded-xl shadow-2xl border overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            {/* 头部 */}
            <div className="flex items-center justify-between px-6 py-4 border-b bg-muted/30">
              <div>
                <h2 className="text-lg font-semibold">数据预览: {previewDataset.name}</h2>
                <p className="text-sm text-muted-foreground">
                  显示前 10 条样本 (共 {previewDataset.stats.total_samples} 条)
                </p>
              </div>
              <button 
                onClick={closePreview}
                className="p-2 rounded-lg hover:bg-muted transition-colors"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            
            {/* 内容 */}
            <div className="max-h-[65vh] overflow-auto">
              {previewLoading ? (
                <div className="flex items-center justify-center py-16 text-muted-foreground">
                  <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary mr-3" />
                  加载中...
                </div>
              ) : previewData ? (
                <table className="w-full">
                  <thead className="bg-muted/50 sticky top-0">
                    <tr>
                      <th className="px-6 py-3 text-left text-xs font-semibold text-muted-foreground uppercase tracking-wider w-16">#</th>
                      <th className="px-6 py-3 text-left text-xs font-semibold text-muted-foreground uppercase tracking-wider">文本内容</th>
                      <th className="px-6 py-3 text-left text-xs font-semibold text-muted-foreground uppercase tracking-wider w-28">标签</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {previewData.samples.map((sample, index) => (
                      <tr key={index} className="hover:bg-muted/30 transition-colors">
                        <td className="px-6 py-4 text-sm text-muted-foreground font-medium">{index + 1}</td>
                        <td className="px-6 py-4 text-sm">
                          <p className="line-clamp-2 leading-relaxed">{sample.text}</p>
                        </td>
                        <td className="px-6 py-4">
                          <span className={`inline-flex items-center px-2.5 py-1 text-xs font-medium rounded-full ${
                            sample.label === 'positive' || sample.label === '正面'
                              ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300'
                              : 'bg-rose-100 text-rose-700 dark:bg-rose-900/50 dark:text-rose-300'
                          }`}>
                            {sample.label}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div className="flex items-center justify-center py-16 text-muted-foreground">
                  暂无数据
                </div>
              )}
            </div>
          </div>
        </div>,
        document.body
      )}
    </div>
  )
}

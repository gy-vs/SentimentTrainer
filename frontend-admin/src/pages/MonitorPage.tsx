import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import { Play, Square, Clock, CheckCircle, XCircle, AlertCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Progress } from '@/components/ui/progress'
import { trainingApi, type TrainingJob } from '@/lib/api'

const STATUS_CONFIG: Record<string, { label: string; color: string; icon: React.ElementType }> = {
  pending: { label: '等待中', color: 'text-yellow-500', icon: Clock },
  running: { label: '训练中', color: 'text-blue-500', icon: Play },
  completed: { label: '已完成', color: 'text-green-500', icon: CheckCircle },
  failed: { label: '失败', color: 'text-red-500', icon: XCircle },
  cancelled: { label: '已取消', color: 'text-gray-500', icon: AlertCircle },
}

export function MonitorPage() {
  const [searchParams] = useSearchParams()
  const jobId = searchParams.get('job')
  
  const [jobs, setJobs] = useState<TrainingJob[]>([])
  const [selectedJob, setSelectedJob] = useState<TrainingJob | null>(null)
  const [loading, setLoading] = useState(true)

  const fetchJobs = async () => {
    try {
      const response = await trainingApi.list()
      setJobs(response.data)
      
      // 如果有指定 job，选中它
      if (jobId) {
        const job = response.data.find((j: TrainingJob) => j.id === parseInt(jobId))
        if (job) setSelectedJob(job)
      } else if (response.data.length > 0 && !selectedJob) {
        setSelectedJob(response.data[0])
      }
    } catch (error) {
      console.error('获取任务失败:', error)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchJobs()
    
    // 轮询更新
    const interval = setInterval(fetchJobs, 3000)
    return () => clearInterval(interval)
  }, [jobId])

  const handleStop = async (id: number) => {
    try {
      await trainingApi.stop(id)
      fetchJobs()
    } catch (error) {
      console.error('停止失败:', error)
    }
  }

  const getProgress = (job: TrainingJob) => {
    // 优先使用 step 计算进度，如果无效则用 epoch
    if (job.total_steps && job.total_steps > 0) {
      return ((job.current_step || 0) / job.total_steps) * 100
    }
    // 降级使用 epoch 计算
    if (job.total_epochs && job.total_epochs > 0) {
      return ((job.current_epoch || 0) / job.total_epochs) * 100
    }
    return 0
  }

  const formatTime = (dateStr: string | null) => {
    if (!dateStr) return '-'
    return new Date(dateStr).toLocaleString('zh-CN')
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold">训练监控</h2>
        <p className="text-muted-foreground">实时监控训练进度和指标</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Left: Job List */}
        <div className="space-y-4">
          <h3 className="font-medium">训练任务</h3>
          {loading ? (
            <p className="text-muted-foreground">加载中...</p>
          ) : jobs.length === 0 ? (
            <Card className="p-4">
              <p className="text-muted-foreground text-center">暂无训练任务</p>
            </Card>
          ) : (
            <div className="space-y-2">
              {jobs.map((job: TrainingJob) => {
                const status = STATUS_CONFIG[job.status] || STATUS_CONFIG.pending
                const StatusIcon = status.icon
                
                return (
                  <Card
                    key={job.id}
                    className={`p-4 cursor-pointer transition-colors ${
                      selectedJob?.id === job.id ? 'border-primary' : ''
                    }`}
                    onClick={() => setSelectedJob(job)}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <span className="font-medium truncate">{job.model_name}</span>
                      <StatusIcon className={`h-4 w-4 ${status.color}`} />
                    </div>
                    <div className="text-sm text-muted-foreground">
                      {job.model_type.toUpperCase()} · {status.label}
                    </div>
                    {job.status === 'running' && (
                      <Progress value={getProgress(job)} className="mt-2 h-1" />
                    )}
                  </Card>
                )
              })}
            </div>
          )}
        </div>

        {/* Right: Detail */}
        <div className="lg:col-span-3 space-y-6">
          {selectedJob ? (
            <>
              {/* Status Card */}
              <Card>
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <div>
                      <CardTitle>{selectedJob.model_name}</CardTitle>
                      <CardDescription>
                        {selectedJob.model_type.toUpperCase()} · 
                        创建于 {formatTime(selectedJob.created_at)}
                      </CardDescription>
                    </div>
                    {selectedJob.status === 'running' && (
                      <Button variant="destructive" size="sm" onClick={() => handleStop(selectedJob.id)}>
                        <Square className="h-4 w-4 mr-1" />
                        停止
                      </Button>
                    )}
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                    <div className="text-center p-4 bg-secondary/50 rounded-lg">
                      <p className="text-sm text-muted-foreground">Epoch</p>
                      <p className="text-2xl font-bold">
                        {selectedJob.current_epoch}/{selectedJob.total_epochs}
                      </p>
                    </div>
                    <div className="text-center p-4 bg-secondary/50 rounded-lg">
                      <p className="text-sm text-muted-foreground">训练损失</p>
                      <p className="text-2xl font-bold">
                        {selectedJob.train_loss?.toFixed(4) || '-'}
                      </p>
                    </div>
                    <div className="text-center p-4 bg-secondary/50 rounded-lg">
                      <p className="text-sm text-muted-foreground">训练准确率</p>
                      <p className="text-2xl font-bold">
                        {selectedJob.train_accuracy 
                          ? `${(selectedJob.train_accuracy * 100).toFixed(1)}%` 
                          : '-'}
                      </p>
                    </div>
                    <div className="text-center p-4 bg-secondary/50 rounded-lg">
                      <p className="text-sm text-muted-foreground">验证准确率</p>
                      <p className="text-2xl font-bold text-primary">
                        {selectedJob.val_accuracy 
                          ? `${(selectedJob.val_accuracy * 100).toFixed(1)}%` 
                          : '-'}
                      </p>
                    </div>
                  </div>

                  {selectedJob.status === 'running' && (
                    <div className="mt-4">
                      <div className="flex justify-between text-sm mb-1">
                        <span>训练进度</span>
                        <span>{getProgress(selectedJob).toFixed(1)}%</span>
                      </div>
                      <Progress value={getProgress(selectedJob)} />
                    </div>
                  )}

                  {selectedJob.error_message && (
                    <div className="mt-4 p-4 bg-destructive/10 text-destructive rounded-lg">
                      <p className="font-medium">错误信息</p>
                      <p className="text-sm">{selectedJob.error_message}</p>
                    </div>
                  )}
                </CardContent>
              </Card>

              {/* Training Curve */}
              {selectedJob.training_history && selectedJob.training_history.length > 0 && (
                <Card>
                  <CardHeader>
                    <CardTitle>训练曲线</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="h-80">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={selectedJob.training_history}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="epoch" />
                          <YAxis yAxisId="loss" orientation="left" domain={[0, 'auto']} />
                          <YAxis yAxisId="acc" orientation="right" domain={[0, 1]} />
                          <Tooltip />
                          <Legend />
                          <Line
                            yAxisId="loss"
                            type="monotone"
                            dataKey="train_loss"
                            stroke="#ef4444"
                            name="训练损失"
                            strokeWidth={2}
                          />
                          <Line
                            yAxisId="loss"
                            type="monotone"
                            dataKey="val_loss"
                            stroke="#f97316"
                            name="验证损失"
                            strokeWidth={2}
                          />
                          <Line
                            yAxisId="acc"
                            type="monotone"
                            dataKey="train_accuracy"
                            stroke="#22c55e"
                            name="训练准确率"
                            strokeWidth={2}
                          />
                          <Line
                            yAxisId="acc"
                            type="monotone"
                            dataKey="val_accuracy"
                            stroke="#3b82f6"
                            name="验证准确率"
                            strokeWidth={2}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </CardContent>
                </Card>
              )}
            </>
          ) : (
            <Card className="p-12">
              <div className="text-center text-muted-foreground">
                <p>选择一个训练任务查看详情</p>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}

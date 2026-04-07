import { useState } from 'react'
import { Send, Sparkles, ThumbsUp, ThumbsDown, Minus } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { predictionApi, type PredictionResult } from '@/lib/api'

const SENTIMENT_ICONS: Record<string, React.ElementType> = {
  positive: ThumbsUp,
  negative: ThumbsDown,
  neutral: Minus,
}

const SENTIMENT_COLORS: Record<string, string> = {
  positive: 'text-green-500 bg-green-50 dark:bg-green-950',
  negative: 'text-red-500 bg-red-50 dark:bg-red-950',
  neutral: 'text-gray-500 bg-gray-50 dark:bg-gray-800',
}

export function PredictPage() {
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [history, setHistory] = useState<PredictionResult[]>([])

  const handlePredict = async () => {
    if (!text.trim()) return

    try {
      setLoading(true)
      const response = await predictionApi.predict(text)
      setResult(response.data)
      setHistory(prev => [response.data, ...prev.slice(0, 9)])
      setText('')
    } catch (error: any) {
      console.error('预测失败:', error)
      alert(error.response?.data?.detail || '预测失败，请确保有可用的模型')
    } finally {
      setLoading(false)
    }
  }

  const getSentimentIcon = (label: string) => {
    return SENTIMENT_ICONS[label.toLowerCase()] || Sparkles
  }

  const getSentimentColor = (label: string) => {
    return SENTIMENT_COLORS[label.toLowerCase()] || SENTIMENT_COLORS.neutral
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold">在线预测</h2>
        <p className="text-muted-foreground">使用训练好的模型进行情感分析</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input */}
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>输入文本</CardTitle>
              <CardDescription>输入要分析的文本内容</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <textarea
                className="w-full h-40 p-4 border rounded-lg resize-none focus:outline-none focus:ring-2 focus:ring-primary bg-background"
                placeholder="在这里输入文本..."
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && e.ctrlKey) {
                    handlePredict()
                  }
                }}
              />
              <div className="flex justify-between items-center">
                <p className="text-sm text-muted-foreground">
                  按 Ctrl+Enter 快速提交
                </p>
                <Button onClick={handlePredict} disabled={!text.trim() || loading}>
                  <Send className="h-4 w-4 mr-2" />
                  {loading ? '分析中...' : '分析'}
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* Result */}
          {result && (
            <Card>
              <CardHeader>
                <CardTitle>分析结果</CardTitle>
              </CardHeader>
              <CardContent>
                <div className={`p-6 rounded-lg ${getSentimentColor(result.prediction.label)}`}>
                  <div className="flex items-center gap-4 mb-4">
                    {(() => {
                      const Icon = getSentimentIcon(result.prediction.label)
                      return <Icon className="h-12 w-12" />
                    })()}
                    <div>
                      <p className="text-2xl font-bold capitalize">{result.prediction.label}</p>
                      <p className="text-sm opacity-80">
                        置信度: {(result.prediction.confidence * 100).toFixed(1)}%
                      </p>
                    </div>
                  </div>

                  {/* Probability Distribution */}
                  <div className="space-y-2">
                    <p className="text-sm font-medium">概率分布</p>
                    {(Object.entries(result.prediction.probabilities) as [string, number][]).map(([label, prob]) => (
                      <div key={label} className="flex items-center gap-2">
                        <span className="w-20 text-sm capitalize">{label}</span>
                        <div className="flex-1 h-2 bg-background/50 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-current rounded-full transition-all"
                            style={{ width: `${prob * 100}%` }}
                          />
                        </div>
                        <span className="w-16 text-sm text-right">
                          {(prob * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="mt-4 pt-4 border-t text-sm text-muted-foreground">
                  <p>使用模型: {result.model_name} ({result.model_type})</p>
                </div>
              </CardContent>
            </Card>
          )}
        </div>

        {/* History */}
        <div>
          <Card>
            <CardHeader>
              <CardTitle>历史记录</CardTitle>
              <CardDescription>最近 10 条预测结果</CardDescription>
            </CardHeader>
            <CardContent>
              {history.length === 0 ? (
                <div className="text-center py-8 text-muted-foreground">
                  <Sparkles className="h-8 w-8 mx-auto mb-2 opacity-50" />
                  <p>暂无预测记录</p>
                </div>
              ) : (
                <div className="space-y-3">
                  {history.map((item, index) => {
                    const Icon = getSentimentIcon(item.prediction.label)
                    return (
                      <div
                        key={index}
                        className="p-3 border rounded-lg hover:bg-secondary/50 transition-colors"
                      >
                        <div className="flex items-start gap-3">
                          <div className={`p-2 rounded-lg ${getSentimentColor(item.prediction.label)}`}>
                            <Icon className="h-4 w-4" />
                          </div>
                          <div className="flex-1 min-w-0">
                            <p className="text-sm line-clamp-2">{item.text}</p>
                            <div className="flex items-center gap-2 mt-1">
                              <span className="text-xs font-medium capitalize">
                                {item.prediction.label}
                              </span>
                              <span className="text-xs text-muted-foreground">
                                {(item.prediction.confidence * 100).toFixed(1)}%
                              </span>
                            </div>
                          </div>
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}

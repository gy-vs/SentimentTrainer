import { Routes, Route } from 'react-router-dom'
import { useEffect } from 'react'
import { Layout } from '@/components/layout/Layout'
import { DatasetsPage } from '@/pages/DatasetsPage'
import { TrainingPage } from '@/pages/TrainingPage'
import { MonitorPage } from '@/pages/MonitorPage'
import { ModelsPage } from '@/pages/ModelsPage'
import { PredictPage } from '@/pages/PredictPage'

function App() {
  // 初始化主题
  useEffect(() => {
    const savedTheme = localStorage.getItem('theme')
    if (savedTheme === 'dark') {
      document.documentElement.classList.add('dark')
    }
  }, [])

  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<DatasetsPage />} />
        <Route path="/training" element={<TrainingPage />} />
        <Route path="/monitor" element={<MonitorPage />} />
        <Route path="/models" element={<ModelsPage />} />
        <Route path="/predict" element={<PredictPage />} />
      </Route>
    </Routes>
  )
}

export default App

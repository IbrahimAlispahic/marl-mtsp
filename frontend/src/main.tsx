import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ExperimentsPage } from './experiments'
import { ModelsPage } from './models'
import { SimPage } from './sim'
import { TrainPage } from './train'
import { useDemo } from './ui'
import './style.css'

const TABS = [
  ['sim', 'Simulation'],
  ['train', 'Training'],
  ['experiments', 'Experiments'],
  ['models', 'Models'],
] as const

type Theme = 'system' | 'light' | 'dark'

function parseHash() {
  const [path, query] = location.hash.replace(/^#\/?/, '').split('?')
  return { tab: path || 'sim', params: new URLSearchParams(query) }
}

function App() {
  const demo = useDemo()
  const [route, setRoute] = useState(parseHash)
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem('theme') as Theme) || 'system')

  useEffect(() => {
    const on = () => setRoute(parseHash())
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])

  useEffect(() => {
    localStorage.setItem('theme', theme)
    if (theme === 'system') delete document.documentElement.dataset.theme
    else document.documentElement.dataset.theme = theme
    window.dispatchEvent(new Event('resize')) // canvases re-read CSS colours on resize
  }, [theme])

  const next: Record<Theme, Theme> = { system: 'light', light: 'dark', dark: 'system' }
  const policy = route.params.get('policy') ?? undefined

  return (
    <>
      <header className="topbar">
        <b className="brand">MARL mTSP</b>
        <nav>
          {TABS.map(([id, label]) => (
            <a key={id} href={`#/${id}`} className={route.tab === id ? 'on' : ''} data-testid={`tab-${id}`}>
              {label}
            </a>
          ))}
        </nav>
        {demo && (
          <span className="demo-badge" title="Simulation and small evaluations only; training and deleting models need a local install">
            public demo
          </span>
        )}
        <button className="theme" onClick={() => setTheme(next[theme])} title="toggle theme">
          theme: {theme}
        </button>
      </header>
      {route.tab === 'sim' && <SimPage key={policy ?? ''} initialPolicy={policy} />}
      {route.tab === 'train' && <TrainPage />}
      {route.tab === 'experiments' && <ExperimentsPage />}
      {route.tab === 'models' && <ModelsPage />}
    </>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

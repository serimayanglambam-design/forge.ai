import { Suspense, lazy, useEffect, useState } from 'react'
import { Activity, Boxes, ChartNoAxesColumn, FileText, History, LayoutDashboard, Menu, MessageSquare, PanelLeftClose, PanelLeftOpen, SlidersHorizontal } from 'lucide-react'
import { Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { ForgeMark } from './components/ForgeArt'
import { PageMotion } from './components/Motion'
import Landing from './pages/Landing'
import { ConnectedHistory, ConnectedOverview, ConnectedPipeline, ReportView, connectedQuality } from './pages/Connected'
import { api } from './services/api'
import { useRemote } from './services/useRemote'
import Builder from './pages/Builder'

import { Button, DataState, Empty, PageTitle, Status } from './components/ui'

const ConnectedPlayground = lazy(() => import('./pages/Playground'))
const Evaluations = lazy(() => import('./pages/Quality').then(module => ({ default: connectedQuality(module.Evaluations, "evaluations") })))
const Optimization = lazy(() => import('./pages/Quality').then(module => ({ default: connectedQuality(module.Optimization, "optimization") })))

const navigation = [
  { title: 'Overview', to: '/workspace', icon: LayoutDashboard, Page: ConnectedOverview },
  { title: 'Agent Builder', to: '/workspace/builder', icon: Boxes, Page: Builder },
  { title: 'Pipeline Monitor', to: '/workspace/pipeline', icon: Activity, Page: ConnectedPipeline },
  { title: 'Evaluations', to: '/workspace/evaluations', icon: ChartNoAxesColumn, Page: Evaluations },
  { title: 'Optimization', to: '/workspace/optimization', icon: SlidersHorizontal, Page: Optimization },
  { title: 'Agent Playground', to: '/workspace/playground', icon: MessageSquare, Page: ConnectedPlayground },
  { title: 'Run History', to: '/workspace/history', icon: History, Page: ConnectedHistory },
  { title: 'Reports', to: '/workspace/reports', icon: FileText, Page: ReportView },
]

function Sidebar({ collapsed, mobileOpen, closeMobile }) {
  return <aside id="sidebar" className={'sidebar' + (mobileOpen ? ' mobile-open' : '')}>
    <Link to="/" className="brand" aria-label="Return to ForgeAI home" onClick={closeMobile}>
      <span className="brand-icon"><ForgeMark size={26} /></span>
      <span className="sidebar-label"><strong>ForgeAI</strong><small>Agent factory</small></span>
    </Link>
    <nav aria-label="Workspace">
      {navigation.map(({ title, to, icon: Icon }) => <NavLink key={to} to={to} end={to === '/workspace'} title={collapsed ? title : undefined} aria-label={title} onClick={closeMobile}>
        <Icon size={19} aria-hidden="true" /><span className="sidebar-label">{title}</span>
      </NavLink>)}
    </nav>
    <div className="sidebar-footer"><span className="workspace-icon">F</span><span className="sidebar-label"><strong>ForgeAI Workspace</strong><small>Local frontend</small></span></div>
  </aside>
}

function Header({ title, collapsed, setCollapsed, mobileOpen, setMobileOpen }) {
  const health = useRemote(api.health)
  const label = health.loading ? 'Checking API' : health.error ? 'API offline' : health.data?.execution_enabled ? 'API connected' : 'API ? read-only'
  return <header className="topbar">
    <div className="topbar-path">
      <span className="desktop-toggle"><Button variant="icon" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-controls="sidebar" aria-expanded={!collapsed} onClick={() => setCollapsed(!collapsed)}>
        {collapsed ? <PanelLeftOpen size={19} /> : <PanelLeftClose size={19} />}
      </Button></span>
      <span className="mobile-toggle"><Button variant="icon" aria-label={mobileOpen ? 'Close menu' : 'Open menu'} aria-controls="sidebar" aria-expanded={mobileOpen} onClick={() => setMobileOpen(!mobileOpen)}><Menu size={21} /></Button></span>
      <span className="breadcrumb">Workspace <span>/</span></span><strong>{title}</strong>
    </div>
    <div className="workspace-actions"><Link className="home-link" to="/">Product home</Link><Status>{label}</Status></div>
  </header>
}

function Workspace() {
  const { pathname } = useLocation()
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const title = navigation.find(item => item.to === pathname)?.title ?? (pathname.startsWith('/workspace/history/') ? 'Run detail' : 'Page not found')

  useEffect(() => {
    document.title = title + ' · ForgeAI'
  }, [title])

  return <div className={'shell' + (collapsed ? ' collapsed' : '')} onKeyDown={event => {
    if (event.key === 'Escape' && mobileOpen) {
      setMobileOpen(false)
      document.querySelector('.mobile-toggle button')?.focus()
    }
  }}>
    <a className="skip-link" href="#main-content">Skip to content</a>
    <Sidebar collapsed={collapsed} mobileOpen={mobileOpen} closeMobile={() => setMobileOpen(false)} />
    <div className="workspace">
      <Header {...{ title, collapsed, setCollapsed, mobileOpen, setMobileOpen }} />
      <main id="main-content" tabIndex={-1}>
        <PageMotion key={pathname}><Suspense fallback={<DataState loading />}><Routes>
          {navigation.map(({ to, Page }) => <Route key={to} path={to} element={<Page />} />)}
          <Route path="/workspace/history/:runId" element={<ConnectedPipeline />} />
          <Route path="*" element={<><PageTitle title="Page not found" description="This address does not match a ForgeAI page." /><Empty title="Return to your workspace"><Link to="/workspace">Open overview</Link></Empty></>} />
        </Routes></Suspense></PageMotion>
      </main>
    </div>
  </div>
}
export default function App() {
  const { pathname, hash } = useLocation()

  useEffect(() => {
    if (!hash) window.scrollTo({ top: 0, behavior: 'instant' })
  }, [pathname, hash])

  return pathname === '/' ? <Landing /> : <Workspace />
}

import { Outlet } from 'react-router-dom'
import { Sidebar } from './Sidebar'
import { useWebSocket } from '../../hooks/useWebSocket'

export function AppShell() {
  useWebSocket()

  return (
    <div className="min-h-screen bg-bg-primary text-text-primary flex">
      <Sidebar />
      <main className="flex-1 ml-[220px] min-h-screen overflow-auto">
        <div className="p-6 max-w-[1400px] mx-auto">
          <Outlet />
        </div>
      </main>
    </div>
  )
}

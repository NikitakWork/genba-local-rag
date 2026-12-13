import { useState } from 'react'
import { Layout, type View } from './components/Layout'
import { DEFAULT_ROLE, type UserRole } from './services/api'

export default function App(): JSX.Element {
  const [view, setView] = useState<View>('dashboard')
  const [role, setRole] = useState<UserRole>(DEFAULT_ROLE)

  return (
    <Layout view={view} onNavigate={setView} role={role} onRoleChange={setRole} />
  )
}

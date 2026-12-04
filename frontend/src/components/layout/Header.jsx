import React from 'react';
import {
  Activity,
  Database,
  RefreshCw,
  Menu,
} from 'lucide-react';
import { deriveHealthStatus } from '../../utils/healthStatus';

export default function Header({
  health,
  isCheckingHealth,
  onRefreshHealth,
  onToggleMobileSidebar,
}) {
  const {
    isChecking,
    isHealthy,
    isDegraded,
    isSupabaseConnected,
    isInMemory,
    backendLabel,
    headerDbLabel,
    headerDbTitle,
  } = deriveHealthStatus(health, isCheckingHealth);

  return (
    <header className="top-header">
      <div className="header-inner">
        {/* Brand & Mobile Toggle */}
        <div className="brand-section">
          {onToggleMobileSidebar && (
            <button
              type="button"
              onClick={onToggleMobileSidebar}
              className="btn btn-secondary btn-sm"
              style={{ padding: '6px 8px', marginRight: '4px' }}
              aria-label="Toggle mobile menu"
            >
              <Menu size={18} />
            </button>
          )}

          <div className="brand-icon">
            <Activity size={22} />
          </div>

          <div className="brand-text">
            <h1>
              <span>NASA C-MAPSS Predictive Maintenance</span>
              <span
                style={{
                  fontSize: '10px',
                  fontWeight: 700,
                  padding: '2px 7px',
                  borderRadius: 'var(--radius-full)',
                  background: 'linear-gradient(135deg, rgba(14, 165, 233, 0.25) 0%, rgba(59, 130, 246, 0.25) 100%)',
                  color: 'var(--accent-cyan)',
                  border: '1px solid rgba(56, 189, 248, 0.35)',
                  letterSpacing: '0.04em',
                }}
              >
                PINN PROGNOSTICS
              </span>
            </h1>
            <p>Academic Turbofan Degradation & Remaining Useful Life (RUL) Analyzer</p>
          </div>
        </div>

        {/* System Status Indicators & Reconnect */}
        <div className="header-status">
          {/* Database status indicator */}
          <div
            className={`status-pill ${
              isSupabaseConnected
                ? 'status-neutral'
                : isInMemory
                ? 'status-warning'
                : isChecking
                ? 'status-neutral'
                : 'status-critical'
            }`}
            title={headerDbTitle}
          >
            <Database size={13} style={{ color: 'var(--text-secondary)' }} />
            <span>{headerDbLabel}</span>
          </div>

          {/* System Health Status */}
          <div
            className={`status-pill ${
              isHealthy
                ? 'status-healthy'
                : isDegraded || isChecking
                ? 'status-warning'
                : 'status-critical'
            }`}
            title={
              isHealthy
                ? `FastAPI Backend Online & ML Model Ready (${health?.model_version})`
                : isDegraded
                ? 'Backend degraded: ML model or scaler not loaded'
                : isChecking
                ? 'Checking FastAPI Backend health...'
                : 'FastAPI Backend Offline or Unreachable'
            }
          >
            <span
              className={`status-dot ${
                isHealthy
                  ? 'healthy pulse'
                  : isDegraded
                  ? 'warning'
                  : isChecking
                  ? 'warning pulse'
                  : 'critical'
              }`}
            />
            <span>{backendLabel}</span>
          </div>

          {/* Manual Refresh Button */}
          <button
            type="button"
            onClick={onRefreshHealth}
            disabled={isCheckingHealth}
            className="btn btn-secondary btn-sm"
            title="Refresh backend status"
            aria-label="Refresh backend status"
          >
            <RefreshCw
              size={13}
              style={{
                animation: isCheckingHealth ? 'spin 1s linear infinite' : 'none',
              }}
            />
          </button>
        </div>
      </div>
    </header>
  );
}

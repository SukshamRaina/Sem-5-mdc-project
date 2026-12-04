import React from 'react';
import { Cpu, Database, Layers, Shield, Sliders } from 'lucide-react';
import Card from '../common/Card';
import { deriveHealthStatus } from '../../utils/healthStatus';

export default function SystemHealthCard({ health, isCheckingHealth = false }) {
  const {
    isHealthy,
    isChecking,
    isSupabaseConnected,
    cardDbLabel,
    cardDbMetaLabel,
  } = deriveHealthStatus(health, isCheckingHealth);

  return (
    <Card
      title="System Operational Readiness"
      subtitle="FastAPI Microservice, In-Memory ML Model & Persistent Repository"
      icon={Shield}
      className="mb-4"
    >
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: '16px',
        }}
      >
        {/* ML Model In-Memory State */}
        <div
          style={{
            padding: '14px',
            backgroundColor: 'var(--bg-canvas)',
            borderRadius: 'var(--radius-md)',
            border: '1px solid var(--border-light)',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              color: 'var(--text-secondary)',
              fontSize: '12px',
              fontWeight: 600,
            }}
          >
            <Cpu size={15} />
            <span>PINN PROGNOSTICS ENGINE</span>
          </div>
          <div
            style={{
              fontSize: '16px',
              fontWeight: 700,
              color: isHealthy
                ? 'var(--healthy-main)'
                : isChecking
                ? 'var(--warning-main)'
                : 'var(--critical-main)',
              marginTop: '6px',
            }}
          >
            {health?.model_loaded
              ? 'Physics-Informed Resident'
              : isChecking
              ? 'Checking...'
              : health
              ? 'Not Loaded'
              : 'Offline'}
          </div>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Model: {health?.model_type || 'PINN'} &bull; {health?.model_version || 'v1.0'}
          </div>
        </div>

        {/* Feature Scaler */}
        <div
          style={{
            padding: '14px',
            backgroundColor: 'var(--bg-canvas)',
            borderRadius: 'var(--radius-md)',
            border: '1px solid var(--border-light)',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              color: 'var(--text-secondary)',
              fontSize: '12px',
              fontWeight: 600,
            }}
          >
            <Sliders size={15} />
            <span>FEATURE NORMALIZER</span>
          </div>
          <div
            style={{
              fontSize: '16px',
              fontWeight: 700,
              color: health?.scaler_loaded
                ? 'var(--healthy-main)'
                : isChecking
                ? 'var(--warning-main)'
                : health
                ? 'var(--warning-main)'
                : 'var(--critical-main)',
              marginTop: '6px',
            }}
          >
            {health?.scaler_loaded
              ? 'Fitted Scaler Ready'
              : isChecking
              ? 'Checking...'
              : health
              ? 'Degraded'
              : 'Offline'}
          </div>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Dimensions: {health?.features_count || 14} active channels
          </div>
        </div>

        {/* Sliding Window */}
        <div
          style={{
            padding: '14px',
            backgroundColor: 'var(--bg-canvas)',
            borderRadius: 'var(--radius-md)',
            border: '1px solid var(--border-light)',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              color: 'var(--text-secondary)',
              fontSize: '12px',
              fontWeight: 600,
            }}
          >
            <Layers size={15} />
            <span>TEMPORAL WINDOW</span>
          </div>
          <div
            style={{
              fontSize: '16px',
              fontWeight: 700,
              color: 'var(--text-main)',
              marginTop: '6px',
            }}
          >
            {health?.sequence_length || 30} Operational Cycles
          </div>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Zero-padded for cycles &lt; 30
          </div>
        </div>

        {/* Supabase Repository */}
        <div
          style={{
            padding: '14px',
            backgroundColor: 'var(--bg-canvas)',
            borderRadius: 'var(--radius-md)',
            border: '1px solid var(--border-light)',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              color: 'var(--text-secondary)',
              fontSize: '12px',
              fontWeight: 600,
            }}
          >
            <Database size={15} />
            <span>DATABASE STORAGE</span>
          </div>
          <div
            style={{
              fontSize: '16px',
              fontWeight: 700,
              color: isSupabaseConnected
                ? 'var(--healthy-main)'
                : isChecking
                ? 'var(--warning-main)'
                : 'var(--text-main)',
              marginTop: '6px',
            }}
          >
            {cardDbLabel}
          </div>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            {cardDbMetaLabel}
          </div>
        </div>
      </div>
    </Card>
  );
}

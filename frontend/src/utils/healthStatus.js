/**
 * Shared system health & database status derivation helper.
 * Ensures Header, Sidebar, SystemHealthCard, and Overview badges interpret
 * /health responses and active checking states consistently without false
 * "Offline" or "In-Memory" fallbacks while unreachable or checking.
 */
export function deriveHealthStatus(health, isCheckingHealth = false) {
  const hasHealthPayload = Boolean(
    health && typeof health === 'object' && typeof health.status === 'string'
  );
  const isChecking = Boolean(isCheckingHealth && !hasHealthPayload);

  const isHealthy = hasHealthPayload && health.status === 'healthy';
  const isDegraded = hasHealthPayload && health.status === 'degraded';
  const isOffline = !hasHealthPayload && !isChecking;

  const isSupabaseConnected =
    hasHealthPayload &&
    health.database_connected === true &&
    health.database_type === 'supabase';

  const isInMemory =
    hasHealthPayload &&
    !isSupabaseConnected &&
    (health.database_type === 'in-memory-fallback' || health.database_connected === false);

  let backendLabel = 'Backend Offline';
  let telemetryStatusLabel = 'Offline';
  if (isHealthy) {
    backendLabel = 'Backend Live';
    telemetryStatusLabel = 'Nominal';
  } else if (isDegraded) {
    backendLabel = 'Degraded';
    telemetryStatusLabel = 'Degraded';
  } else if (isChecking) {
    backendLabel = 'Checking...';
    telemetryStatusLabel = 'Checking...';
  }

  let headerDbLabel = 'DB Offline';
  let headerDbTitle = 'Database status unavailable (backend unreachable)';
  let sidebarStoreLabel = 'Unavailable';
  let overviewDbModeLabel = 'Offline';
  let overviewDbMetaLabel = 'Backend health unreachable';
  let overviewLogBadgeLabel = 'Storage Unreachable';
  let cardDbLabel = 'Unavailable';
  let cardDbMetaLabel = 'Backend unreachable';

  if (isChecking) {
    headerDbLabel = 'DB Checking...';
    headerDbTitle = 'Checking backend database connectivity...';
    sidebarStoreLabel = 'Checking...';
    overviewDbModeLabel = 'Checking...';
    overviewDbMetaLabel = 'Querying backend health...';
    overviewLogBadgeLabel = 'Checking Storage...';
    cardDbLabel = 'Checking...';
    cardDbMetaLabel = 'Querying backend health...';
  } else if (isSupabaseConnected) {
    headerDbLabel = 'Supabase DB';
    headerDbTitle = `Database Connected (${health.database_type})`;
    sidebarStoreLabel = 'Supabase';
    overviewDbModeLabel = 'Supabase Cloud';
    overviewDbMetaLabel = 'Connected with UUID keys';
    overviewLogBadgeLabel = 'Persistent Supabase Log';
    cardDbLabel = 'Supabase Cloud (Live)';
    cardDbMetaLabel = 'Persistent UUID Storage';
  } else if (isInMemory) {
    headerDbLabel = 'In-Memory';
    headerDbTitle = 'Operating in In-Memory Cache Mode';
    sidebarStoreLabel = 'In-Memory';
    overviewDbModeLabel = 'In-Memory Fallback';
    overviewDbMetaLabel = 'Resilient local mode';
    overviewLogBadgeLabel = 'In-Memory Session Log';
    cardDbLabel = 'In-Memory Fallback';
    cardDbMetaLabel = 'Session Memory';
  } else if (hasHealthPayload && health.database_type) {
    headerDbLabel = health.database_type;
    headerDbTitle = health.database_connected
      ? `Database Connected (${health.database_type})`
      : `Database Disconnected (${health.database_type})`;
    sidebarStoreLabel = health.database_type;
    overviewDbModeLabel = health.database_type;
    overviewDbMetaLabel = health.database_connected ? 'Database connected' : 'Database disconnected';
    overviewLogBadgeLabel = health.database_connected ? 'Database Log' : 'Database Disconnected';
    cardDbLabel = health.database_type;
    cardDbMetaLabel = health.database_connected ? 'Database connected' : 'Database disconnected';
  }

  return {
    hasHealthPayload,
    isChecking,
    isHealthy,
    isDegraded,
    isOffline,
    isSupabaseConnected,
    isInMemory,
    backendLabel,
    telemetryStatusLabel,
    headerDbLabel,
    headerDbTitle,
    sidebarStoreLabel,
    overviewDbModeLabel,
    overviewDbMetaLabel,
    overviewLogBadgeLabel,
    cardDbLabel,
    cardDbMetaLabel,
  };
}

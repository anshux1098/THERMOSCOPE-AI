import { create } from 'zustand';
import type { CanonicalLabel, ReviewPriority, RiskSeverity } from '../api/types';

export type ConsoleMode = 'map' | 'review' | 'analytics' | 'benchmarks' | 'explorer';
export type RailTab = 'layers' | 'inspector' | 'evidence' | 'notes';
export type MapViewMode = '2d' | '3d';

export interface LayerConfig {
  id: string;
  label: string;
  color: string;
  visible: boolean;
  opacity: number; // 0..100
}

export interface ToastNotice {
  id: number;
  message: string;
  tone: 'info' | 'success' | 'warning' | 'critical';
}

export interface MapCameraTarget {
  lat: number;
  lon: number;
  zoom?: number;
  nonce: number;
}

export interface CursorContext {
  lat: number;
  lon: number;
  zoom: number;
  nearestHotspotId?: number | null;
  nearestFrp?: number | null;
  nearestLabel?: string | null;
}

export const DEFAULT_LAYERS: LayerConfig[] = [
  { id: 'hotspots', label: 'Thermal Hotspots (VIIRS)', color: '#FE673B', visible: true, opacity: 95 },
  { id: 'high_hazard', label: 'High-Hazard Halos', color: '#C72D34', visible: true, opacity: 75 },
  { id: 'persistent', label: 'Persistent Sources', color: '#F0C060', visible: true, opacity: 80 },
  { id: 'unclassified', label: 'Unclassified / Abstain', color: '#8A8479', visible: true, opacity: 60 },
  { id: 'graticule', label: 'Coordinate Grid', color: '#5E574B', visible: true, opacity: 40 },
];

export interface ConsoleState {
  activeMode: ConsoleMode;
  railTab: RailTab;
  mapMode: MapViewMode;

  selectedId: number | null;
  playheadIndex: number;
  isPlaying: boolean;
  playbackSpeed: number;

  // Synchronized filters
  filterLabels: CanonicalLabel[];
  filterSeverities: RiskSeverity[];
  filterPriorities: ReviewPriority[];
  onlyConflicts: boolean;
  dateFrom: string;
  dateTo: string;

  layers: LayerConfig[];
  cameraTarget: MapCameraTarget | null;
  cursor: CursorContext | null;

  // Shell overlays
  commandOpen: boolean;
  settingsOpen: boolean;

  // Session-only analyst credentials
  apiKey: string;
  reviewerName: string;

  // Dark overlay toast
  toast: ToastNotice | null;

  // Actions
  setMode: (mode: ConsoleMode) => void;
  setRailTab: (tab: RailTab) => void;
  setMapMode: (mode: MapViewMode) => void;
  selectHotspot: (id: number | null, flyTo?: { lat: number; lon: number; zoom?: number }) => void;
  flyTo: (lat: number, lon: number, zoom?: number) => void;
  setPlayheadIndex: (idx: number) => void;
  setPlaying: (playing: boolean) => void;
  setPlaybackSpeed: (speed: number) => void;
  toggleLabelFilter: (label: CanonicalLabel) => void;
  toggleSeverityFilter: (sev: RiskSeverity) => void;
  togglePriorityFilter: (pri: ReviewPriority) => void;
  setOnlyConflicts: (val: boolean) => void;
  setDateRange: (from: string, to: string) => void;
  resetFilters: () => void;
  toggleLayer: (id: string) => void;
  setLayerOpacity: (id: string, opacity: number) => void;
  setCursor: (cursor: CursorContext | null) => void;
  setCommandOpen: (open: boolean) => void;
  setSettingsOpen: (open: boolean) => void;
  setApiKey: (key: string) => void;
  setReviewerName: (name: string) => void;
  showToast: (message: string, tone?: ToastNotice['tone']) => void;
  clearToast: () => void;
}

export const useConsoleStore = create<ConsoleState>((set) => ({
  activeMode: 'map',
  railTab: 'inspector',
  mapMode: '2d',

  selectedId: null,
  playheadIndex: 0,
  isPlaying: false,
  playbackSpeed: 1,

  filterLabels: [],
  filterSeverities: [],
  filterPriorities: [],
  onlyConflicts: false,
  dateFrom: '',
  dateTo: '',

  layers: DEFAULT_LAYERS,
  cameraTarget: null,
  cursor: null,

  commandOpen: false,
  settingsOpen: false,

  apiKey: '',
  reviewerName: 'analyst',
  toast: null,

  setMode: (activeMode) => set({ activeMode }),
  setRailTab: (railTab) => set({ railTab }),
  setMapMode: (mapMode) => set({ mapMode }),

  selectHotspot: (selectedId, flyTo) =>
    set((state) => ({
      selectedId,
      railTab: selectedId !== null && state.railTab === 'layers' ? 'inspector' : state.railTab,
      cameraTarget: flyTo ? { ...flyTo, nonce: Date.now() } : state.cameraTarget,
    })),

  flyTo: (lat, lon, zoom = 10) =>
    set({ cameraTarget: { lat, lon, zoom, nonce: Date.now() } }),

  setPlayheadIndex: (playheadIndex) => set({ playheadIndex: Math.max(0, playheadIndex) }),
  setPlaying: (isPlaying) => set({ isPlaying }),
  setPlaybackSpeed: (playbackSpeed) => set({ playbackSpeed }),

  toggleLabelFilter: (label) =>
    set((s) => ({
      filterLabels: s.filterLabels.includes(label)
        ? s.filterLabels.filter((x) => x !== label)
        : [...s.filterLabels, label],
    })),

  toggleSeverityFilter: (sev) =>
    set((s) => ({
      filterSeverities: s.filterSeverities.includes(sev)
        ? s.filterSeverities.filter((x) => x !== sev)
        : [...s.filterSeverities, sev],
    })),

  togglePriorityFilter: (pri) =>
    set((s) => ({
      filterPriorities: s.filterPriorities.includes(pri)
        ? s.filterPriorities.filter((x) => x !== pri)
        : [...s.filterPriorities, pri],
    })),

  setOnlyConflicts: (onlyConflicts) => set({ onlyConflicts }),
  setDateRange: (dateFrom, dateTo) => set({ dateFrom, dateTo }),
  resetFilters: () =>
    set({
      filterLabels: [],
      filterSeverities: [],
      filterPriorities: [],
      onlyConflicts: false,
      dateFrom: '',
      dateTo: '',
    }),

  toggleLayer: (id) =>
    set((s) => ({
      layers: s.layers.map((l) => (l.id === id ? { ...l, visible: !l.visible } : l)),
    })),

  setLayerOpacity: (id, opacity) =>
    set((s) => ({
      layers: s.layers.map((l) =>
        l.id === id ? { ...l, opacity: Math.max(0, Math.min(100, opacity)) } : l,
      ),
    })),

  setCursor: (cursor) => set({ cursor }),
  setCommandOpen: (commandOpen) => set({ commandOpen }),
  setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
  setApiKey: (apiKey) => set({ apiKey }),
  setReviewerName: (reviewerName) => set({ reviewerName }),

  showToast: (message, tone = 'info') =>
    set({ toast: { id: Date.now(), message, tone } }),
  clearToast: () => set({ toast: null }),
}));

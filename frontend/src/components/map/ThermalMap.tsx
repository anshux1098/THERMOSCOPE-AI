import { useEffect, useMemo, useRef, useState } from 'react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { MapboxOverlay } from '@deck.gl/mapbox';
import { ScatterplotLayer } from '@deck.gl/layers';
import { Compass, Maximize2, Minimize2 } from 'lucide-react';
import type { HotspotGeoJSON } from '../../api/types';
import { useConsoleStore } from '../../store/useConsoleStore';
import { featureSlotKey, type TimeSlot } from './timeBuckets';

type FeatureItem = HotspotGeoJSON['features'][number];

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [254, 103, 59];
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function buildBasemapStyle(mode: '2d' | '3d'): maplibregl.StyleSpecification {
  if (mode === '3d') {
    return {
      version: 8,
      sources: {
        imagery: {
          type: 'raster',
          tiles: [
            'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
          ],
          tileSize: 256,
          attribution: 'Esri World Imagery | NASA FIRMS',
        },
      },
      layers: [
        {
          id: 'imagery-layer',
          type: 'raster',
          source: 'imagery',
          paint: { 'raster-saturation': -0.15, 'raster-contrast': 0.05 },
        },
      ],
    };
  }
  // 2D pale warm-paper cartographic basemap
  return {
    version: 8,
    sources: {
      topo: {
        type: 'raster',
        tiles: ['https://a.tile.openstreetmap.org/{z}/{x}/{y}.png'],
        tileSize: 256,
        attribution: '&copy; OpenStreetMap contributors | NASA FIRMS',
      },
    },
    layers: [
      { id: 'paper-bg', type: 'background', paint: { 'background-color': '#E8E6DC' } },
      {
        id: 'topo-layer',
        type: 'raster',
        source: 'topo',
        paint: {
          'raster-opacity': 0.78,
          'raster-saturation': -0.45,
          'raster-brightness-min': 0.12,
          'raster-hue-rotate': 8,
        },
      },
    ],
  };
}

export function ThermalMap({
  features,
  timeSlots,
  compactHud = false,
}: {
  features: FeatureItem[];
  timeSlots: TimeSlot[];
  compactHud?: boolean;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const overlayRef = useRef<MapboxOverlay | null>(null);
  const [bearing, setBearing] = useState(0);
  const [zoom, setZoom] = useState(4.6);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const mapMode = useConsoleStore((s) => s.mapMode);
  const setMapMode = useConsoleStore((s) => s.setMapMode);
  const selectedId = useConsoleStore((s) => s.selectedId);
  const selectHotspot = useConsoleStore((s) => s.selectHotspot);
  const cameraTarget = useConsoleStore((s) => s.cameraTarget);
  const layers = useConsoleStore((s) => s.layers);
  const playheadIndex = useConsoleStore((s) => s.playheadIndex);
  const cursor = useConsoleStore((s) => s.cursor);
  const setCursor = useConsoleStore((s) => s.setCursor);

  const reducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

  const activeSlotKey = timeSlots[playheadIndex]?.key ?? null;

  // Filter features up to current playhead when timeline has slots
  const visibleFeatures = useMemo(() => {
    const showUnclassified = layers.find((l) => l.id === 'unclassified')?.visible ?? true;
    return features.filter((f) => {
      if (!showUnclassified && f.properties.label === 'unclassified') return false;
      if (activeSlotKey) {
        const key = featureSlotKey(f.properties.acq_date, f.properties.acq_time);
        if (key > activeSlotKey) return false;
      }
      return true;
    });
  }, [features, layers, activeSlotKey]);

  // Mount MapLibre GL JS + deck.gl overlay ONCE
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: buildBasemapStyle('2d'),
      center: [78.9629, 21.5937],
      zoom: 4.6,
      pitch: 0,
      bearing: 0,
      attributionControl: false,
    });

    const overlay = new MapboxOverlay({ interleaved: false, layers: [] });
    map.addControl(overlay as unknown as maplibregl.IControl);
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 100, unit: 'metric' }), 'bottom-right');

    map.on('rotate', () => setBearing(map.getBearing()));
    map.on('zoom', () => setZoom(map.getZoom()));
    map.on('mousemove', (e) => {
      setCursor({
        lat: e.lngLat.lat,
        lon: e.lngLat.lng,
        zoom: map.getZoom(),
      });
    });

    mapRef.current = map;
    overlayRef.current = overlay;

    return () => {
      overlay.finalize();
      map.remove();
      mapRef.current = null;
      overlayRef.current = null;
    };
  }, [setCursor]);

  // Switch 2D / 3D basemap & pitch (900ms ease-in-out per PDF Section 6)
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    map.setStyle(buildBasemapStyle(mapMode));
    map.easeTo({
      pitch: mapMode === '3d' ? 52 : 0,
      duration: reducedMotion ? 0 : 900,
    });
  }, [mapMode, reducedMotion]);

  // Fly to cameraTarget (1400ms ease-in-out per PDF Section 6)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !cameraTarget) return;
    map.flyTo({
      center: [cameraTarget.lon, cameraTarget.lat],
      zoom: cameraTarget.zoom ?? 10.5,
      duration: reducedMotion ? 0 : 1400,
      essential: true,
    });
  }, [cameraTarget, reducedMotion]);

  // Update deck.gl ScatterplotLayers whenever data, selection, or layer opacity changes
  useEffect(() => {
    const overlay = overlayRef.current;
    if (!overlay) return;

    const hotspotCfg = layers.find((l) => l.id === 'hotspots');
    const hazardCfg = layers.find((l) => l.id === 'high_hazard');
    const persistCfg = layers.find((l) => l.id === 'persistent');

    const selectedFeature = visibleFeatures.find((f) => f.properties.id === selectedId);
    const highHazardFeatures = visibleFeatures.filter(
      (f) => f.properties.severity === 'high' || f.properties.severity === 'critical',
    );
    const persistentFeatures = visibleFeatures.filter(
      (f) =>
        f.properties.label === 'gas_flare' || f.properties.label === 'industrial_process_heat',
    );

    const deckLayers = [
      hazardCfg?.visible
        ? new ScatterplotLayer<FeatureItem>({
            id: 'high-hazard-halos',
            data: highHazardFeatures,
            getPosition: (d) => d.geometry.coordinates,
            getRadius: (d) => Math.max(4500, Math.min(24000, (d.properties.frp ?? 10) * 280)),
            radiusMinPixels: 10,
            radiusMaxPixels: 34,
            getFillColor: [199, 45, 52, Math.round((hazardCfg.opacity / 100) * 75)],
            getLineColor: [254, 103, 59, Math.round((hazardCfg.opacity / 100) * 180)],
            stroked: true,
            lineWidthMinPixels: 1,
            pickable: false,
          })
        : null,
      persistCfg?.visible
        ? new ScatterplotLayer<FeatureItem>({
            id: 'persistent-rings',
            data: persistentFeatures,
            getPosition: (d) => d.geometry.coordinates,
            getRadius: 3200,
            radiusMinPixels: 7,
            radiusMaxPixels: 18,
            filled: false,
            stroked: true,
            getLineColor: [240, 192, 96, Math.round((persistCfg.opacity / 100) * 230)],
            lineWidthMinPixels: 1.5,
            pickable: false,
          })
        : null,
      hotspotCfg?.visible
        ? new ScatterplotLayer<FeatureItem>({
            id: 'thermal-hotspots',
            data: visibleFeatures,
            getPosition: (d) => d.geometry.coordinates,
            getRadius: (d) => Math.max(1800, Math.min(12000, (d.properties.frp ?? 5) * 140)),
            radiusMinPixels: 4.5,
            radiusMaxPixels: 16,
            getFillColor: (d) => {
              const [r, g, b] = hexToRgb(d.properties.color_hex);
              return [r, g, b, Math.round((hotspotCfg.opacity / 100) * 235)];
            },
            getLineColor: (d) =>
              d.properties.id === selectedId ? [243, 237, 228, 255] : [35, 28, 23, 190],
            stroked: true,
            lineWidthMinPixels: 1.2,
            pickable: true,
            onClick: (info) => {
              const feat = info.object as FeatureItem | undefined;
              if (feat) {
                selectHotspot(feat.properties.id, {
                  lat: feat.geometry.coordinates[1],
                  lon: feat.geometry.coordinates[0],
                  zoom: Math.max(zoom, 9.5),
                });
              }
            },
            onHover: (info) => {
              const feat = info.object as FeatureItem | undefined;
              if (feat) {
                setCursor({
                  lat: feat.geometry.coordinates[1],
                  lon: feat.geometry.coordinates[0],
                  zoom,
                  nearestHotspotId: feat.properties.id,
                  nearestFrp: feat.properties.frp,
                  nearestLabel: feat.properties.display_name,
                });
              }
            },
          })
        : null,
      selectedFeature
        ? new ScatterplotLayer<FeatureItem>({
            id: 'selected-ring',
            data: [selectedFeature],
            getPosition: (d) => d.geometry.coordinates,
            getRadius: 7000,
            radiusMinPixels: 14,
            radiusMaxPixels: 28,
            filled: false,
            stroked: true,
            getLineColor: [188, 74, 43, 255],
            lineWidthMinPixels: 2.5,
            pickable: false,
          })
        : null,
    ].filter(Boolean);

    overlay.setProps({ layers: deckLayers });
  }, [visibleFeatures, layers, selectedId, selectHotspot, setCursor, zoom]);

  const toggleFullscreen = () => {
    const el = containerRef.current?.parentElement;
    if (!el) return;
    if (!document.fullscreenElement) {
      void el.requestFullscreen?.().then(() => setIsFullscreen(true));
    } else {
      void document.exitFullscreen?.().then(() => setIsFullscreen(false));
    }
  };

  return (
    <div className="relative w-full h-full bg-[#E8E6DC] overflow-hidden select-none">
      <div ref={containerRef} className="w-full h-full" />

      {/* Top-left: 30px dark warm-black North Compass */}
      <button
        type="button"
        onClick={() => mapRef.current?.resetNorthPitch({ duration: reducedMotion ? 0 : 600 })}
        title="Reset north"
        className="absolute top-3 left-3 z-10 grid size-8 place-items-center rounded-pill bg-overlay border border-overlay-line text-ink-inverse shadow-overlay hover:bg-overlay-bar"
      >
        <Compass
          className="size-4 transition-transform"
          style={{ transform: `rotate(${-bearing}deg)` }}
        />
      </button>

      {/* Bottom-right: Dark warm-black CursorReadout + 2D/3D segmented toggle + fullscreen */}
      <div className="absolute bottom-3 right-3 z-10 flex flex-col items-end gap-1.5">
        {cursor && !compactHud && (
          <div className="bg-overlay border border-overlay-line rounded px-2.5 py-1.5 text-ink-inverse font-mono text-label shadow-overlay min-w-[210px]">
            <div className="flex items-center justify-between gap-3 text-micro uppercase text-ink-inverse/75">
              <span>{cursor.nearestLabel ?? 'India Terrain'}</span>
              {cursor.nearestHotspotId && <span className="text-fire-path">#{cursor.nearestHotspotId}</span>}
            </div>
            {cursor.nearestFrp !== null && cursor.nearestFrp !== undefined && (
              <div className="text-label text-fire-spread mt-0.5 tabular">
                FRP {cursor.nearestFrp.toFixed(1)} MW
              </div>
            )}
            <div className="border-t border-overlay-line my-1" />
            <div className="text-micro tabular text-ink-inverse/90">
              {cursor.lat.toFixed(4)}° N · {cursor.lon.toFixed(4)}° E
            </div>
          </div>
        )}

        <div className="flex items-center gap-1.5">
          {/* 2D / 3D dark segmented control */}
          <div className="inline-flex rounded bg-overlay border border-overlay-line p-0.5 shadow-overlay text-micro font-mono font-semibold text-ink-inverse">
            {(['2d', '3d'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMapMode(m)}
                className={`px-2 py-0.5 rounded-sm uppercase transition-colors ${
                  mapMode === m ? 'bg-accent text-ink-inverse' : 'text-ink-inverse/75 hover:text-ink-inverse'
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          <span className="px-2 py-1 rounded bg-overlay border border-overlay-line text-micro font-mono tabular text-ink-inverse shadow-overlay">
            Z {zoom.toFixed(1)}
          </span>

          <button
            type="button"
            onClick={toggleFullscreen}
            aria-label="Toggle fullscreen map"
            className="grid size-6 place-items-center rounded bg-overlay border border-overlay-line text-ink-inverse shadow-overlay hover:bg-overlay-bar"
          >
            {isFullscreen ? <Minimize2 className="size-3" /> : <Maximize2 className="size-3" />}
          </button>
        </div>
      </div>
    </div>
  );
}

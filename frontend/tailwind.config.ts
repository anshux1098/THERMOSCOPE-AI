import type { Config } from 'tailwindcss';

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#D0C7B8',
        gutter: '#D1CABA',
        surface: '#DDD8CC',
        topbar: '#E0DBCD',
        raised: '#F3EDE4',
        hover: '#E6E1D6',
        selected: '#DACAB9',
        line: {
          subtle: '#D4CDBD',
          DEFAULT: '#CFCBB8',
          strong: '#B5AE9F',
          focus: '#BC4A2B',
        },
        ink: {
          DEFAULT: '#211B12',
          2: '#5E574B',
          muted: '#8A8479',
          disabled: '#A39E92',
          inverse: '#F3EDE4',
        },
        accent: {
          DEFAULT: '#BC4A2B',
          hover: '#A84024',
          soft: '#DDC8B9',
        },
        control: '#464133',
        overlay: {
          DEFAULT: 'rgb(35 28 23 / 0.90)',
          bar: '#1A1814',
          line: 'rgb(255 255 255 / 0.10)',
        },
        ir: '#6910B7',
        critical: '#C72D34',
        warning: '#DE7C27',
        success: '#6F8756',
        info: '#4A86C6',
        fire: {
          spread: '#FE673B',
          path: '#F0C060',
          prob: '#CE2D36',
          scar: '#4A2318',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      fontSize: {
        micro: ['10px', { lineHeight: '12px' }],
        label: ['11px', { lineHeight: '14px' }],
        body: ['12px', { lineHeight: '16px' }],
        title: ['13px', { lineHeight: '16px', fontWeight: '600' }],
        kpi: ['16px', { lineHeight: '20px', fontWeight: '600', letterSpacing: '-0.01em' }],
        brand: ['16px', { lineHeight: '20px', fontWeight: '700', letterSpacing: '-0.01em' }],
      },
      borderRadius: {
        sm: '2px',
        DEFAULT: '4px',
        md: '6px',
        lg: '8px',
        pill: '9999px',
      },
      boxShadow: {
        none: 'none',
        overlay: '0 4px 12px rgb(20 14 8 / 0.25)',
      },
      spacing: {
        topbar: '36px',
        rail: '272px',
        timeline: '84px',
        charts: '112px',
        events: '192px',
      },
      transitionDuration: {
        swap: '200ms',
        expand: '450ms',
        pitch: '900ms',
        fly: '1400ms',
      },
    },
  },
  plugins: [],
} satisfies Config;

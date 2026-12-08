/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          DEFAULT: '#171B3B',
          light: '#232957',
          dark: '#0F1228',
        },
        violet: {
          DEFAULT: '#7656E8',
          light: '#8E74EE',
          dark: '#5C3ED1',
        },
        cyan: {
          DEFAULT: '#26B9DC',
          light: '#52CBE8',
          dark: '#1995B4',
        },
        cloud: {
          DEFAULT: '#F3F5FA',
          dark: '#E5E9F3',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        display: ['Plus Jakarta Sans', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      boxShadow: {
        soft: '0 4px 20px -2px rgba(23, 27, 59, 0.06)',
        card: '0 8px 30px -4px rgba(23, 27, 59, 0.08)',
      },
    },
  },
  plugins: [],
};

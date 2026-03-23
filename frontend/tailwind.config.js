/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    __dirname.replace(/\\/g, '/') + '/index.html',
    __dirname.replace(/\\/g, '/') + '/src/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    extend: {
      colors: {
        bg: {
          primary: '#0a0e1a',
          secondary: '#0f1623',
          card: '#141c2e',
          hover: '#1a2338',
          border: '#1e2a42',
        },
        accent: {
          DEFAULT: '#00d4aa',
          dim: '#00a882',
        },
        buy: {
          DEFAULT: '#00d084',
          dim: '#00a668',
        },
        sell: {
          DEFAULT: '#ff4d4f',
          dim: '#cc3d3e',
        },
        hold: {
          DEFAULT: '#ffa940',
          dim: '#cc8730',
        },
        text: {
          primary: '#e8eaf0',
          secondary: '#8892a4',
          muted: '#4a5568',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      boxShadow: {
        card: '0 4px 24px rgba(0,0,0,0.4)',
      },
    },
  },
  plugins: [],
}

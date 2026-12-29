/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./web/index.html', './web/*.js'],
  theme: {
    colors: {
      inherit: 'inherit', transparent: 'transparent', current: 'currentColor',
      canvas: '#f1f5f6', paper: '#ffffff', ink: '#142d3c', muted: '#516774',
      action: '#006d65', strong: '#00554f', fill: '#8ce2c1', tint: '#e5f5ef',
      rule: '#d9e2e6', field: '#788e99', danger: '#a22a23', warning: '#87420a'
    },
    fontFamily: {
      sans: ['"Segoe UI Variable Text"', '"Segoe UI"', '"Microsoft YaHei UI"', '"PingFang SC"', 'system-ui', 'sans-serif'],
      mono: ['"Cascadia Mono"', 'Consolas', 'ui-monospace', 'monospace']
    },
    extend: {
      borderRadius: {surface: '1.125rem', control: '.625rem'},
      maxWidth: {frame: '74rem'}
    }
  },
  plugins: []
};

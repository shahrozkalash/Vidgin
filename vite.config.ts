import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import path from 'path';
import {defineConfig} from 'vite';

export default defineConfig(() => {
  return {
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        '@': path.resolve('.'),
      },
    },
    server: {
      host: '0.0.0.0',
      port: 3000,
      // FAIL CLOSED (red-team fix 2026-12-18): allowedHosts:true
      // accepted ANY Host header, so a malicious site could use
      // DNS rebinding to read this dev server (source included)
      // from the developer's browser. Vite's default host check
      // (localhost/IPs) now applies. Only if a named preview
      // domain must reach the dev server, opt in explicitly:
      //   VIDGIN_ALLOW_ALL_HOSTS=true npm run dev
      ...(process.env.VIDGIN_ALLOW_ALL_HOSTS === 'true'
        ? {allowedHosts: true as const}
        : {}),
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
    preview: {
      // Same fail-closed host check as the dev server above.
      ...(process.env.VIDGIN_ALLOW_ALL_HOSTS === 'true'
        ? {allowedHosts: true as const}
        : {}),
    },
  };
});

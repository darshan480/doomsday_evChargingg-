/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        midnight: "#101827",
        deepnavy: "#172438",
        cyan: {
          electric: "#20C9E8",
        },
        volt: "#A3E635",
        violet: {
          ai: "#8B5CF6",
        },
        amber: {
          warn: "#F59E0B",
        },
        alert: "#F05252",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        display: ["Space Grotesk", "Inter", "system-ui", "sans-serif"],
      },
      boxShadow: {
        card: "0 12px 32px -12px rgba(2, 6, 23, 0.7)",
        glow: "0 0 24px -6px rgba(32, 201, 232, 0.25)",
      },
    },
  },
  plugins: [],
};

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          950: "#0c0d10",
          900: "#12141a",
          800: "#1a1d26",
          700: "#242833",
          600: "#323744",
        },
        mist: {
          100: "#e8eaef",
          300: "#a8afbc",
          500: "#6b7385",
        },
        pitch: {
          400: "#5fd68a",
          500: "#3dbf6e",
          600: "#2a9a55",
        },
        steel: {
          400: "#7eb6d4",
          500: "#4aa3c8",
          600: "#357fa0",
        },
        amber: {
          warn: "#e8a645",
        },
        coral: {
          bad: "#e85a5a",
        },
      },
      fontFamily: {
        display: ['"Space Grotesk"', "system-ui", "sans-serif"],
        sans: ['"IBM Plex Sans"', "system-ui", "sans-serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "monospace"],
      },
      boxShadow: {
        panel: "0 12px 40px rgba(0,0,0,0.35)",
      },
    },
  },
  plugins: [],
};

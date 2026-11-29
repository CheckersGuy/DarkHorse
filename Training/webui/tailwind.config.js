import animate from "tailwindcss-animate";

const c = (v) => `rgb(var(--${v}) / <alpha-value>)`;
/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        background: c("bg"), foreground: c("fg"), card: c("card"), muted: c("muted"),
        "muted-foreground": c("muted-fg"), border: c("border"), input: c("border"),
        primary: { DEFAULT: c("primary"), foreground: c("primary-fg") }, violet: c("violet"),
        good: c("good"), warn: c("warn"), bad: c("bad"), ring: c("primary"),
      },
      fontFamily: {
        sans: ["var(--font)"],
        mono: ["JetBrains Mono", "Cascadia Mono", "Consolas", "monospace"],
      },
      borderRadius: { xl: "var(--r-xl)", lg: "var(--r-lg)", md: "var(--r-md)", sm: "var(--r-sm)" },
      boxShadow: { card: "var(--shadow)", lift: "var(--shadow-lift)" },
      keyframes: { pulse2: { "0%": { boxShadow: "0 0 0 0 rgb(var(--good) / .55)" }, "70%": { boxShadow: "0 0 0 6px transparent" }, "100%": { boxShadow: "0 0 0 0 transparent" } } },
      animation: { pulse2: "pulse2 2s infinite" },
    },
  },
  plugins: [animate],
};

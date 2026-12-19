import tailwind from "@tailwindcss/vite";
export default {
  plugins: [tailwind()],
  server: {
    proxy: {
      "^/(qa|models?|metrics|tokenize|generate|chat|health)(/|[?]|$)":
        "http://127.0.0.1:8000",
    },
  },
};

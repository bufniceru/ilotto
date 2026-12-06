import { copyFile } from "node:fs/promises"
import { build } from "esbuild"

const assets = "../src/ilotto/gui_assets"
await build({
  entryPoints: ["src/app.tsx"],
  outfile: `${assets}/app.js`,
  bundle: true,
  minify: true,
  legalComments: "linked",
  jsx: "automatic",
  target: "es2022",
})
await copyFile("index.html", `${assets}/index.html`)
await copyFile("SHADCN-LICENSE.txt", `${assets}/SHADCN-LICENSE.txt`)

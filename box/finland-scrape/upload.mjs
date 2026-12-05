// Upload out/<season>.json to R2 as finland/scraped/<season>.json for the Fly pipeline.
// Credentials come from ~/.config/finland-scrape/r2.env (STORAGE_BUCKET, R2_ENDPOINT, STORAGE_ACCESS_KEY,
// STORAGE_SECRET_KEY, the same names as the Fly app's secrets). The file is written by Markus, never by a session.
import { S3Client, PutObjectCommand, HeadObjectCommand } from "@aws-sdk/client-s3";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const envFile = path.join(os.homedir(), ".config/finland-scrape/r2.env");
const env = Object.fromEntries(fs.readFileSync(envFile, "utf8").split("\n")
  .map(l => l.trim()).filter(l => l && !l.startsWith("#") && l.includes("="))
  .map(l => { const i = l.indexOf("="); return [l.slice(0, i).trim(), l.slice(i + 1).trim().replace(/^["']|["']$/g, "")]; }));
for (const k of ["STORAGE_BUCKET", "R2_ENDPOINT", "STORAGE_ACCESS_KEY", "STORAGE_SECRET_KEY"])
  if (!env[k]) throw new Error(`${k} missing in ${envFile}`);
const s3 = new S3Client({ region: "auto", endpoint: env.R2_ENDPOINT,
  credentials: { accessKeyId: env.STORAGE_ACCESS_KEY, secretAccessKey: env.STORAGE_SECRET_KEY } });
const OUT = path.join(path.dirname(new URL(import.meta.url).pathname), "out");
const current = "2026-2027";
for (const f of fs.readdirSync(OUT).filter(f => f.endsWith(".json")).sort()) {
  const season = f.replace(".json", ""), Key = `finland/scraped/${f}`;
  if (season !== current) {
    try { await s3.send(new HeadObjectCommand({ Bucket: env.STORAGE_BUCKET, Key })); console.log(`${Key}: already there`); continue; } catch {}
  }
  await s3.send(new PutObjectCommand({ Bucket: env.STORAGE_BUCKET, Key, Body: fs.readFileSync(path.join(OUT, f)), ContentType: "application/json" }));
  console.log(`${Key}: uploaded`);
}

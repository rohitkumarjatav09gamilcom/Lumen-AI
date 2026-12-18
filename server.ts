import "dotenv/config";
import express, { type Request, type Response } from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

const audioAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

type AllowedModel = "gemini-4-hydrogen" | "gemini-3.5-flash-lite";
type AllowedThinking = "low" | "medium" | "high";

interface IncomingImage {
  mimeType: string;
  base64: string;
}

interface IncomingMessage {
  role: "user" | "assistant";
  content: string;
  images?: IncomingImage[];
}

function getFriendlyErrorMessage(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  const lower = raw.toLowerCase();

  if (!process.env.GEMINI_API_KEY) {
    return {
      status: 500,
      message: "Gemini API key is not configured. Please check Settings > Secrets.",
    };
  }
  if (lower.includes("api_key_invalid") || lower.includes("permission_denied") || lower.includes("403")) {
    return {
      status: 403,
      message: "Invalid or unauthorized API key. Please check your key in Settings > Secrets.",
    };
  }
  if (lower.includes("resource_exhausted") || lower.includes("429") || lower.includes("quota") || lower.includes("rate limit")) {
    if (lower.includes("free tier") || lower.includes("requests per day")) {
      return {
        status: 429,
        message:
          "Daily Free Tier quota reached for this model. Switch to Lumen Fast or use a billing-enabled API key in Settings > Secrets.",
      };
    }
    return {
      status: 429,
      message: "Rate limit or quota reached. Please wait a moment and try again.",
    };
  }
  if (lower.includes("not_found") || lower.includes("404")) {
    return {
      status: 404,
      message: "The requested model endpoint was not found.",
    };
  }
  return {
    status: 500,
    message: raw || "An unexpected error occurred while contacting Gemini.",
  };
}

function sanitizeImageParts(images: unknown): Array<{ mimeType: string; base64: string }> {
  if (!Array.isArray(images)) return [];
  const valid: Array<{ mimeType: string; base64: string }> = [];
  for (const item of images.slice(0, 4)) {
    if (!item || typeof item !== "object") continue;
    const rawMime = (item as { mimeType?: unknown }).mimeType;
    const rawBase64 = (item as { base64?: unknown }).base64;
    if (typeof rawMime !== "string" || typeof rawBase64 !== "string") continue;
    const mimeType = rawMime.split(";")[0].trim().toLowerCase();
    if (!mimeType.startsWith("image/") || rawBase64.length === 0) continue;
    valid.push({ mimeType, base64: rawBase64 });
  }
  return valid;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "25mb" }));

  // Handle CORS and preflight cleanly for /api/* routes
  app.use("/api", (req: Request, res: Response, next) => {
    const origin = req.headers.origin;
    if (origin) {
      res.setHeader("Access-Control-Allow-Origin", origin);
      res.setHeader("Vary", "Origin");
      res.setHeader("Access-Control-Allow-Credentials", "true");
    }
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
    if (req.method === "OPTIONS") {
      res.status(204).end();
      return;
    }
    next();
  });

  app.get("/api/health", (_req: Request, res: Response) => {
    res.json({ ok: true });
  });

  app.post("/api/chat", async (req: Request, res: Response) => {
    const body = req.body as {
      messages?: IncomingMessage[];
      model?: string;
      thinkingLevel?: string;
      systemInstruction?: string;
    };

    const messages = Array.isArray(body?.messages)
      ? body.messages
          .map((m) => {
            if (!m || (m.role !== "user" && m.role !== "assistant")) return null;
            const content = typeof m.content === "string" ? m.content : "";
            const images = m.role === "user" ? sanitizeImageParts(m.images) : [];
            if (content.trim().length === 0 && images.length === 0) return null;
            return { role: m.role, content, images };
          })
          .filter((m): m is NonNullable<typeof m> => m !== null)
      : [];

    if (messages.length === 0) {
      res.status(400).json({ error: "At least one message or image is required." });
      return;
    }

    const model: AllowedModel =
      body?.model === "gemini-3.5-flash-lite"
        ? "gemini-3.5-flash-lite"
        : "gemini-4-hydrogen";

    const thinkingLevel: AllowedThinking | undefined =
      model === "gemini-4-hydrogen" &&
      (body?.thinkingLevel === "low" ||
        body?.thinkingLevel === "medium" ||
        body?.thinkingLevel === "high")
        ? body.thinkingLevel
        : undefined;

    const systemInstruction =
      typeof body?.systemInstruction === "string" && body.systemInstruction.trim()
        ? body.systemInstruction.trim().slice(0, 4000)
        : "You are Lumen, a thoughtful, bilingual (English & Hindi) AI assistant. Reply naturally in the same language the user uses (English, Hindi, or Hinglish) and format responses cleanly with Markdown when helpful.";

    const inputSteps = messages.map((msg) => {
      if (msg.role === "assistant") {
        return {
          type: "model_output" as const,
          content: [{ type: "text" as const, text: msg.content }],
        };
      }

      const contentParts: Array<
        | { type: "image"; mime_type: string; data: string }
        | { type: "text"; text: string }
      > = msg.images.map((img) => ({
        type: "image" as const,
        mime_type: img.mimeType,
        data: img.base64,
      }));

      const textValue =
        msg.content.trim() ||
        "Please analyze the attached image(s) and share what you observe.";
      contentParts.push({ type: "text" as const, text: textValue });

      return {
        type: "user_input" as const,
        content: contentParts,
      };
    });

    let closed = false;
    let keepaliveTimer: ReturnType<typeof setInterval> | null = null;

    const clearKeepalive = () => {
      if (keepaliveTimer) {
        clearInterval(keepaliveTimer);
        keepaliveTimer = null;
      }
    };

    res.on("close", () => {
      if (!res.writableEnded) {
        closed = true;
      }
      clearKeepalive();
    });

    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("X-Accel-Buffering", "no");
    res.flushHeaders?.();
    res.write(": connected\n\n");

    keepaliveTimer = setInterval(() => {
      if (!closed && !res.writableEnded) {
        try {
          res.write(": keepalive\n\n");
        } catch {
          closed = true;
          clearKeepalive();
        }
      }
    }, 5000);

    try {
      const stream = await ai.interactions.create({
        model,
        input: inputSteps,
        system_instruction: systemInstruction,
        ...(thinkingLevel
          ? { generation_config: { thinking_level: thinkingLevel } }
          : {}),
        stream: true,
        store: false,
      });

      for await (const event of stream) {
        if (closed || res.writableEnded) break;
        if (
          event.event_type === "step.delta" &&
          event.delta.type === "text" &&
          event.delta.text
        ) {
          res.write(
            `data: ${JSON.stringify({ type: "delta", text: event.delta.text })}\n\n`
          );
        }
      }

      if (!closed && !res.writableEnded) {
        res.write(`data: ${JSON.stringify({ type: "done" })}\n\n`);
        res.end();
      }
    } catch (err) {
      if (closed || res.writableEnded) return;
      const { message } = getFriendlyErrorMessage(err);
      try {
        res.write(`data: ${JSON.stringify({ type: "error", message })}\n\n`);
        res.end();
      } catch {
        // Socket already closed
      }
    } finally {
      clearKeepalive();
    }
  });

  app.post("/api/title", async (req: Request, res: Response) => {
    const body = req.body as {
      userMessage?: string;
      assistantMessage?: string;
    };
    const userMessage = typeof body?.userMessage === "string" ? body.userMessage.slice(0, 600) : "";
    const assistantMessage =
      typeof body?.assistantMessage === "string" ? body.assistantMessage.slice(0, 600) : "";

    if (!userMessage) {
      res.status(400).json({ error: "userMessage is required." });
      return;
    }

    try {
      const interaction = await ai.interactions.create({
        model: "gemini-3.5-flash-lite",
        system_instruction:
          "Generate a concise, descriptive 3 to 6 word title for this chat conversation. Return only the title text with no quotes, no markdown, and no trailing period.",
        input: `User: ${userMessage}\nAssistant: ${assistantMessage}`,
        store: false,
      });

      const title = (interaction.output_text || "")
        .replace(/^["'`]+|["'`]+$/g, "")
        .replace(/\.+$/, "")
        .trim()
        .slice(0, 64);

      res.json({ title: title || userMessage.slice(0, 44) });
    } catch (err) {
      const { status, message } = getFriendlyErrorMessage(err);
      res.status(status).json({ error: message });
    }
  });

  app.post("/api/transcribe", async (req: Request, res: Response) => {
    const body = req.body as {
      audioBase64?: string;
      mimeType?: string;
      language?: string;
    };

    if (!body?.audioBase64 || typeof body.audioBase64 !== "string") {
      res.status(400).json({ error: "Audio payload is required." });
      return;
    }

    const rawMime = typeof body.mimeType === "string" ? body.mimeType : "audio/webm";
    const normalizedMime = rawMime.split(";")[0].trim() || "audio/webm";
    const langHint =
      body.language === "hi-IN"
        ? "The speaker is speaking in Hindi (use natural Devanagari script, or English words where spoken). "
        : body.language === "en-IN"
          ? "The speaker is speaking in English. "
          : "The speaker may speak in English, Hindi, or Hinglish; transcribe accurately in the language spoken (Devanagari for Hindi, Latin for English). ";

    try {
      const interaction = await audioAi.interactions.create({
        model: "gemini-3.5-transcribe",
        input: [
          {
            type: "audio",
            data: body.audioBase64,
            mime_type: normalizedMime,
          },
          {
            type: "text",
            text: `${langHint}Transcribe this spoken audio accurately with natural punctuation. Output only the spoken words.`,
          },
        ],
        store: false,
      });

      const text = (interaction.output_text || "").trim();
      res.json({ text });
    } catch (err) {
      const { status, message } = getFriendlyErrorMessage(err);
      res.status(status).json({ error: message });
    }
  });

  app.post("/api/tts", async (req: Request, res: Response) => {
    const body = req.body as {
      text?: string;
      voice?: string;
      language?: string;
    };

    const rawText = typeof body?.text === "string" ? body.text.trim() : "";
    if (!rawText) {
      res.status(400).json({ error: "Text is required for speech synthesis." });
      return;
    }

    // Strip dense markdown markers for cleaner spoken output
    const cleanText = rawText
      .replace(/```[\s\S]*?```/g, " [code block omitted] ")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/[#*_~>]/g, "")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 3500);

    const allowedVoices = new Set(["Puck", "Charon", "Kore", "Fenrir", "Zephyr"]);
    const voice =
      typeof body?.voice === "string" && allowedVoices.has(body.voice)
        ? body.voice
        : "Kore";

    const hasDevanagari = /[\u0900-\u097F]/.test(cleanText);
    const ttsLanguage =
      body?.language === "hi-IN" || hasDevanagari ? "hi-IN" : "en-US";

    try {
      const interaction = await audioAi.interactions.create({
        model: "gemini-3.8-flash-lite-tts",
        input: [
          {
            type: "text",
            text: cleanText,
          },
        ],
        response_format: { type: "audio" },
        generation_config: {
          speech_config: [
            {
              language: ttsLanguage,
              voice,
            },
          ],
        },
        store: false,
      });

      const audio = interaction.output_audio;
      if (!audio?.data) {
        res.status(502).json({ error: "No audio returned by speech model." });
        return;
      }

      res.json({
        audioBase64: audio.data,
        mimeType: audio.mime_type || "audio/wav",
      });
    } catch (err) {
      const { status, message } = getFriendlyErrorMessage(err);
      res.status(status).json({ error: message });
    }
  });

  interface AndroidAppEntry {
    id: string;
    displayName: string;
    aliases: string[];
    packageName?: string;
    websiteUrl?: string;
    isSystemApp?: boolean;
    requiresNativeCompanion?: boolean;
    nativeLimitationNote?: string;
    buildAppLink: (query?: string) => string;
    buildIntentUri: (query?: string) => string;
    requiredPermission: string;
  }

  const ANDROID_APP_REGISTRY: AndroidAppEntry[] = [
    {
      id: "instagram",
      displayName: "Instagram",
      aliases: ["instagram", "insta", "ig", "इंस्टाग्राम", "इंस्टा"],
      packageName: "com.instagram.android",
      websiteUrl: "https://www.instagram.com/",
      requiredPermission: "Android App Link / Intent (com.instagram.android)",
      nativeLimitationNote:
        "Browsers cannot verify in advance whether Instagram is installed or auto-launch it without a tap. If Instagram is not installed, use Official Website.",
      buildAppLink: () => "https://www.instagram.com/",
      buildIntentUri: () =>
        `intent://instagram.com/#Intent;scheme=https;package=com.instagram.android;S.browser_fallback_url=${encodeURIComponent("https://www.instagram.com/")};end`,
    },
    {
      id: "youtube",
      displayName: "YouTube",
      aliases: ["youtube", "yt", "you tube", "यूट्यूब"],
      packageName: "com.google.android.youtube",
      websiteUrl: "https://www.youtube.com/",
      requiredPermission: "Android App Link / Intent (com.google.android.youtube)",
      nativeLimitationNote:
        "Tapping Open App triggers YouTube via Android Intent with automatic fallback to youtube.com if the app is not installed.",
      buildAppLink: (q) =>
        q
          ? `https://www.youtube.com/results?search_query=${encodeURIComponent(q)}`
          : "https://www.youtube.com/",
      buildIntentUri: (q) => {
        const fallback = q
          ? `https://www.youtube.com/results?search_query=${encodeURIComponent(q)}`
          : "https://www.youtube.com/";
        const pathPart = q
          ? `www.youtube.com/results?search_query=${encodeURIComponent(q)}`
          : "www.youtube.com/";
        return `intent://${pathPart}#Intent;scheme=https;package=com.google.android.youtube;S.browser_fallback_url=${encodeURIComponent(fallback)};end`;
      },
    },
    {
      id: "whatsapp",
      displayName: "WhatsApp",
      aliases: ["whatsapp", "whats app", "wa", "व्हाट्सएप", "वाट्सएप"],
      packageName: "com.whatsapp",
      websiteUrl: "https://web.whatsapp.com/",
      requiredPermission: "Android Intent / Deep Link (com.whatsapp)",
      nativeLimitationNote:
        "Sending messages directly or reading your WhatsApp contacts list requires a native Android companion app.",
      buildAppLink: () => "https://wa.me/",
      buildIntentUri: () =>
        `intent://send#Intent;scheme=whatsapp;package=com.whatsapp;S.browser_fallback_url=${encodeURIComponent("https://web.whatsapp.com/")};end`,
    },
    {
      id: "maps",
      displayName: "Google Maps",
      aliases: ["google maps", "maps", "map", "गूगल मैप्स", "मैप्स"],
      packageName: "com.google.android.apps.maps",
      websiteUrl: "https://maps.google.com/",
      requiredPermission: "ACCESS_FINE_LOCATION (in Google Maps) · Intent",
      nativeLimitationNote:
        "Hands off to Google Maps on Android or opens maps.google.com in your browser if the app is unavailable.",
      buildAppLink: (q) =>
        q
          ? `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(q)}`
          : "https://maps.google.com/",
      buildIntentUri: (q) => {
        const fallback = q
          ? `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(q)}`
          : "https://maps.google.com/";
        const pathPart = q
          ? `maps.google.com/?q=${encodeURIComponent(q)}`
          : "maps.google.com/";
        return `intent://${pathPart}#Intent;scheme=https;package=com.google.android.apps.maps;S.browser_fallback_url=${encodeURIComponent(fallback)};end`;
      },
    },
    {
      id: "spotify",
      displayName: "Spotify",
      aliases: ["spotify", "स्पॉटिफाई"],
      packageName: "com.spotify.music",
      websiteUrl: "https://open.spotify.com/",
      requiredPermission: "Android App Link / Intent (com.spotify.music)",
      buildAppLink: (q) =>
        q
          ? `https://open.spotify.com/search/${encodeURIComponent(q)}`
          : "https://open.spotify.com/",
      buildIntentUri: (q) => {
        const fallback = q
          ? `https://open.spotify.com/search/${encodeURIComponent(q)}`
          : "https://open.spotify.com/";
        const pathPart = q
          ? `open.spotify.com/search/${encodeURIComponent(q)}`
          : "open.spotify.com/";
        return `intent://${pathPart}#Intent;scheme=https;package=com.spotify.music;S.browser_fallback_url=${encodeURIComponent(fallback)};end`;
      },
    },
    {
      id: "gmail",
      displayName: "Gmail",
      aliases: ["gmail", "mail", "email", "जीमेल"],
      packageName: "com.google.android.gm",
      websiteUrl: "https://mail.google.com/",
      requiredPermission: "Android Intent / App Link (com.google.android.gm)",
      buildAppLink: () => "https://mail.google.com/",
      buildIntentUri: () =>
        `intent://mail.google.com/#Intent;scheme=https;package=com.google.android.gm;S.browser_fallback_url=${encodeURIComponent("https://mail.google.com/")};end`,
    },
    {
      id: "chrome",
      displayName: "Google Chrome",
      aliases: ["chrome", "google chrome", "browser", "क्रोम"],
      packageName: "com.android.chrome",
      websiteUrl: "https://www.google.com/",
      requiredPermission: "Android Intent (com.android.chrome)",
      buildAppLink: () => "https://www.google.com/",
      buildIntentUri: () =>
        `intent://www.google.com/#Intent;scheme=https;package=com.android.chrome;S.browser_fallback_url=${encodeURIComponent("https://www.google.com/")};end`,
    },
    {
      id: "telegram",
      displayName: "Telegram",
      aliases: ["telegram", "टेलीग्राम"],
      packageName: "org.telegram.messenger",
      websiteUrl: "https://web.telegram.org/",
      requiredPermission: "Android Intent (org.telegram.messenger)",
      buildAppLink: () => "https://web.telegram.org/",
      buildIntentUri: () =>
        `intent://resolve#Intent;scheme=tg;package=org.telegram.messenger;S.browser_fallback_url=${encodeURIComponent("https://web.telegram.org/")};end`,
    },
    {
      id: "facebook",
      displayName: "Facebook",
      aliases: ["facebook", "fb", "फेसबुक"],
      packageName: "com.facebook.katana",
      websiteUrl: "https://www.facebook.com/",
      requiredPermission: "Android App Link / Intent (com.facebook.katana)",
      buildAppLink: () => "https://www.facebook.com/",
      buildIntentUri: () =>
        `intent://www.facebook.com/#Intent;scheme=https;package=com.facebook.katana;S.browser_fallback_url=${encodeURIComponent("https://www.facebook.com/")};end`,
    },
    {
      id: "x",
      displayName: "X (Twitter)",
      aliases: ["twitter", "x", "ट्विटर"],
      packageName: "com.twitter.android",
      websiteUrl: "https://x.com/",
      requiredPermission: "Android App Link / Intent (com.twitter.android)",
      buildAppLink: () => "https://x.com/",
      buildIntentUri: () =>
        `intent://x.com/#Intent;scheme=https;package=com.twitter.android;S.browser_fallback_url=${encodeURIComponent("https://x.com/")};end`,
    },
    {
      id: "netflix",
      displayName: "Netflix",
      aliases: ["netflix", "नेटफ्लिक्स"],
      packageName: "com.netflix.mediaclient",
      websiteUrl: "https://www.netflix.com/",
      requiredPermission: "Android App Link / Intent (com.netflix.mediaclient)",
      buildAppLink: () => "https://www.netflix.com/",
      buildIntentUri: () =>
        `intent://www.netflix.com/#Intent;scheme=https;package=com.netflix.mediaclient;S.browser_fallback_url=${encodeURIComponent("https://www.netflix.com/")};end`,
    },
    {
      id: "amazon",
      displayName: "Amazon",
      aliases: ["amazon", "अमेज़न", "अमेजन"],
      packageName: "in.amazon.mShop.android.shopping",
      websiteUrl: "https://www.amazon.in/",
      requiredPermission: "Android App Link / Intent (Amazon)",
      buildAppLink: () => "https://www.amazon.in/",
      buildIntentUri: () =>
        `intent://www.amazon.in/#Intent;scheme=https;package=in.amazon.mShop.android.shopping;S.browser_fallback_url=${encodeURIComponent("https://www.amazon.in/")};end`,
    },
    {
      id: "flipkart",
      displayName: "Flipkart",
      aliases: ["flipkart", "फ्लिपकार्ट"],
      packageName: "com.flipkart.android",
      websiteUrl: "https://www.flipkart.com/",
      requiredPermission: "Android App Link / Intent (com.flipkart.android)",
      buildAppLink: () => "https://www.flipkart.com/",
      buildIntentUri: () =>
        `intent://www.flipkart.com/#Intent;scheme=https;package=com.flipkart.android;S.browser_fallback_url=${encodeURIComponent("https://www.flipkart.com/")};end`,
    },
    {
      id: "zomato",
      displayName: "Zomato",
      aliases: ["zomato", "ज़ोमैटो", "जोमैटो"],
      packageName: "com.application.zomato",
      websiteUrl: "https://www.zomato.com/",
      requiredPermission: "Android App Link / Intent (com.application.zomato)",
      buildAppLink: () => "https://www.zomato.com/",
      buildIntentUri: () =>
        `intent://www.zomato.com/#Intent;scheme=https;package=com.application.zomato;S.browser_fallback_url=${encodeURIComponent("https://www.zomato.com/")};end`,
    },
    {
      id: "swiggy",
      displayName: "Swiggy",
      aliases: ["swiggy", "स्विगी"],
      packageName: "in.swiggy.android",
      websiteUrl: "https://www.swiggy.com/",
      requiredPermission: "Android App Link / Intent (in.swiggy.android)",
      buildAppLink: () => "https://www.swiggy.com/",
      buildIntentUri: () =>
        `intent://www.swiggy.com/#Intent;scheme=https;package=in.swiggy.android;S.browser_fallback_url=${encodeURIComponent("https://www.swiggy.com/")};end`,
    },
    {
      id: "uber",
      displayName: "Uber",
      aliases: ["uber", "उबर"],
      packageName: "com.ubercab",
      websiteUrl: "https://m.uber.com/",
      requiredPermission: "Android App Link / Intent (com.ubercab)",
      buildAppLink: () => "https://m.uber.com/",
      buildIntentUri: () =>
        `intent://m.uber.com/#Intent;scheme=https;package=com.ubercab;S.browser_fallback_url=${encodeURIComponent("https://m.uber.com/")};end`,
    },
    {
      id: "gpay",
      displayName: "Google Pay",
      aliases: ["google pay", "gpay", "g pay", "जीपे"],
      packageName: "com.google.android.apps.nbu.paisa.user",
      websiteUrl: "https://pay.google.com/",
      requiredPermission: "Android Intent (Google Pay)",
      buildAppLink: () => "https://pay.google.com/",
      buildIntentUri: () =>
        `intent://pay.google.com/#Intent;scheme=https;package=com.google.android.apps.nbu.paisa.user;S.browser_fallback_url=${encodeURIComponent("https://pay.google.com/")};end`,
    },
    {
      id: "phonepe",
      displayName: "PhonePe",
      aliases: ["phonepe", "phone pe", "फोनपे"],
      packageName: "com.phonepe.app",
      websiteUrl: "https://www.phonepe.com/",
      requiredPermission: "Android Intent (com.phonepe.app)",
      buildAppLink: () => "https://www.phonepe.com/",
      buildIntentUri: () =>
        `intent://#Intent;package=com.phonepe.app;S.browser_fallback_url=${encodeURIComponent("https://www.phonepe.com/")};end`,
    },
    {
      id: "paytm",
      displayName: "Paytm",
      aliases: ["paytm", "पेटीएम"],
      packageName: "net.one97.paytm",
      websiteUrl: "https://paytm.com/",
      requiredPermission: "Android Intent (net.one97.paytm)",
      buildAppLink: () => "https://paytm.com/",
      buildIntentUri: () =>
        `intent://#Intent;package=net.one97.paytm;S.browser_fallback_url=${encodeURIComponent("https://paytm.com/")};end`,
    },
    {
      id: "calendar",
      displayName: "Google Calendar",
      aliases: ["calendar", "google calendar", "कैलेंडर"],
      packageName: "com.google.android.calendar",
      websiteUrl: "https://calendar.google.com/",
      requiredPermission: "Android App Link / Intent (Calendar)",
      buildAppLink: () => "https://calendar.google.com/",
      buildIntentUri: () =>
        `intent://calendar.google.com/#Intent;scheme=https;package=com.google.android.calendar;S.browser_fallback_url=${encodeURIComponent("https://calendar.google.com/")};end`,
    },
    {
      id: "photos",
      displayName: "Google Photos",
      aliases: ["google photos", "photos", "gallery", "गैलरी", "फोटो"],
      packageName: "com.google.android.apps.photos",
      websiteUrl: "https://photos.google.com/",
      requiredPermission: "READ_MEDIA_IMAGES / App Link (Google Photos)",
      buildAppLink: () => "https://photos.google.com/",
      buildIntentUri: () =>
        `intent://photos.google.com/#Intent;scheme=https;package=com.google.android.apps.photos;S.browser_fallback_url=${encodeURIComponent("https://photos.google.com/")};end`,
    },
    {
      id: "camera",
      displayName: "Camera",
      aliases: ["camera", "cam", "कैमरा"],
      isSystemApp: true,
      requiresNativeCompanion: true,
      requiredPermission: "CAMERA · Android System Camera Intent",
      nativeLimitationNote:
        "Mobile browsers often restrict direct system Camera intents. Guaranteed Camera app launch requires a native Android companion app (or tap + Take Photo inside Lumen).",
      buildAppLink: () =>
        "intent:#Intent;action=android.media.action.STILL_IMAGE_CAMERA;end",
      buildIntentUri: () =>
        "intent:#Intent;action=android.media.action.STILL_IMAGE_CAMERA;end",
    },
    {
      id: "settings",
      displayName: "Android Settings",
      aliases: ["settings", "setting", "android settings", "सेटिंग्स", "सेटिंग"],
      isSystemApp: true,
      requiresNativeCompanion: true,
      requiredPermission: "Android Settings Intent (Native Companion recommended)",
      nativeLimitationNote:
        "Opening Android Settings or toggling Wi-Fi, Bluetooth, or Flashlight directly requires a native Android companion app.",
      buildAppLink: () =>
        "intent:#Intent;action=android.settings.SETTINGS;end",
      buildIntentUri: () =>
        "intent:#Intent;action=android.settings.SETTINGS;end",
    },
    {
      id: "phone",
      displayName: "Phone Dialer",
      aliases: ["phone", "dialer", "phone app", "फोन", "डायलर"],
      isSystemApp: true,
      requiresNativeCompanion: true,
      requiredPermission: "CALL_PHONE / Dialer Intent (tel:)",
      nativeLimitationNote:
        "Browsers can open the Phone dialer (tel:) after your tap, while placing direct calls or reading Contacts requires a native Android companion app.",
      buildAppLink: () => "tel:",
      buildIntentUri: () => "tel:",
    },
    {
      id: "messages",
      displayName: "Messages",
      aliases: ["messages", "sms", "text messages", "मैसेज", "एसएमएस"],
      isSystemApp: true,
      requiresNativeCompanion: true,
      requiredPermission: "SEND_SMS / Messages Intent (sms:)",
      nativeLimitationNote:
        "Browsers can open the Messages app (sms:) with a pre-filled draft, while silent SMS sending or Contacts lookup requires a native Android companion app.",
      buildAppLink: () => "sms:",
      buildIntentUri: () => "sms:",
    },
    {
      id: "calculator",
      displayName: "Calculator",
      aliases: ["calculator", "calc", "कैलकुलेटर"],
      packageName: "com.google.android.calculator",
      isSystemApp: true,
      requiresNativeCompanion: true,
      requiredPermission: "QUERY_ALL_PACKAGES (Native Android Companion required)",
      nativeLimitationNote:
        "System apps like Calculator have no web App Link and vary by phone manufacturer, so launching them reliably requires a native Android companion app.",
      buildAppLink: () =>
        "intent:#Intent;action=android.intent.action.MAIN;category=android.intent.category.APP_CALCULATOR;end",
      buildIntentUri: () =>
        "intent:#Intent;action=android.intent.action.MAIN;category=android.intent.category.APP_CALCULATOR;end",
    },
  ];

  function findAppInRegistry(nameOrPhrase: string): AndroidAppEntry | undefined {
    const clean = nameOrPhrase
      .trim()
      .toLowerCase()
      .replace(/[^\p{L}\p{M}\p{N}\s]/gu, " ")
      .replace(/\s+/g, " ")
      .trim();
    if (!clean) return undefined;

    for (const entry of ANDROID_APP_REGISTRY) {
      if (entry.aliases.some((alias) => alias === clean)) {
        return entry;
      }
    }
    for (const entry of ANDROID_APP_REGISTRY) {
      if (
        entry.aliases.some(
          (alias) =>
            clean === `${alias} app` ||
            clean.includes(` ${alias} `) ||
            clean.startsWith(`${alias} `) ||
            clean.endsWith(` ${alias}`)
        )
      ) {
        return entry;
      }
    }
    return undefined;
  }

  function buildOpenAppPayload(
    appInput: string,
    query?: string,
    preferHindi?: boolean
  ) {
    const actionId = `act_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
    const matched = findAppInRegistry(appInput);

    if (matched) {
      const uri = matched.buildAppLink(query);
      const intentUri = matched.buildIntentUri(query);
      const title = `Open ${matched.displayName}`;
      const description = preferHindi
        ? `${matched.displayName} खोलने के लिए नीचे 'Open App' पर टैप करें।${matched.websiteUrl ? " यदि ऐप इंस्टॉल नहीं है, तो आप आधिकारिक वेबसाइट खोल सकते हैं।" : ""}`
        : `Tap Open App below to launch ${matched.displayName} on Android.${matched.websiteUrl ? " If it is not installed, you can open its official website." : ""}`;

      return {
        intentType: "open_app" as const,
        replyText: description,
        action: {
          id: actionId,
          intentType: "open_app" as const,
          title,
          description,
          appName: matched.displayName,
          packageName: matched.packageName,
          query: query || undefined,
          uri,
          intentUri,
          fallbackUri: intentUri !== uri ? intentUri : undefined,
          websiteUrl: matched.websiteUrl,
          sensitive: false,
          requiresNativeCompanion: Boolean(matched.requiresNativeCompanion),
          nativeLimitationNote:
            matched.nativeLimitationNote ||
            "Browsers cannot inspect your installed apps list beforehand; Android resolves the Intent or falls back to the official website.",
          requiredPermission: matched.requiredPermission,
          status: "pending" as const,
        },
      };
    }

    const cleanName = appInput.trim().slice(0, 60) || "App";
    const searchUrl = `https://www.google.com/search?q=${encodeURIComponent(`${cleanName} official website`)}`;
    const description = preferHindi
      ? `${cleanName} वेब ब्राउज़र की ज्ञात ऐप सूची में नहीं मिला। किसी भी इंस्टॉल किए गए ऐप को पहचानने और लॉन्च करने के लिए नेटिव Android companion ऐप की आवश्यकता होती है; आप नीचे आधिकारिक वेबसाइट खोज सकते हैं।`
      : `${cleanName} is not in Lumen's verified web App Link list. Detecting arbitrary installed apps requires a native Android companion app, or you can open its official website search below.`;

    return {
      intentType: "open_app" as const,
      replyText: description,
      action: {
        id: actionId,
        intentType: "open_app" as const,
        title: `Open ${cleanName}`,
        description,
        appName: cleanName,
        query: query || undefined,
        uri: searchUrl,
        websiteUrl: searchUrl,
        sensitive: false,
        requiresNativeCompanion: true,
        nativeLimitationNote:
          "Web browsers cannot query Android PackageManager (QUERY_ALL_PACKAGES) to look up unknown installed apps; a native Android companion app is required.",
        requiredPermission: "QUERY_ALL_PACKAGES (Native Android Companion required)",
        status: "pending" as const,
      },
    };
  }

  function detectFastOpenAppCommand(rawText: string) {
    const text = rawText.trim();
    const hasDevanagari = /[\u0900-\u097F]/.test(text);

    // Match Hinglish/Hindi suffix verbs: "Instagram kholo", "YouTube open karo", "Camera chalu karo", "कैमरा खोलो"
    const suffixMatch =
      /^(?:please\s+|hey\s+lumen[\s,]*|ok\s+lumen[\s,]*|lumen[\s,]+)?(.+?)(?:\s+app)?\s+(?:kholo|khol\s+do|kholna|kholiye|open\s+karo|open\s+kar\s+do|chalu\s+karo|chalao|start\s+karo|launch\s+karo|खोलो|खोल\s+दो|खोलिए|चलाओ|चालू\s+करो)[.!?।]*$/i.exec(
        text
      );

    // Match English prefix verbs: "Open Instagram", "Launch YouTube", "Start Camera"
    const prefixMatch =
      /^(?:please\s+|hey\s+lumen[\s,]*|ok\s+lumen[\s,]*|lumen[\s,]+)?(?:open|launch|start)\s+(?:the\s+)?(.+?)(?:\s+app)?[.!?।]*$/i.exec(
        text
      );

    const candidate = (suffixMatch?.[1] || prefixMatch?.[1] || "").trim();
    if (!candidate || candidate.split(/\s+/).length > 4) {
      return null;
    }

    // Avoid hijacking "open youtube and search ..." or complex multi-clause sentences
    if (/\b(?:and|or|pe|par|mein|me|for|to|with|search)\b/i.test(candidate)) {
      const matchedFirst = findAppInRegistry(candidate);
      if (!matchedFirst) return null;
    }

    return buildOpenAppPayload(candidate, undefined, hasDevanagari);
  }

  app.post("/api/assistant/intent", async (req: Request, res: Response) => {
    const body = req.body as {
      text?: string;
      hasImages?: boolean;
    };

    const text = typeof body?.text === "string" ? body.text.trim() : "";
    if (!text || body?.hasImages) {
      res.json({ intentType: "chat" });
      return;
    }

    // 1. Instant deterministic match for direct Hindi/Hinglish/English app launch commands
    const fastAppLaunch = detectFastOpenAppCommand(text);
    if (fastAppLaunch) {
      res.json(fastAppLaunch);
      return;
    }

    interface ParsedIntent {
      intentType:
        | "chat"
        | "open_app"
        | "make_call"
        | "send_message"
        | "send_email"
        | "navigate"
        | "web_search";
      appName?: string;
      recipient?: string;
      phoneNumber?: string;
      messageText?: string;
      query?: string;
      confirmationPrompt?: string;
    }

    try {
      const interaction = await ai.interactions.create({
        model: "gemini-3.5-flash-lite",
        system_instruction: [
          "You classify natural user commands in English, Hindi, or Hinglish for an Android voice assistant.",
          "Return intentType='chat' for general questions, explanations, coding, writing, or conversation.",
          "Only return a device/app intent when the user clearly asks to open an app (e.g. 'Instagram kholo', 'YouTube kholo', 'Camera kholo'), call someone, send an SMS/WhatsApp/email message, navigate somewhere, or search YouTube/Spotify/Google.",
          "Supported apps include Instagram, YouTube, WhatsApp, Google Maps, Phone, Messages, Gmail, Spotify, Chrome, Camera, Settings, Calendar, Telegram, Facebook, X, Netflix, Amazon, Flipkart, Zomato, Swiggy, Uber, Google Pay, PhonePe, Paytm, Google Photos, Calculator.",
          "Write confirmationPrompt in the user's language (Hindi if they spoke Hindi/Devanagari, English otherwise), asking the user to tap the button to confirm—NEVER claim the app has already been opened.",
        ].join(" "),
        input: text.slice(0, 1000),
        store: false,
        response_format: {
          type: "text",
          mime_type: "application/json",
          schema: {
            type: "object",
            properties: {
              intentType: {
                type: "string",
                enum: [
                  "chat",
                  "open_app",
                  "make_call",
                  "send_message",
                  "send_email",
                  "navigate",
                  "web_search",
                ],
              },
              appName: { type: "string" },
              recipient: { type: "string" },
              phoneNumber: { type: "string" },
              messageText: { type: "string" },
              query: { type: "string" },
              confirmationPrompt: { type: "string" },
            },
            required: ["intentType"],
          },
        },
      });

      const rawJson = (interaction.output_text || "{}").trim();
      const parsed = JSON.parse(rawJson) as ParsedIntent;

      if (!parsed.intentType || parsed.intentType === "chat") {
        res.json({ intentType: "chat" });
        return;
      }

      const appRaw = (parsed.appName || "").trim();
      const appLower = appRaw.toLowerCase();
      const recipient = (parsed.recipient || "").trim();
      const phone = (parsed.phoneNumber || "").replace(/[^+\d]/g, "");
      const msgBody = (parsed.messageText || "").trim();
      const query = (parsed.query || "").trim();
      const hasDevanagari = /[\u0900-\u097F]/.test(text);

      if (parsed.intentType === "open_app") {
        res.json(buildOpenAppPayload(appRaw || query || text, query || undefined, hasDevanagari));
        return;
      }

      const actionId = `act_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

      let uri = "";
      let intentUri: string | undefined;
      let fallbackUri: string | undefined;
      let websiteUrl: string | undefined;
      let packageName: string | undefined;
      let title = "Confirm Action";
      let description = parsed.confirmationPrompt || "Please confirm this action below.";
      let sensitive = false;
      let requiresNativeCompanion = false;
      let nativeLimitationNote: string | undefined;
      let requiredPermission = "Android App Intent";

      if (parsed.intentType === "make_call") {
        sensitive = true;
        requiresNativeCompanion = true;
        const target = phone || recipient;
        uri = phone ? `tel:${phone}` : "tel:";
        intentUri = uri;
        title = target ? `Call ${target}` : "Open Phone Dialer";
        requiredPermission = "CALL_PHONE / Phone Dialer (tel:)";
        nativeLimitationNote =
          "Web browsers can open your Android Phone dialer after confirmation, whereas reading Contacts or dialing without tapping Call requires a native Android companion app.";
        if (!parsed.confirmationPrompt) {
          description = phone
            ? `Tap Confirm below to open the Phone dialer for ${recipient ? `${recipient} (${phone})` : phone}.`
            : `Tap Confirm below to open the Phone dialer${recipient ? ` for ${recipient}` : ""}.`;
        }
      } else if (parsed.intentType === "send_message") {
        sensitive = true;
        const isWhatsApp = appLower.includes("whatsapp") || appLower.includes("wa");
        if (isWhatsApp) {
          const encodedMsg = encodeURIComponent(msgBody);
          packageName = "com.whatsapp";
          websiteUrl = "https://web.whatsapp.com/";
          uri = phone
            ? `https://wa.me/${phone.replace(/^\+/, "")}${msgBody ? `?text=${encodedMsg}` : ""}`
            : `https://wa.me/${msgBody ? `?text=${encodedMsg}` : ""}`;
          intentUri = `intent://send${phone || msgBody ? `?${phone ? `phone=${encodeURIComponent(phone)}` : ""}${phone && msgBody ? "&" : ""}${msgBody ? `text=${encodedMsg}` : ""}` : ""}#Intent;scheme=whatsapp;package=com.whatsapp;S.browser_fallback_url=${encodeURIComponent(uri)};end`;
          title = recipient ? `WhatsApp ${recipient}` : "Open WhatsApp Message";
          requiredPermission = "WhatsApp Intent (com.whatsapp) & Contact confirmation";
          nativeLimitationNote =
            "Opens WhatsApp with your draft after you tap Open App; you still press Send inside WhatsApp. Auto-resolving contact phone numbers requires a native Android companion app.";
        } else {
          requiresNativeCompanion = true;
          uri = `sms:${phone}${msgBody ? `?body=${encodeURIComponent(msgBody)}` : ""}`;
          intentUri = uri;
          title = recipient ? `Message ${recipient}` : "Open SMS App";
          requiredPermission = "SEND_SMS / Messages App (sms:)";
          nativeLimitationNote =
            "Opens your Android Messages app with a draft; silent SMS sending and Contacts lookup require a native Android companion app.";
        }
        if (!parsed.confirmationPrompt) {
          description = `Ready to open ${isWhatsApp ? "WhatsApp" : "Messages"}${recipient ? ` for ${recipient}` : ""}${msgBody ? ` with: "${msgBody}"` : ""}. Tap below to continue.`;
        }
      } else if (parsed.intentType === "send_email") {
        sensitive = true;
        const emailTo = recipient.includes("@") ? recipient : "";
        const params = new URLSearchParams();
        if (query) params.set("subject", query);
        if (msgBody) params.set("body", msgBody);
        const qs = params.toString();
        uri = `mailto:${encodeURIComponent(emailTo)}${qs ? `?${qs}` : ""}`;
        intentUri = uri;
        websiteUrl = "https://mail.google.com/";
        title = emailTo ? `Email ${emailTo}` : "Compose Email";
        requiredPermission = "Email App Intent (mailto:)";
      } else if (parsed.intentType === "navigate") {
        const dest = query || recipient || "directions";
        const mapsEntry = findAppInRegistry("google maps");
        uri = mapsEntry ? mapsEntry.buildAppLink(dest) : `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(dest)}`;
        intentUri = mapsEntry?.buildIntentUri(dest);
        fallbackUri = `geo:0,0?q=${encodeURIComponent(dest)}`;
        websiteUrl = uri;
        packageName = "com.google.android.apps.maps";
        title = `Navigate to ${dest}`;
        requiredPermission = "ACCESS_FINE_LOCATION (used by Google Maps)";
      } else {
        // web_search
        const searchTerm = query || text;
        if (appLower.includes("youtube")) {
          const yt = findAppInRegistry("youtube")!;
          uri = yt.buildAppLink(searchTerm);
          intentUri = yt.buildIntentUri(searchTerm);
          websiteUrl = uri;
          packageName = yt.packageName;
          title = `Search YouTube: ${searchTerm}`;
          requiredPermission = "Android App Link / Intent (com.google.android.youtube)";
        } else if (appLower.includes("spotify")) {
          const sp = findAppInRegistry("spotify")!;
          uri = sp.buildAppLink(searchTerm);
          intentUri = sp.buildIntentUri(searchTerm);
          websiteUrl = uri;
          packageName = sp.packageName;
          title = `Search Spotify: ${searchTerm}`;
          requiredPermission = "Android App Link / Intent (com.spotify.music)";
        } else {
          uri = `https://www.google.com/search?q=${encodeURIComponent(searchTerm)}`;
          websiteUrl = uri;
          title = `Search Google: ${searchTerm}`;
          requiredPermission = "Browser Intent (https://)";
        }
      }

      res.json({
        intentType: parsed.intentType,
        replyText: description,
        action: {
          id: actionId,
          intentType: parsed.intentType,
          title,
          description,
          appName: appRaw || undefined,
          packageName,
          recipient: recipient || undefined,
          phoneNumber: phone || undefined,
          messageText: msgBody || undefined,
          query: query || undefined,
          uri,
          intentUri,
          fallbackUri,
          websiteUrl,
          sensitive,
          requiresNativeCompanion,
          nativeLimitationNote,
          requiredPermission,
          status: "pending",
        },
      });
    } catch {
      // If intent classification fails, gracefully fall back to normal chat
      res.json({ intentType: "chat" });
    }
  });

  if (process.env.NODE_ENV === "production") {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("/{*splat}", (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true, allowedHosts: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
